// Policy head, GAE, metrics, norm and PopArt updates and grad reductions, shared by the tiny and
// GEMM backends. With USE_TINY also the tiny rollouts' steps, a block being a warp of N agents.
// - obs_norm 0 freezes the norm's stats and affine (norm_recover_db zeroes its grads); main.py's
//   backward freezes only its stats.
// - value_var_update is models.py's PopArtLinear.update, on the master weights.
#include "core.h"
#ifndef USE_TINY
#    error "USE_TINY must be set by the build (flash/cuda/__init__.py's uses_tiny() decides it)"
#endif
#define ADV_EPS 1e-8f
#if __CUDA_ARCH__ >= 900  // programmatic dependent launch: jit.py launches kernels holding PDL_WAIT() early
#define PDL_WAIT() asm volatile("griddepcontrol.wait;" ::: "memory")  // the previous kernel's writes visible
#define PDL_TRIGGER() asm volatile("griddepcontrol.launch_dependents;")  // the next may start its prologue
#else
#define PDL_WAIT()
#define PDL_TRIGGER()
#endif
#define M 16  // mma tile: M x N x K
#define N 8
#define K 16
#define NORM_OFF (USE_NORM * 2 * N_OBS)
#define LOGSTD_MIN (-20.f)  // main.rollout's clip
#define LOGSTD_MAX 2.f
#define N_OUT (N_ACT_OUT + 1)  // action outputs + value

#define DISC_CHOICES(h) ((h) ? N_DISC_CHOICES_1 : N_DISC_CHOICES_0)  // literal: logp stays in registers

__device__ __forceinline__ void read_logp(const f16 *out, f32 *logp, i32 stride) {  // logp: out's rows, logstd clipped
    for (i32 j = 0; j < N_CONT_ACTS; j++) {
        logp[j] = __half2float(out[j * stride]);
        f32 logstd = __half2float(out[(N_CONT_ACTS + j) * stride]);
        logp[N_CONT_ACTS + j] = logstd < LOGSTD_MIN ? LOGSTD_MIN
                              : logstd > LOGSTD_MAX ? LOGSTD_MAX : logstd;
    }
    #pragma unroll
    for (i32 h = 0, offset = 2 * N_CONT_ACTS; h < N_DISC_ACTS; offset += DISC_CHOICES(h++)) {
        const f16 *logits = &out[offset * stride];
        f32 max_logit = __half2float(logits[0]), denom = 0.f;
        for (i32 j = 1; j < DISC_CHOICES(h); j++)
            max_logit = fmaxf(max_logit, __half2float(logits[j * stride]));
        for (i32 j = 0; j < DISC_CHOICES(h); j++)
            denom += __expf(__half2float(logits[j * stride]) - max_logit);
        f32 logsum = max_logit + __logf(denom);
        for (i32 j = 0; j < DISC_CHOICES(h); j++)
            logp[offset + j] = __half2float(logits[j * stride]) - logsum;
    }
}

__device__ __forceinline__ f32 compute_logp_act(const f32 *logp, const f32 *act) {
    f32 lp = 0.f;
    for (i32 j = 0; j < N_CONT_ACTS; j++) {
        f32 logstd = logp[N_CONT_ACTS + j];
        f32 z = (act[j] - logp[j]) / __expf(logstd);
        lp += -.5f * (z * z + 2.f * logstd + 1.8378770664f);  // log(2 pi)
    }
    #pragma unroll
    for (i32 h = 0, offset = 2 * N_CONT_ACTS; h < N_DISC_ACTS; offset += DISC_CHOICES(h++))
        lp += logp[offset + (i32)act[N_CONT_ACTS + h]];
    return lp;
}

__device__ __forceinline__ i32 rand_row(i32 run_id, i32 i, i32 n_per_run, i32 shift) {
    i32 r = i + shift;
    return run_id * n_per_run + (r < n_per_run ? r : r - n_per_run);
}

__device__ __forceinline__ f32 value_sigma(Buffers bufs, i32 run_id) {
    return sqrtf(fmaxf(bufs.value_var[run_id], POPART_MIN_VAR));
}

__device__ __forceinline__ f32
sample_acts(const f16 *out, f32 value, Buffers bufs, i32 idx, i32 run_id, const f32 *rands, i32 stride = N) {
    value = value * value_sigma(bufs, run_id) + bufs.value_mean[run_id];
    bufs.value[idx] = value;
    f32 logp_reg[N_DISC_LOGITS + 2 * N_CONT_ACTS];
    f32 *act = &bufs.act[idx * N_ACT];
    read_logp(out, logp_reg, stride);
    for (i32 j = 0; j < N_CONT_ACTS; j++)
        act[j] = logp_reg[j]
                 + (rands[j] < 1.f ? __expf(logp_reg[N_CONT_ACTS + j]) * normcdfinv(rands[j]) : 0.f);
    #pragma unroll
    for (i32 h = 0, offset = 2 * N_CONT_ACTS; h < N_DISC_ACTS; offset += DISC_CHOICES(h++)) {
        i32 dim = DISC_CHOICES(h), a = dim - 1;
        const f32 *lp = &logp_reg[offset];
        f32 r = rands[N_CONT_ACTS + h], cumsum = 0.f;
        if (r < 1.f) {
            f32 total = 0.f;
            for (i32 j = 0; j < dim; j++) total += expf(lp[j]);
            r *= total;  // f16 logp sum < 1: r past it would force the last action
            for (i32 j = 0; j < dim; j++)
                if (r <= (cumsum += expf(lp[j]))) { a = j; break; }
        } else {  // rand 1: greedy
            a = 0;
            for (i32 j = 1; j < dim; j++) if (lp[j] > lp[a]) a = j;
        }
        act[N_CONT_ACTS + h] = (f32)a;
    }
    return value;
}

struct RolloutSums { f32 adv = 0.f, adv_sq = 0.f, target = 0.f, target_sq = 0.f; };
extern "C" const i32 n_rollout_sums = sizeof(RolloutSums) / sizeof(f32);

__device__ __forceinline__ void
gae_and_return(Buffers bufs, const RunConfig *config, const f32 *reward, const f32 *value,
               const i8 *done, i32 stride, i32 n_steps, i32 agent_idx, i32 n_agents, RolloutSums *sums) {
    f32 gamma = config->gamma, lambda_ = config->lambda_, advantage = 0.f, next_value = 0.f;  // no bootstrap
    f32 a_sum = 0.f, a_sumsq = 0.f, t_sum = 0.f, t_sumsq = 0.f;
    for (i32 s = n_steps - 1; s >= 0; s--) {
        f32 not_done = done[s * stride] ? 0.f : 1.f, v = value[s * stride], target;
        advantage = reward[s * stride] + gamma * next_value * not_done - v
                    + gamma * lambda_ * not_done * advantage;
        bufs.adv[s * n_agents + agent_idx] = advantage;
        next_value = v;
        target = v + advantage;
        a_sum += advantage;
        a_sumsq += advantage * advantage;
        t_sum += target;
        t_sumsq += target * target;
    }
    sums->adv += a_sum;
    sums->adv_sq += a_sumsq;
    sums->target += t_sum;
    sums->target_sq += t_sumsq;
    f32 running_return = bufs.running_return[agent_idx];
    f32 *metrics_return = &bufs.metrics[(i64)METRIC_RETURN_COL * n_steps * n_agents + agent_idx];
    for (i32 s = 0; s < n_steps; s++)
        metrics_return[(i64)s * n_agents] = track_return(reward[s * stride], done[s * stride], &running_return);
    bufs.running_return[agent_idx] = running_return;
}

__device__ __forceinline__ f32 compute_entropy_disc(const f32 *logp, f32 *entropy_per_head) {
    f32 total = 0.f;
    #pragma unroll
    for (i32 h = 0, offset = 2 * N_CONT_ACTS; h < N_DISC_ACTS; offset += DISC_CHOICES(h++)) {
        f32 entropy_h = 0.f;
        for (i32 j = offset; j < offset + DISC_CHOICES(h); j++) {
            f32 p = __expf(logp[j]);
            if (p > 0.f) entropy_h -= p * logp[j];
        }
        entropy_per_head[h] = entropy_h;
        total += entropy_h;
    }
    return total;
}

__device__ __forceinline__ f32 compute_entropy_cont(const f32 *logp) {
    f32 entropy = 0.f;
    for (i32 j = 0; j < N_CONT_ACTS; j++)
        entropy += 1.4189385332f + logp[N_CONT_ACTS + j];  // (1 + log(2 pi)) / 2
    return entropy;
}

__device__ __forceinline__ f32
dloss_for_row(i32 j, const f32 *logp, const f32 *act, f32 adv_normed, f32 v_err,
              const f32 *entropy_per_head, f32 entropy_coef, f32 value_coef) {
    if (j < 2 * N_CONT_ACTS) {
        i32 a = j < N_CONT_ACTS ? j : j - N_CONT_ACTS;
        f32 logstd = logp[N_CONT_ACTS + a], std = __expf(logstd);
        f32 z = (act[a] - logp[a]) / std;
        if (j < N_CONT_ACTS) return -adv_normed * z / std;
        if (logstd <= LOGSTD_MIN || logstd >= LOGSTD_MAX) return 0.f;  // clipped: no gradient
        return -adv_normed * (z * z - 1.f) - entropy_coef;
    }
    if (j < N_ACT_OUT) {
        i32 h = 0, local = j - 2 * N_CONT_ACTS;
        while (local >= DISC_CHOICES(h)) local -= DISC_CHOICES(h++);
        f32 p = __expf(logp[j]);
        return -adv_normed * ((local == (i32)act[N_CONT_ACTS + h] ? 1.f : 0.f) - p)
               + entropy_coef * p * (logp[j] + entropy_per_head[h]);
    }
    return value_coef * v_err;
}

__device__ __host__ static inline i32 get_w_off(i32 l) {
    return (l == 0) ? 0 : (N_OBS * N_HIDDEN + (l - 1) * N_HIDDEN * N_HIDDEN);
}

__device__ __host__ static inline i32 get_b_off(i32 l) {
    return NORM_OFF + l * N_HIDDEN;
}

__device__ __host__ static inline i32 gru_w_off(i32 l, i32 is_h = 0) {  // MinGRU layer l's Wz/Wh; l N_LAYERS: the head
    return N_OBS * N_HIDDEN + (2 * l + is_h) * N_HIDDEN * N_HIDDEN;
}

__device__ __host__ static inline i32 gru_b_off(i32 l, i32 is_h = 0) {
    return NORM_OFF + N_HIDDEN + (2 * l + is_h) * N_HIDDEN;
}

#if USE_NORM
__device__ __forceinline__ void
norm_affine(Net net, const RunConfig *run_config, i32 run_id, i32 k, f32 *scale, f32 *shift) {
    i32 idx = run_id * N_OBS + k;
    const f16 *net_b = &((const f16 *)net.b)[run_id * net.b_size];
    f32 sc = __half2float(net_b[k]) / sqrtf(net.norm_var[idx] + run_config[run_id].norm_eps);
    *scale = sc;
    *shift = __half2float(net_b[N_OBS + k]) - net.norm_mean[idx] * sc;
}

__device__ __forceinline__ void
norm_affine_smem(Net net, const RunConfig *run_config, i32 run_id, f32 *s_scale, f32 *s_shift) {
    for (i32 k = threadIdx.x; k < N_OBS; k += blockDim.x)
        norm_affine(net, run_config, run_id, k, &s_scale[k], &s_shift[k]);
    __syncthreads();
}

__device__ __forceinline__ void
norm_accum_stats(const f32 *obs, i32 n_rows, i32 obs_stride, f32 *s_sum, f32 *s_sumsq, i32 tid) {
    for (i32 k = tid; k < N_OBS; k += WARP_SIZE) {
        f32 sum = 0.f, sumsq = 0.f;
        for (i32 e = 0; e < n_rows; e++) {
            f32 v = obs[e * obs_stride + k];
            sum += v;
            sumsq += v * v;
        }
        s_sum[k] += sum;
        s_sumsq[k] += sumsq;
    }
}

__device__ __forceinline__ void
norm_recover_db(const f16 *net_w, const f16 *net_b, const f32 *dw0, const f32 *db0,
                f32 *db_s, i32 obs_norm, i32 tid, i32 stride = WARP_SIZE) {
    for (i32 k = tid; k < N_OBS; k += stride) {
        f32 dweight_k = 0.f, dbias_k = 0.f;
        for (i32 h = 0; h < N_HIDDEN; h++) {
            f32 w = __half2float(net_w[h * N_OBS + k]);  // layer 0's
            dweight_k += w * dw0[h * N_OBS + k];
            dbias_k += w * db0[h];
        }
        f32 gamma = __half2float(net_b[k]);  // f16 norm weights do reach exactly 0 in long runs: x/0 = inf
        f32 dweight_correct = gamma != 0.f ? (dweight_k - __half2float(net_b[N_OBS + k]) * dbias_k) / gamma : 0.f;
        db_s[k] = obs_norm ? dweight_correct : 0.f;
        db_s[N_OBS + k] = obs_norm ? dbias_k : 0.f;
    }
    __syncwarp();
}
#endif  // USE_NORM

__global__ void norm_update(Net net, i32 bs_per_run) {
    i32 run_id = blockIdx.y;
    i32 k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= N_OBS) return;
    i32 off = run_id * N_OBS + k;
    f32 inv_bs = 1.f / bs_per_run;
    f32 batch_mean = net.norm_sum[off] * inv_bs;
    f32 batch_var = net.norm_sumsq[off] * inv_bs - batch_mean * batch_mean;
    if (batch_var < 0.f) batch_var = 0.f;  // harmless next to norm_eps (1e-5)
    batch_var *= (f32)bs_per_run / (bs_per_run - 1);
    net.norm_sum[off] = 0.f;
    net.norm_sumsq[off] = 0.f;
    f32 factor = 1.f / (f32)(net.norm_count[run_id] + 1);  // norm_bump_count bumps it: other blocks still read it
    net.norm_mean[off] += factor * (batch_mean - net.norm_mean[off]);
    net.norm_var[off] += factor * (batch_var - net.norm_var[off]);
}

__global__ void norm_bump_count(Net net, i32 n_runs) {
    i32 run_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (run_id < n_runs) net.norm_count[run_id] += 1;
}

__device__ __forceinline__ void
store_step_metrics(Buffers bufs, i64 idx, i64 col_stride, const f32 *metric_reg) {  // idx: the env's first agent
    for (i32 a = 0; a < N_AGENTS_PER_ENV; a++) {
        f32 *metrics = &bufs.metrics[idx + a];
        metrics[METRIC_REWARD_COL * col_stride] = bufs.reward[idx + a];
        metrics[METRIC_DONE_COL * col_stride] = (f32)bufs.done[idx + a];
        for (i32 m = 0; m < N_METRICS; m++)
            metrics[(METRIC_ENV_COL + m) * col_stride] = metric_reg[a * N_METRICS + m];
    }
}

__device__ __forceinline__ void
store_loss_metrics(Buffers bufs, i64 idx, i64 col_stride, f32 policy_loss, f32 entropy, f32 value_loss) {
    bufs.metrics[METRIC_POLICY_LOSS_COL * col_stride + idx] = policy_loss;
    bufs.metrics[METRIC_ENTROPY_COL * col_stride + idx] = entropy;
    bufs.metrics[METRIC_VALUE_LOSS_COL * col_stride + idx] = value_loss;
}

__device__ __forceinline__ void rollout_epilogue(Buffers bufs, i32 run_id, i32 bs_per_run, RolloutSums sums) {
    __shared__ i32 is_last_block;
    i32 tid = threadIdx.x;
    f32 *vals = (f32 *)&sums;
    for (i32 i = 0; i < n_rollout_sums; i++) vals[i] = warp_sum(vals[i]);  // lane 0's
    f32 *slots = &bufs.block_sums[(i64)run_id * gridDim.x * n_rollout_sums];
    if (tid == 0) {
        for (i32 i = 0; i < n_rollout_sums; i++) slots[blockIdx.x * n_rollout_sums + i] = vals[i];
        __threadfence();
        is_last_block = atomicAdd(&bufs.adv_block_counter[run_id], 1) == gridDim.x - 1;
    }
    __syncthreads();
    if (is_last_block) {
        RolloutSums tot;
        f32 *tot_vals = (f32 *)&tot;
        for (i32 j = tid; j < gridDim.x; j += blockDim.x)
            for (i32 i = 0; i < n_rollout_sums; i++) tot_vals[i] += slots[j * n_rollout_sums + i];
        for (i32 i = 0; i < n_rollout_sums; i++) tot_vals[i] = warp_sum(tot_vals[i]);
        if (tid == 0) {
            f32 mean = tot.adv / bs_per_run;
            f32 var = (tot.adv_sq / bs_per_run - mean * mean) * (f32)bs_per_run
                      / (bs_per_run > 1 ? bs_per_run - 1 : 1);
            bufs.adv_mean[run_id] = mean;
            bufs.adv_std[run_id] = sqrtf(fmaxf(var, 0.f));
            bufs.value_target_sums[run_id * 2] = tot.target;
            bufs.value_target_sums[run_id * 2 + 1] = tot.target_sq;
            bufs.adv_block_counter[run_id] = 0;
        }
    }
}

#define METRIC_BLOCK_SIZE 8192  // metrics per block of mean_metrics
#define N_LOSS_COLS (METRIC_ENV_COL - METRIC_POLICY_LOSS_COL)

__device__ __forceinline__ i32 mean_col(i32 y, i32 is_loss) {  // the rollout's means skip the loss cols
    return is_loss ? METRIC_POLICY_LOSS_COL + y : y < METRIC_POLICY_LOSS_COL ? y : y + N_LOSS_COLS;
}

__global__ void mean_metrics(Buffers bufs, i32 n_agents, i32 steps_per_block, i32 is_loss) {
    __shared__ f32 warp_vals[2 * THREADS / WARP_SIZE];
    __shared__ i32 is_last_block;
    i32 tid = threadIdx.x, n_runs = bufs.n_runs, agents_per_run = n_agents / n_runs;
    i32 s_end = min(bufs.n_steps, (blockIdx.x + 1) * steps_per_block);
    const f32 *metric = &bufs.metrics[(i64)mean_col(blockIdx.y, is_loss) * bufs.n_steps * n_agents
                                      + blockIdx.z * agents_per_run];
    f32 sum = 0.f, count = 0.f;
    for (i32 s = blockIdx.x * steps_per_block; s < s_end; s++)
        for (i32 a = tid; a < agents_per_run; a += THREADS) {
            f32 v = metric[(i64)s * n_agents + a];
            if (v == v) { sum += v; count += 1.f; }
        }
    sum = warp_sum(sum);
    count = warp_sum(count);
    if (tid % WARP_SIZE == 0) {
        warp_vals[2 * (tid / WARP_SIZE)] = sum;
        warp_vals[2 * (tid / WARP_SIZE) + 1] = count;
    }
    __syncthreads();
    if (tid == 0) {
        for (i32 w = 1; w < THREADS / WARP_SIZE; w++) {
            sum += warp_vals[2 * w];
            count += warp_vals[2 * w + 1];
        }
        i32 slot = (blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
        bufs.metric_slots[2 * slot] = sum;
        bufs.metric_slots[2 * slot + 1] = count;
        __threadfence();
        is_last_block = atomicAdd(bufs.metric_counter, 1) == gridDim.x * gridDim.y * gridDim.z - 1;
    }
    __syncthreads();
    if (!is_last_block) return;
    for (i32 i = tid / WARP_SIZE; i < gridDim.y * gridDim.z; i += THREADS / WARP_SIZE) {
        const f32 *slots = &bufs.metric_slots[2 * i * gridDim.x];
        sum = count = 0.f;
        for (i32 c = tid % WARP_SIZE; c < gridDim.x; c += WARP_SIZE) {
            sum += slots[2 * c];
            count += slots[2 * c + 1];
        }
        sum = warp_sum(sum);
        count = warp_sum(count);
        if (tid % WARP_SIZE == 0)
            bufs.metrics_mean[mean_col(i % gridDim.y, is_loss) * n_runs + i / gridDim.y] = count ? sum / count : NAN;
    }
    if (tid == 0) *bufs.metric_counter = 0;
}

static void launch_mean_metrics(Envs *envs, Buffers *bufs, i32 is_loss) {
    i32 steps_per_block = CDIV(METRIC_BLOCK_SIZE, envs->n_agents / bufs->n_runs);
    i32 n_cols = is_loss ? N_LOSS_COLS : METRIC_ENV_COL - N_LOSS_COLS + N_METRICS;
    dim3 grid(CDIV(bufs->n_steps, steps_per_block), n_cols, bufs->n_runs);
    mean_metrics<<<grid, THREADS>>>(*bufs, envs->n_agents, steps_per_block, is_loss);
}

#define REDUCE_SLICE 256  // partials a block of reduce_blocks' first pass sums, when there are more than 4 slices

// block (WARP_SIZE, rows): a value per lane, its partials split over the rows. grid.z > 1: the first pass, each z sums
// a slice of partials into its first one; else the partials every slice-th, into out
__global__ void
reduce_blocks_kernel(f32 *out, f32 *block_vals, i32 size_per_run, i32 bwd_blocks_per_run, i32 accumulate,
                     i32 out_stride, i32 slice) {
    __shared__ f32 row_sums[WARP_SIZE][WARP_SIZE];
    i32 run_id = blockIdx.y, j = blockIdx.x * WARP_SIZE + threadIdx.x, first_pass = gridDim.z > 1;
    i32 b0 = blockIdx.z * slice, b_end = first_pass ? min(b0 + slice, bwd_blocks_per_run) : bwd_blocks_per_run;
    i32 b_step = first_pass ? 1 : slice;
    f32 *vals = &block_vals[(i64)run_id * bwd_blocks_per_run * size_per_run + j], sum = 0.f;  // can pass 2^31
    if (j < size_per_run)
        for (i32 b = b0 + threadIdx.y * b_step; b < b_end; b += blockDim.y * b_step) sum += vals[(i64)b * size_per_run];
    row_sums[threadIdx.y][threadIdx.x] = sum;
    __syncthreads();
    if (threadIdx.y > 0 || j >= size_per_run) return;
    sum = 0.f;
    for (i32 r = 0; r < blockDim.y; r++) sum += row_sums[r][threadIdx.x];
    if (first_pass) {
        vals[(i64)b0 * size_per_run] = sum;
        return;
    }
    i32 out_idx = run_id * (out_stride < 0 ? size_per_run : out_stride) + j;
    out[out_idx] = (accumulate ? out[out_idx] : 0.f) + sum;
}

static void reduce_blocks(f32 *out, f32 *block_vals, i32 size_per_run, i32 bwd_blocks_per_run,
                          i32 n_runs, i32 accumulate = 0, i32 out_stride = -1) {
    i32 n_slices = CDIV(bwd_blocks_per_run, REDUCE_SLICE), slice = n_slices > 4 ? REDUCE_SLICE : 1;
    dim3 grid(CDIV(size_per_run, WARP_SIZE), n_runs, n_slices);
    if (slice > 1)
        reduce_blocks_kernel<<<grid, dim3(WARP_SIZE, WARP_SIZE)>>>(out, block_vals, size_per_run, bwd_blocks_per_run,
                                                                    accumulate, out_stride, slice);
    dim3 block(WARP_SIZE, min(WARP_SIZE, CDIV(CDIV(bwd_blocks_per_run, slice), 8)));
    reduce_blocks_kernel<<<dim3(grid.x, n_runs), block>>>(out, block_vals, size_per_run, bwd_blocks_per_run,
                                                          accumulate, out_stride, slice);
}

__global__ void value_var_update(Buffers bufs, Net net, i32 bs_per_run) {
    __shared__ f32 s_scale[2];  // the value row's w' = w * a, b' = b * a + c
    i32 run_id = blockIdx.x, n = bs_per_run;
    if (threadIdx.x == 0) {
        f32 sum = bufs.value_target_sums[run_id * 2];
        f32 sumsq = bufs.value_target_sums[run_id * 2 + 1];
        f32 var = (sumsq - sum * sum / n) / (n - 1);
        f32 sigma = value_sigma(bufs, run_id), mu = bufs.value_mean[run_id];
        bufs.value_var[run_id] += .1f * (var - bufs.value_var[run_id]);
        bufs.value_mean[run_id] += .1f * (sum / n - mu);
        f32 sigma_new = value_sigma(bufs, run_id);
        s_scale[0] = sigma / sigma_new;
        s_scale[1] = (mu - bufs.value_mean[run_id]) / sigma_new;
    }
    __syncthreads();
    i64 w0 = (i64)(run_id + 1) * net.w_size - N_HIDDEN, b0 = (i64)(run_id + 1) * net.b_size - 1;  // the last row
    for (i32 k = threadIdx.x; k <= N_HIDDEN; k += blockDim.x) {
        f16 *p = k < N_HIDDEN ? &((f16 *)net.w)[w0 + k] : &((f16 *)net.b)[b0];
        f32 *res = k < N_HIDDEN ? &net.w_res[w0 + k] : &net.b_res[b0];
        f32 master = (__half2float(*p) + *res) * s_scale[0] + (k < N_HIDDEN ? 0.f : s_scale[1]);
        *p = __float2half(master);
        *res = master - __half2float(*p);
    }
}

static void norm_value_update(Envs *envs, Buffers *bufs, Net *net, i32 obs_norm, i32 value_norm) {
    i32 n_runs = bufs->n_runs, bs_per_run = envs->n_agents / n_runs * bufs->n_steps;
    if (USE_NORM && obs_norm) {
        norm_update<<<dim3(CDIV(N_OBS, THREADS), n_runs), THREADS>>>(*net, bs_per_run);
        norm_bump_count<<<CDIV(n_runs, THREADS), THREADS>>>(*net, n_runs);
    }
    if (value_norm) value_var_update<<<n_runs, THREADS>>>(*bufs, *net, bs_per_run);
}

#if USE_TINY
__device__ __forceinline__ void copy_ram_s(Envs envs, u8 *ram_s, i32 env0, bool load) {  // u32s: rams are 4-aligned
    for (i32 j = threadIdx.x; j < (N / N_AGENTS_PER_ENV) * (N_RAM_BYTES / 4); j += WARP_SIZE) {
        i32 env = j / (N_RAM_BYTES / 4), word = j % (N_RAM_BYTES / 4);
        u32 *ram = &((u32 *)envs.ram)[(i64)(env0 + env) * (envs.ram_stride / 4) + word];
        if (load) ((u32 *)ram_s)[j] = *ram;
        else *ram = ((u32 *)ram_s)[j];
    }
}

__device__ __forceinline__ void store_env_ram(Envs envs, Buffers bufs, const u8 *ram_s, i32 env0, i32 s) {
    const i32 words = N_RAM_OBS_BYTES / 4;  // env_ram keeps each env's ram's obs prefix
    u32 *out = &((u32 *)bufs.env_ram)[((i64)s * (envs.n_agents / N_AGENTS_PER_ENV) + env0) * words];
    for (i32 j = threadIdx.x; j < N / N_AGENTS_PER_ENV * words; j += WARP_SIZE)
        out[j] = ((const u32 *)ram_s)[j / words * (N_RAM_BYTES / 4) + j % words];
}

__device__ __forceinline__ void
load_rands(Buffers bufs, i32 n_agents, i32 rand_step, i32 rand_agent, i32 rand_env, f32 *act_r, f32 *env_r) {
    if (threadIdx.x >= N) return;
    for (i32 k = 0; k < N_ACT; k++)
        act_r[k] = bufs.act_rand[(rand_step * n_agents + rand_agent) * N_ACT + k];
    for (i32 k = 0; k < N_RANDS; k++)
        env_r[k] = bufs.env_rand[(rand_step * (n_agents / N_AGENTS_PER_ENV) + rand_env) * N_RANDS + k];
}

__device__ __forceinline__ void  // USE_NORM: normed
env_obs(Envs envs, u8 *ram_s, f32 *obs_s, i32 stride, const f32 *scale_s, const f32 *shift_s) {
    i32 agent = threadIdx.x % N;
    if (threadIdx.x >= N) return;
    f32 *obs = &obs_s[agent * stride];
    EnvObsRam *ram = (EnvObsRam *)&ram_s[agent / N_AGENTS_PER_ENV * N_RAM_BYTES];
    env_ram_obs(envs.config, ram, agent % N_AGENTS_PER_ENV, obs);
#    if USE_NORM
    for (i32 k = 0; k < N_OBS; k++) obs[k] = obs[k] * scale_s[k] + shift_s[k];
#    endif
}

__device__ __forceinline__ void
act_and_step(Envs envs, Buffers bufs, u8 *ram_s, const f16 *output_s,
             const f32 *value_s, i32 idx, i32 run_id, f32 *act_r, f32 *env_r) {
    i32 tid = threadIdx.x, agent = tid % N;
    if (tid < N) sample_acts(&output_s[agent], value_s[agent], bufs, idx, run_id, act_r);
    __syncwarp();
    if (tid < N && agent % N_AGENTS_PER_ENV == 0) {
        f32 metric_reg[N_AGENTS_PER_ENV * N_METRICS + 1] = {0};  // a metric env_step skips counts as 0
        env_step(envs.config, (EnvRam *)&ram_s[agent / N_AGENTS_PER_ENV * N_RAM_BYTES], &bufs.act[idx * N_ACT],
                 env_r, &bufs.reward[idx], &bufs.done[idx], metric_reg);
        store_step_metrics(bufs, idx, (i64)N_STEPS * envs.n_agents, metric_reg);
    }
    __syncwarp();
}

__device__ __forceinline__ void
load_w_tile(i32 tid, f16 *w_tile_s, const f16 *w, i32 base_off, i32 t, i32 c, i32 row_lim, i32 col_lim) {
    const f16 zero = __float2half(0.f);
    for (i32 i = tid; i < M * K; i += WARP_SIZE) {
        i32 row = t * M + i / K, col = c * K + i % K;
        w_tile_s[i] = (row < row_lim && col < col_lim) ? w[base_off + row * col_lim + col] : zero;
    }
}

__device__ __forceinline__ u32 ldmatrix_offset(i32 tid) {  // lanes 0-15 address an x4's left 8 columns, 16-31 the right
    return ((tid % M) * K + (tid / M) * N) * sizeof(f16);
}

__device__ __forceinline__ void load_bias_acc(i32 tid, const f16 *net_b, i32 off, i32 dim, i32 t, u32 *out) {
    const f16 zero = __float2half(0.f);
    i32 row = t * M + (tid / (WARP_SIZE / (M / 2)));
    half2 h1 = __half2half2((row < dim) ? net_b[off + row] : zero);
    half2 h2 = __half2half2((row + M / 2 < dim) ? net_b[off + row + M / 2] : zero);
    out[0] = *reinterpret_cast<u32 *>(&h1);
    out[1] = *reinterpret_cast<u32 *>(&h2);
}

__device__ __forceinline__ void split_f16x2(f32 v0, f32 v1, u32 *hi, u32 *lo) {
    half2 h = __floats2half2_rn(v0, v1);
    float2 h_f = __half22float2(h);
    half2 l = __floats2half2_rn(v0 - h_f.x, v1 - h_f.y);
    *hi = *reinterpret_cast<u32 *>(&h);
    *lo = *reinterpret_cast<u32 *>(&l);
}

__device__ __forceinline__ void bias_to_f32(const u32 *bias_frag, f32 *acc) {
    for (i32 k = 0; k < 4; k++) acc[k] = __half2float(((const f16 *)bias_frag)[k]);
}

__device__ __forceinline__ void f32_to_frag(const f32 *acc, u32 *frag) {
    half2 lo = __floats2half2_rn(acc[0], acc[1]), hi = __floats2half2_rn(acc[2], acc[3]);
    frag[0] = *reinterpret_cast<u32 *>(&lo);
    frag[1] = *reinterpret_cast<u32 *>(&hi);
}

__device__ __forceinline__ void  // layer 0's B fragment from obs[col * stride + p], as hi + lo f16
obs_frag(const f32 *obs, i32 stride, i32 c, i32 col, u32 *hi_reg, u32 *lo_reg) {
    i32 lane = threadIdx.x % WARP_SIZE;
    for (i32 j = 0; j < K / N; j++) {
        f32 v[2] = {0.f, 0.f};
        for (i32 i = 0; i < 2; i++) {
            i32 p = c * K + j * N + (lane % (WARP_SIZE / N)) * 2 + i;
            if (p < N_OBS) v[i] = obs[col * stride + p];
        }
        split_f16x2(v[0], v[1], &hi_reg[j], &lo_reg[j]);
    }
}

static void backward_epilogue(Envs *envs, Buffers *bufs, Net *net, i32 n_blocks, i32 obs_norm, i32 value_norm) {
    i32 n_runs = bufs->n_runs;
    reduce_blocks(net->dw, net->block_dw, net->w_size, n_blocks, n_runs);
    reduce_blocks(net->db, net->block_db, net->b_size, n_blocks, n_runs);
    if (USE_NORM) {
        reduce_blocks(net->norm_sum, net->block_norm_sum, N_OBS, n_blocks, n_runs);
        reduce_blocks(net->norm_sumsq, net->block_norm_sumsq, N_OBS, n_blocks, n_runs);
    }
    norm_value_update(envs, bufs, net, obs_norm, value_norm);
    launch_mean_metrics(envs, bufs, 1);
}
#endif  // USE_TINY
