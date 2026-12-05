// MLP rollout and backward for small nets (uses_tiny picks it): one warp per block, the weights in
// registers and smem.
// - rollout: a block runs N agents through all steps. Layer 0's w sits in w0_reg, the other
//   layers' in w_s.
// - Layer 0 multiplies obs as hi + lo f16, in f32: obs' f16 rounding would perturb the whole
//   forward. The output layer accumulates in f32 too, so the value is written unrounded.
// - backward: a block sums the grads of BWD_SAMPLES samples, re-rendered from env_ram and re-run
//   forward 2 * N = K at a time (an mma's K). dw_s holds layer 0's and the output layer's dW, the
//   hidden layers' go straight to block_dw.
// - dout summed over K samples (the value row most) overflows f16, so its mmas run on
//   dout / GRAD_SCALE.
#include "common.h"
#define H_TILES CDIV(N_HIDDEN, M)
#define OUT_TILES CDIV(N_OUT, M)
#define B_TILES (H_TILES > OUT_TILES ? H_TILES : OUT_TILES)  // b_reg rows hold hidden or output biases
#define OBS_CHUNKS CDIV(N_OBS, K)
#define BWD_ACCUM_STEPS 4
#define BWD_SAMPLES (BWD_ACCUM_STEPS * WARP_SIZE)  // per block
#define OBS_STRIDE (N_RAW_OBS + ((N_RAW_OBS % 32 == 0) ? 8 : 0))  // rows 32k floats apart would bank-conflict
#define GRAD_SCALE 1024.f
static_assert(N_OBS == N_RAW_OBS && N_LAYERS > 0, "tiny_mlp: no patches, at least one hidden layer");
static_assert(M == K, "a layer's out tiles are the next one's in chunks");
#define W_SMEM_SIZE (((N_LAYERS - 1) * H_TILES + OUT_TILES) * H_TILES * M * K)  // layers 1.., w0 is in registers
#define TOTAL_B_SIZE (NORM_OFF + N_LAYERS * N_HIDDEN + N_OUT)

__device__ __host__ static inline i32 get_w_smem_off(i32 l) {
    return (l - 1) * H_TILES * H_TILES * M * K;
}

#if USE_NORM
__device__ __forceinline__ void
norm_obs_tile(f32 *obs, i32 n_rows, i32 obs_stride, const f32 *scale_s, const f32 *shift_s, i32 tid) {
    for (i32 j = tid; j < n_rows * obs_stride; j += WARP_SIZE) {
        i32 k = j % obs_stride;
        if (k < N_OBS) obs[j] = obs[j] * scale_s[k] + shift_s[k];
    }
    __syncwarp();
}
#endif

__device__ __forceinline__ void
load_net(i32 tid, f16 *net_w, f16 *net_b, u32 offset,
         f16 *stage_s, f16 *w_s, u32 *w0_reg, u32 b_reg[][B_TILES * 2]) {
    #pragma unroll
    for (i32 l = 1; l <= N_LAYERS; l++)
        for (i32 t = 0; t < (l == N_LAYERS ? OUT_TILES : H_TILES); t++)
            for (i32 c = 0; c < H_TILES; c++)
                load_w_tile(tid, &w_s[get_w_smem_off(l) + (t * H_TILES + c) * M * K], net_w, get_w_off(l), t, c,
                            l == N_LAYERS ? N_OUT : N_HIDDEN, N_HIDDEN);
    for (i32 t = 0; t < H_TILES; t++)
        for (i32 c = 0; c < OBS_CHUNKS; c++) {
            load_w_tile(tid, stage_s, net_w, get_w_off(0), t, c, N_HIDDEN, N_OBS);
            __syncwarp();
            ldmatrix_m8n8_x4(&w0_reg[(t * OBS_CHUNKS + c) * 4], stage_s, offset);
            __syncwarp();
        }
    #pragma unroll
    for (i32 l = 0; l <= N_LAYERS; l++) {
        i32 n_rows = (l == N_LAYERS) ? N_OUT : N_HIDDEN;
        for (i32 t = 0; t < CDIV(n_rows, M); t++)
            load_bias_acc(tid, net_b, get_b_off(l), n_rows, t, &b_reg[l][t * 2]);
    }
}

__device__ __forceinline__ void
forward(i32 tid, f32 *obs_s, u32 *w0_reg, u32 b_reg[][B_TILES * 2],
        f16 *w_s, u32 offset, u32 h_reg[][H_TILES * 2], f32 *out_acc) {
    u32 in_reg[H_TILES * 2];
    #pragma unroll
    for (i32 l = 0; l < N_LAYERS; l++) {
        for (i32 t = 0; t < H_TILES; t++) {
            if (l == 0) {
                f32 acc[4];
                bias_to_f32(&b_reg[0][t * 2], acc);
                for (i32 c = 0; c < OBS_CHUNKS; c++) {
                    u32 hi_reg[2], lo_reg[2];
                    obs_frag(obs_s, OBS_STRIDE, c, tid / (WARP_SIZE / N), hi_reg, lo_reg);
                    mma_m16n8k16_f32(&w0_reg[(t * OBS_CHUNKS + c) * 4], hi_reg, acc);
                    mma_m16n8k16_f32(&w0_reg[(t * OBS_CHUNKS + c) * 4], lo_reg, acc);
                }
                f32_to_frag(acc, &h_reg[0][t * 2]);
            } else {
                h_reg[l][t * 2] = b_reg[l][t * 2];
                h_reg[l][t * 2 + 1] = b_reg[l][t * 2 + 1];
                for (i32 c = 0; c < H_TILES; c++) {
                    u32 w_reg[4];
                    i32 w_tile = get_w_smem_off(l) + (t * H_TILES + c) * M * K;
                    ldmatrix_m8n8_x4(w_reg, &w_s[w_tile], offset);
                    mma_m16n8k16_f16(w_reg, &in_reg[c * 2], &h_reg[l][t * 2], &h_reg[l][t * 2]);
                }
            }
            relu(&h_reg[l][t * 2]);
        }
        for (i32 t = 0; t < H_TILES; t++) {
            movmatrix_m8n8_trans(&h_reg[l][t * 2], &in_reg[t * 2]);
            movmatrix_m8n8_trans(&h_reg[l][t * 2 + 1], &in_reg[t * 2 + 1]);
        }
    }
    for (i32 t = 0; t < OUT_TILES; t++) {
        bias_to_f32(&b_reg[N_LAYERS][t * 2], &out_acc[t * 4]);
        for (i32 c = 0; c < H_TILES; c++) {
            u32 w_reg[4];
            i32 w_tile = get_w_smem_off(N_LAYERS) + (t * H_TILES + c) * M * K;
            ldmatrix_m8n8_x4(w_reg, &w_s[w_tile], offset);
            mma_m16n8k16_f32(w_reg, &in_reg[c * 2], &out_acc[t * 4]);
        }
    }
}

__global__ void rollout(Envs envs, Buffers bufs, Net net, RunConfig *run_config) {
    __shared__ __align__(16) f16 w_s[W_SMEM_SIZE];
    __shared__ __align__(16) f16 stage_s[M * K];
    __shared__ f16 output_s[OUT_TILES * M * N];
    __shared__ f32 value_s[N];
    __shared__ __align__(16) u8 ram_s[(N / N_AGENTS_PER_ENV) * N_RAM_BYTES];
    __shared__ f32 obs_s[N * OBS_STRIDE];
    i32 tid = threadIdx.x, bid = blockIdx.x, agent = tid % N;
    i32 run_id = blockIdx.y, gid = tid / 4, tid_in_group = tid % 4;
    i32 agents_per_run = envs.n_agents / bufs.n_runs;
    i32 envs_per_run = agents_per_run / N_AGENTS_PER_ENV;
    i32 agent_idx = run_id * agents_per_run + bid * N + agent;
    f16 *net_w = &((f16 *)net.w)[run_id * net.w_size];
    f16 *net_b = &((f16 *)net.b)[run_id * net.b_size];
    u32 offset = ldmatrix_offset(tid);
    u32 w0_reg[H_TILES * OBS_CHUNKS * 4], b_reg[N_LAYERS + 1][B_TILES * 2];
    load_net(tid, net_w, net_b, offset, stage_s, w_s, w0_reg, b_reg);
    i32 rand_step = (N_STEPS - bufs.rand_roll % N_STEPS) % N_STEPS;
    i32 run_agent = bid * N + agent, run_env = run_agent / N_AGENTS_PER_ENV;
    i32 rand_agent = rand_row(run_id, run_agent, agents_per_run, bufs.rand_roll % agents_per_run);
    i32 rand_env = rand_row(run_id, run_env, envs_per_run, bufs.rand_roll % envs_per_run);
    i32 ram_env0 = run_id * envs_per_run + bid * (N / N_AGENTS_PER_ENV);
#if USE_NORM
    __shared__ f32 norm_scale_s[N_OBS], norm_shift_s[N_OBS];
    norm_affine_smem(net, run_config, run_id, norm_scale_s, norm_shift_s);
#else
    f32 *norm_scale_s = nullptr, *norm_shift_s = nullptr;
#endif
    copy_ram_s(envs, ram_s, ram_env0, true);
    __syncwarp();
    env_obs(envs, ram_s, obs_s, OBS_STRIDE, norm_scale_s, norm_shift_s);
    __syncwarp();
    for (i32 s = 0; s < N_STEPS; s++) {
        store_env_ram(envs, bufs, ram_s, ram_env0, s);
        f32 act_r[N_ACT], env_r[N_RANDS];  // loaded before forward to hide their latency behind it
        load_rands(bufs, envs.n_agents, rand_step, rand_agent, rand_env, act_r, env_r);
        f32 out_acc[OUT_TILES * 4];
        u32 h_reg[N_LAYERS][H_TILES * 2];
        forward(tid, obs_s, w0_reg, b_reg, w_s, offset, h_reg, out_acc);
        for (i32 t = 0; t < OUT_TILES; t++)
            for (i32 k = 0; k < 4; k++) {
                i32 row = t * M + tc_row(gid, k);
                if (row < N_ACT_OUT)
                    output_s[row * N + tc_col(tid_in_group, k)] = __float2half(out_acc[t * 4 + k]);
                if (row == N_ACT_OUT) value_s[tc_col(tid_in_group, k)] = out_acc[t * 4 + k];
            }
        __syncwarp();
        i32 idx = s * envs.n_agents + agent_idx;
        act_and_step(envs, bufs, ram_s, output_s, value_s, idx, run_id, act_r, env_r);
        rand_step = (rand_step + 1) % N_STEPS;
        env_obs(envs, ram_s, obs_s, OBS_STRIDE, norm_scale_s, norm_shift_s);
        __syncwarp();
    }
    copy_ram_s(envs, ram_s, ram_env0, false);
    RolloutSums sums;
    if (tid < N) {
#if N_STEPS >= 64  // the register copies below give wrong adv here (Cookie pixels, 128x1)
        gae_and_return(bufs, &run_config[run_id], &bufs.reward[agent_idx], &bufs.value[agent_idx],
                       &bufs.done[agent_idx], envs.n_agents, N_STEPS, agent_idx, envs.n_agents, &sums);
#else
        f32 value_reg[N_STEPS], reward_reg[N_STEPS];  // filled only now: kept over the steps, nvvm -O3 overlaid them
        i8 done_reg[N_STEPS];                         // with env_ram_obs's sparse vals
        #pragma unroll 128  // capped: a full unroll took 73 s to compile at 512 steps
        for (i32 s = 0; s < N_STEPS; s++) {
            i32 idx = s * envs.n_agents + agent_idx;
            value_reg[s] = bufs.value[idx], reward_reg[s] = bufs.reward[idx], done_reg[s] = bufs.done[idx];
        }
        gae_and_return(bufs, &run_config[run_id], reward_reg, value_reg, done_reg, 1, N_STEPS,
                       agent_idx, envs.n_agents, &sums);
#endif
    }
    rollout_epilogue(bufs, run_id, agents_per_run * N_STEPS, sums);
}

__global__ void
backward(Envs envs, Buffers bufs, Net net, RunConfig *run_config, i32 bs_per_run, i32 obs_norm) {
    __shared__ __align__(16) f16 w_s[W_SMEM_SIZE];
    __shared__ __align__(16) f16 stage_s[M * K];
    __shared__ f32 db_s[TOTAL_B_SIZE];
    __shared__ __align__(16) f16 dloss_s[OUT_TILES * M * K];
    __shared__ __align__(16) u8 ram_s[CDIV(2 * N, N_AGENTS_PER_ENV) * N_RAM_OBS_BYTES];
    __shared__ f32 obs_s[2 * N * OBS_STRIDE];
    constexpr i32 DW_OUT_OFF = N_OBS * N_HIDDEN;
    __shared__ f32 dw_s[DW_OUT_OFF + N_HIDDEN * N_OUT];
    i32 tid = threadIdx.x, bid = blockIdx.x, run_id = blockIdx.y;
    i32 gid = tid / 4, tid_in_group = tid % 4;
    i32 agents_per_run = envs.n_agents / bufs.n_runs;
    i32 block_idx = run_id * bs_per_run / BWD_SAMPLES + bid;
    f32 *block_dw = &net.block_dw[(i64)block_idx * net.w_size];
    f16 *net_w = &((f16 *)net.w)[run_id * net.w_size];
    f16 *net_b = &((f16 *)net.b)[run_id * net.b_size];
    f32 entropy_coef = run_config[run_id].entropy_coef, value_coef = run_config[run_id].value_coef;
    f32 adv_mean = bufs.adv_mean[run_id], adv_std = bufs.adv_std[run_id];
    u32 offset = ldmatrix_offset(tid);
    for (i32 j = tid; j < DW_OUT_OFF + N_HIDDEN * N_OUT; j += WARP_SIZE) dw_s[j] = 0.f;
    for (i32 j = tid; j < (N_LAYERS - 1) * N_HIDDEN * N_HIDDEN; j += WARP_SIZE)
        block_dw[get_w_off(1) + j] = 0.f;
    for (i32 j = tid; j < TOTAL_B_SIZE; j += WARP_SIZE) db_s[j] = 0.f;
#if USE_NORM
    __shared__ f32 feat_sum_s[N_OBS], feat_sumsq_s[N_OBS], norm_scale_s[N_OBS], norm_shift_s[N_OBS];
    for (i32 j = tid; j < N_OBS; j += WARP_SIZE) feat_sum_s[j] = feat_sumsq_s[j] = 0.f;
    norm_affine_smem(net, run_config, run_id, norm_scale_s, norm_shift_s);
#endif
    u32 w0_reg[H_TILES * OBS_CHUNKS * 4], b_reg[N_LAYERS + 1][B_TILES * 2];
    load_net(tid, net_w, net_b, offset, stage_s, w_s, w0_reg, b_reg);
    u32 zero_reg[2] = {0, 0}, one_reg[2] = {0x3C003C00, 0x3C003C00};  // f16 1s: an mma with them sums dh's rows for db
    f16 zero = __float2half(0.f);
    for (i32 j = N_OUT * K + tid; j < OUT_TILES * M * K; j += WARP_SIZE) dloss_s[j] = zero;  // padding rows
    for (i32 s = 0; s < BWD_ACCUM_STEPS; s++) {
        i32 step_base = bid * BWD_SAMPLES + s * WARP_SIZE, sample = step_base + tid;
        i32 idx = (sample / agents_per_run) * envs.n_agents + run_id * agents_per_run
                  + sample % agents_per_run;
        f32 adv = bufs.adv[idx];
        f32 adv_normed = (adv - adv_mean) / (adv_std + ADV_EPS);
        for (i32 b = 0; b < WARP_SIZE / (2 * N); b++) {
            i32 batch_start = step_base + b * (2 * N);
            i32 agent_start = run_id * agents_per_run + batch_start % agents_per_run;
            i32 env_start = agent_start / N_AGENTS_PER_ENV;
            i32 env_idx = (batch_start / agents_per_run) * (envs.n_agents / N_AGENTS_PER_ENV)
                          + env_start;
            u8 *global_ram = &bufs.env_ram[(i64)env_idx * N_RAM_OBS_BYTES];
            for (i32 j = tid; j < (i32)sizeof(ram_s) / 4; j += WARP_SIZE)
                ((u32 *)ram_s)[j] = ((u32 *)global_ram)[j];
            __syncwarp();
            if (tid < 2 * N) {
                i32 agent_idx = agent_start + tid;
                i32 env = agent_idx / N_AGENTS_PER_ENV - env_start;
                EnvObsRam *ram = (EnvObsRam *)&ram_s[env * N_RAM_OBS_BYTES];
                env_ram_obs(envs.config, ram, agent_idx % N_AGENTS_PER_ENV, &obs_s[tid * OBS_STRIDE]);
            }
            __syncwarp();
#if USE_NORM
            norm_accum_stats(obs_s, 2 * N, OBS_STRIDE, feat_sum_s, feat_sumsq_s, tid);
            norm_obs_tile(obs_s, 2 * N, OBS_STRIDE, norm_scale_s, norm_shift_s, tid);
#endif
            u32 h_reg[2][N_LAYERS][H_TILES * 2], dh_reg[2][2][H_TILES * 2];
            f32 out_acc[2][OUT_TILES * 4];
            for (i32 half = 0; half < 2; half++)
                forward(tid, &obs_s[half * N * OBS_STRIDE], w0_reg, b_reg, w_s, offset,
                        h_reg[half], out_acc[half]);
            for (i32 half = 0; half < 2; half++)
                for (i32 t = 0; t < OUT_TILES; t++)
                    for (i32 k = 0; k < 4; k++) {
                        i32 row = t * M + tc_row(gid, k), col = half * N + tc_col(tid_in_group, k);
                        if (row < N_OUT)
                            dloss_s[row * K + col] = __float2half(out_acc[half][t * 4 + k]);
                    }
            __syncwarp();
            f32 logp_reg[N_DISC_LOGITS + 2 * N_CONT_ACTS];
            read_logp(&dloss_s[tid % K], logp_reg, K);
            f32 entropy_per_head[MAX_DISC_ACTS];
            f32 entropy = compute_entropy_cont(logp_reg)
                          + compute_entropy_disc(logp_reg, entropy_per_head);
            bool is_own = tid / (2 * N) == b;  // the lane's own sample is in this batch
            if (is_own) {
                f32 logp_act = compute_logp_act(logp_reg, &bufs.act[idx * N_ACT]);
                store_loss_metrics(bufs, idx, (i64)bs_per_run * bufs.n_runs,
                                   -logp_act * adv_normed, entropy, .5f * adv * adv);
            }
            __syncwarp();
            f32 v_err = -adv / value_sigma(bufs, run_id);
            for (i32 j = 0; j < N_OUT; j++) {
                f32 dout = 0.f;
                if (is_own) {
                    dout = dloss_for_row(j, logp_reg, &bufs.act[idx * N_ACT], adv_normed, v_err,
                                         entropy_per_head, entropy_coef, value_coef);
                    dloss_s[j * K + tid % K] = __float2half(dout);
                }
                f32 sum = warp_sum(dout);
                if (tid == 0) db_s[get_b_off(N_LAYERS) + j] += sum;
            }
            __syncwarp();
            i32 cur_dh = 0;
            for (i32 o = 0; o < OUT_TILES; o++) {
                u32 dout_A_reg[4];
                ldmatrix_m8n8_x4(dout_A_reg, &dloss_s[o * M * K], offset);
                f16 *dout_A = (f16 *)dout_A_reg;
                #pragma unroll
                for (i32 i = 0; i < 8; i++)
                    dout_A[i] = __float2half(__half2float(dout_A[i]) / GRAD_SCALE);
                u32 dout_left_reg[2], dout_right_reg[2];
                movmatrix_m8n8_trans(&dout_A_reg[0], &dout_left_reg[0]);
                movmatrix_m8n8_trans(&dout_A_reg[1], &dout_left_reg[1]);
                movmatrix_m8n8_trans(&dout_A_reg[2], &dout_right_reg[0]);
                movmatrix_m8n8_trans(&dout_A_reg[3], &dout_right_reg[1]);
                for (i32 t = 0; t < H_TILES; t++) {
                    u32 h_left_reg[2] = {h_reg[0][N_LAYERS - 1][t * 2],
                                         h_reg[1][N_LAYERS - 1][t * 2]};
                    u32 h_right_reg[2] = {h_reg[0][N_LAYERS - 1][t * 2 + 1],
                                          h_reg[1][N_LAYERS - 1][t * 2 + 1]};
                    u32 dw_left_reg[2], dw_right_reg[2], wt_reg[4];
                    mma_m16n8k16_f16(dout_A_reg, h_left_reg, zero_reg, dw_left_reg);
                    mma_m16n8k16_f16(dout_A_reg, h_right_reg, zero_reg, dw_right_reg);
                    f16 *dw_ptr_l = (f16 *)dw_left_reg, *dw_ptr_r = (f16 *)dw_right_reg;
                    for (i32 k = 0; k < 4; k++) {
                        i32 row = o * M + tc_row(gid, k), col = t * K + tc_col(tid_in_group, k);
                        if (row < N_OUT) {
                            f32 *dw = &dw_s[DW_OUT_OFF + row * N_HIDDEN];
                            if (col < N_HIDDEN)
                                dw[col] += __half2float(dw_ptr_l[k]) * GRAD_SCALE;
                            if (col + N < N_HIDDEN)
                                dw[col + N] += __half2float(dw_ptr_r[k]) * GRAD_SCALE;
                        }
                    }
                    i32 w_tile = get_w_smem_off(N_LAYERS) + (o * H_TILES + t) * M * K;
                    ldmatrix_m8n8_x4_trans(wt_reg, &w_s[w_tile], offset);
                    u32 *dh_l = &dh_reg[cur_dh][0][t * 2], *dh_r = &dh_reg[cur_dh][1][t * 2];
                    mma_m16n8k16_f16(wt_reg, dout_left_reg, o ? dh_l : zero_reg, dh_l);
                    mma_m16n8k16_f16(wt_reg, dout_right_reg, o ? dh_r : zero_reg, dh_r);
                    if (o < OUT_TILES - 1) continue;
                    f16 *dh0 = (f16 *)dh_l, *dh1 = (f16 *)dh_r;
                    #pragma unroll
                    for (i32 i = 0; i < 4; i++) {
                        dh0[i] = __float2half(__half2float(dh0[i]) * GRAD_SCALE);
                        dh1[i] = __float2half(__half2float(dh1[i]) * GRAD_SCALE);
                    }
                }
            }
            #pragma unroll
            for (i32 l = N_LAYERS - 1; l >= 0; l--) {
                i32 next_dh = 1 - cur_dh;
                if (l > 0) {
                    #pragma unroll
                    for (i32 half = 0; half < 2; half++)
                        for (i32 k = 0; k < H_TILES * 2; k++) dh_reg[next_dh][half][k] = 0;
                }
                for (i32 t = 0; t < H_TILES; t++) {
                    #pragma unroll
                    for (i32 half = 0; half < 2; half++) {
                        f16 *dh_ptr = (f16 *)&dh_reg[cur_dh][half][t * 2];
                        f16 *h_ptr = (f16 *)&h_reg[half][l][t * 2];
                        for (i32 i = 0; i < 4; i++) dh_ptr[i] = zero < h_ptr[i] ? dh_ptr[i] : zero;
                    }
                    u32 dh_A_reg[4] = {dh_reg[cur_dh][0][t * 2], dh_reg[cur_dh][0][t * 2 + 1],
                                       dh_reg[cur_dh][1][t * 2], dh_reg[cur_dh][1][t * 2 + 1]};
                    u32 sum_reg[2];
                    mma_m16n8k16_f16(dh_A_reg, one_reg, zero_reg, sum_reg);
                    for (i32 k = 0; k < 4; k++) {
                        i32 row = t * M + tc_row(gid, k);
                        if (tc_col(tid_in_group, k) == 0 && row < N_HIDDEN)
                            db_s[get_b_off(l) + row] += __half2float(((f16 *)sum_reg)[k]);
                    }
                    if (l == 0) {
                        for (i32 c = 0; c < OBS_CHUNKS; c++) {
                            #pragma unroll
                            for (i32 c_half = 0; c_half < 2; c_half++) {
                                u32 obs_reg[2], dw_reg[2];
                                for (i32 j = 0; j < K / N; j++) {
                                    f32 v[2] = {0.f, 0.f};
                                    for (i32 i = 0; i < 2; i++) {
                                        i32 e = j * N + (tid % (WARP_SIZE / N)) * 2 + i;
                                        i32 p = c * K + c_half * N + tid / (WARP_SIZE / N);
                                        if (p < N_OBS) v[i] = obs_s[e * OBS_STRIDE + p];
                                    }
                                    half2 h2 = __floats2half2_rn(v[0], v[1]);
                                    obs_reg[j] = *reinterpret_cast<u32 *>(&h2);
                                }
                                mma_m16n8k16_f16(dh_A_reg, obs_reg, zero_reg, dw_reg);
                                for (i32 k = 0; k < 4; k++) {
                                    i32 row = tc_row(gid, k), col = tc_col(tid_in_group, k);
                                    i32 obs_k = c * K + c_half * N + col;
                                    if (obs_k < N_OBS && t * M + row < N_HIDDEN)
                                        dw_s[(t * M + row) * N_OBS + obs_k] +=
                                            __half2float(((f16 *)dw_reg)[k]);
                                }
                            }
                        }
                    } else {
                        u32 dh_left_reg[2], dh_right_reg[2];
                        movmatrix_m8n8_trans(&dh_A_reg[0], &dh_left_reg[0]);
                        movmatrix_m8n8_trans(&dh_A_reg[1], &dh_left_reg[1]);
                        movmatrix_m8n8_trans(&dh_A_reg[2], &dh_right_reg[0]);
                        movmatrix_m8n8_trans(&dh_A_reg[3], &dh_right_reg[1]);
                        for (i32 c = 0; c < H_TILES; c++) {
                            u32 h_left_reg[2] = {h_reg[0][l - 1][c * 2], h_reg[1][l - 1][c * 2]};
                            u32 h_right_reg[2] = {h_reg[0][l - 1][c * 2 + 1],
                                                  h_reg[1][l - 1][c * 2 + 1]};
                            u32 dw_left_reg[2], dw_right_reg[2], wt_reg[4];
                            mma_m16n8k16_f16(dh_A_reg, h_left_reg, zero_reg, dw_left_reg);
                            mma_m16n8k16_f16(dh_A_reg, h_right_reg, zero_reg, dw_right_reg);
                            f16 *dw_ptr_l = (f16 *)dw_left_reg, *dw_ptr_r = (f16 *)dw_right_reg;
                            for (i32 k = 0; k < 4; k++) {
                                i32 row = t * M + tc_row(gid, k);
                                i32 col = c * K + tc_col(tid_in_group, k);
                                if (row < N_HIDDEN) {
                                    f32 *dw = &block_dw[get_w_off(l) + row * N_HIDDEN];
                                    if (col < N_HIDDEN)
                                        dw[col] += __half2float(dw_ptr_l[k]);
                                    if (col + N < N_HIDDEN)
                                        dw[col + N] += __half2float(dw_ptr_r[k]);
                                }
                            }
                            u32 *dh_l = &dh_reg[next_dh][0][c * 2];
                            u32 *dh_r = &dh_reg[next_dh][1][c * 2];
                            i32 w_tile = get_w_smem_off(l) + (t * H_TILES + c) * M * K;
                            ldmatrix_m8n8_x4_trans(wt_reg, &w_s[w_tile], offset);
                            mma_m16n8k16_f16(wt_reg, dh_left_reg, dh_l, dh_l);
                            mma_m16n8k16_f16(wt_reg, dh_right_reg, dh_r, dh_r);
                        }
                    }
                }
                cur_dh = next_dh;
            }
        }
    }
    __syncwarp();
#if USE_NORM
    norm_recover_db(net_w, net_b, &dw_s[get_w_off(0)], &db_s[get_b_off(0)], db_s, obs_norm, tid);
    for (i32 k = tid; k < N_OBS; k += WARP_SIZE) {
        net.block_norm_sum[block_idx * N_OBS + k] = feat_sum_s[k];
        net.block_norm_sumsq[block_idx * N_OBS + k] = feat_sumsq_s[k];
    }
#endif
    for (i32 j = tid; j < DW_OUT_OFF; j += WARP_SIZE) block_dw[j] = dw_s[j] / bs_per_run;
    for (i32 j = tid; j < N_HIDDEN * N_OUT; j += WARP_SIZE)
        block_dw[get_w_off(N_LAYERS) + j] = dw_s[DW_OUT_OFF + j] / bs_per_run;
    for (i32 j = tid; j < (N_LAYERS - 1) * N_HIDDEN * N_HIDDEN; j += WARP_SIZE)
        block_dw[get_w_off(1) + j] /= bs_per_run;
    f32 *block_db = &net.block_db[block_idx * TOTAL_B_SIZE];
    for (i32 j = tid; j < TOTAL_B_SIZE; j += WARP_SIZE) block_db[j] = db_s[j] / bs_per_run;
}

extern "C" {
void run_rollout(Envs *envs, Buffers *bufs, Net *net, RunConfig *config) {
    dim3 grid(CDIV(envs->n_agents / bufs->n_runs, N), bufs->n_runs);
    rollout<<<grid, WARP_SIZE>>>(*envs, *bufs, *net, config);
    launch_mean_metrics(envs, bufs, 0);
}

void run_backward(Envs *envs, Buffers *bufs, Net *net, RunConfig *config, i32 obs_norm, i32 value_norm) {
    i32 n_runs = bufs->n_runs, bs_per_run = envs->n_agents / n_runs * bufs->n_steps;
    i32 blocks_per_run = bs_per_run / BWD_SAMPLES;
    dim3 grid(blocks_per_run, n_runs);
    backward<<<grid, WARP_SIZE>>>(*envs, *bufs, *net, config, bs_per_run, obs_norm);
    backward_epilogue(envs, bufs, net, blocks_per_run, obs_norm, value_norm);
}
}
