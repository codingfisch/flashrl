// MinGRU rollout and backward for small nets (uses_tiny picks it); weights stream from global
// memory via smem tiles.
// - Per layer z then h_tilde weights (w_off, b_off), each [N_HIDDEN][N_HIDDEN]; layer N_LAYERS is
//   the decoder.
// - rollout: a warp runs N agents through all steps with the state in registers, writing each
//   step's to rnn_h[s].
// - Layer 0 multiplies obs as hi + lo f16, in f32: x0's f16 rounding would perturb the whole
//   forward. The decoder accumulates in f32 too, so the value is written unrounded.
// - backward: BWD_WARPS warps share a block's N agents, warp wid owning every BWD_WARPS-th hidden
//   tile and its dW. It walks the horizon backwards in chunks of CHUNK_STEPS steps, re-running
//   each chunk's forward from rnn_h and carrying dh across chunks in dh_next_reg.
// - dW sums over the whole horizon: decoder and encoder in f32 (the value row's sum overflows
//   f16), the cells' in f16 (f32 would cost 25-40% of backward via registers, for ~4x on their
//   1e-5-level error).
#include "common.h"
#define CHUNK_STEPS 2
#define CHUNK_SIZE (CHUNK_STEPS * N)  // samples
#define H_TILES CDIV(N_HIDDEN, M)
#define OBS_CHUNKS CDIV(N_OBS, K)
#define OBS_CHUNKS8 CDIV(N_OBS, N)
#define H_CHUNKS CDIV(N_HIDDEN, K)
#define H_CHUNKS8 CDIV(N_HIDDEN, N)
static_assert(N_OBS == N_RAW_OBS && N_OUT <= M, "tiny_mingru: no patches, the decoder's output is a single tile");

template <typename T>
__device__ __forceinline__ void
store_frag(T *dst, i32 stride, i32 row0, i32 col0, i32 row_lim, i32 col_lim,
           const u32 *frag, f32 scale = 1.f) {
    const f16 *ptr = (const f16 *)frag;
    for (i32 k = 0; k < 4; k++) {
        i32 lane = threadIdx.x % WARP_SIZE;
        i32 row = row0 + tc_row(lane / 4, k), col = col0 + tc_col(lane % 4, k);
        if (row >= row_lim || col >= col_lim) continue;
        if constexpr (sizeof(T) == sizeof(f16)) dst[row * stride + col] = ptr[k];
        else dst[row * stride + col] = __half2float(ptr[k]) * scale;
    }
}

template <typename T>
__device__ __forceinline__ void
store_frag(T *dst, i32 stride, i32 row0, i32 col0, i32 row_lim, i32 col_lim,
           const f32 *frag, f32 scale = 1.f) {
    for (i32 k = 0; k < 4; k++) {
        i32 lane = threadIdx.x % WARP_SIZE;
        i32 row = row0 + tc_row(lane / 4, k), col = col0 + tc_col(lane % 4, k);
        if (row < row_lim && col < col_lim) dst[row * stride + col] = (T)(frag[k] * scale);
    }
}

__device__ __forceinline__ void copy_state(f16 *state, f32 *buf, i32 agent0, bool load) {
    i32 lane = threadIdx.x % WARP_SIZE;
    for (i32 l = 0; l < N_LAYERS; l++)
        for (i32 t = 0; t < H_TILES; t++)
            for (i32 k = 0; k < 4; k++) {
                i32 row = t * M + tc_row(lane / 4, k), agent = agent0 + tc_col(lane % 4, k);
                bool valid = row < N_HIDDEN;
                f16 &st = state[(l * H_TILES + t) * 4 + k];
                f32 *v = &buf[(agent * N_LAYERS + l) * N_HIDDEN + row];
                if (load) st = __float2half(valid ? *v : 0.f);
                else if (valid) *v = __half2float(st);
            }
}

__global__ void __launch_bounds__(WARP_SIZE, 16)  // 128 regs: uncapped, some shapes take 194, 20-30% slower
rollout(Envs envs, Buffers bufs, Net net, RunConfig *run_config) {
    __shared__ __align__(16) f16 w_tile_s[M * K];
    __shared__ f16 output_s[M * N];
    __shared__ f32 value_s[N];
    __shared__ __align__(16) u8 ram_s[(N / N_AGENTS_PER_ENV) * N_RAM_BYTES];
    __shared__ f32 obs_f32_s[N * N_OBS];
    i32 tid = threadIdx.x, agent = tid % N, tid_in_group = tid % 4, run_id = blockIdx.y;
    i32 n_agents = envs.n_agents, agents_per_run = n_agents / bufs.n_runs;
    i32 envs_per_run = agents_per_run / N_AGENTS_PER_ENV;
    i32 block_agent_start = run_id * agents_per_run + blockIdx.x * N;
    i32 block_env_start = run_id * envs_per_run + blockIdx.x * (N / N_AGENTS_PER_ENV);
    i32 agent_idx = block_agent_start + agent;
    f16 *net_w = &((f16 *)net.w)[run_id * net.w_size];
    f16 *net_b = &((f16 *)net.b)[run_id * net.b_size];
#if USE_NORM
    __shared__ f32 norm_scale_s[N_OBS], norm_shift_s[N_OBS];
    norm_affine_smem(net, run_config, run_id, norm_scale_s, norm_shift_s);
#else
    f32 *norm_scale_s = nullptr, *norm_shift_s = nullptr;
#endif
    f16 zero = __float2half(0.f);
    u32 offset = ldmatrix_offset(tid);
    u32 state_reg[N_LAYERS * H_TILES * 2];
    f16 *state_ptr = (f16 *)state_reg;
    copy_ram_s(envs, ram_s, block_env_start, true);
    __syncwarp();
    f32 *carry = &bufs.rnn_h[(i64)N_STEPS * n_agents * N_LAYERS * N_HIDDEN];
    copy_state(state_ptr, carry, block_agent_start, true);
    u32 h0_bias_reg[H_TILES * 2];
    for (i32 t = 0; t < H_TILES; t++)
        load_bias_acc(tid, net_b, NORM_OFF, N_HIDDEN, t, &h0_bias_reg[t * 2]);
    u32 z_bias_reg[N_LAYERS][H_TILES * 2], ht_bias_reg[N_LAYERS][H_TILES * 2];
    for (i32 l = 0; l < N_LAYERS; l++)
        for (i32 t = 0; t < H_TILES; t++) {
            load_bias_acc(tid, net_b, gru_b_off(l), N_HIDDEN, t, &z_bias_reg[l][t * 2]);
            load_bias_acc(tid, net_b, gru_b_off(l, 1), N_HIDDEN, t, &ht_bias_reg[l][t * 2]);
        }
    u32 out_bias_reg[2];
    load_bias_acc(tid, net_b, gru_b_off(N_LAYERS), N_OUT, 0, out_bias_reg);
    i32 rand_step = (N_STEPS - bufs.rand_roll % N_STEPS) % N_STEPS;
    i32 run_agent = blockIdx.x * N + agent, run_env = run_agent / N_AGENTS_PER_ENV;
    i32 rand_agent = rand_row(run_id, run_agent, agents_per_run, bufs.rand_roll % agents_per_run);
    i32 rand_env = rand_row(run_id, run_env, envs_per_run, bufs.rand_roll % envs_per_run);
    for (i32 s = 0; s < N_STEPS; s++) {
        f32 act_r[N_ACT], env_r[N_RANDS];  // loaded before forward to hide their latency behind it
        load_rands(bufs, n_agents, rand_step, rand_agent, rand_env, act_r, env_r);
        store_env_ram(envs, bufs, ram_s, block_env_start, s);
        __syncwarp();
        env_obs(envs, ram_s, obs_f32_s, N_OBS, norm_scale_s, norm_shift_s);
        __syncwarp();
        f32 *rnn_h = &bufs.rnn_h[(i64)s * n_agents * N_LAYERS * N_HIDDEN];
        copy_state(state_ptr, rnn_h, block_agent_start, false);
        u32 in_reg[H_TILES * 2], z_reg[H_TILES * 2], ht_reg[H_TILES * 2];
        for (i32 t = 0; t < H_TILES; t++) {
            f32 acc[4];
            bias_to_f32(&h0_bias_reg[t * 2], acc);
            for (i32 c = 0; c < OBS_CHUNKS; c++) {
                load_w_tile(tid, w_tile_s, net_w, 0, t, c, N_HIDDEN, N_OBS);
                __syncwarp();
                u32 w_reg[4], hi_reg[2], lo_reg[2];
                ldmatrix_m8n8_x4(w_reg, w_tile_s, offset);
                __syncwarp();
                obs_frag(obs_f32_s, N_OBS, c, tid / (WARP_SIZE / N), hi_reg, lo_reg);
                mma_m16n8k16_f32(w_reg, hi_reg, acc);
                mma_m16n8k16_f32(w_reg, lo_reg, acc);
            }
            f32_to_frag(acc, &in_reg[t * 2]);
            relu(&in_reg[t * 2]);
            movmatrix_m8n8_trans(&in_reg[t * 2], &in_reg[t * 2]);
            movmatrix_m8n8_trans(&in_reg[t * 2 + 1], &in_reg[t * 2 + 1]);
        }
        for (i32 l = 0; l < N_LAYERS; l++) {
            for (i32 t = 0; t < H_TILES; t++) {
                z_reg[t * 2] = z_bias_reg[l][t * 2];
                z_reg[t * 2 + 1] = z_bias_reg[l][t * 2 + 1];
                ht_reg[t * 2] = ht_bias_reg[l][t * 2];
                ht_reg[t * 2 + 1] = ht_bias_reg[l][t * 2 + 1];
                for (i32 c = 0; c < H_CHUNKS; c++) {
                    u32 wz_reg[4], wh_reg[4];
                    load_w_tile(tid, w_tile_s, net_w, gru_w_off(l), t, c, N_HIDDEN, N_HIDDEN);
                    __syncwarp();
                    ldmatrix_m8n8_x4(wz_reg, w_tile_s, offset);
                    __syncwarp();
                    mma_m16n8k16_f16(wz_reg, &in_reg[c * 2], &z_reg[t * 2], &z_reg[t * 2]);
                    load_w_tile(tid, w_tile_s, net_w, gru_w_off(l, 1), t, c, N_HIDDEN, N_HIDDEN);
                    __syncwarp();
                    ldmatrix_m8n8_x4(wh_reg, w_tile_s, offset);
                    __syncwarp();
                    mma_m16n8k16_f16(wh_reg, &in_reg[c * 2], &ht_reg[t * 2], &ht_reg[t * 2]);
                }
                sigmoid(&z_reg[t * 2]);
                tanh_frag(&ht_reg[t * 2]);
            }
            for (i32 t = 0; t < H_TILES; t++)
                for (i32 frag_half = 0; frag_half < 2; frag_half++) {
                    half2 &st = reinterpret_cast<half2 &>(state_reg[(l * H_TILES + t) * 2 + frag_half]);
                    half2 &z = reinterpret_cast<half2 &>(z_reg[t * 2 + frag_half]);
                    half2 &ht = reinterpret_cast<half2 &>(ht_reg[t * 2 + frag_half]);
                    st = __hfma2(z, __hsub2(ht, st), st);
                }
            for (i32 t = 0; t < H_TILES; t++) {
                in_reg[t * 2] = state_reg[(l * H_TILES + t) * 2];
                in_reg[t * 2 + 1] = state_reg[(l * H_TILES + t) * 2 + 1];
                movmatrix_m8n8_trans(&in_reg[t * 2], &in_reg[t * 2]);
                movmatrix_m8n8_trans(&in_reg[t * 2 + 1], &in_reg[t * 2 + 1]);
            }
        }
        f32 out_acc[4];
        bias_to_f32(out_bias_reg, out_acc);
        for (i32 c = 0; c < H_CHUNKS; c++) {
            load_w_tile(tid, w_tile_s, net_w, gru_w_off(N_LAYERS), 0, c, N_OUT, N_HIDDEN);
            __syncwarp();
            u32 w_reg[4];
            ldmatrix_m8n8_x4(w_reg, w_tile_s, offset);
            __syncwarp();
            mma_m16n8k16_f32(w_reg, &in_reg[c * 2], out_acc);
        }
        store_frag(output_s, N, 0, 0, N_ACT_OUT, N, out_acc);
        for (i32 k = 0; k < 4; k++)
            if (tc_row(tid / 4, k) == N_ACT_OUT) value_s[tc_col(tid_in_group, k)] = out_acc[k];
        __syncwarp();
        i32 idx = s * n_agents + agent_idx;
        act_and_step(envs, bufs, ram_s, output_s, value_s, idx, run_id, act_r, env_r);
        rand_step = (rand_step + 1) % N_STEPS;
        u32 done_mask = __ballot_sync(0xffffffff, tid < N && bufs.done[idx]);
        for (i32 l = 0; l < N_LAYERS; l++)
            for (i32 t = 0; t < H_TILES; t++)
                for (i32 frag_half = 0; frag_half < 2; frag_half++) {
                    half2 &st = reinterpret_cast<half2 &>(state_reg[(l * H_TILES + t) * 2 + frag_half]);
                    if (done_mask & (1u << tc_col(tid_in_group, 0))) st.x = zero;
                    if (done_mask & (1u << tc_col(tid_in_group, 1))) st.y = zero;
                }
        __syncwarp();
    }
    copy_state(state_ptr, carry, block_agent_start, false);
    copy_ram_s(envs, ram_s, block_env_start, false);
    __syncwarp();
    RolloutSums sums;
    if (tid < N) {
#if N_STEPS >= 64  // the register copies below give wrong adv here (Cookie pixels, 128x1)
        gae_and_return(bufs, &run_config[run_id], &bufs.reward[agent_idx], &bufs.value[agent_idx],
                       &bufs.done[agent_idx], n_agents, N_STEPS, agent_idx, n_agents, &sums);
#else
        f32 value_reg[N_STEPS], reward_reg[N_STEPS];  // filled only now, as tiny_mlp's
        i8 done_reg[N_STEPS];
        #pragma unroll 128  // capped as tiny_mlp's
        for (i32 s = 0; s < N_STEPS; s++) {
            i32 idx = s * n_agents + agent_idx;
            value_reg[s] = bufs.value[idx], reward_reg[s] = bufs.reward[idx], done_reg[s] = bufs.done[idx];
        }
        gae_and_return(bufs, &run_config[run_id], reward_reg, value_reg, done_reg, 1, N_STEPS,
                       agent_idx, n_agents, &sums);
#endif
    }
    rollout_epilogue(bufs, run_id, agents_per_run * N_STEPS, sums);
}

#define BWD_WARPS (H_TILES < 4 ? H_TILES : 4)
#define BWD_THREADS (BWD_WARPS * WARP_SIZE)
#define H_TILES_PER_WARP CDIV(H_TILES, BWD_WARPS)
#define H_ROWS (H_TILES * M)  // a layer's rows in the state buffers below; padding rows stay 0

__global__ void
backward(Envs envs, Buffers bufs, Net net, RunConfig *run_config, i32 bs_per_run, i32 obs_norm) {
    __shared__ __align__(16) f16 dloss_s[M * CHUNK_SIZE];
    __shared__ __align__(16) f16 rnn_h_s[N_LAYERS * H_ROWS * CHUNK_SIZE];
    __shared__ __align__(16) f16 z_s[N_LAYERS * H_ROWS * CHUNK_SIZE];
    __shared__ f16 ht_s[N_LAYERS * H_ROWS * CHUNK_SIZE];
    __shared__ __align__(16) f16 h_s[N_LAYERS * H_ROWS * CHUNK_SIZE];
    __shared__ __align__(16) f16 h0_s[H_ROWS * CHUNK_SIZE];
    __shared__ __align__(16) f16 dh0_s[H_ROWS * CHUNK_SIZE];
    __shared__ __align__(16) f16 obs_s[N_OBS * CHUNK_SIZE];
    __shared__ f32 obs_f32_s[N_OBS * CHUNK_SIZE];
    __shared__ __align__(16) f16 w_tiles_s[BWD_WARPS * M * K];
    __shared__ f16 dh_s[H_ROWS * CHUNK_SIZE];
    f16 *dz_s = rnn_h_s, *dht_s = z_s;  // reused once the backward scan has consumed the forward values
    i32 block_tid = threadIdx.x, tid = block_tid % WARP_SIZE, wid = block_tid / WARP_SIZE;
    i32 run_id = blockIdx.y;
    f16 *w_tile_s = &w_tiles_s[wid * M * K];
    i32 gid = tid / 4, tid_in_group = tid % 4, col0 = tc_col(tid_in_group, 0);
    i32 n_agents = envs.n_agents, agents_per_run = n_agents / bufs.n_runs;
    i32 block_agent_start = run_id * agents_per_run + blockIdx.x * N;
    f16 *net_w = &((f16 *)net.w)[run_id * net.w_size];
    f16 *net_b = &((f16 *)net.b)[run_id * net.b_size];
    f32 entropy_coef = run_config[run_id].entropy_coef, value_coef = run_config[run_id].value_coef;
    f32 adv_mean = bufs.adv_mean[run_id], adv_std = bufs.adv_std[run_id];
    i32 block_idx = run_id * (agents_per_run / N) + blockIdx.x;
    f32 *block_dw = &net.block_dw[(i64)block_idx * net.w_size];
    f32 *block_db = &net.block_db[block_idx * net.b_size];
#if USE_NORM
    __shared__ f32 feat_sum_s[N_OBS], feat_sumsq_s[N_OBS], norm_scale_s[N_OBS], norm_shift_s[N_OBS];
    for (i32 k = block_tid; k < N_OBS; k += BWD_THREADS)
        feat_sum_s[k] = feat_sumsq_s[k] = 0.f;
    norm_affine_smem(net, run_config, run_id, norm_scale_s, norm_shift_s);
#endif
    f32 inv_bs = 1.f / bs_per_run;
    f16 zero = __float2half(0.f), one = __float2half(1.f);
    u32 offset = ldmatrix_offset(tid);
    f32 dw_dec_acc[CDIV(H_CHUNKS8, BWD_WARPS)][4] = {};
    f32 dw_enc_acc[H_TILES_PER_WARP][OBS_CHUNKS8][4] = {};
    u32 dwz_acc[N_LAYERS][H_TILES_PER_WARP][H_CHUNKS8][2] = {};
    u32 dwh_acc[N_LAYERS][H_TILES_PER_WARP][H_CHUNKS8][2] = {};
    u32 dh_next_reg[N_LAYERS * H_TILES_PER_WARP * 2] = {};
    for (i32 i = block_tid; i < net.b_size; i += BWD_THREADS) block_db[i] = 0.f;  // the chunks add their db
    for (i32 chunk_start = N_STEPS - CHUNK_STEPS; chunk_start >= 0; chunk_start -= CHUNK_STEPS) {
        __syncthreads();
        for (i32 sample = block_tid; sample < CHUNK_SIZE; sample += BWD_THREADS) {
            i32 s = chunk_start + sample / N, agent_idx = block_agent_start + sample % N;
            i64 ram_off = ((i64)s * (n_agents / N_AGENTS_PER_ENV) + agent_idx / N_AGENTS_PER_ENV)
                          * N_RAM_OBS_BYTES;
            EnvObsRam *obs_ram = (EnvObsRam *)&bufs.env_ram[ram_off];
            env_ram_obs(envs.config, obs_ram, agent_idx % N_AGENTS_PER_ENV,
                        &obs_f32_s[sample * N_OBS]);
        }
        __syncthreads();
#if USE_NORM
        if (wid == 0)
            norm_accum_stats(obs_f32_s, CHUNK_SIZE, N_OBS, feat_sum_s, feat_sumsq_s, tid);
        __syncthreads();
#endif
        for (i32 i = block_tid; i < N_OBS * CHUNK_SIZE; i += BWD_THREADS) {
            i32 sample = i / N_OBS, p = i % N_OBS;
#if USE_NORM
            obs_f32_s[i] = obs_f32_s[i] * norm_scale_s[p] + norm_shift_s[p];
#endif
            obs_s[p * CHUNK_SIZE + sample] = __float2half(obs_f32_s[i]);
        }
        for (i32 i = block_tid; i < N_LAYERS * H_ROWS * CHUNK_SIZE; i += BWD_THREADS) {
            i32 row_idx = i / CHUNK_SIZE;
            i32 l = row_idx / H_ROWS, j = row_idx % H_ROWS;
            i32 agent_idx = block_agent_start + i % N, s = chunk_start + (i / N) % CHUNK_STEPS;
            f32 v = 0.f;
            if (j < N_HIDDEN)
                v = bufs.rnn_h[(((i64)s * n_agents + agent_idx) * N_LAYERS + l) * N_HIDDEN + j];
            rnn_h_s[i] = __float2half(v);
        }
        u32 done_prev[CHUNK_STEPS];  // bit a: agent a's previous step ended its episode
        for (i32 step = 0; step < CHUNK_STEPS; step++) {
            i32 s = chunk_start + step;
            bool done = tid < N && s > 0 && bufs.done[(s - 1) * n_agents + block_agent_start + tid];
            done_prev[step] = __ballot_sync(0xffffffff, done);
        }
        __syncthreads();
        for (i32 t = wid; t < H_TILES; t += BWD_WARPS) {
            u32 bias_reg[2];
            load_bias_acc(tid, net_b, NORM_OFF, N_HIDDEN, t, bias_reg);
            f32 h0_acc[CHUNK_STEPS][4];
            for (i32 s = 0; s < CHUNK_STEPS; s++) bias_to_f32(bias_reg, h0_acc[s]);
            for (i32 c = 0; c < OBS_CHUNKS; c++) {
                load_w_tile(tid, w_tile_s, net_w, 0, t, c, N_HIDDEN, N_OBS);
                __syncwarp();
                u32 w_reg[4];
                ldmatrix_m8n8_x4(w_reg, w_tile_s, offset);
                __syncwarp();
                for (i32 s = 0; s < CHUNK_STEPS; s++) {
                    u32 hi_reg[2], lo_reg[2];
                    obs_frag(obs_f32_s, N_OBS, c, s * N + tid / (WARP_SIZE / N), hi_reg, lo_reg);
                    mma_m16n8k16_f32(w_reg, hi_reg, h0_acc[s]);
                    mma_m16n8k16_f32(w_reg, lo_reg, h0_acc[s]);
                }
            }
            for (i32 s = 0; s < CHUNK_STEPS; s++) {
                u32 h0_reg[2];
                f32_to_frag(h0_acc[s], h0_reg);
                relu(h0_reg);
                store_frag(h0_s, CHUNK_SIZE, t * M, s * N, H_ROWS, CHUNK_SIZE, h0_reg);  // padding: relu(0)
            }
        }
        __syncthreads();
        for (i32 l = 0; l < N_LAYERS; l++) {
            f16 *in_s = (l == 0) ? h0_s : &h_s[(l - 1) * H_ROWS * CHUNK_SIZE];
            for (i32 t = wid; t < H_TILES; t += BWD_WARPS) {
                u32 z_acc[CHUNK_STEPS][2], ht_acc[CHUNK_STEPS][2];
                for (i32 s = 0; s < CHUNK_STEPS; s++) {
                    load_bias_acc(tid, net_b, gru_b_off(l), N_HIDDEN, t, z_acc[s]);
                    load_bias_acc(tid, net_b, gru_b_off(l, 1), N_HIDDEN, t, ht_acc[s]);
                }
                for (i32 c = 0; c < H_CHUNKS; c++) {
                    u32 wz_reg[4], wh_reg[4];
                    load_w_tile(tid, w_tile_s, net_w, gru_w_off(l), t, c, N_HIDDEN, N_HIDDEN);
                    __syncwarp();
                    ldmatrix_m8n8_x4(wz_reg, w_tile_s, offset);
                    __syncwarp();
                    load_w_tile(tid, w_tile_s, net_w, gru_w_off(l, 1), t, c, N_HIDDEN, N_HIDDEN);
                    __syncwarp();
                    ldmatrix_m8n8_x4(wh_reg, w_tile_s, offset);
                    __syncwarp();
                    for (i32 s = 0; s < CHUNK_STEPS; s++) {
                        u32 in_reg[2];
                        ldmatrix_m8n8_x2_trans(in_reg, &in_s[(c * K + tid % M) * CHUNK_SIZE + s * N]);
                        mma_m16n8k16_f16(wz_reg, in_reg, z_acc[s], z_acc[s]);
                        mma_m16n8k16_f16(wh_reg, in_reg, ht_acc[s], ht_acc[s]);
                    }
                }
                for (i32 s = 0; s < CHUNK_STEPS; s++) {
                    sigmoid(z_acc[s]);
                    tanh_frag(ht_acc[s]);
                    f16 *z_ptr = (f16 *)z_acc[s], *ht_ptr = (f16 *)ht_acc[s];
                    for (i32 k = 0; k < 4; k++) {
                        i32 row = t * M + tc_row(gid, k), col = tc_col(tid_in_group, k) + s * N;
                        i32 flat_idx = (l * H_ROWS + row) * CHUNK_SIZE + col;
                        f16 z_val = z_ptr[k], ht_val = ht_ptr[k];  // padding rows: zero weights, so h = 0
                        h_s[flat_idx] = (one - z_val) * rnn_h_s[flat_idx] + z_val * ht_val;
                        z_s[flat_idx] = z_val;
                        ht_s[flat_idx] = ht_val;
                    }
                }
            }
            __syncthreads();
        }
        f32 out_acc[CHUNK_STEPS][4];
        if (wid == 0) {
            u32 bias_reg[2];
            load_bias_acc(tid, net_b, gru_b_off(N_LAYERS), N_OUT, 0, bias_reg);
            for (i32 s = 0; s < CHUNK_STEPS; s++) bias_to_f32(bias_reg, out_acc[s]);
            for (i32 c = 0; c < H_CHUNKS; c++) {
                load_w_tile(tid, w_tile_s, net_w, gru_w_off(N_LAYERS), 0, c, N_OUT, N_HIDDEN);
                __syncwarp();
                u32 w_reg[4];
                ldmatrix_m8n8_x4(w_reg, w_tile_s, offset);
                __syncwarp();
                i32 h_row = (N_LAYERS - 1) * H_ROWS + c * K + tid % M;
                for (i32 s = 0; s < CHUNK_STEPS; s++) {
                    u32 h_frag[2];
                    ldmatrix_m8n8_x2_trans(h_frag, &h_s[h_row * CHUNK_SIZE + s * N]);
                    mma_m16n8k16_f32(w_reg, h_frag, out_acc[s]);
                }
            }
        }
        for (i32 i = block_tid; i < M * CHUNK_SIZE; i += BWD_THREADS) dloss_s[i] = zero;
        __syncthreads();
        if (wid == 0)
            for (i32 s = 0; s < CHUNK_STEPS; s++)
                store_frag(dloss_s, CHUNK_SIZE, 0, s * N, N_OUT, CHUNK_SIZE, out_acc[s]);
        __syncthreads();
        for (i32 sample = block_tid; sample < CHUNK_SIZE; sample += BWD_THREADS) {
            i32 idx = (chunk_start + sample / N) * n_agents + block_agent_start + sample % N;
            f32 adv = bufs.adv[idx], adv_normed = (adv - adv_mean) / (adv_std + ADV_EPS);
            f32 logp_reg[N_DISC_LOGITS + 2 * N_CONT_ACTS];
            read_logp(&dloss_s[sample], logp_reg, CHUNK_SIZE);
            f32 entropy_per_head[MAX_DISC_ACTS];
            f32 entropy = compute_entropy_cont(logp_reg)
                          + compute_entropy_disc(logp_reg, entropy_per_head);
            const f32 *act_p = &bufs.act[idx * N_ACT];
            f32 logp_act = compute_logp_act(logp_reg, act_p);
            store_loss_metrics(bufs, idx, (i64)bs_per_run * bufs.n_runs,
                               -logp_act * adv_normed, entropy, .5f * adv * adv);
            f32 v_err = -adv / value_sigma(bufs, run_id);
            for (i32 j = 0; j < N_OUT; j++) {
                f32 dloss = dloss_for_row(j, logp_reg, act_p, adv_normed, v_err,
                                          entropy_per_head, entropy_coef, value_coef);
                dloss_s[j * CHUNK_SIZE + sample] = __float2half(dloss);
            }
        }
        __syncthreads();
        for (i32 t = wid; t < H_TILES; t += BWD_WARPS) {
            u32 wt_reg[4];
            load_w_tile(tid, w_tile_s, net_w, gru_w_off(N_LAYERS), 0, t, N_OUT, N_HIDDEN);
            __syncwarp();
            ldmatrix_m8n8_x4_trans(wt_reg, w_tile_s, offset);
            __syncwarp();
            for (i32 s = 0; s < CHUNK_STEPS; s++) {
                u32 dout_reg[2], zero_reg[2] = {0, 0}, dh_reg[2];
                ldmatrix_m8n8_x2_trans(dout_reg, dloss_s,
                                       ((tid % M) * CHUNK_SIZE + s * N) * sizeof(f16));
                mma_m16n8k16_f16(wt_reg, dout_reg, zero_reg, dh_reg);
                store_frag(dh_s, CHUNK_SIZE, t * M, s * N, N_HIDDEN, CHUNK_SIZE, dh_reg);
            }
        }
        __syncthreads();
        for (i32 l = N_LAYERS - 1; l >= 0; l--) {
            for (i32 step = CHUNK_STEPS - 1; step >= 0; step--) {
                for (i32 i = 0, t = wid; t < H_TILES; i++, t += BWD_WARPS) {
                    f16 *dh_next = (f16 *)&dh_next_reg[(l * H_TILES_PER_WARP + i) * 2];
                    for (i32 k = 0; k < 4; k++) {
                        i32 row = t * M + tc_row(gid, k);
                        i32 col = step * N + tc_col(tid_in_group, k);
                        i32 flat_idx = (l * H_ROWS + row) * CHUNK_SIZE + col;
                        if (row < N_HIDDEN) {
                            f16 dh_total = dh_s[row * CHUNK_SIZE + col] + dh_next[k];
                            f16 z_val = z_s[flat_idx], st_val = rnn_h_s[flat_idx];
                            f16 ht_val = ht_s[flat_idx];
                            dz_s[flat_idx] = dh_total * (ht_val - st_val) * z_val * (one - z_val);
                            dht_s[flat_idx] = dh_total * z_val * (one - ht_val * ht_val);
                            bool is_done = (done_prev[step] >> tc_col(tid_in_group, k)) & 1;
                            dh_next[k] = is_done ? zero : dh_total * (one - z_val);
                        } else {
                            dz_s[flat_idx] = zero;
                            dht_s[flat_idx] = zero;
                            dh_next[k] = zero;
                        }
                    }
                }
            }
            __syncthreads();
            for (i32 c = wid; c < H_CHUNKS; c += BWD_WARPS) {
                u32 dh_prev_reg[CHUNK_STEPS][2] = {};
                for (i32 t = 0; t < H_TILES; t++) {
                    u32 w_reg[4];
                    u32 frag_off = (l * H_ROWS + t * M + tid % M) * CHUNK_SIZE * sizeof(f16);
                    load_w_tile(tid, w_tile_s, net_w, gru_w_off(l), t, c, N_HIDDEN, N_HIDDEN);
                    __syncwarp();
                    ldmatrix_m8n8_x4_trans(w_reg, w_tile_s, offset);
                    __syncwarp();
                    for (i32 s = 0; s < CHUNK_STEPS; s++) {
                        u32 dz_reg[2];
                        ldmatrix_m8n8_x2_trans(dz_reg, dz_s, frag_off + s * N * sizeof(f16));
                        mma_m16n8k16_f16(w_reg, dz_reg, dh_prev_reg[s], dh_prev_reg[s]);
                    }
                    load_w_tile(tid, w_tile_s, net_w, gru_w_off(l, 1), t, c, N_HIDDEN, N_HIDDEN);
                    __syncwarp();
                    ldmatrix_m8n8_x4_trans(w_reg, w_tile_s, offset);
                    __syncwarp();
                    for (i32 s = 0; s < CHUNK_STEPS; s++) {
                        u32 dht_reg[2];
                        ldmatrix_m8n8_x2_trans(dht_reg, dht_s, frag_off + s * N * sizeof(f16));
                        mma_m16n8k16_f16(w_reg, dht_reg, dh_prev_reg[s], dh_prev_reg[s]);
                    }
                }
                for (i32 s = 0; s < CHUNK_STEPS; s++) {
                    if (l > 0) {
                        store_frag(dh_s, CHUNK_SIZE, c * M, s * N, N_HIDDEN, CHUNK_SIZE, dh_prev_reg[s]);
                        continue;
                    }
                    f16 *ptr = (f16 *)dh_prev_reg[s];
                    for (i32 k = 0; k < 4; k++) {
                        i32 row = c * M + tc_row(gid, k), col = tc_col(tid_in_group, k) + s * N;
                        f16 h0_val = h0_s[row * CHUNK_SIZE + col];
                        dh0_s[row * CHUNK_SIZE + col] = (h0_val > zero) ? ptr[k] : zero;
                    }
                }
            }
            __syncthreads();
        }
        u32 dout_A_reg[4], dz_A_reg[H_TILES_PER_WARP][4], dht_A_reg[H_TILES_PER_WARP][4], h_reg[2];
        u32 dh0_A_reg[H_TILES_PER_WARP][4];
        ldmatrix_m8n8_x4(dout_A_reg, dloss_s, offset);
        for (i32 i = 0, c = wid; c < H_CHUNKS8; i++, c += BWD_WARPS) {
            i32 base = ((N_LAYERS - 1) * H_ROWS + c * N + gid) * CHUNK_SIZE + col0;
            h_reg[0] = *(u32 *)&h_s[base];
            h_reg[1] = *(u32 *)&h_s[base + CHUNK_SIZE / 2];
            mma_m16n8k16_f32(dout_A_reg, h_reg, dw_dec_acc[i]);
        }
        for (i32 l = 0; l < N_LAYERS; l++) {
            for (i32 i = 0, t = wid; t < H_TILES; i++, t += BWD_WARPS) {
                i32 tile_off = (l * H_ROWS + t * M) * CHUNK_SIZE;
                ldmatrix_m8n8_x4(dz_A_reg[i], &dz_s[tile_off], offset);
                ldmatrix_m8n8_x4(dht_A_reg[i], &dht_s[tile_off], offset);
            }
            f16 *in_s = (l == 0) ? h0_s : &h_s[(l - 1) * H_ROWS * CHUNK_SIZE];
            for (i32 c = 0; c < H_CHUNKS8; c++) {
                i32 base = (c * N + gid) * CHUNK_SIZE + col0;
                h_reg[0] = *(u32 *)&in_s[base];
                h_reg[1] = *(u32 *)&in_s[base + CHUNK_SIZE / 2];
                for (i32 i = 0, t = wid; t < H_TILES; i++, t += BWD_WARPS) {
                    u32 *dwz = dwz_acc[l][i][c], *dwh = dwh_acc[l][i][c];
                    mma_m16n8k16_f16(dz_A_reg[i], h_reg, dwz, dwz);
                    mma_m16n8k16_f16(dht_A_reg[i], h_reg, dwh, dwh);
                }
            }
        }
        for (i32 i = 0, t = wid; t < H_TILES; i++, t += BWD_WARPS)
            ldmatrix_m8n8_x4(dh0_A_reg[i], &dh0_s[t * M * CHUNK_SIZE], offset);
        for (i32 c = 0; c < OBS_CHUNKS8; c++) {
            i32 p = c * N + gid;
            u32 obs_reg[2] = {0, 0};
            if (p < N_OBS) {
                obs_reg[0] = *(u32 *)&obs_s[p * CHUNK_SIZE + col0];
                obs_reg[1] = *(u32 *)&obs_s[p * CHUNK_SIZE + CHUNK_SIZE / 2 + col0];
            }
            for (i32 i = 0, t = wid; t < H_TILES; i++, t += BWD_WARPS)
                mma_m16n8k16_f32(dh0_A_reg[i], obs_reg, dw_enc_acc[i][c]);
        }
        for (i32 i = block_tid; i < N_OUT; i += BWD_THREADS) {
            f32 sum = 0.f;
            for (i32 k = 0; k < CHUNK_SIZE; k++) sum += __half2float(dloss_s[i * CHUNK_SIZE + k]);
            block_db[gru_b_off(N_LAYERS) + i] += sum * inv_bs;
        }
        for (i32 i = block_tid; i < N_HIDDEN; i += BWD_THREADS) {
            f32 sum = 0.f;
            for (i32 k = 0; k < CHUNK_SIZE; k++) sum += __half2float(dh0_s[i * CHUNK_SIZE + k]);
            block_db[NORM_OFF + i] += sum * inv_bs;
        }
        for (i32 l = 0; l < N_LAYERS; l++) {
            for (i32 i = block_tid; i < N_HIDDEN; i += BWD_THREADS) {
                f32 sum_z = 0.f, sum_h = 0.f;
                for (i32 k = 0; k < CHUNK_SIZE; k++) {
                    sum_z += __half2float(dz_s[(l * H_ROWS + i) * CHUNK_SIZE + k]);
                    sum_h += __half2float(dht_s[(l * H_ROWS + i) * CHUNK_SIZE + k]);
                }
                block_db[gru_b_off(l) + i] += sum_z * inv_bs;
                block_db[gru_b_off(l, 1) + i] += sum_h * inv_bs;
            }
        }
        __syncthreads();
    }
    for (i32 i = 0, c = wid; c < H_CHUNKS8; i++, c += BWD_WARPS)
        store_frag(&block_dw[gru_w_off(N_LAYERS)], N_HIDDEN, 0, c * N, N_OUT, N_HIDDEN,
                   dw_dec_acc[i], inv_bs);
    for (i32 l = 0; l < N_LAYERS; l++)
        for (i32 i = 0, t = wid; t < H_TILES; i++, t += BWD_WARPS)
            for (i32 c = 0; c < H_CHUNKS8; c++) {
                f32 *dwz = &block_dw[gru_w_off(l)], *dwh = &block_dw[gru_w_off(l, 1)];
                store_frag(dwz, N_HIDDEN, t * M, c * N, N_HIDDEN, N_HIDDEN,
                           dwz_acc[l][i][c], inv_bs);
                store_frag(dwh, N_HIDDEN, t * M, c * N, N_HIDDEN, N_HIDDEN,
                           dwh_acc[l][i][c], inv_bs);
            }
    for (i32 i = 0, t = wid; t < H_TILES; i++, t += BWD_WARPS)
        for (i32 c = 0; c < OBS_CHUNKS8; c++)
            store_frag(block_dw, N_OBS, t * M, c * N, N_HIDDEN, N_OBS,
                       dw_enc_acc[i][c], inv_bs);
#if USE_NORM
    __syncthreads();
    if (wid == 0) {
        norm_recover_db(net_w, net_b, block_dw, &block_db[NORM_OFF], block_db, obs_norm, tid);
        for (i32 k = tid; k < N_OBS; k += WARP_SIZE) {
            net.block_norm_sum[block_idx * N_OBS + k] = feat_sum_s[k];
            net.block_norm_sumsq[block_idx * N_OBS + k] = feat_sumsq_s[k];
        }
    }
#endif
}

extern "C" {
void run_rollout(Envs *envs, Buffers *bufs, Net *net, RunConfig *config) {
    dim3 grid(CDIV(envs->n_agents / bufs->n_runs, N), bufs->n_runs);
    rollout<<<grid, WARP_SIZE>>>(*envs, *bufs, *net, config);
    launch_mean_metrics(envs, bufs, 0);
}

void run_backward(Envs *envs, Buffers *bufs, Net *net, RunConfig *config, i32 obs_norm, i32 value_norm) {
    i32 n_runs = bufs->n_runs, bs_per_run = envs->n_agents / n_runs * bufs->n_steps;
    i32 blocks_per_run = envs->n_agents / n_runs / N;
    dim3 grid(blocks_per_run, n_runs);
    backward<<<grid, BWD_THREADS>>>(*envs, *bufs, *net, config, bs_per_run, obs_norm);
    backward_epilogue(envs, bufs, net, blocks_per_run, obs_norm, value_norm);
}
}
