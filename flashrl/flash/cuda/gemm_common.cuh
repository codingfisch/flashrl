// Kernels shared by gemm_mlp.cuh and gemm_mingru.cuh: obs (+ patch embed and norm), layer 0, the
// head, the env step, GAE and the dW/db/norm-stat reductions.
// - Layer 0: l0_forward replaces the GEMM if memory-bound (flop/byte < ~118: RTX 5090's f16 ridge)
//   and smem <= 32KB. x0 is hi + lo f16 (X0_LO): its rounding perturbs the forward, barely dW0.
// - Backward chunks: row i is step r / n_ag of agent a0 + r % n_ag, r = row0 + i. MLP: step-major
//   row ranges (a0 = 0, n_ag = agents_per_run), MinGRU: whole sequences of agents a0.. (row0 = 0).
// - Obs: with the patches store, the rollout writes it and accumulates norm stats, the backward
//   reads it. Without, the rollout checkpoints env ram, the backward re-renders obs and norm stats.
// - Norm stats go to block_norm_sum/sumsq slots, one per 32 rows (ram_obs, pixel_obs), block
//   (obs_patches_sparse) or row (obs_patches), which reduce_norm_slots sums and zeroes again.
// - h_prev: the previous step's last layer. Its sample_step (head, sampling, env step) runs first,
//   inside ram_obs and obs_patches_sparse, else as a head_sample launch (launch_obs).
// - sample_step: N_AGENTS_PER_ENV divides BLOCK_WARPS, so a block holds whole envs. MinGRU's state
//   ([run][layer][agent][N_HIDDEN]) is zeroed where an episode ended.
// - obs_patches_sparse: a warp sums background and overlays, then per round of 32 sparse cells each
//   lane's cell embedding delta. A segmented scan sums a patch's runs of lanes, its lowest run tail
//   adds them in lane order: fixed orders keep the obs deterministic.
#include "gemm.cuh"

__device__ __host__ static inline i32 head_w_off(i32 w_size) { return w_size - N_OUT * N_HIDDEN; }
__device__ __host__ static inline i32 head_b_off(i32 b_size) { return b_size - N_OUT; }

#define BLOCK_WARPS (THREADS / WARP_SIZE)
#define FUSE_L0 ((N_OBS * N_HIDDEN) / (N_OBS + N_HIDDEN) < 118 && \
                 N_HIDDEN * N_OBS * 2 + BLOCK_WARPS * N_OBS * 4 <= 32768)
#define X0_LO (FUSE_L0 && !USE_PATCHES)
extern "C" const i32 gemm_x0_lo = X0_LO;
#define GEMM_BWD_CHUNK 1048576  // rows
#ifndef GEMM_OBS_STORE_MAX_MB
#    define GEMM_OBS_STORE_MAX_MB 512  // keep rollout obs for the backward if they fit in this; tests set 0
#endif
extern "C" const i32 gemm_obs_store_max_mb = GEMM_OBS_STORE_MAX_MB;

typedef struct { i32 n, row0, a0, n_ag; } Chunk;

__device__ __forceinline__ void chunk_row(Chunk c, i32 i, i32 *step, i32 *a) {
    i32 r = c.row0 + i;
    *step = r / c.n_ag;
    *a = c.a0 + r % c.n_ag;
}

__device__ __forceinline__ void put_x0(f32 y, f16 *dst, i64 lo_off) {  // X0_LO: lo at dst + lo_off
    f16 hi = __float2half(y);
    *dst = hi;
    if (X0_LO) dst[lo_off] = __float2half(y - __half2float(hi));
}

__device__ __forceinline__ void
write_x0(const f32 *obs, const f32 *s_scale, const f32 *s_shift, f16 *dst, i64 lo_off, i32 k0, i32 dk) {
    for (i32 k = k0; k < N_OBS; k += dk)
#if USE_NORM
        put_x0(obs[k] * s_scale[k] + s_shift[k], &dst[k], lo_off);
#else
        put_x0(obs[k], &dst[k], lo_off);
#endif
}

__device__ __forceinline__ const u8 *
row_obs_ram(Envs envs, Buffers bufs, Net net, Chunk c, i32 i, i32 rollout,
            i32 agents_per_run, bool copier, i32 first, i32 stride, i32 *agent_id) {
    i32 step, a;
    chunk_row(c, i, &step, &a);
    i32 agent_idx = blockIdx.y * agents_per_run + a, env_idx = agent_idx / N_AGENTS_PER_ENV;
    *agent_id = agent_idx - env_idx * N_AGENTS_PER_ENV;
    i64 ckpt_off = (i64)(step * (envs.n_agents / N_AGENTS_PER_ENV) + env_idx) * N_RAM_OBS_BYTES;
    u8 *ckpt = &bufs.env_ram[ckpt_off];
    if (!rollout) return ckpt;
    const u8 *live = &envs.ram[env_idx * envs.ram_stride];
    if (!net.patches_store && copier && *agent_id == 0)
        for (i32 o = first; o < N_RAM_OBS_BYTES; o += stride) ckpt[o] = live[o];
    return live;
}

#if defined(ENV_HAS_PIXEL_OBS) && !USE_PATCHES
__global__ void
pixel_obs(Envs envs, Buffers bufs, Net net, RunConfig *run_config, Chunk c, i32 n_rows, i32 rollout,
          i32 agents_per_run, f16 *x0, i64 stride_x, i32 slot_base, i32 slot_stride) {
    i32 run_id = blockIdx.y;
    i64 thread = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    i32 k = (i32)(thread % N_OBS), group = (i32)(thread / N_OBS);
    if (group * n_rows >= c.n) return;
    f32 scale = 1.f, shift = 0.f;
#    if USE_NORM
    norm_affine(net, run_config, run_id, k, &scale, &shift);
#    endif
    f64 sum = 0., sumsq = 0.;
    for (i32 i = group * n_rows; i < min(c.n, (group + 1) * n_rows); i++) {
        i32 agent_id;
        const u8 *ram = row_obs_ram(envs, bufs, net, c, i, rollout,
                                    agents_per_run, true, k, N_OBS, &agent_id);
        f32 v;
        env_pixel_obs(envs.config, (EnvObsRam *)ram, agent_id, k, &v);
        f16 *dst = &x0[run_id * stride_x + (i64)i * N_OBS + k];
        put_x0(v * scale + shift, dst, gridDim.y * stride_x);
        sum += v;
        sumsq += (f64)v * v;
    }
#    if USE_NORM
    i64 slot = ((i64)run_id * slot_stride + slot_base + group) * N_OBS + k;
    if (!rollout) { net.block_norm_sum[slot] = sum; net.block_norm_sumsq[slot] = sumsq; }
#    endif
}
#endif  // defined(ENV_HAS_PIXEL_OBS) && !USE_PATCHES

__device__ __forceinline__ void
sample_step(Envs envs, Buffers bufs, Net net, i32 step, i32 agents_per_run, const f16 *h_row, f16 *state);

__global__ void
ram_obs(Envs envs, Buffers bufs, Net net, RunConfig *run_config, Chunk c, i32 rollout, i32 agents_per_run,
        f16 *x0, i64 stride_x, i32 slot_base, i32 slot_stride, const f16 *h_prev = nullptr, i64 stride_h = 0) {
    i32 run_id = blockIdx.y;
    if (h_prev) {
        i32 a = blockIdx.x * BLOCK_WARPS + threadIdx.x / WARP_SIZE;
        sample_step(envs, bufs, net, c.row0 / agents_per_run - 1, agents_per_run,
                    &h_prev[run_id * stride_h + (i64)a * N_HIDDEN], nullptr);
        __syncthreads();
    }
#if USE_NORM
    __shared__ f32 s_scale[N_OBS], s_shift[N_OBS];
    norm_affine_smem(net, run_config, run_id, s_scale, s_shift);
#else
    const f32 *s_scale = nullptr, *s_shift = nullptr;
#endif
    i32 i = blockIdx.x * (h_prev ? BLOCK_WARPS : blockDim.x) + threadIdx.x;
    f32 obs[N_OBS] = {0.f};  // lanes past c.n add zeros to the warp_sums
    if (i < c.n && (!h_prev || threadIdx.x < BLOCK_WARPS)) {
        i32 agent_id;
        const u8 *ram = row_obs_ram(envs, bufs, net, c, i, rollout, agents_per_run, true, 0, 1,
                                    &agent_id);
        env_ram_obs(envs.config, (EnvObsRam *)ram, agent_id, obs);
        f16 *dst = &x0[run_id * stride_x + (i64)i * N_OBS];
        write_x0(obs, s_scale, s_shift, dst, gridDim.y * stride_x, 0, 1);
    }
#if USE_NORM
    if (rollout) return;
    i32 lane = threadIdx.x % WARP_SIZE;
    i32 slot = slot_base + blockIdx.x * BLOCK_WARPS + threadIdx.x / WARP_SIZE;
    f32 *block_sum = &net.block_norm_sum[((i64)run_id * slot_stride + slot) * N_OBS];
    f32 *block_sumsq = &net.block_norm_sumsq[((i64)run_id * slot_stride + slot) * N_OBS];
    for (i32 k = 0; k < N_OBS; k++) {
        f32 val = warp_sum(obs[k]), val_sq = warp_sum(obs[k] * obs[k]);
        if (lane == 0) {
            block_sum[k] = val;
            block_sumsq[k] = val_sq;
        }
    }
#endif
}

#if USE_PATCHES
__device__ __forceinline__ void
write_patch(const f32 *sum, i32 patch, Net net, const RunConfig *run_config, i32 run_id, i64 slot, f16 *dst) {
#    if USE_NORM
    for (i32 d = 0; d < EMBED_DIM; d++) {
        i32 f = patch * EMBED_DIM + d;
        if (slot >= 0) {  // else skips the stats
            net.block_norm_sum[slot * N_OBS + f] += sum[d];
            net.block_norm_sumsq[slot * N_OBS + f] += sum[d] * sum[d];
        }
        f32 scale, shift;
        norm_affine(net, run_config, run_id, f, &scale, &shift);
        dst[d] = __float2half(sum[d] * scale + shift);
    }
#    else
    for (i32 d = 0; d < EMBED_DIM; d++) dst[d] = __float2half(sum[d]);
#    endif
}

__global__ void obs_patches(Envs envs, Buffers bufs, Net net, RunConfig *run_config, Chunk c, i32 rollout,
                            i32 agents_per_run, f16 *x0, i64 stride_x, i32 slot_base, i32 slot_stride) {
    i32 run_id = blockIdx.y, lane = threadIdx.x % WARP_SIZE;
    i32 p = blockIdx.x * BLOCK_WARPS + threadIdx.x / WARP_SIZE;
    if (p >= c.n * PATCHES_PER_AGENT) return;
    i32 i = p / PATCHES_PER_AGENT, patch = p - i * PATCHES_PER_AGENT, agent_id;
    const u8 *obs_ram = row_obs_ram(envs, bufs, net, c, i, rollout, agents_per_run,
                                    patch == 0, lane, WARP_SIZE, &agent_id);
    f32 sum[EMBED_DIM];
    embed_patch(envs.config, (EnvObsRam *)obs_ram, agent_id, envs.w_embed, patch, lane, WARP_SIZE, sum);
    for (i32 d = 0; d < EMBED_DIM; d++) sum[d] = warp_sum(sum[d]);
    if (lane != 0) return;
    f16 *dst = &x0[run_id * stride_x + (i64)i * N_OBS + (i64)patch * EMBED_DIM];
    i64 slot = !rollout || net.patches_store ? (i64)run_id * slot_stride + slot_base + i : -1;
    write_patch(sum, patch, net, run_config, run_id, slot, dst);
}

#    ifdef ENV_HAS_SPARSE_PIXEL_OBS
typedef struct {
    f32 obs[BLOCK_WARPS][N_OBS];
    union {  // a warp's overlay rows, then its sparse cells
        i32 rows[OVERLAYS_REG];
        struct {
            i32 idx[MAX_SPARSE_PIXEL_OBS];
            f32 val[MAX_SPARSE_PIXEL_OBS], c[WARP_SIZE * EMBED_DIM];
        } cells;
    } warp[BLOCK_WARPS];
} SparseSmem;

__device__ __forceinline__ void
patches_sparse_warp(Envs envs, const u8 *obs_ram, i32 agent_id, i32 lane,
                    f32 *s_obs, i32 *s_idx, f32 *s_val, f32 *s_c, i32 *s_rows) {
    i32 rows[OVERLAYS_REG], n_rows = 0;  // compacted in active_overlay_rows' order: fixed float sums
    env_overlay_rows(envs.config, (EnvObsRam *)obs_ram, agent_id, rows);
    #pragma unroll
    for (i32 s0 = 0; s0 < N_OVERLAYS; s0 += WARP_SIZE) {
        i32 row = -1;
        #pragma unroll
        for (i32 s = s0; s < N_OVERLAYS && s < s0 + WARP_SIZE; s++)
            if (s - s0 == lane) row = rows[s];
        u32 kept = __ballot_sync(0xffffffff, row >= 0);
        if (row >= 0) s_rows[n_rows + __popc(kept & ((1u << lane) - 1))] = row;
        n_rows += __popc(kept);
    }
    __syncwarp();
    f32 v[CDIV(N_OBS, WARP_SIZE)] = {0};  // rows outer: a row's loads are in flight together
    for (i32 r = -1; r < n_rows; r++)
        #pragma unroll
        for (i32 j = 0, k = lane; j < CDIV(N_OBS, WARP_SIZE); j++, k += WARP_SIZE)
            if (k < N_OBS) v[j] += envs.background[(i64)(r < 0 ? 0 : 1 + s_rows[r]) * N_OBS + k];
    #pragma unroll
    for (i32 j = 0, k = lane; j < CDIV(N_OBS, WARP_SIZE); j++, k += WARP_SIZE)
        if (k < N_OBS) s_obs[k] = v[j];
    __syncwarp();  // s_idx, s_val, s_c reuse s_rows
#        ifdef ENV_HAS_SPARSE_PIXEL_OBS_WARP
    i32 n = env_sparse_pixel_obs_warp(envs.config, (EnvObsRam *)obs_ram,
                                      agent_id, lane, s_idx, s_val, MAX_SPARSE_PIXEL_OBS);
#        else
    i32 n = 0;
    if (lane == 0) n = env_sparse_pixel_obs(envs.config, (EnvObsRam *)obs_ram,
                                            agent_id, s_idx, s_val, MAX_SPARSE_PIXEL_OBS);
    n = __shfl_sync(0xffffffff, n, 0);
#        endif
    __syncwarp();
    for (i32 r0 = 0; r0 < n; r0 += WARP_SIZE) {
        i32 si = r0 + lane, patch = -1, patch_pix;
        f32 c[EMBED_DIM];
        #pragma unroll
        for (i32 d = 0; d < EMBED_DIM; d++) c[d] = 0.f;
        if (si < n && pixel_to_patch(s_idx[si], &patch, &patch_pix)) {
            f32 background_v;
            env_pixel_background(envs.config, (EnvObsRam *)obs_ram, agent_id, s_idx[si], &background_v);
            f32 v = s_val[si] - background_v;
            #pragma unroll
            for (i32 d = 0; d < EMBED_DIM; d++) c[d] = v * envs.w_embed[patch_pix * EMBED_DIM + d];
        }
        i32 prev = __shfl_up_sync(0xffffffff, patch, 1);
        i32 next = __shfl_down_sync(0xffffffff, patch, 1);
        u32 heads = __ballot_sync(0xffffffff, lane == 0 || prev != patch);
        i32 seg = __popc(heads & ((2u << lane) - 1));
        #pragma unroll
        for (i32 off = 1; off < WARP_SIZE; off <<= 1) {
            i32 seg_o = __shfl_up_sync(0xffffffff, seg, off);
            bool take = lane >= off && seg_o == seg;
            #pragma unroll
            for (i32 d = 0; d < EMBED_DIM; d++) {
                f32 o = __shfl_up_sync(0xffffffff, c[d], off);
                if (take) c[d] += o;
            }
        }
        bool tail = patch >= 0 && (lane == WARP_SIZE - 1 || next != patch);
        if (tail)
            #pragma unroll
            for (i32 d = 0; d < EMBED_DIM; d++) s_c[lane * EMBED_DIM + d] = c[d];
        u32 tails = __match_any_sync(0xffffffff, tail ? patch : -2 - lane);
        __syncwarp();
        if (tail && lane == __ffs(tails) - 1) {
            f32 sum[EMBED_DIM];
            #pragma unroll
            for (i32 d = 0; d < EMBED_DIM; d++) sum[d] = 0.f;
            for (u32 m = tails; m; m &= m - 1)
                #pragma unroll
                for (i32 d = 0; d < EMBED_DIM; d++)
                    sum[d] += s_c[(__ffs(m) - 1) * EMBED_DIM + d];
            #pragma unroll
            for (i32 d = 0; d < EMBED_DIM; d++) s_obs[patch * EMBED_DIM + d] += sum[d];
        }
        __syncwarp();
    }
}

#        if USE_NORM
__device__ __forceinline__ void block_obs_stats(f32 (*s_obs_all)[N_OBS], bool live, i32 lane, Net net, i64 slot) {
    if (!live)
        for (i32 k = lane; k < N_OBS; k += WARP_SIZE) s_obs_all[threadIdx.x / WARP_SIZE][k] = 0.f;
    __syncthreads();
    for (i32 k = threadIdx.x; k < N_OBS; k += blockDim.x) {
        f32 sum = 0.f, sumsq = 0.f;
        for (i32 w = 0; w < BLOCK_WARPS; w++) {
            f32 v = s_obs_all[w][k];
            sum += v;
            sumsq += v * v;
        }
        atomicAdd(&net.block_norm_sum[slot * N_OBS + k], sum);  // fire and forget: one thread per address
        atomicAdd(&net.block_norm_sumsq[slot * N_OBS + k], sumsq);
    }
}
#        endif

__global__ void __launch_bounds__(THREADS, 4)  // 4 blocks/SM: 4096 agents in one wave on 170 SMs
obs_patches_sparse(Envs envs, Buffers bufs, Net net, RunConfig *run_config, Chunk c, i32 rollout,
                   i32 agents_per_run, f16 *x0, i64 stride_x, i32 slot_base, i32 slot_stride,
                   const f16 *h_prev, i64 stride_h) {
    PDL_TRIGGER();
    i32 run_id = blockIdx.y, lane = threadIdx.x % WARP_SIZE, warp = threadIdx.x / WARP_SIZE;
    i32 i = blockIdx.x * BLOCK_WARPS + warp;
    if (h_prev)
        sample_step(envs, bufs, net, c.row0 / agents_per_run - 1, agents_per_run,
                    &h_prev[run_id * stride_h + (i64)i * N_HIDDEN], nullptr);
    __shared__ SparseSmem sm;
#        if USE_NORM
    __shared__ f32 s_scale[N_OBS], s_shift[N_OBS];
    for (i32 k = blockDim.x - 1 - threadIdx.x; k < N_OBS; k += blockDim.x)  // warp 0 steps the envs
        norm_affine(net, run_config, run_id, k, &s_scale[k], &s_shift[k]);
#        else
    const f32 *s_scale = nullptr, *s_shift = nullptr;
#        endif
    __syncthreads();  // s_scale, s_shift and the stepped envs
    bool live = i < c.n;
    if (live) {
        i32 agent_id;
        const u8 *obs_ram = row_obs_ram(envs, bufs, net, c, i, rollout, agents_per_run,
                                        true, lane, WARP_SIZE, &agent_id);
        patches_sparse_warp(envs, obs_ram, agent_id, lane, sm.obs[warp], sm.warp[warp].cells.idx,
                            sm.warp[warp].cells.val, sm.warp[warp].cells.c, sm.warp[warp].rows);
        f16 *dst = &x0[run_id * stride_x + (i64)i * N_OBS];
        write_x0(sm.obs[warp], s_scale, s_shift, dst, 0, lane, WARP_SIZE);
    }
#        if USE_NORM
    if (!rollout || net.patches_store)
        block_obs_stats(sm.obs, live, lane, net, (i64)run_id * slot_stride + slot_base + blockIdx.x);
#        endif
}
#    endif  // ENV_HAS_SPARSE_PIXEL_OBS
#endif  // USE_PATCHES

#if FUSE_L0
__global__ void l0_forward(Net net, i32 n, const f16 *x0, f16 *h0, i64 stride_x, i64 stride_h) {
    __shared__ f16 w_s[N_HIDDEN * N_OBS];
    __shared__ f32 s_x[BLOCK_WARPS * N_OBS];
    i32 run_id = blockIdx.y;
    const f16 *w0 = &((const f16 *)net.w)[run_id * net.w_size + get_w_off(0)];
    const f16 *b0 = &((const f16 *)net.b)[run_id * net.b_size + get_b_off(0)];
    for (i32 j = threadIdx.x; j < N_HIDDEN * N_OBS; j += blockDim.x) w_s[j] = w0[j];
    __syncthreads();
    i32 lane = threadIdx.x % WARP_SIZE, warp = threadIdx.x / WARP_SIZE;
    i32 row = blockIdx.x * BLOCK_WARPS + warp;
    if (row >= n) return;
    const f16 *x = &x0[run_id * stride_x + (i64)row * N_OBS];
    f32 *xv = &s_x[warp * N_OBS];
    const f16 *x_lo = &x[gridDim.y * stride_x];
    for (i32 k = lane; k < N_OBS; k += WARP_SIZE)
        xv[k] = X0_LO ? __half2float(x[k]) + __half2float(x_lo[k]) : __half2float(x[k]);
    __syncwarp();
    f16 *out = &h0[run_id * stride_h + (i64)row * N_HIDDEN];
    for (i32 k = lane; k < N_HIDDEN; k += WARP_SIZE) {
        f32 sum = __half2float(b0[k]);
        for (i32 f = 0; f < N_OBS; f++) sum += xv[f] * __half2float(w_s[k * N_OBS + f]);
        out[k] = __float2half(sum > 0.f ? sum : 0.f);
    }
}
#endif  // FUSE_L0

static void
layer0_forward(const Net *net, i32 n, i32 n_runs, const f16 *x0, i64 stride_x, f16 *h0, i64 stride_h) {
#if FUSE_L0
    dim3 grid(CDIV(n, BLOCK_WARPS), n_runs);
    l0_forward<<<grid, THREADS>>>(*net, n, x0, h0, stride_x, stride_h);
#else
    GemmBatch bat = {n_runs, stride_x, net->w_size, stride_h, net->b_size, 0};
    const f16 *w0 = &((const f16 *)net->w)[get_w_off(0)];
    const f16 *b0 = &((const f16 *)net->b)[get_b_off(0)];
    gemm_launch<0, 0, 1>(x0, w0, nullptr, h0, b0, nullptr, n, N_HIDDEN, N_OBS, 1.f, 1, bat);
#endif
}

__device__ __forceinline__ void
head_logits(const f16 *w_s, const f16 *b_out, const f16 *h, i32 lane,
            f16 *logits, f32 *h_reg = nullptr, f32 *value = nullptr) {  // h_reg: lane's slice of h
    f32 acc[N_OUT];
    for (i32 j = 0; j < N_OUT; j++) acc[j] = 0.f;
    for (i32 k = lane, e = 0; k < N_HIDDEN; k += WARP_SIZE, e++) {
        f32 hv = __half2float(h[k]);
        if (h_reg) h_reg[e] = hv;
        for (i32 j = 0; j < N_OUT; j++) acc[j] += hv * __half2float(w_s[j * N_HIDDEN + k]);
    }
    for (i32 j = 0; j < N_OUT; j++) {
        f32 out = warp_sum(acc[j]) + __half2float(b_out[j]);
        logits[j] = __float2half(out);
        if (value && j == N_ACT_OUT) *value = out;
    }
}

__global__ void
head_backward(Envs envs, Buffers bufs, Net net, RunConfig *run_config, Chunk c, i32 agents_per_run,
              const f16 *h_last, f16 *dout, f16 *dh_next, i64 stride_h, i64 stride_dh, i64 stride_out) {
    __shared__ f16 w_s[N_OUT * N_HIDDEN];
    i32 run_id = blockIdx.y;
    const f16 *w_out = &((const f16 *)net.w)[run_id * net.w_size + head_w_off(net.w_size)];
    for (i32 j = threadIdx.x; j < N_OUT * N_HIDDEN; j += blockDim.x) w_s[j] = w_out[j];
    __syncthreads();
    const f16 *b_out = &((const f16 *)net.b)[run_id * net.b_size + head_b_off(net.b_size)];
    i32 lane = threadIdx.x % WARP_SIZE;
    i32 i = blockIdx.x * BLOCK_WARPS + threadIdx.x / WARP_SIZE;
    if (i >= c.n) return;
    i32 step, a;
    chunk_row(c, i, &step, &a);
    i32 idx = step * envs.n_agents + run_id * agents_per_run + a;
    f32 h_reg[CDIV(N_HIDDEN, WARP_SIZE)];
    f16 logp[N_OUT];
    head_logits(w_s, b_out, &h_last[run_id * stride_h + (i64)i * N_HIDDEN], lane, logp, h_reg);
    f32 d[N_OUT];
    if (lane == 0) {
        f32 logp_reg[N_DISC_LOGITS + 2 * N_CONT_ACTS];
        read_logp(logp, logp_reg, 1);
        f32 entropy_per_head[MAX_DISC_ACTS];
        f32 entropy = compute_entropy_cont(logp_reg) + compute_entropy_disc(logp_reg, entropy_per_head);
        f32 adv = bufs.adv[idx];
        f32 adv_normed = (adv - bufs.adv_mean[run_id]) / (bufs.adv_std[run_id] + ADV_EPS);
        const f32 *act = &bufs.act[(i64)idx * N_ACT];
        store_loss_metrics(bufs, idx, (i64)bufs.n_steps * envs.n_agents,
                           -compute_logp_act(logp_reg, act) * adv_normed, entropy, .5f * adv * adv);
        f32 entropy_coef = run_config[run_id].entropy_coef, value_coef = run_config[run_id].value_coef;
        f32 v_err = -adv / value_sigma(bufs, run_id);
        for (i32 j = 0; j < N_OUT; j++) {
            d[j] = dloss_for_row(j, logp_reg, act, adv_normed, v_err,
                                 entropy_per_head, entropy_coef, value_coef);
            dout[run_id * stride_out + i * N_OUT + j] = __float2half(d[j]);
        }
    }
    for (i32 j = 0; j < N_OUT; j++) d[j] = __shfl_sync(0xffffffff, d[j], 0);
    f16 *dh = &dh_next[run_id * stride_dh + (i64)i * N_HIDDEN];
    for (i32 k = lane, e = 0; k < N_HIDDEN; k += WARP_SIZE, e++) {
        f32 g = 0.f;
        for (i32 j = 0; j < N_OUT; j++) g += d[j] * __half2float(w_s[j * N_HIDDEN + k]);
        dh[k] = __float2half(IS_RNN || h_reg[e] > 0.f ? g : 0.f);  // relu mask: MinGRU's h has none
    }
}

__device__ __forceinline__ void  // h_row: this warp's agent's last layer
sample_step(Envs envs, Buffers bufs, Net net, i32 step, i32 agents_per_run, const f16 *h_row, f16 *state) {
    i32 run_id = blockIdx.y, n_steps = bufs.n_steps;
    i32 rand_step = (n_steps - bufs.rand_roll % n_steps + step) % n_steps;
    i32 agent_shift = bufs.rand_roll % agents_per_run;
    const f16 *w_out = &((const f16 *)net.w)[run_id * net.w_size + head_w_off(net.w_size)];  // no smem
    const f16 *b_out = &((const f16 *)net.b)[run_id * net.b_size + head_b_off(net.b_size)];
    i32 lane = threadIdx.x % WARP_SIZE;
    i32 a = blockIdx.x * BLOCK_WARPS + threadIdx.x / WARP_SIZE;
    i32 envs_per_run = agents_per_run / N_AGENTS_PER_ENV;
    i32 env = blockIdx.x * (BLOCK_WARPS / N_AGENTS_PER_ENV) + threadIdx.x;
    bool stepper = threadIdx.x < BLOCK_WARPS / N_AGENTS_PER_ENV && env < envs_per_run;
    i32 rand_env = rand_step * (envs.n_agents / N_AGENTS_PER_ENV)
                   + rand_row(run_id, env, envs_per_run, bufs.rand_roll % envs_per_run);
    f32 env_r[N_RANDS];  // in flight during the head
    #pragma unroll
    for (i32 j = 0; j < N_RANDS; j++)
        if (stepper) env_r[j] = bufs.env_rand[rand_env * N_RANDS + j];
    if (a < agents_per_run) {
        f16 logp[N_OUT];
        f32 value, rands[N_ACT];  // in flight during the head
        i32 rand_agent = rand_row(run_id, a, agents_per_run, agent_shift);
        const f32 *act_rand = &bufs.act_rand[(rand_step * envs.n_agents + rand_agent) * N_ACT];
        #pragma unroll
        for (i32 j = 0; j < N_ACT; j++) if (lane == 0) rands[j] = act_rand[j];
        head_logits(w_out, b_out, h_row, lane, logp, nullptr, &value);
        if (lane == 0)
            sample_acts(logp, value, bufs, step * envs.n_agents + run_id * agents_per_run + a, run_id, rands, 1);
    }
    __syncthreads();
    if (!stepper) return;
    i32 env_idx = run_id * envs_per_run + env;
    i32 idx = step * envs.n_agents + env_idx * N_AGENTS_PER_ENV;
    f32 metric_reg[N_AGENTS_PER_ENV * N_METRICS + 1] = {0};  // a metric env_step skips counts as 0
    EnvRam *ram_g = (EnvRam *)&envs.ram[env_idx * envs.ram_stride], ram = *ram_g;  // global: ~1.7x slower
    env_step(envs.config, &ram, &bufs.act[idx * N_ACT], env_r, &bufs.reward[idx], &bufs.done[idx], metric_reg);
    *ram_g = ram;
    store_step_metrics(bufs, idx, (i64)bufs.n_steps * envs.n_agents, metric_reg);
    for (i32 i = 0; state && i < N_AGENTS_PER_ENV; i++) {
        if (!bufs.done[idx + i]) continue;
        f16 *st = &state[((i64)run_id * N_LAYERS * agents_per_run + env * N_AGENTS_PER_ENV + i) * N_HIDDEN];
        for (i32 l = 0; l < N_LAYERS; l++, st += (i64)agents_per_run * N_HIDDEN)
            for (i32 h = 0; h < N_HIDDEN; h++) st[h] = __float2half(0.f);
    }
}

__global__ void head_sample(Envs envs, Buffers bufs, Net net, i32 step, i32 agents_per_run,
                            const f16 *h_last, i64 stride_h, f16 *state) {
    i32 a = blockIdx.x * BLOCK_WARPS + threadIdx.x / WARP_SIZE;
    const f16 *h_row = &h_last[blockIdx.y * stride_h + (i64)a * N_HIDDEN];
    sample_step(envs, bufs, net, step, agents_per_run, h_row, state);
}

static void launch_head_sample(Envs *envs, Buffers *bufs, Net *net, i32 step,
                               const f16 *h_last, i64 stride_h, f16 *state = nullptr) {
    i32 agents_per_run = envs->n_agents / bufs->n_runs;
    head_sample<<<dim3(CDIV(agents_per_run, BLOCK_WARPS), bufs->n_runs), THREADS>>>(
        *envs, *bufs, *net, step, agents_per_run, h_last, stride_h, state);
}

static void  // acc 0 overwrites dw/db, else adds; the dW GEMM (EPI 2) also sums db
layer_grads(const Net *net, i32 n, i32 n_runs, const f16 *dout, i64 stride_dout, const f16 *in,
            i64 stride_in, i32 n_out, i32 n_in, i32 dw_off, i32 db_off, f32 inv_bs, i32 acc) {
    GemmBatch bat = {n_runs, stride_dout, stride_in, net->w_size, 0, 0};
    i32 split = gemm_dw_split_k(), size = n_out * n_in;
    gemm_launch<1, 1, 2>(dout, in, net->block_dw, nullptr, nullptr, nullptr,
                         n_out, n_in, n, inv_bs, split, bat);
    f32 *block_db = &net->block_dw[(i64)n_runs * split * size];
    reduce_blocks(&net->dw[dw_off], net->block_dw, size, split, n_runs, acc, net->w_size);
    reduce_blocks(&net->db[db_off], block_db, n_out, split, n_runs, acc, net->b_size);
}

#if USE_NORM
__global__ void norm_recover(Net net, i32 obs_norm) {  // linear in dW0/db0: runs once after all chunks
    i32 run_id = blockIdx.y, k = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;
    const f16 *net_w = &((const f16 *)net.w)[run_id * net.w_size];
    const f16 *net_b = &((const f16 *)net.b)[run_id * net.b_size];
    const f32 *dw0 = &net.dw[run_id * net.w_size + get_w_off(0)];
    const f32 *db0 = &net.db[run_id * net.b_size + get_b_off(0)];
    f32 *db = &net.db[run_id * net.b_size];
    norm_recover_db(net_w, net_b, dw0, db0, db, obs_norm, k, stride);
}
#endif

__global__ void gae_and_stats(Envs envs, Buffers bufs, RunConfig *run_config, i32 agents_per_run) {
    i32 run_id = blockIdx.y, n_agents = envs.n_agents;
    RolloutSums sums;
    for (i32 a = blockIdx.x * blockDim.x + threadIdx.x; a < agents_per_run;
         a += gridDim.x * blockDim.x) {
        i32 idx = run_id * agents_per_run + a;
        gae_and_return(bufs, &run_config[run_id], &bufs.reward[idx], &bufs.value[idx],
                       &bufs.done[idx], n_agents, bufs.n_steps, idx, n_agents, &sums);
    }
    rollout_epilogue(bufs, run_id, agents_per_run * bufs.n_steps, sums);
}

#if USE_NORM
__global__ void norm_slots_partial(Net net, i32 n_slots) {
    i64 base = (i64)blockIdx.y * n_slots * N_OBS;
    for (i32 j = threadIdx.x; j < N_OBS; j += blockDim.x) {
        f32 sum = 0.f, sumsq = 0.f;
        for (i64 b = blockIdx.x; b < n_slots; b += gridDim.x) {
            sum += net.block_norm_sum[base + b * N_OBS + j];
            sumsq += net.block_norm_sumsq[base + b * N_OBS + j];
        }
        net.block_norm_sum[base + (i64)blockIdx.x * N_OBS + j] = sum;
        net.block_norm_sumsq[base + (i64)blockIdx.x * N_OBS + j] = sumsq;
    }
}

__global__ void reduce_blocks_wide_pair(f32 *out_sum, f32 *out_sumsq, f32 *block_sum, f32 *block_sumsq,
                                        i32 size_per_run, i32 bwd_blocks_per_run, i32 run_rows) {
    __shared__ f32 wsum_s[32], wsumsq_s[32];
    i32 run_id = blockIdx.x / size_per_run, j = blockIdx.x % size_per_run;
    f32 sum = 0.f, sumsq = 0.f;
    for (i32 b = threadIdx.x; b < bwd_blocks_per_run; b += blockDim.x) {
        i32 idx = (run_id * run_rows + b) * size_per_run + j;
        sum += block_sum[idx];
        sumsq += block_sumsq[idx];
    }
    i32 lane = threadIdx.x % WARP_SIZE, wid = threadIdx.x / WARP_SIZE;
    sum = warp_sum(sum);
    sumsq = warp_sum(sumsq);
    if (lane == 0) {
        wsum_s[wid] = sum;
        wsumsq_s[wid] = sumsq;
    }
    __syncthreads();
    if (wid == 0) {
        i32 warps = blockDim.x / WARP_SIZE;
        sum = warp_sum((lane < warps) ? wsum_s[lane] : 0.f);
        sumsq = warp_sum((lane < warps) ? wsumsq_s[lane] : 0.f);
    }
    if (threadIdx.x == 0) {
        out_sum[blockIdx.x] = sum;
        out_sumsq[blockIdx.x] = sumsq;
    }
}

static void reduce_norm_slots(const Net *net, i32 n_runs, i32 n_slots) {  // and zeroes them
    i32 n_groups = min(n_slots, 128);  // fixed summation order: same results across batching and GPUs
    norm_slots_partial<<<dim3(n_groups, n_runs), THREADS>>>(*net, n_slots);
    reduce_blocks_wide_pair<<<N_OBS * n_runs, THREADS>>>(
        net->norm_sum, net->norm_sumsq, net->block_norm_sum, net->block_norm_sumsq,
        N_OBS, n_groups, n_slots);
    cudaMemset(net->block_norm_sum, 0, (i64)n_runs * n_slots * N_OBS * sizeof(f32));
    cudaMemset(net->block_norm_sumsq, 0, (i64)n_runs * n_slots * N_OBS * sizeof(f32));
}
#endif  // USE_NORM

static inline i32 bwd_slots_per_chunk(i32 n) {  // for run_backward and Python's buffer sizing
#if USE_PATCHES && defined(ENV_HAS_SPARSE_PIXEL_OBS)
    return CDIV(n, BLOCK_WARPS);
#elif USE_PATCHES
    return n;
#else
    return CDIV(n, THREADS) * BLOCK_WARPS;
#endif
}

extern "C" {
i32 bwd_chunk_rows(i32 agents_per_run, i32 n_steps);

i32 bwd_norm_slot_stride(i32 agents_per_run, i32 n_steps) {
    i32 rows = bwd_chunk_rows(agents_per_run, n_steps);
    return CDIV(agents_per_run * n_steps, rows) * bwd_slots_per_chunk(rows);
}

#if USE_PATCHES
i32 roll_norm_slot_stride(i32 agents_per_run) { return bwd_slots_per_chunk(agents_per_run); }
#endif

}  // extern "C"

static void
launch_obs(Envs *envs, Buffers *bufs, Net *net, RunConfig *config, Chunk c, i32 rollout, f16 *out,
           i64 stride_x, i32 slot_base, i32 slot_stride, const f16 *h_prev = nullptr, i64 stride_h = 0) {
    i32 n_runs = bufs->n_runs, agents_per_run = envs->n_agents / n_runs;
#if USE_PATCHES ? !defined(ENV_HAS_SPARSE_PIXEL_OBS) : defined(ENV_HAS_PIXEL_OBS)  // else the obs kernel runs it
    if (h_prev) launch_head_sample(envs, bufs, net, c.row0 / agents_per_run - 1, h_prev, stride_h);
#endif
#if USE_PATCHES && defined(ENV_HAS_SPARSE_PIXEL_OBS)
    obs_patches_sparse<<<dim3(CDIV(c.n, BLOCK_WARPS), n_runs), THREADS>>>(
        *envs, *bufs, *net, config, c, rollout, agents_per_run, out,
        stride_x, slot_base, slot_stride, h_prev, stride_h);
#elif USE_PATCHES
    obs_patches<<<dim3(CDIV(c.n * PATCHES_PER_AGENT, BLOCK_WARPS), n_runs), THREADS>>>(
        *envs, *bufs, *net, config, c, rollout, agents_per_run, out,
        stride_x, slot_base, slot_stride);
#elif defined(ENV_HAS_PIXEL_OBS)
    i32 n_rows = rollout ? 1 : WARP_SIZE;
    pixel_obs<<<dim3((i32)CDIV((i64)CDIV(c.n, n_rows) * N_OBS, THREADS), n_runs), THREADS>>>(
        *envs, *bufs, *net, config, c, n_rows, rollout, agents_per_run, out,
        stride_x, slot_base, slot_stride);
#else
    ram_obs<<<dim3(CDIV(c.n, h_prev ? BLOCK_WARPS : THREADS), n_runs), THREADS>>>(
        *envs, *bufs, *net, config, c, rollout, agents_per_run, out,
        stride_x, slot_base, slot_stride, h_prev, stride_h);
#endif
}

static const f16* rollout_obs(Envs *envs, Buffers *bufs, Net *net, RunConfig *config, i32 step, f16 *x0,
                              i64 stride_x, i64 *stride_in, const f16 *h_prev = nullptr, i64 stride_h = 0) {
    i32 agents_per_run = envs->n_agents / bufs->n_runs;
    Chunk c = {agents_per_run, step * agents_per_run, 0, agents_per_run};
    f16 *out = x0;
    i32 slot_stride = 0;
    *stride_in = stride_x;
#if USE_PATCHES
    slot_stride = roll_norm_slot_stride(agents_per_run);
    if (net->patches_store) {
        out = &net->patches_store[(i64)step * agents_per_run * N_OBS];
        *stride_in = (i64)agents_per_run * bufs->n_steps * N_OBS;
    }
#endif
    launch_obs(envs, bufs, net, config, c, 1, out, *stride_in, 0, slot_stride, h_prev, stride_h);
#if USE_PATCHES && USE_NORM
    if (net->patches_store && step == bufs->n_steps - 1)
        reduce_norm_slots(net, bufs->n_runs, slot_stride);
#endif
    return out;
}

static const f16* backward_obs(Envs *envs, Buffers *bufs, Net *net, RunConfig *config, Chunk c,
                               f16 *x0, i64 stride_x, i32 slot_base, i32 slot_stride, i64 *stride_in) {
    *stride_in = stride_x;
#if USE_PATCHES
    if (net->patches_store) {
        i32 n_runs = bufs->n_runs, agents_per_run = envs->n_agents / n_runs;
        i64 store_stride = (i64)agents_per_run * bufs->n_steps * N_OBS;
        if (c.n_ag == agents_per_run) {
            *stride_in = store_stride;
            return &net->patches_store[(i64)c.row0 * N_OBS];
        }
        i64 row_bytes = (i64)N_OBS * sizeof(f16);  // MinGRU chunk: n_ag columns of [step][agent] rows
        for (i32 r = 0; r < n_runs; r++) {
            const f16 *src = &net->patches_store[r * store_stride + (i64)c.a0 * N_OBS];
            cudaMemcpy2DAsync(&x0[r * stride_x], c.n_ag * row_bytes, src,
                              agents_per_run * row_bytes, c.n_ag * row_bytes, c.n / c.n_ag,
                              cudaMemcpyDeviceToDevice, 0);
        }
        return x0;
    }
#endif
    launch_obs(envs, bufs, net, config, c, 0, x0, stride_x, slot_base, slot_stride);
    return x0;
}

static void
backward_epilogue(Envs *envs, Buffers *bufs, Net *net, i32 slot_stride, i32 obs_norm, i32 value_norm) {
#if USE_NORM
    if (!USE_PATCHES || !net->patches_store) reduce_norm_slots(net, bufs->n_runs, slot_stride);
    norm_recover<<<dim3(CDIV(N_OBS, WARP_SIZE), bufs->n_runs), WARP_SIZE>>>(*net, obs_norm);
#endif
    norm_value_update(envs, bufs, net, obs_norm, value_norm);
    launch_mean_metrics(envs, bufs, 1);
}
