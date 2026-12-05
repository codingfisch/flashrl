// Steps the f16 w/b plus f32 residuals (core.h's master weights), one set per run
// - Muon/Anvil run a block per (matrix, run) through phases: 0 momentum and X = G / |G|, then
//   3 GEMMs per Newton-Schulz iteration (S = X X^T, T = a I + b S + c S^2, X' = T X), then update.
//   One launch if every matrix fits a 64-tile, else one per phase with 32-tiles for more CTAs.
// - Per-matrix scratch: S, T [r][r] and two ping-ponged X [r][c], r = min(n_rows, n_cols) and
//   c = max(n_rows, n_cols): tall matrices go in and out transposed.
#include "core.h"

__global__ void
adam_step(i32 n_runs, f32 *m, f32 *v, f32 *betas, RunConfig *run_config,
          f16 *params, f32 *residual, const f32 *grads, i32 size_per_run) {
    i32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= size_per_run * n_runs) return;
    i32 run_id = i / size_per_run;
    RunConfig config = run_config[run_id];
    f32 g = grads[i];
    m[i] = config.b1 * m[i] + (1.f - config.b1) * g;
    v[i] = config.b2 * v[i] + (1.f - config.b2) * g * g;
    f32 m_hat = m[i] / (1.f - betas[run_id * 2]), v_hat = v[i] / (1.f - betas[run_id * 2 + 1]);
    f32 master = __half2float(params[i]) + residual[i]
                 - config.lr * m_hat / (sqrtf(v_hat) + config.eps);
    params[i] = __float2half(master);
    residual[i] = master - __half2float(params[i]);
}

__device__ f32 block_sum(f32 x, f32 *warp_sums) {  // warp_sums: 33 smem floats; every thread gets the total
    x = warp_sum(x);
    __syncthreads();
    if (threadIdx.x % WARP_SIZE == 0) warp_sums[threadIdx.x / WARP_SIZE] = x;
    __syncthreads();
    if (threadIdx.x < WARP_SIZE) {
        x = warp_sum(threadIdx.x < blockDim.x / WARP_SIZE ? warp_sums[threadIdx.x] : 0.f);
        if (threadIdx.x == 0) warp_sums[32] = x;
    }
    __syncthreads();
    return warp_sums[32];
}

__global__ void update_betas(f32 *betas, RunConfig *run_config, i32 n_runs) {
    i32 run_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (run_id >= n_runs) return;
    RunConfig config = run_config[run_id];
    betas[run_id * 2]     *= config.b1;
    betas[run_id * 2 + 1] *= config.b2;
}

template <i32 TILE>  // 16x16 threads, TILE/16 x TILE/16 outputs each
__device__ void newton_schulz_gemm(i32 r, i32 c, f32 *S, i32 parity, i32 mode, f32 ca, f32 cb, f32 cc) {
    f32 *T = &S[r * r], *X0 = &T[r * r];
    f32 *X = &X0[parity * r * c], *X_next = &X0[(1 - parity) * r * c];
    const f32 *A, *B;  // C [r, N] = A [r, K] @ B [K, N]
    f32 *C;
    i32 N, K;
    if (mode == 0)      { A = X; B = X; C = S; N = r; K = c; }      // S = X X^T, B read as X^T
    else if (mode == 1) { A = S; B = S; C = T; N = r; K = r; }      // T = ca I + cb S + cc S^2
    else                { A = T; B = X; C = X_next; N = c; K = r; }  // X' = T X
    i32 n_tiles = CDIV(N, TILE);
    i32 row0 = blockIdx.x / n_tiles * TILE, col0 = blockIdx.x % n_tiles * TILE;
    if (row0 >= r) return;
    __shared__ f32 sA[16][TILE + 4], sB[16][TILE + 4];  // [k][m], [k][n]; +4: no bank conflicts
    i32 tx = threadIdx.x % 16, ty = threadIdx.x / 16;
    constexpr i32 TS = TILE / 16;
    f32 acc[TS][TS] = {};
    for (i32 k0 = 0; k0 < K; k0 += 16) {
        #pragma unroll
        for (i32 i = threadIdx.x; i < 16 * TILE; i += 256) {  // blockDim 256: unrolls; coalesced along K or N
            i32 row = i / 16, k = i % 16, kb = i / TILE, col = i % TILE;
            sA[k][row] = row0 + row < r && k0 + k < K ? A[(row0 + row) * K + k0 + k] : 0.f;
            if (mode == 0) sB[k][row] = col0 + row < N && k0 + k < K ? B[(col0 + row) * K + k0 + k] : 0.f;
            else           sB[kb][col] = col0 + col < N && k0 + kb < K ? B[(k0 + kb) * N + col0 + col] : 0.f;
        }
        __syncthreads();
        if (row0 + ty < r && col0 + tx < N)
            #pragma unroll
            for (i32 k = 0; k < 16; k++)
                #pragma unroll
                for (i32 i = 0; i < TS; i++)
                    #pragma unroll
                    for (i32 j = 0; j < TS; j++)
                        acc[i][j] += sA[k][ty + 16 * i] * sB[k][tx + 16 * j];
        __syncthreads();
    }
    for (i32 i = 0; i < TS; i++)
        for (i32 j = 0; j < TS; j++) {
            i32 row = row0 + ty + 16 * i, col = col0 + tx + 16 * j;
            if (row >= r || col >= N) continue;
            f32 out = acc[i][j];
            if (mode == 1) out = ca * (row == col) + cb * S[row * r + col] + cc * out;
            C[row * N + col] = out;
        }
}

template <i32 TILE>
__global__ void muon_step(Muon muon, Net net, RunConfig *run_config, i32 phase0, i32 n_phases) {
    i32 n_rows = 0, n_cols = 0, w_off = 0, scratch_off = 0, scratch_size = 0;
    for (i32 i = 0; i < n_matrices(net); i++) {
        i32 n_rows_i, n_cols_i;
        matrix_shape(net, i, &n_rows_i, &n_cols_i);
        i32 scratch_i = 2 * min(n_rows_i, n_cols_i) * (n_rows_i + n_cols_i);
        if (i == blockIdx.y) { n_rows = n_rows_i; n_cols = n_cols_i; }
        if (i < blockIdx.y) { w_off += n_rows_i * n_cols_i; scratch_off += scratch_i; }
        scratch_size += scratch_i;
    }
    i32 r = min(n_rows, n_cols), c = max(n_rows, n_cols), run_id = blockIdx.z;
    w_off += run_id * net.w_size;
    f16 *w = &((f16 *)net.w)[w_off];
    f32 *residual = &net.w_res[w_off], *dw = &net.dw[w_off];
    f32 *scratch = &muon.scratch[run_id * scratch_size + scratch_off];
    RunConfig config = run_config[run_id];
    __shared__ f32 warp_sums[33];
    for (i32 p = phase0; p < phase0 + n_phases; p++) {  // 0 prep, 1-15 Newton-Schulz gemms, 16 update
        if (p == 0) {
            f32 *X = &scratch[2 * r * r], *m = &muon.m_w[w_off];
            f32 sum_sq = 0.f;
            for (i32 i = threadIdx.x; i < r * c; i += blockDim.x) {
                m[i] = m[i] * config.muon_momentum + dw[i];
                f32 g = dw[i] + m[i] * config.muon_momentum;
                X[n_rows > n_cols ? (i % r) * c + i / r : i] = g;
                sum_sq += g * g;
            }
            f32 norm = fmaxf(sqrtf(block_sum(sum_sq, warp_sums)), config.muon_eps);
            for (i32 i = threadIdx.x; i < r * c; i += blockDim.x) X[i] /= norm;
        } else if (p == 16) {
            f32 *X = &scratch[r * (2 * r + c)];  // after 5 iterations X is in parity 1
            f32 decay = 1.f - config.lr * config.weight_decay, scale = config.lr * sqrtf((f32)c);
            for (i32 i = threadIdx.x; i < r * c; i += blockDim.x) {
                f32 x = X[n_rows > n_cols ? (i % r) * c + i / r : i];
                f32 master = (__half2float(w[i]) + residual[i]) * decay - scale * x;
                w[i] = __float2half(master);
                residual[i] = master - __half2float(w[i]);
            }
        } else {
            newton_schulz_gemm<TILE>(r, c, scratch, (p - 1) / 3 % 2, (p - 1) % 3,
                                     3.4445f, -4.7750f, 2.0315f);
        }
        __syncthreads();
    }
}

__constant__ f32 ANVIL2_MAPS[6][3] = {{3.923798038567f, -6.095026865488f, 3.905234618423f},
                                      {3.278126713798f, -3.328923386476f, 0.989127286973f},
                                      {3.505298394150f, -5.137358782410f, 1.968325560615f},
                                      {2.815058591845f, -3.685181239622f, 1.417196497642f},
                                      {2.245503932403f, -2.443826979899f, 0.963091710461f},
                                      {2.256537145403f, -2.166840097229f, 0.929501253245f}};

template <i32 TILE>
__global__ void anvil2_step(Anvil2 anvil2, Net net, RunConfig *run_config, i32 phase0, i32 n_phases) {
    i32 n_rows = 0, n_cols = 0, w_off = 0, lane_off = 0, scratch_off = 0;
    i32 lane_size = 0, scratch_size = 0;
    for (i32 i = 0; i < n_matrices(net); i++) {
        i32 n_rows_i, n_cols_i;
        matrix_shape(net, i, &n_rows_i, &n_cols_i);
        i32 scratch_i = 2 * min(n_rows_i, n_cols_i) * (n_rows_i + n_cols_i);
        if (i == blockIdx.y) { n_rows = n_rows_i; n_cols = n_cols_i; }
        if (i < blockIdx.y) {
            w_off += n_rows_i * n_cols_i;
            lane_off += max(n_rows_i, n_cols_i);
            scratch_off += scratch_i;
        }
        lane_size += max(n_rows_i, n_cols_i);
        scratch_size += scratch_i;
    }
    i32 r = min(n_rows, n_cols), c = max(n_rows, n_cols), run_id = blockIdx.z;
    w_off += run_id * net.w_size;
    f16 *w = &((f16 *)net.w)[w_off];
    f32 *residual = &net.w_res[w_off], *dw = &net.dw[w_off];
    f32 *fast = &anvil2.vel[w_off], *slow = &anvil2.vel[gridDim.z * net.w_size + w_off];
    f32 *lane = &anvil2.lane[run_id * lane_size + lane_off];
    f32 *scratch = &anvil2.scratch[run_id * scratch_size + scratch_off];
    f32 *X = &scratch[2 * r * r], *tmp = &X[r * c];  // after 6 maps X is back in parity 0; parity 1 is free
    RunConfig config = run_config[run_id];
    __shared__ f32 warp_sums[33];
    for (i32 p = phase0; p < phase0 + n_phases; p++) {
        if (p == 0) {
            f32 sum_sq = 0.f;
            for (i32 i = threadIdx.x; i < r * c; i += blockDim.x) {
                f32 g = dw[i];
                fast[i] += (1.f - anvil2.fast_beta) * (g - fast[i]);
                slow[i] += (1.f - anvil2.slow_beta) * (g - slow[i]);
                f32 blend = anvil2.fast_weight * fast[i] + (1.f - anvil2.fast_weight) * slow[i];
                g += anvil2.momentum * (blend - g);
                X[n_rows > n_cols ? (i % r) * c + i / r : i] = g;
                sum_sq += g * g;
            }
            f32 norm = sqrtf(block_sum(sum_sq, warp_sums)) * 1.05f + 1e-6f;
            for (i32 i = threadIdx.x; i < r * c; i += blockDim.x) X[i] /= norm;
        } else if (p == 19) {
            f32 pre = 0.f, post = 0.f;
            for (i32 l = threadIdx.x; l < c; l += blockDim.x) {
                f32 power = 0.f;
                for (i32 k = 0; k < r; k++) {  // r: the reduced (shorter) dim
                    i32 i = n_rows >= n_cols ? l * n_cols + k : k * n_cols + l;  // >=: a square's lanes are n_rows
                    f32 x = X[n_rows > n_cols ? (i % r) * c + i / r : i];
                    power += x * x;
                }
                power /= r;
                lane[l] += (1.f - anvil2.beta2) * (power - lane[l]);
                f32 gain = rsqrtf(fmaxf(lane[l], 1e-10f));
                tmp[l] = gain;
                pre += power * r;
                post += power * r * gain * gain;
            }
            pre = block_sum(pre, warp_sums);
            post = block_sum(post, warp_sums);
            f32 scale = config.lr * sqrtf((f32)c) * sqrtf(pre) / fmaxf(sqrtf(post), 1e-10f);
            f32 decay = config.lr * config.weight_decay;
            for (i32 i = threadIdx.x; i < r * c; i += blockDim.x) {
                f32 x = X[n_rows > n_cols ? (i % r) * c + i / r : i]
                        * tmp[n_rows >= n_cols ? i / n_cols : i % n_cols];
                f32 master = __half2float(w[i]) + residual[i];
                master -= (slow[i] * master >= 0.f ? master * decay : 0.f) + scale * x;
                w[i] = __float2half(master);
                residual[i] = master - __half2float(w[i]);
            }
        } else {
            const f32 *m = ANVIL2_MAPS[(p - 1) / 3];
            newton_schulz_gemm<TILE>(r, c, scratch, (p - 1) / 3 % 2, (p - 1) % 3, m[0], m[1], m[2]);
        }
        __syncthreads();
    }
}

static i32 newton_schulz_tiles(Net net, i32 tile) {
    i32 tiles = 1;
    for (i32 i = 0; i < n_matrices(net); i++) {
        i32 n_rows, n_cols;
        matrix_shape(net, i, &n_rows, &n_cols);
        tiles = max(tiles, CDIV(n_rows, tile) * CDIV(n_cols, tile));
    }
    return tiles;
}

template <typename Opt>  // the first and last phase are elementwise: one CTA per (matrix, run)
static void
newton_schulz_launch(void (*k64)(Opt, Net, RunConfig *, i32, i32),
                     void (*k32)(Opt, Net, RunConfig *, i32, i32),
                     Opt opt, RunConfig *config, Net *net, i32 n_runs, i32 n_phases) {
    dim3 one(1, n_matrices(*net), n_runs);
    if (newton_schulz_tiles(*net, 64) == 1) return k64<<<one, 256>>>(opt, *net, config, 0, n_phases);
    for (i32 p = 0; p < n_phases; p++) {
        dim3 grid(p % (n_phases - 1) ? newton_schulz_tiles(*net, 32) : 1, n_matrices(*net), n_runs);
        k32<<<grid, 256>>>(opt, *net, config, p, 1);
    }
}

extern "C" {
void run_adam_step(Adam *adam, RunConfig *config, Net *net, i32 n_runs, i32 only_1d) {
    update_betas<<<CDIV(n_runs, THREADS), THREADS>>>(adam->betas, config, n_runs);
    if (!only_1d)
        adam_step<<<CDIV(net->w_size * n_runs, THREADS), THREADS>>>(n_runs, adam->m_w, adam->v_w,
            adam->betas, config, (f16 *)net->w, net->w_res, net->dw, net->w_size);
    if (net->b_size > 0)
        adam_step<<<CDIV(net->b_size * n_runs, THREADS), THREADS>>>(n_runs, adam->m_b, adam->v_b,
            adam->betas, config, (f16 *)net->b, net->b_res, net->db, net->b_size);
}

void run_muon_step(Muon *muon, RunConfig *config, Net *net, i32 n_runs) {
    newton_schulz_launch(muon_step<64>, muon_step<32>, *muon, config, net, n_runs, 17);
}

void run_anvil2_step(Anvil2 *anvil2, RunConfig *config, Net *net, i32 n_runs) {
    newton_schulz_launch(anvil2_step<64>, anvil2_step<32>, *anvil2, config, net, n_runs, 20);
}
}
