// The GEMM backend's matmuls: the tiled gemm_kernel and the register-resident chain_kernel.
// gemm_kernel needs only core.h, so __init__.py's gemm_cubins builds its instantiations once into
// cubins every gemm net loads from (GEMM_KERNEL_EXTERN: the net's device pass skips them); the
// rest needs the net's macros.
// - gemm_kernel: C = alpha * A @ B, A_T/B_T picking the operands' layouts (ldmatrix .trans or not):
//   A [M][K] -> As[m][k], x4 (A_T 0), A [K][M] -> As[k][m], x4.trans (A_T 1)
//   B [N][K] -> Bs[n][k], x2 (B_T 0), B [K][N] -> Bs[k][n], x2.trans (B_T 1)
//   The MLP backward runs forward <0,0>, dX <0,1> and dW <1,1>, f32-accumulated: dW's K = bs can
//   reach ~1e6.
// - Split-K is deterministic: each split writes a disjoint scratch slice that reduce_blocks sums.
// - EPI: 0 store f32, 1 hidden (bias + relu), 2 dW split-K slice and db (A's column sums, A_T, by
//   the first N tile's CTAs), 3 output (bias), 4 relu-backward mask, 5 dX raw, 6 MinGRU step: B's
//   rows are [z; h~] interleaved, so a thread's columns are z_j, h~_j, and Ch, the [M][N / 2]
//   state, becomes (1 - s) * Ch + s * tanh(h~), s = sigmoid(z).
// - GemmBatch folds n_runs into gridDim.z, so the launch count doesn't grow with n_runs.
// - chain_kernel: NMID layers [TM x HDIM] @ [HDIM x HDIM] in one launch. A warp owns 16 full rows,
//   so its m16n8 accumulators are directly the next layer's m16k16 A fragments: activations stay
//   in registers, smem holds only W, double-buffered (the next layer's W streams in during this
//   one's MMAs) where it fits.
// - Wider layers run as NSPLIT output-column stages, the fewest whose W slice double-buffers (above
//   HDIM 192 the accumulators need >= 2): registers and smem hold only a stage's accumulators and
//   W slice, and earlier stages' results wait in pend until the last stage is done reading af.
// - K0 > 0 (FWD): in is x0 and layer 0 runs first (chain_layer0), so its activation never
//   round-trips. x0 comes as hi (+ lo) f16 halves, two MMAs each: f32-exact x0 * W0.
//   FWD: act = relu(act @ W_l^T + b_l), l = 1..NMID, aux = bias
//   BWD: dout = mask(dout @ W_l, act_l > 0), l = NMID..1, aux = act_l
#include "core.h"

#define GEMM_BK 32
#define GEMM_PAD 8
#define GEMM_THREADS 256
#define GEMM_WARP_M 2
#define GEMM_WARP_N 4

typedef struct {
    i32 n;  // 1 disables the whole batch path
    i64 s_a, s_b, s_c, s_bias, s_mask;
} GemmBatch;

// PAIR: row r is gmem's row r / 2 + (r odd) * row_lim / 2 (EPI 6's interleave). V: halves per cp.async
template <i32 ROWS, i32 COLS, i32 STRIDE, i32 N_THR = GEMM_THREADS, bool PAIR = false, i32 V = 8>
__device__ __forceinline__ void
gemm_stage(u32 smem_base, f16 *smem, const f16 *gmem, i32 ld,
           i32 row0, i32 col0, i32 row_lim, i32 col_lim) {
    if (ld % V == 0 && (u64)gmem % (2 * V) == 0) {  // cp.async alignment, else V / 2 (n_obs 180, odd-sized params)
        const i32 chunks_per_row = COLS / V;
        for (i32 c = threadIdx.x; c < ROWS * chunks_per_row; c += N_THR) {
            i32 r = c / chunks_per_row, k = (c % chunks_per_row) * V;
            i32 valid = 0;  // 0 zero-fills without reading, so out-of-range addresses stay memcheck-clean
            if (row0 + r < row_lim) {
                i32 rem = col_lim - (col0 + k);
                valid = rem <= 0 ? 0 : (rem > V ? V : rem);
            }
            i32 g_row = PAIR ? (row0 + r) / 2 + ((row0 + r) & 1) * (row_lim / 2) : row0 + r;
            const f16 *src = &gmem[(i64)g_row * ld + col0 + k];
            cp_async<2 * V>(smem_base + (r * STRIDE + k) * (u32)sizeof(f16), src, valid * 2);
        }
    } else if constexpr (V > 2) {
        gemm_stage<ROWS, COLS, STRIDE, N_THR, PAIR, V / 2>(smem_base, smem, gmem, ld,
                                                           row0, col0, row_lim, col_lim);
    } else {
        for (i32 e = threadIdx.x; e < ROWS * COLS; e += N_THR) {
            i32 r = e / COLS, k = e - r * COLS;
            bool ok = (row0 + r < row_lim) && (col0 + k < col_lim);
            i32 g_row = PAIR ? (row0 + r) / 2 + ((row0 + r) & 1) * (row_lim / 2) : row0 + r;
            smem[r * STRIDE + k] = ok ? gmem[(i64)g_row * ld + col0 + k] : __float2half(0.f);
        }
    }
}

template <i32 A_T, i32 B_T, i32 EPI, i32 TM, i32 TN>
__global__ void __launch_bounds__(GEMM_THREADS, 2)  // caps registers at 128
gemm_kernel(const f16 *A, const f16 *B, f32 *C, f16 *Ch, const f16 *bias, const f16 *mask,
            i32 Mdim, i32 Ndim, i32 Kdim, f32 alpha, GemmBatch bat, i32 k_split, i32 k_per) {
    constexpr i32 WM = TM / GEMM_WARP_M, WN = TN / GEMM_WARP_N, MT = WM / 16, NT = WN / 8;
    constexpr i32 AR = A_T ? GEMM_BK : TM, AC = A_T ? TM : GEMM_BK, AS = AC + GEMM_PAD;
    constexpr i32 BR = B_T ? GEMM_BK : TN, BC = B_T ? TN : GEMM_BK, BS = BC + GEMM_PAD;
    __shared__ __align__(16) f16 As[AR * AS];
    __shared__ __align__(16) f16 Bs[BR * BS];
    constexpr u32 F16 = sizeof(f16);
    const i32 tid = threadIdx.x, wid = tid / 32, lane = tid % 32;
    const i32 lr = lane % 16, lc = (lane / 16) * 8, lr8 = lane % 8, lc8 = (lane / 8) * 8;
    const i32 wm = wid / GEMM_WARP_N, wn = wid % GEMM_WARP_N;
    const i32 m0 = blockIdx.y * TM, n0 = blockIdx.x * TN;
    i32 split = blockIdx.z, batch = 0;
    if (bat.n > 1) {
        batch = blockIdx.z / k_split;
        split = blockIdx.z - batch * k_split;
        A += batch * bat.s_a;
        B += batch * bat.s_b;
        if (C && EPI != 2) C += batch * bat.s_c;  // EPI 2 indexes its scratch by (batch, split)
        if (Ch)   Ch   += batch * bat.s_c;
        if (bias) bias += batch * bat.s_bias;
        if (mask) mask += batch * bat.s_mask;
    }
    const i32 k_beg = split * k_per, k_end = min(Kdim, k_beg + k_per);
    f32 acc[MT][NT][4], db_acc = 0.f;  // the explicit unrolls matter: else the paired-store epilogue is far slower
    #pragma unroll
    for (i32 i = 0; i < MT; i++)
        for (i32 j = 0; j < NT; j++)
            for (i32 e = 0; e < 4; e++) acc[i][j][e] = 0.f;
    u32 as_base = __cvta_generic_to_shared(As), bs_base = __cvta_generic_to_shared(Bs);
    for (i32 k0 = k_beg; k0 < k_end; k0 += GEMM_BK) {
        if (A_T) gemm_stage<GEMM_BK, TM, AS>(as_base, As, A, Mdim, k0, m0, Kdim, Mdim);
        else     gemm_stage<TM, GEMM_BK, AS>(as_base, As, A, Kdim, m0, k0, Mdim, Kdim);
        if (B_T) gemm_stage<GEMM_BK, TN, BS>(bs_base, Bs, B, Ndim, k0, n0, Kdim, Ndim);
        else     gemm_stage<TN, GEMM_BK, BS, GEMM_THREADS, EPI == 6>(bs_base, Bs, B, Kdim, n0, k0, Ndim, Kdim);
        cp_async_commit_wait();
        __syncthreads();
        if (EPI == 2 && blockIdx.x == 0 && tid < TM)  // zero-filled past Kdim/Mdim
            for (i32 kk = 0; kk < GEMM_BK; kk++) db_acc += __half2float(As[kk * AS + tid]);
        #pragma unroll
        for (i32 kk = 0; kk < GEMM_BK; kk += 16) {
            u32 af[MT][4], bf[NT][2];
            #pragma unroll
            for (i32 i = 0; i < MT; i++) {
                i32 m = wm * WM + i * 16;
                if (A_T) ldmatrix_m8n8_x4_trans(af[i], As, ((kk + lr) * AS + m + lc) * F16);
                else     ldmatrix_m8n8_x4      (af[i], As, ((m + lr) * AS + kk + lc) * F16);
            }
            #pragma unroll
            for (i32 j = 0; j < NT; j++) {
                i32 n = wn * WN + j * 8;
                if (B_T) ldmatrix_m8n8_x2_trans(bf[j], Bs, ((kk + lr) * BS + n + lc) * F16);
                else     ldmatrix_m8n8_x2      (bf[j], Bs, ((n + lr8) * BS + kk + lc8) * F16);
            }
            #pragma unroll
            for (i32 i = 0; i < MT; i++)
                #pragma unroll
                for (i32 j = 0; j < NT; j++) mma_m16n8k16_f32(af[i], bf[j], acc[i][j]);
        }
        __syncthreads();
    }
    if (EPI == 2 && blockIdx.x == 0 && tid < TM && m0 + tid < Mdim)
        C[(i64)bat.n * k_split * Mdim * Ndim + ((i64)batch * k_split + split) * Mdim + m0 + tid]
            = db_acc * alpha;
    #pragma unroll
    for (i32 i = 0; i < MT; i++) {
        #pragma unroll
        for (i32 j = 0; j < NT; j++) {
            i32 n = n0 + wn * WN + j * 8 + (lane % 4) * 2;
            #pragma unroll
            for (i32 e = 0; e < 4; e += 2) {
                i32 m = m0 + wm * WM + i * 16 + lane / 4 + (e >= 2 ? 8 : 0);
                if (m >= Mdim || n >= Ndim) continue;
                i64 idx = (i64)m * Ndim + n;
                if (EPI == 0 || EPI == 2 || (Ndim & 1)) {
                    #pragma unroll
                    for (i32 q = 0; q < 2 && n + q < Ndim; q++) {
                        f32 v = acc[i][j][e + q] * alpha;
                        if      (EPI == 0) C[idx + q] = v;
                        else if (EPI == 2) C[((i64)batch * k_split + split) * Mdim * Ndim + idx + q] = v;
                        else if (EPI == 1) { v += __half2float(bias[n + q]);
                                             Ch[idx + q] = __float2half(v > 0.f ? v : 0.f); }
                        else if (EPI == 3) { v += __half2float(bias[n + q]);
                                             Ch[idx + q] = __float2half(v); }
                        else if (EPI == 4)
                            Ch[idx + q] = __float2half(__half2float(mask[idx + q]) > 0.f ? v : 0.f);
                        else if (EPI == 5) Ch[idx + q] = __float2half(v);
                    }
                    continue;
                }
                f32 v0 = acc[i][j][e] * alpha, v1 = acc[i][j][e + 1] * alpha;
                if (EPI == 1 || EPI == 3) { v0 += __half2float(bias[n]);
                                            v1 += __half2float(bias[n + 1]); }
                if (EPI == 1) { v0 = v0 > 0.f ? v0 : 0.f; v1 = v1 > 0.f ? v1 : 0.f; }
                if (EPI == 4) { __half2 mk = *(const __half2 *)&mask[idx];
                                v0 = __low2float(mk) > 0.f ? v0 : 0.f;
                                v1 = __high2float(mk) > 0.f ? v1 : 0.f; }
                if (EPI == 6) {  // n even: v0 = z_j, v1 = h~_j
                    i64 si = (i64)m * (Ndim / 2) + n / 2;
                    f32 z = 1.f / (1.f + __expf(-(v0 + __half2float(bias[n / 2]))));
                    Ch[si] = __float2half((1.f - z) * __half2float(Ch[si])
                                          + z * tanhf(v1 + __half2float(bias[Ndim / 2 + n / 2])));
                    continue;
                }
                *(__half2 *)&Ch[idx] = __floats2half2_rn(v0, v1);  // Ndim even, so idx is too: half2-aligned
            }
        }
    }
}

#define GEMM_TILES(TM) {gemm_kernel<A_T, B_T, EPI, TM, 32>, gemm_kernel<A_T, B_T, EPI, TM, 64>, \
                        gemm_kernel<A_T, B_T, EPI, TM, 128>}
template <i32 A_T, i32 B_T, i32 EPI>  // tm, tn: 32, 64 or 128
static inline auto gemm_kernel_for(i32 tm, i32 tn) {
    static decltype(&gemm_kernel<A_T, B_T, EPI, 32, 32>) const kernels[3][3] = {
        GEMM_TILES(32), GEMM_TILES(64), GEMM_TILES(128)};
    return kernels[tm / 64][tn / 64];
}

#ifdef GEMM_EPI  // __init__.py's gemm_cubins: this <A_T, B_T, EPI>'s tiles only, the rest needs the net macros
void gemm_instantiate() { gemm_kernel_for<GEMM_A_T, GEMM_B_T, GEMM_EPI>(0, 0); }
#else
#include "common.h"

#define MLP_CHAIN_MAX 256  // chain_kernel's N_HIDDEN cap: its activations live in registers
#define MLP_CHAIN (N_HIDDEN <= MLP_CHAIN_MAX && N_HIDDEN % 2 == 0)  // else per-layer gemm_launch
extern "C" const i32 mlp_chain = MLP_CHAIN;

static inline i32 gemm_n_sm() {
    static i32 n_sm = 0;
    if (!n_sm) {
        i32 dev;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&n_sm, cudaDevAttrMultiProcessorCount, dev);
    }
    return n_sm;
}
extern "C" i32 gemm_dw_split_k() { return gemm_n_sm(); }  // dW's grid is tiny unsplit: whole waves at 2 CTAs/SM

template <i32 A_T, i32 B_T, i32 EPI>
static inline void
gemm_launch(const f16 *A, const f16 *B, f32 *C, f16 *Ch, const f16 *bias, const f16 *mask,
            i32 Mdim, i32 Ndim, i32 Kdim, f32 alpha, i32 k_split, GemmBatch bat) {
#if !(GEMM_KERNEL_EXTERN && defined(__CUDA_ARCH__))  // else the device pass instantiates __init__.py's gemm_cubins
    i32 tm = Mdim <= 32 ? 32 : (Mdim <= 64 ? 64 : 128);
    i32 tn = Ndim <= 32 ? 32 : (Ndim <= 64 ? 64 : 128);
    i64 ctas = (i64)CDIV(Mdim, tm) * CDIV(Ndim, tn) * k_split * bat.n;
    if (ctas < gemm_n_sm() && tn > 64) { tn = 64; ctas *= 2; }
    if (ctas < gemm_n_sm() && tm > 64) { tm = 64; ctas *= 2; }
    auto kern = gemm_kernel_for<A_T, B_T, EPI>(tm, tn);
    i32 k_per = CDIV(CDIV(Kdim, k_split), GEMM_BK) * GEMM_BK;
    dim3 grid(CDIV(Ndim, tn), CDIV(Mdim, tm), bat.n * k_split);
    kern<<<grid, GEMM_THREADS>>>(A, B, C, Ch, bias, mask, Mdim, Ndim, Kdim, alpha, bat, k_split, k_per);
#endif
}

#define CHAIN_MAX_SMEM 101376   // sm_120 per-block opt-in smem cap (99KB)
#ifndef CHAIN_F16_ACC
#    define CHAIN_F16_ACC 0     // FWD mid layers accumulate in f16 (2x MMA rate on GeForce), MLP(f16_acc=True)
#endif
template <i32 HDIM, bool BWD, i32 K0 = 0> struct ChainCfg {  // W slices FWD [NH * 8][TN], BWD [TN][NH * 8], then W0
    static constexpr i32 TN = CDIV(HDIM, 16) * 16, K0P = CDIV(K0, 16) * 16, AS0 = K0P + GEMM_PAD;
    static constexpr i32 W0_BYTES = K0 ? TN * AS0 * (i32)sizeof(f16) : 0;
    static constexpr i32 stage_bytes(i32 ns) {
        return (BWD ? TN * (TN / ns + GEMM_PAD) : TN / ns * (TN + GEMM_PAD)) * (i32)sizeof(f16);
    }
    static constexpr bool fits_dbuf(i32 ns) {
        return TN / 8 % ns == 0 && 2 * stage_bytes(ns) + W0_BYTES <= CHAIN_MAX_SMEM;
    }
    static constexpr i32 NSPLIT = HDIM <= 192 && fits_dbuf(1) ? 1
                                : fits_dbuf(2) ? 2 : TN / 8 % 4 == 0 ? 4 : 2;
    static constexpr i32 NH = TN / 8 / NSPLIT;
    static constexpr i32 ROWS = BWD ? TN : NH * 8, COLS = BWD ? NH * 8 : TN, AS = COLS + GEMM_PAD;
    static constexpr i32 NBUF = 2 * stage_bytes(NSPLIT) + W0_BYTES <= CHAIN_MAX_SMEM ? 2 : 1;
    static constexpr i32 BYTES = NBUF * stage_bytes(NSPLIT) + W0_BYTES;
};

template <i32 HDIM, bool BWD, i32 K0, i32 N_THR>
__device__ __forceinline__ void
chain_stage(u32 smem_base, f16 *smem, const f16 *w, i32 split) {
    using C = ChainCfg<HDIM, BWD, K0>;  // W0's smem can force a finer NSPLIT
    i32 off = split * C::NH * 8;  // the stage's first output column
    gemm_stage<C::ROWS, C::COLS, C::AS, N_THR>(smem_base, smem, w, HDIM,
                                               BWD ? 0 : off, BWD ? off : 0, HDIM, HDIM);
}
template <i32 HDIM, i32 NSPLIT, i32 NH, i32 K0, i32 K0P, i32 AS0>
__device__ __forceinline__ void
chain_layer0(i32 Mdim, const f16 *x, const f16 *x_lo, f16 *w0_s, const f16 *b0, f16 *out0,
             i64 x_off, i64 off0, i32 r0, i32 lane, u32 (*af)[4]) {
    constexpr i32 KT0 = K0P / 16;
    constexpr bool LO = K0 <= 64;  // larger K0 only chains where l0_forward can't run: no x0_lo
    i32 t2 = (lane % 4) * 2;
    bool ok[2] = {r0 < Mdim, r0 + 8 < Mdim};
    u32 xf[LO ? 2 : 1][KT0][4];
    #pragma unroll
    for (i32 kk = 0; kk < KT0; kk++)
        #pragma unroll
        for (i32 e = 0; e < 4; e++) {
            i32 c = kk * 16 + (e / 2) * 8 + t2, r = e & 1;
            i64 o = x_off + (i64)(r0 + 8 * r) * K0 + c;
            xf[0][kk][e] = ok[r] && c < K0 ? *(const u32 *)&x[o] : 0u;
            if (LO) xf[LO][kk][e] = x_lo && ok[r] && c < K0 ? *(const u32 *)&x_lo[o] : 0u;
        }
    cp_async_wait<1>();  // W0's group; the chain's first W stage may still be in flight
    __syncthreads();
    #pragma unroll
    for (i32 s = 0; s < NSPLIT; s++) {
        f32 acc[NH][4] = {};
        #pragma unroll
        for (i32 kk = 0; kk < KT0; kk++)
            #pragma unroll
            for (i32 j = 0; j < NH; j++) {
                u32 bf[2];
                u32 off = ((s * NH + j) * 8 + lane % 8) * AS0 + kk * 16 + (lane / 8) * 8;
                ldmatrix_m8n8_x2(bf, w0_s, off * (u32)sizeof(f16));
                mma_m16n8k16_f32(xf[0][kk], bf, acc[j]);
                if (LO && x_lo) mma_m16n8k16_f32(xf[LO][kk], bf, acc[j]);
            }
        #pragma unroll
        for (i32 j = 0; j < NH; j++) {
            i32 jg = s * NH + j, c = jg * 8 + t2;
            __half2 bb = c < HDIM ? __halves2half2(__ldg(&b0[c]), __ldg(&b0[c + 1]))
                                  : __float2half2_rn(0.f);
            f32 b_0 = __low2float(bb), b_1 = __high2float(bb);
            __half2 h0 = __floats2half2_rn(fmaxf(acc[j][0] + b_0, 0.f), fmaxf(acc[j][1] + b_1, 0.f));
            __half2 h1 = __floats2half2_rn(fmaxf(acc[j][2] + b_0, 0.f), fmaxf(acc[j][3] + b_1, 0.f));
            af[jg / 2][(jg & 1) * 2]     = *(u32 *)&h0;
            af[jg / 2][(jg & 1) * 2 + 1] = *(u32 *)&h1;
            if (out0 && c < HDIM) {
                if (ok[0]) *(u32 *)&out0[off0 + c] = *(u32 *)&h0;
                if (ok[1]) *(u32 *)&out0[off0 + 8 * HDIM + c] = *(u32 *)&h1;
            }
        }
    }
}

template <i32 NMID> struct ChainPtrs {
    const f16 *w[NMID];
    const f16 *aux[NMID];
    f16 *out[NMID];  // nullptr skips the store
    const f16 *x0_lo, *w0, *b0;  // K0 > 0: in is x0 [M][K0] (+ its lo half, nullptr if none), run through layer 0
    f16 *out0;
    i64 s_x;
};

template <i32 HDIM, i32 NMID, i32 WARPS, bool BWD, i32 K0 = 0>
__global__ void __launch_bounds__(WARPS * 32)
chain_kernel(i32 Mdim, const f16 *in, ChainPtrs<NMID> p, i64 s_a, i64 s_w, i64 s_b) {
    static_assert(HDIM <= MLP_CHAIN_MAX && HDIM % 2 == 0,
                  "need HDIM <= MLP_CHAIN_MAX and even (u32 loads)");
    static_assert(K0 % 2 == 0 && !(BWD && K0), "need an even K0 (u32 loads), FWD only");
    using C = ChainCfg<HDIM, BWD, K0>;
    constexpr i32 TN = C::TN, AS = C::AS, NBUF = C::NBUF, NSPLIT = C::NSPLIT, NH = C::NH;
    constexpr i32 KT = TN / 16, N_THR = WARPS * 32, NSTAGE = NMID * NSPLIT;
    extern __shared__ __align__(16) f16 smem[];
    f16 *w_s[2] = {smem, &smem[(NBUF - 1) * C::ROWS * AS]};  // NBUF=1: both alias the one buffer
    u32 w_base[2] = {(u32)__cvta_generic_to_shared(w_s[0]), (u32)__cvta_generic_to_shared(w_s[1])};
    i32 batch = blockIdx.z, lane = threadIdx.x % 32, wid = threadIdx.x / 32;
    i32 g = lane / 4, t2 = (lane % 4) * 2;
    i32 r0 = blockIdx.y * (16 * WARPS) + wid * 16 + g;
    bool ok0 = r0 < Mdim, ok1 = r0 + 8 < Mdim;
    const i64 w_off = (i64)batch * s_w;
    i64 off0 = (i64)batch * s_a + (i64)r0 * HDIM, off1 = off0 + 8 * HDIM;
    f16 *w0_s = &smem[NBUF * C::ROWS * AS];
    if constexpr (K0 > 0) {
        u32 w0_base = __cvta_generic_to_shared(w0_s);
        gemm_stage<TN, C::K0P, C::AS0, N_THR>(w0_base, w0_s, &p.w0[w_off], K0, 0, 0, HDIM, K0);
        cp_async_commit();
    }
    chain_stage<HDIM, BWD, K0, N_THR>(w_base[0], w_s[0], &p.w[0][w_off], 0);
    cp_async_commit();
    PDL_WAIT();  // the weight loads overlap the previous kernel
    u32 af[KT][4];
    if constexpr (K0 > 0)
        chain_layer0<HDIM, NSPLIT, NH, K0, C::K0P, C::AS0>(
            Mdim, in, p.x0_lo, w0_s, &p.b0[(i64)batch * s_b], p.out0,
            batch * p.s_x, off0, r0, lane, af);
    else
        #pragma unroll
        for (i32 kk = 0; kk < KT; kk++)
            #pragma unroll
            for (i32 h = 0; h < 2; h++) {
                i32 c = kk * 16 + h * 8 + t2;
                af[kk][2 * h]     = ok0 && c < HDIM ? *(const u32 *)&in[off0 + c] : 0u;
                af[kk][2 * h + 1] = ok1 && c < HDIM ? *(const u32 *)&in[off1 + c] : 0u;
            }
    u32 pend[NSPLIT > 1 ? (NSPLIT - 1) * NH : 1][2];
    i32 cur = 0;
    #pragma unroll 1
    for (i32 l = 0; l < NMID; l++) {
        #pragma unroll
        for (i32 s = 0; s < NSPLIT; s++) {
            i32 next = cur ^ 1, next_stage = l * NSPLIT + s + 1;
            cp_async_wait<0>();
            __syncthreads();  // also: every warp done reading w_s[next] before it's refilled
            if (NBUF == 2 && next_stage < NSTAGE) {
                chain_stage<HDIM, BWD, K0, N_THR>(w_base[next], w_s[next], &p.w[next_stage / NSPLIT][w_off],
                                                  next_stage % NSPLIT);
                cp_async_commit();
            }
            u32 epi_reg[NH][2];  // the epilogue's operands, loaded before the MMAs to hide their latency
            #pragma unroll
            for (i32 j = 0; j < NH; j++) {
                i32 c = (s * NH + j) * 8 + t2;
                if (BWD) {
                    epi_reg[j][0] = ok0 && c < HDIM ? __ldg((const u32 *)&p.aux[l][off0 + c]) : 0u;
                    epi_reg[j][1] = ok1 && c < HDIM ? __ldg((const u32 *)&p.aux[l][off1 + c]) : 0u;
                } else {
                    const f16 *b = &p.aux[l][(i64)batch * s_b + c];  // 2 half loads: an odd s_b misaligns u32s
                    __half2 bb = c < HDIM ? __halves2half2(__ldg(b), __ldg(&b[1]))
                                          : __float2half2_rn(0.f);
                    epi_reg[j][0] = *(u32 *)&bb;
                }
            }
            constexpr bool F16_ACC = !BWD && CHAIN_F16_ACC;
            f32 acc[NH][4] = {};
            u32 acc_h[NH][2] = {};
            #pragma unroll
            for (i32 kk = 0; kk < KT; kk++) {
                #pragma unroll
                for (i32 j = 0; j < NH; j++) {
                    u32 bf[2];
                    u32 off = BWD ? (kk * 16 + lane % 16) * AS + j * 8 + (lane / 16) * 8
                                  : (j * 8 + lane % 8) * AS + kk * 16 + (lane / 8) * 8;
                    if (BWD) ldmatrix_m8n8_x2_trans(bf, w_s[cur], off * (u32)sizeof(f16));
                    else     ldmatrix_m8n8_x2(bf, w_s[cur], off * (u32)sizeof(f16));
                    if (F16_ACC) mma_m16n8k16_f16(af[kk], bf, acc_h[j]);
                    else         mma_m16n8k16_f32(af[kk], bf, acc[j]);
                }
            }
            #pragma unroll
            for (i32 j = 0; F16_ACC && j < NH; j++) {
                float2 lo = __half22float2(*(__half2 *)&acc_h[j][0]);
                float2 hi = __half22float2(*(__half2 *)&acc_h[j][1]);
                acc[j][0] = lo.x; acc[j][1] = lo.y; acc[j][2] = hi.x; acc[j][3] = hi.y;
            }
            if (NBUF == 1 && next_stage < NSTAGE) {
                __syncthreads();
                chain_stage<HDIM, BWD, K0, N_THR>(w_base[0], w_s[0], &p.w[next_stage / NSPLIT][w_off],
                                                  next_stage % NSPLIT);
                cp_async_commit();
            }
            f16 *out = p.out[l];
            #pragma unroll
            for (i32 j = 0; j < NH; j++) {
                f32 v[4];
                if (BWD) {
                    __half2 m0 = *(__half2 *)&epi_reg[j][0], m1 = *(__half2 *)&epi_reg[j][1];
                    v[0] = __low2float(m0) > 0.f ? acc[j][0] : 0.f;
                    v[1] = __high2float(m0) > 0.f ? acc[j][1] : 0.f;
                    v[2] = __low2float(m1) > 0.f ? acc[j][2] : 0.f;
                    v[3] = __high2float(m1) > 0.f ? acc[j][3] : 0.f;
                } else {
                    __half2 b = *(__half2 *)&epi_reg[j][0];
                    f32 b0 = __low2float(b), b1 = __high2float(b);
                    v[0] = fmaxf(acc[j][0] + b0, 0.f);
                    v[1] = fmaxf(acc[j][1] + b1, 0.f);
                    v[2] = fmaxf(acc[j][2] + b0, 0.f);
                    v[3] = fmaxf(acc[j][3] + b1, 0.f);
                }
                __half2 h0 = __floats2half2_rn(v[0], v[1]), h1 = __floats2half2_rn(v[2], v[3]);
                u32 u0 = *(u32 *)&h0, u1 = *(u32 *)&h1;
                i32 jg = s * NH + j, c = jg * 8 + t2;
                if (s == NSPLIT - 1) {
                    af[jg / 2][(jg & 1) * 2]     = u0;
                    af[jg / 2][(jg & 1) * 2 + 1] = u1;
                } else {
                    pend[jg][0] = u0;
                    pend[jg][1] = u1;
                }
                if (out && c < HDIM) {
                    if (ok0) *(u32 *)&out[off0 + c] = u0;
                    if (ok1) *(u32 *)&out[off1 + c] = u1;
                }
            }
            cur = NBUF == 2 ? next : 0;
        }
        #pragma unroll
        for (i32 j = 0; j < (NSPLIT - 1) * NH; j++) {
            af[j / 2][(j & 1) * 2]     = pend[j][0];
            af[j / 2][(j & 1) * 2 + 1] = pend[j][1];
        }
    }
}
template <i32 HDIM, i32 NMID, bool BWD, i32 K0 = 0>
static inline void
chain_launch(i32 Mdim, i32 n_runs, const f16 *in, ChainPtrs<NMID> p, i64 s_a, i64 s_w, i64 s_b) {
    constexpr i32 bytes = ChainCfg<HDIM, BWD, K0>::BYTES;
    static bool configured = false;
    if (!configured) {
        const auto attr = cudaFuncAttributeMaxDynamicSharedMemorySize;
        cudaFuncSetAttribute(chain_kernel<HDIM, NMID, 8, BWD, K0>, attr, (int)bytes);
        cudaFuncSetAttribute(chain_kernel<HDIM, NMID, 4, BWD, K0>, attr, (int)bytes);
        configured = true;
    }
    const i32 blocks8 = CDIV(Mdim, 16 * 8), blocks4 = CDIV(Mdim, 16 * 4);
    if ((i64)blocks8 * n_runs * 2 >= gemm_n_sm())
        chain_kernel<HDIM, NMID, 8, BWD, K0><<<dim3(1, blocks8, n_runs), 8 * 32, bytes>>>(
            Mdim, in, p, s_a, s_w, s_b);
    else
        chain_kernel<HDIM, NMID, 4, BWD, K0><<<dim3(1, blocks4, n_runs), 4 * 32, bytes>>>(
            Mdim, in, p, s_a, s_w, s_b);
}
#endif  // GEMM_EPI
