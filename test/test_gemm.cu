/* Standalone correctness + speed check for gemm_kernel and chain_kernel; not in the JIT build.
 *
 * nvcc test/test_gemm.cu -arch=native -use_fast_math -std=c++17 -O3 -o /tmp/test_gemm
 * /tmp/test_gemm   # -O3: the host reference runs 3.6x slower without it
 *
 * Keep the ragged shapes: row strides not a multiple of 8 halves (n_obs = 4, n_act_out + 1 = 6)
 * once broke cp.async while every round shape passed.
 *
 * check_gemm: gemm_launch vs ref_gemm + the epilogue, and EPI 2's db vs A's column sums.
 * check_chain: chain_kernel's nmid layers vs a per-layer ref_gemm + epilogue that, like the
 * kernel, rounds each layer's output to f16 before it feeds the next. warps = 0 uses
 * chain_launch, which picks warps by SM count. mask_l is the layer's input activation:
 *   FWD: x = relu(x @ W_l^T + b_l)    BWD: x = (mask_l > 0) ? x @ W_l : 0
 * Both checks: with n_runs > 1 each run gets its own data, so a run that reads run 0's operands
 * fails. report() fails on a large relative L2 error, on any single far-off element (rel_l2
 * alone hides a few) and on a NaN.
 * gemm_run and chain_run (end of file) map the runtime fields onto the template instances the
 * checks use, any other combination exits with an error.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
// gemm.cuh's flash/cuda/common.h needs the net macros below and an env (env/common.h supplies a
// default one); their values don't matter here.
#define USE_TINY 0
#define N_LAYERS 1
#define N_HIDDEN 32
#define N_RNN_H 0
#define USE_NORM 0
#define POPART_MIN_VAR 1e-2f
#include "../flashrl/env/common.h"
#include "../flashrl/flash/cuda/gemm.cuh"

static void check_cuda(cudaError_t e, const char *file, i32 line) {
    if (e != cudaSuccess) {
        printf("CUDA error %s:%d: %s\n", file, line, cudaGetErrorString(e));
        exit(1);
    }
}
#define CHECK_CUDA(x) check_cuda((x), __FILE__, __LINE__)

#define ALPHA .5f   // gemm_launch's output scale; not 1, so a missing or doubled scale fails
#define MAX_NMID 4
#define WARMUP 10
#define ITERS 50

static int n_fail = 0;

__global__ void fill_rand(f16 *d, size_t n, u32 seed) {   // [-0.25, 0.25), hashed from (seed, i)
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n;
         i += (size_t)gridDim.x * blockDim.x) {
        u32 h = (u32)i * 0x9E3779B9u ^ seed * 0x85EBCA6Bu;   // lowbias32 hash
        h ^= h >> 16;
        h *= 0x7FEB352Du;
        h ^= h >> 15;
        h *= 0x846CA68Bu;
        h ^= h >> 16;
        f32 u = (h >> 8) / 16777216.f;   // top 24 bits -> [0, 1)
        d[i] = __float2half((u - .5f) * .5f);
    }
}

static f16 *rand_dev(size_t n, u32 seed) {
    f16 *d;
    CHECK_CUDA(cudaMalloc(&d, n * sizeof(f16)));
    fill_rand<<<1024, 256>>>(d, n, seed);
    CHECK_CUDA(cudaGetLastError());
    return d;
}

static void *poison_dev(size_t bytes) {   // 0xFF: NaN in f16 and f32, so unwritten outputs fail
    void *d;
    CHECK_CUDA(cudaMalloc(&d, bytes));
    CHECK_CUDA(cudaMemset(d, 0xFF, bytes));
    return d;
}

static void *to_host(const void *d, size_t bytes) {
    void *h = malloc(bytes);
    CHECK_CUDA(cudaMemcpy(h, d, bytes, cudaMemcpyDeviceToHost));
    return h;
}

template <typename T> static f32 time_ms(void (*run)(const T *), const T *x, i32 reps) {
    cudaEvent_t start, stop;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));
    for (i32 i = 0; i < WARMUP * reps; i++) run(x);
    CHECK_CUDA(cudaEventRecord(start));
    for (i32 i = 0; i < ITERS * reps; i++) run(x);
    CHECK_CUDA(cudaEventRecord(stop));
    CHECK_CUDA(cudaEventSynchronize(stop));
    CHECK_CUDA(cudaGetLastError());   // a launch that failed would otherwise just look fast
    f32 ms;
    CHECK_CUDA(cudaEventElapsedTime(&ms, start, stop));
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    return ms / ITERS;
}

static void print_speed(const char *name, f32 ms, double flops) {
    printf("  %-46s %8.3f ms  %6.1f TF/s\n", name, ms, flops / (ms * 1e-3) / 1e12);
}

// C[m][n] = sum_k A[m][k] * B[n][k]; A_T/B_T as in gemm.cuh's header
static void ref_gemm(i32 A_T, i32 B_T, const f16 *hA, const f16 *hB, double *C, i32 Mdim, i32 Ndim, i32 Kdim) {
    // both operands repacked k-contiguous, so the dot product below vectorizes (~20x)
    double *a = (double *)malloc((size_t)Mdim * Kdim * sizeof(double));
    double *b = (double *)malloc((size_t)Ndim * Kdim * sizeof(double));
    for (i32 m = 0; m < Mdim; m++)
        for (i32 k = 0; k < Kdim; k++)
            a[(size_t)m * Kdim + k] = __half2float(A_T ? hA[(size_t)k * Mdim + m]
                                                       : hA[(size_t)m * Kdim + k]);
    for (i32 n = 0; n < Ndim; n++)
        for (i32 k = 0; k < Kdim; k++)
            b[(size_t)n * Kdim + k] = __half2float(B_T ? hB[(size_t)k * Ndim + n]
                                                       : hB[(size_t)n * Kdim + k]);
    for (i32 m = 0; m < Mdim; m++) {
        for (i32 n = 0; n < Ndim; n++) {
            const double *ar = &a[(size_t)m * Kdim], *br = &b[(size_t)n * Kdim];
            double s = 0;
            for (i32 k = 0; k < Kdim; k++) s += ar[k] * br[k];
            C[(size_t)m * Ndim + n] = s;
        }
    }
    free(a);
    free(b);
}

typedef struct {
    double sq_err, sq_ref;   // sums of squared errors and squared reference values
    double max_err;          // largest |error|
    size_t count;
} Err;

static void err_add(Err *e, double got, double want) {
    double d = fabs(got - want);
    e->sq_err += d * d;
    e->sq_ref += want * want;
    if (d > e->max_err) e->max_err = d;
    e->count++;
}

static void report(const char *name, Err e) {
    double rel_l2 = sqrt(e.sq_err / (e.sq_ref + 1e-30));
    double rms = sqrt(e.sq_ref / e.count);
    double max_over_rms = e.max_err / (rms + 1e-30);
    bool ok = rel_l2 < 1e-3 && max_over_rms < 2e-2;
    if (!ok) n_fail++;
    printf("  %-46s rel_l2=%.2e  max/rms=%.2e  %s\n", name, rel_l2, max_over_rms,
           ok ? "\033[32mOK\033[0m" : "\033[31mFAIL\033[0m");
}

typedef struct {
    i32 a_t, b_t, epi;                 // gemm_launch's template args
    i32 Mdim, Ndim, Kdim, k_split, n_runs;
    size_t a_size, b_size, c_size;     // elements per run
    f16 *A, *B;
    f16 *bias;                         // EPI 1 and 3 only
    f16 *mask;                         // EPI 4 only
    f32 *C;                            // EPI 0 and 2 write f32 C, the others f16 Ch
    f16 *Ch;
} Gemm;

static void gemm_run(const Gemm *g);   // template dispatch, at the end of the file

static Gemm gemm_new(i32 a_t, i32 b_t, i32 epi, i32 Mdim, i32 Ndim, i32 Kdim, i32 k_split, i32 n_runs) {
    Gemm g = {.a_t = a_t, .b_t = b_t, .epi = epi, .Mdim = Mdim,
              .Ndim = Ndim, .Kdim = Kdim, .k_split = k_split, .n_runs = n_runs};
    g.a_size = (size_t)Mdim * Kdim;
    g.b_size = (size_t)Ndim * Kdim;
    g.c_size = (size_t)Mdim * Ndim;
    g.A = rand_dev(g.a_size * n_runs, 1);
    g.B = rand_dev(g.b_size * n_runs, 2);
    if (epi == 1 || epi == 3) g.bias = rand_dev((size_t)Ndim * n_runs, 3);
    if (epi == 4) g.mask = rand_dev(g.c_size * n_runs, 4);
    // EPI 2 (split-K): k_split partial slices per run, then db (n_runs * k_split * Mdim) after all
    if (epi == 0 || epi == 2)
        g.C = (f32 *)poison_dev((g.c_size + Mdim) * n_runs * k_split * sizeof(f32));
    else
        g.Ch = (f16 *)poison_dev(g.c_size * n_runs * sizeof(f16));
    return g;
}

static void gemm_free(Gemm *g) {
    cudaFree(g->A);
    cudaFree(g->B);
    cudaFree(g->bias);
    cudaFree(g->mask);
    cudaFree(g->C);
    cudaFree(g->Ch);
}

static void check_gemm(const char *name, i32 a_t, i32 b_t, i32 epi,
                       i32 Mdim, i32 Ndim, i32 Kdim, i32 k_split, i32 n_runs) {
    Gemm g = gemm_new(a_t, b_t, epi, Mdim, Ndim, Kdim, k_split, n_runs);
    gemm_run(&g);
    CHECK_CUDA(cudaGetLastError());
    f16 *hA = (f16 *)to_host(g.A, g.a_size * n_runs * sizeof(f16));
    f16 *hB = (f16 *)to_host(g.B, g.b_size * n_runs * sizeof(f16));
    f16 *hBias = NULL, *hMask = NULL, *hCh = NULL;
    f32 *hC = NULL;
    if (g.bias) hBias = (f16 *)to_host(g.bias, (size_t)Ndim * n_runs * sizeof(f16));
    if (g.mask) hMask = (f16 *)to_host(g.mask, g.c_size * n_runs * sizeof(f16));
    if (g.C) hC = (f32 *)to_host(g.C, (g.c_size + Mdim) * n_runs * k_split * sizeof(f32));
    else hCh = (f16 *)to_host(g.Ch, g.c_size * n_runs * sizeof(f16));
    double *ref = (double *)malloc(g.c_size * sizeof(double));
    Err err = {0};
    for (i32 run = 0; run < n_runs; run++) {
        ref_gemm(a_t, b_t, &hA[run * g.a_size], &hB[run * g.b_size], ref, Mdim, Ndim, Kdim);
        for (size_t i = 0; i < g.c_size; i++) {
            double want = ref[i] * ALPHA;
            if (epi == 1 || epi == 3) want += __half2float(hBias[run * Ndim + i % Ndim]);
            if (epi == 1 && want < 0) want = 0;
            if (epi == 4 && __half2float(hMask[run * g.c_size + i]) <= 0.f) want = 0;

            double got = 0;
            if (hC) {   // sum the split-K slices, as reduce_blocks does downstream
                const f32 *slices = &hC[(size_t)run * k_split * g.c_size];
                for (i32 s = 0; s < k_split; s++) got += slices[s * g.c_size + i];
            } else {
                got = __half2float(hCh[run * g.c_size + i]);
            }
            err_add(&err, got, want);
        }
    }
    report(name, err);
    if (epi == 2) {   // db[m] = ALPHA * sum_k A[k][m] (A_T 1), summed over split-K partials too
        const f32 *db = &hC[g.c_size * n_runs * k_split];
        Err db_err = {0};
        for (i32 run = 0; run < n_runs; run++) {
            for (i32 m = 0; m < Mdim; m++) {
                double want = 0, got = 0;
                for (i32 k = 0; k < Kdim; k++)
                    want += __half2float(hA[run * g.a_size + (size_t)k * Mdim + m]);
                for (i32 s = 0; s < k_split; s++) got += db[((size_t)run * k_split + s) * Mdim + m];
                err_add(&db_err, got, want * ALPHA);
            }
        }
        report("  + db", db_err);
    }
    free(hA);
    free(hB);
    free(hBias);
    free(hMask);
    free(hC);
    free(hCh);
    free(ref);
    gemm_free(&g);
}

// reps back-to-back launches per timed iteration, e.g. 4 to stand in for 4 layers
static void bench_gemm(const char *name, i32 a_t, i32 b_t, i32 epi, i32 Mdim,
                       i32 Ndim, i32 Kdim, i32 k_split, i32 n_runs, i32 reps) {
    Gemm g = gemm_new(a_t, b_t, epi, Mdim, Ndim, Kdim, k_split, n_runs);
    print_speed(name, time_ms(gemm_run, &g, reps), 2.0 * Mdim * Ndim * Kdim * n_runs * reps);
    gemm_free(&g);
}

typedef struct {
    i32 hdim, nmid, warps, bwd;   // chain_kernel's template args
    i32 Mdim, n_runs;
    bool in_place;                // as in rollout: last layer overwrites in, no other stores
    size_t act_size, w_size;      // elements per run
    size_t bias_stride;           // per run; deliberately odd, as net.b_size can be
    f16 *in;
    f16 *W;                       // [run][layer][hdim][hdim]
    f16 *bias;                    // FWD only: [run][bias_stride], layer l at l * hdim
    f16 *mask;                    // BWD only: [layer][run][Mdim][hdim]
    f16 *out[MAX_NMID];           // per layer; NULL skips the store
} Chain;

static void chain_run(const Chain *c);   // template dispatch, at the end of the file


static Chain chain_new(i32 hdim, i32 nmid, i32 warps, i32 bwd, i32 Mdim, i32 n_runs, bool in_place) {
    Chain c = {.hdim = hdim, .nmid = nmid, .warps = warps, .bwd = bwd,
               .Mdim = Mdim, .n_runs = n_runs, .in_place = in_place};
    c.act_size = (size_t)Mdim * hdim;
    c.w_size = (size_t)hdim * hdim * nmid;
    c.bias_stride = (size_t)hdim * nmid + 1;
    c.in = rand_dev(c.act_size * n_runs, 11);
    c.W = rand_dev(c.w_size * n_runs, 12);
    if (bwd) c.mask = rand_dev(c.act_size * n_runs * nmid, 13);
    else c.bias = rand_dev(c.bias_stride * n_runs, 13);
    if (in_place) c.out[nmid - 1] = c.in;
    else
        for (i32 l = 0; l < nmid; l++) c.out[l] = (f16 *)poison_dev(c.act_size * n_runs * sizeof(f16));
    return c;
}

static void chain_free(Chain *c) {
    cudaFree(c->in);
    cudaFree(c->W);
    cudaFree(c->bias);
    cudaFree(c->mask);
    if (!c->in_place)
        for (i32 l = 0; l < c->nmid; l++) cudaFree(c->out[l]);
}

static void check_chain(const char *name, i32 hdim, i32 nmid, i32 warps,
                        i32 bwd, i32 Mdim, i32 n_runs, bool in_place) {
    Chain c = chain_new(hdim, nmid, warps, bwd, Mdim, n_runs, in_place);
    // copy the inputs before the launch: in_place overwrites in
    f16 *hAct = (f16 *)to_host(c.in, c.act_size * n_runs * sizeof(f16));   // advanced per layer
    f16 *hW = (f16 *)to_host(c.W, c.w_size * n_runs * sizeof(f16));
    f16 *hBias = NULL, *hMask = NULL;
    if (bwd) hMask = (f16 *)to_host(c.mask, c.act_size * n_runs * nmid * sizeof(f16));
    else hBias = (f16 *)to_host(c.bias, c.bias_stride * n_runs * sizeof(f16));
    chain_run(&c);
    CHECK_CUDA(cudaGetLastError());
    double *y = (double *)malloc(c.act_size * sizeof(double));
    Err err = {0};
    for (i32 l = 0; l < nmid; l++) {
        f16 *hOut = NULL;
        if (c.out[l]) hOut = (f16 *)to_host(c.out[l], c.act_size * n_runs * sizeof(f16));
        for (i32 run = 0; run < n_runs; run++) {
            f16 *x = &hAct[run * c.act_size];
            const f16 *W = &hW[run * c.w_size + (size_t)l * hdim * hdim];
            const f16 *bias = NULL, *mask = NULL;
            if (bwd) mask = &hMask[((size_t)l * n_runs + run) * c.act_size];
            else bias = &hBias[run * c.bias_stride + l * hdim];

            ref_gemm(0, bwd, x, W, y, Mdim, hdim, hdim);   // FWD: x @ W^T, BWD: x @ W
            for (size_t i = 0; i < c.act_size; i++) {
                if (bwd) {
                    if (__half2float(mask[i]) <= 0.f) y[i] = 0;
                } else {
                    y[i] += __half2float(bias[i % hdim]);
                    if (y[i] < 0) y[i] = 0;
                }
                if (hOut) err_add(&err, __half2float(hOut[run * c.act_size + i]), y[i]);
                x[i] = __float2half(y[i]);   // the next layer's input
            }
        }
        free(hOut);
    }
    report(name, err);
    free(hAct);
    free(hW);
    free(hBias);
    free(hMask);
    free(y);
    chain_free(&c);
}

static void bench_chain(const char *name, i32 hdim, i32 nmid, i32 bwd, i32 Mdim) {
    Chain c = chain_new(hdim, nmid, 0, bwd, Mdim, 1, false);
    print_speed(name, time_ms(chain_run, &c, 1), 2.0 * Mdim * hdim * hdim * nmid);
    chain_free(&c);
}

static void check_chains(i32 bwd) {
    printf("CORRECTNESS %s (chain_kernel)\n", bwd ? "chain_bwd" : "chain_fwd");
    //           name                                         hdim nmid warps bwd   M  runs in_place
    check_chain("HDIM=128 NMID=4 WARPS=8 (t2048-shaped)",      128, 4, 8, bwd, 300, 1, false);
    check_chain("HDIM=32  NMID=1 WARPS=4 (pong-shaped)",        32, 1, 4, bwd, 200, 1, false);
    check_chain("HDIM=128 NMID=4 WARPS=4 ragged M",            128, 4, 4, bwd, 257, 1, false);
    check_chain("HDIM=96  NMID=2 WARPS=8 (off-bucket)",         96, 2, 8, bwd, 150, 1, false);
    check_chain("HDIM=36  NMID=2 (TN pad, scalar W stage)",     36, 2, 4, bwd, 150, 1, false);
    check_chain("HDIM=192 NMID=3 (NSPLIT=2)",                  192, 3, 8, bwd, 150, 1, false);
    check_chain("HDIM=208 NMID=3 (NSPLIT=2, odd NH)",          208, 3, 8, bwd, 150, 1, false);
    check_chain("HDIM=240 NMID=3 (NSPLIT=2, NBUF=1)",          240, 3, 8, bwd, 150, 1, false);
    check_chain("HDIM=256 NMID=3 (NSPLIT=4)",                  256, 3, 8, bwd, 150, 1, false);
    check_chain("HDIM=256 NMID=3 WARPS=4 ragged M n_runs=2",   256, 3, 4, bwd, 257, 2, false);
    check_chain("HDIM=128 NMID=4 n_runs=3",                    128, 4, 8, bwd, 300, 3, false);
    check_chain("HDIM=128 NMID=4 n_runs=3 via chain_launch",   128, 4, 0, bwd, 300, 3, false);
    if (!bwd)   // rollout runs in place, the backward doesn't
        check_chain("HDIM=128 NMID=4 n_runs=2 in place",       128, 4, 8, bwd, 300, 2, true);
}

int main(void) {
    printf("CORRECTNESS gemm (gemm_kernel vs f64 host reference)\n");
    //          name                                  A_T B_T EPI    M    N     K  k_split n_runs
    check_gemm("fwd   <0,0> EPI0  256x128x256",          0, 0, 0,  256, 128,  256,   1, 1);
    check_gemm("dX    <0,1> EPI0  256x128x256",          0, 1, 0,  256, 128,  256,   1, 1);
    check_gemm("dW    <1,1> EPI0  128x128x512",          1, 1, 0,  128, 128,  512,   1, 1);
    check_gemm("fwd   <0,0> EPI0  ragged 200x72x136",    0, 0, 0,  200,  72,  136,   1, 1);
    printf("  -- epilogues --\n");
    check_gemm("fwd hidden  EPI1 bias+relu",             0, 0, 1,  512, 128,  256,   1, 1);
    check_gemm("fwd out     EPI3 bias",                  0, 0, 3,  512,   6,  256,   1, 1);
    check_gemm("fwd out     EPI3 bias, odd N=5",         0, 0, 3,  512,   5,  256,   1, 1);
    check_gemm("dX          EPI4 relu mask",             0, 1, 4,  512, 128,  256,   1, 1);
    check_gemm("dX          EPI5 raw",                   0, 1, 5,  512, 128,  256,   1, 1);
    printf("  -- split-K --\n");
    check_gemm("dW          EPI2 split-K=1",             1, 1, 2,  128, 128, 4096,   1, 1);
    check_gemm("dW          EPI2 split-K=8",             1, 1, 2,  128, 128, 4096,   8, 1);
    check_gemm("dW          EPI2 split-K=64",            1, 1, 2,  128, 128, 4096,  64, 1);
    printf("  -- split-K, ragged K (dW over a partial chunk) --\n");
    check_gemm("dW  K=4096+50     split-K=128",          1, 1, 2,   32,  32, 4146, 128, 1);
    check_gemm("dW  K=7 < split-K=128  n_runs=2",        1, 1, 2,    6, 256,    7, 128, 2);
    check_gemm("dW  K=100 split-K=64 (empty slices)",    1, 1, 2,  128, 128,  100,  64, 1);
    printf("  -- edge layers (unaligned row strides) --\n");
    check_gemm("dW  M=6   (n_act_out+1)  split-K=64",   1, 1, 2,    6, 256, 4096,  64, 1);
    check_gemm("dW  N=4   (n_obs)     split-K=64",       1, 1, 2,   32,   4, 4096,  64, 1);
    check_gemm("fwd K=4   (layer 0)   EPI1",             0, 0, 1,  512, 128,    4,   1, 1);
    printf("  -- n_runs batching (gridDim.z fold) --\n");
    check_gemm("fwd  EPI1  n_runs=4",                    0, 0, 1,  512, 128,  256,   1, 4);
    check_gemm("fwd  EPI3  n_runs=3 N=5",                0, 0, 3,  512,   5,  256,   1, 3);
    check_gemm("dX   EPI4  n_runs=4",                    0, 1, 4,  512, 128,  256,   1, 4);
    check_gemm("dW   EPI2  n_runs=4 split-K=8",          1, 1, 2,  128, 128, 4096,   8, 4);
    check_gemm("dW   EPI2  n_runs=3 M=6 split-K=16",     1, 1, 2,    6, 256, 4096,  16, 3);
    check_gemm("fwd  EPI1  n_runs=2 ragged 200x72x136",  0, 0, 1,  200,  72,  136,   1, 2);
    check_chains(0);
    check_chains(1);

    i32 bs = 4096 * 64, H = 256;
    printf("\nSPEED gemm_kernel (bs=%d, H=%d)\n", bs, H);
    //          name                                       A_T B_T EPI     M  N   K split runs reps
    bench_gemm("fwd  EPI0 (f32 out) [bs x256]@[256x256]^T",  0,  0,  0,   bs, H,  H,    1,   1,   1);
    bench_gemm("fwd  EPI1 (f16 out) [bs x256]@[256x256]^T",  0,  0,  1,   bs, H,  H,    1,   1,   1);
    bench_gemm("dX   EPI4 (f16 out) [bs x256]@[256x256]",    0,  1,  4,   bs, H,  H,    1,   1,   1);
    bench_gemm("dW   split-K=128",                           1,  1,  2,    H, H, bs,  128,   1,   1);
    bench_gemm("fwd  rollout step [4096x256]@[256x256]^T",   0,  0,  1, 4096, H,  H,    1,   1,   1);
    bench_gemm("fwd  rollout step, n_runs=4",                0,  0,  1, 4096, H,  H,    1,   4,   1);

    printf("\nSPEED chain_launch vs. per-layer gemm_launch (the MLP_CHAIN=0 path)\n");
    bench_gemm("gemm   4 FWD layers [32768x128]",   0, 0, 1,  32768, 128, 128, 1, 1, 4);
    bench_chain("chain  4 FWD layers [32768x128]",  128, 4, 0, 32768);
    bench_gemm("gemm   1 FWD layer  [4096x32]",     0, 0, 1,   4096,  32,  32, 1, 1, 1);
    bench_chain("chain  1 FWD layer  [4096x32]",     32, 1, 0, 4096);
    bench_gemm("gemm   1 BWD layer  [262144x128]",  0, 1, 4, 262144, 128, 128, 1, 1, 1);
    bench_chain("chain  1 BWD layer  [262144x128]", 128, 1, 1, 262144);

    printf("\n%s\n", n_fail ? "\033[31mFAILURES\033[0m"
                            : "\033[32mall correctness checks passed\033[0m");
    return n_fail != 0;
}

template <i32 A_T, i32 B_T, i32 EPI> static void gemm_go(const Gemm *g) {
    GemmBatch batch = {g->n_runs, (i64)g->a_size, (i64)g->b_size, (i64)g->c_size, g->Ndim, (i64)g->c_size};
    gemm_launch<A_T, B_T, EPI>(g->A, g->B, g->C, g->Ch, g->bias, g->mask, g->Mdim,
                               g->Ndim, g->Kdim, ALPHA, g->k_split, batch);
}

static void gemm_run(const Gemm *g) {
    i32 at = g->a_t, bt = g->b_t, epi = g->epi;
#define GEMM_GO(A, B, E) if (at == A && bt == B && epi == E) { gemm_go<A, B, E>(g); return; }
    GEMM_GO(0, 0, 0);
    GEMM_GO(0, 1, 0);
    GEMM_GO(1, 1, 0);
    GEMM_GO(0, 0, 1);
    GEMM_GO(0, 0, 3);
    GEMM_GO(0, 1, 4);
    GEMM_GO(0, 1, 5);
    GEMM_GO(1, 1, 2);
#undef GEMM_GO
    printf("gemm_run: no gemm_launch<%d, %d, %d> instance\n", at, bt, epi);
    exit(1);
}

template <i32 HDIM, i32 NMID, i32 WARPS, bool BWD>
static void chain_direct(const Chain *c, ChainPtrs<NMID> p) {
    i32 bytes = ChainCfg<HDIM, BWD>::BYTES;
    CHECK_CUDA(cudaFuncSetAttribute(chain_kernel<HDIM, NMID, WARPS, BWD>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
    dim3 grid(1, CDIV(c->Mdim, 16 * WARPS), c->n_runs);
    chain_kernel<HDIM, NMID, WARPS, BWD><<<grid, WARPS * 32, bytes>>>(c->Mdim, c->in, p, c->act_size,
                                                                      c->w_size, c->bias_stride);
}

template <i32 HDIM, i32 NMID, bool BWD> static void chain_go(const Chain *c) {
    ChainPtrs<NMID> p;
    for (i32 l = 0; l < NMID; l++) {
        p.w[l] = &c->W[(size_t)l * HDIM * HDIM];
        if (BWD) p.aux[l] = &c->mask[(size_t)l * c->n_runs * c->act_size];
        else p.aux[l] = &c->bias[l * HDIM];
        p.out[l] = c->out[l];
    }
    if (c->warps == 0)
        chain_launch<HDIM, NMID, BWD>(c->Mdim, c->n_runs, c->in, p, c->act_size, c->w_size, c->bias_stride);
    else if (c->warps == 8) chain_direct<HDIM, NMID, 8, BWD>(c, p);
    else if (c->warps == 4) chain_direct<HDIM, NMID, 4, BWD>(c, p);
    else {
        printf("chain_go: no chain_kernel instance for WARPS=%d\n", c->warps);
        exit(1);
    }
}

static void chain_run(const Chain *c) {
    i32 hdim = c->hdim, nmid = c->nmid;
#define CHAIN_GO(H, L) if (hdim == H && nmid == L) { \
    if (c->bwd) chain_go<H, L, true>(c); else chain_go<H, L, false>(c); return; }
    CHAIN_GO(128, 4);
    CHAIN_GO(128, 1);
    CHAIN_GO(192, 3);
    CHAIN_GO(208, 3);
    CHAIN_GO(240, 3);
    CHAIN_GO(256, 3);
    CHAIN_GO(96, 2);
    CHAIN_GO(36, 2);
    CHAIN_GO(32, 1);
#undef CHAIN_GO
    printf("chain_run: no chain_kernel instance for HDIM=%d NMID=%d BWD=%d\n", hdim, nmid, c->bwd);
    exit(1);
}
