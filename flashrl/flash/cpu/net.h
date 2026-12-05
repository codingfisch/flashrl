// main.py's rollout and backward for an MLP or MinGRU, one C call each, compiled after env/common.h.
// - run_backward's grad: wt's layout, then with the norm the sums of obs - obs0 and of its squares, then obs0 (the
//   first obs). norm_backward turns the sums into the norm's grads and folds its weight and bias into layer 0's.
// - run_backward sums BWD_GROUPS partial grads in order: its result doesn't depend on the threads.
// - MinGRU backward: per agent chunk, forward over blocks of rows [step][agent], then backward in reverse carrying dh.
#ifdef _OPENMP
#include <omp.h>
#else
#define omp_get_max_threads() 1
#endif
#if defined(_OPENMP) && defined(__APPLE__)  // torch caps omp at the P-cores, the dynamic loops gain from the E-cores
#define N_THREADS omp_get_num_procs()
#define ALL_CORES num_threads(N_THREADS)
#else
#define N_THREADS omp_get_max_threads()
#define ALL_CORES
#endif
#ifndef NET_RNN
#define NET_RNN 1
#endif
#define N_OUT (N_ACT_OUT + 1)
#define LOG2PI 1.8378770664093453f
#define BWD_GROUPS 32
#define RNN_CHUNK 32
#define ROW_BLOCK 64
#ifdef __wasm__  // 16 v128 registers: a 6-sample tile's 24 accumulators spill
#define TILE_ROWS 2
#define BWD_SAMPLES 64
#define ROLLOUT_AGENTS 64
#define DW_BLOCK ROW_BLOCK  // linear_backward's samples per dW update
#elif defined(__APPLE__)  // matmul's sgemm: Accelerate's AMX/SME units, several x the f32x8 tiles' flops on
#define ACCELERATE_NEW_LAPACK  // big tiles, dW in one call
#include <vecLib/cblas_new.h>
#define TILE_ROWS 6
#define BWD_SAMPLES 256
#define ROLLOUT_AGENTS 256
#define DW_BLOCK (1 << 30)
#else
#define TILE_ROWS 6
#define BWD_SAMPLES 32
#define ROLLOUT_AGENTS 64
#define DW_BLOCK ROW_BLOCK
#endif
typedef f32 f32x4 __attribute__((vector_size(16)));
typedef f32 f32x8 __attribute__((vector_size(32)));
static const i32 DISC_CHOICES[MAX_DISC_ACTS] = {N_DISC_CHOICES_0, N_DISC_CHOICES_1};

typedef struct {
    i32 n_obs, n_hidden, is_rnn, n_layers;
    f32 *wt;                                // per linear layer w.T [n_in][n_out], then b
    f32 *w;                                 // torch's w [n_out][n_in], for dx
    f32 *norm;                              // weight / std, bias, 1 / std and mean, n_obs each (0: no norm)
} Net;

typedef struct {  // main.py's bufs, [n_steps][n_agents][...]
    i32 n_steps, n_agents, rand_roll;  // act_rand and env_rand are read shifted by rand_roll, as main.rollout's roll
    f32 value_scale, value_shift;      // value = output * scale + shift: PopArt's sigma and mu
    u8 *env_ram;
    f32 *obs, *act, *act_rand, *env_rand, *value, *adv, *reward;
    i8 *done;
    f32 *metrics;                      // [col][n_steps][n_agents], cols METRIC_*_COL
    f32 *rnn_h;                        // [2][n_agents][n_layers][n_hidden]: epoch start, running
} Bufs;

typedef struct { f32 adv_mean, adv_std, entropy_coef, value_coef; } Loss;

static inline void matmul_tail(const f32 *w, i32 w_stride, const f32 *x, i32 x_col, i32 n_in,
                               const f32 *b, f32 *y, i32 n_out, i32 relu) {
    i32 o = 0;
    for (; o + 4 <= n_out; o += 4) {
        f32x4 acc = {0.f, 0.f, 0.f, 0.f}, w_k;
        if (b) __builtin_memcpy(&acc, &b[o], 16);
        for (i32 k = 0; k < n_in; k++) {
            __builtin_memcpy(&w_k, &w[k * w_stride + o], 16);
            acc += x[k * x_col] * w_k;
        }
        for (i32 j = 0; j < 4; j++) y[o + j] = relu ? fmaxf(acc[j], 0.f) : acc[j];
    }
    for (; o < n_out; o++) {
        f32 sum = b ? b[o] : 0.f;
        for (i32 k = 0; k < n_in; k++) sum += x[k * x_col] * w[k * w_stride + o];
        y[o] = relu ? fmaxf(sum, 0.f) : sum;
    }
}

// b_stride 0: one bias for all samples. b may be y (linear_backward accumulates dwt so)
static inline __attribute__((always_inline)) void
matmul_tile(const f32 *w, i32 w_stride, const f32 *x, i32 x_row, i32 x_col, i32 n_in,
            const f32 *b, i32 b_stride, f32 *y, i32 y_stride, i32 relu, const i32 rows) {
    f32x8 acc[TILE_ROWS][2], w_k[2];
    for (i32 s = 0; s < rows; s++)
        for (i32 t = 0; t < 2; t++) {
            if (b) __builtin_memcpy(&acc[s][t], &b[s * b_stride + 8 * t], 32);
            else   acc[s][t] = (f32x8){0.f};
        }
    for (i32 k = 0; k < n_in; k++) {
        for (i32 t = 0; t < 2; t++) __builtin_memcpy(&w_k[t], &w[k * w_stride + 8 * t], 32);
        for (i32 s = 0; s < rows; s++)
            for (i32 t = 0; t < 2; t++) acc[s][t] += x[s * x_row + k * x_col] * w_k[t];
    }
    for (i32 s = 0; s < rows; s++)
        for (i32 t = 0; t < 2; t++)
            for (i32 j = 0; j < 8; j++) {
                f32 v = acc[s][t][j];
                y[s * y_stride + 8 * t + j] = relu ? fmaxf(v, 0.f) : v;
            }
}

// per ROW_BLOCK samples (x stays in L2) and 16 outputs (w stays in L1)
static inline void matmul(const f32 *w, i32 w_stride, const f32 *x, i32 x_row, i32 x_col, i32 n_in,
                          const f32 *b, i32 b_stride, f32 *y, i32 y_stride, i32 n_out, i32 m, i32 relu) {
#ifdef __APPLE__
    if (b && b != y)
        for (i32 s = 0; s < m; s++) memcpy(&y[(i64)s * y_stride], &b[(i64)s * b_stride], n_out * sizeof(f32));
    cblas_sgemm(CblasRowMajor, x_col == 1 ? CblasNoTrans : CblasTrans, CblasNoTrans, m, n_out, n_in, 1.f,
                x, x_col == 1 ? x_row : x_col, w, w_stride, b ? 1.f : 0.f, y, y_stride);
    if (relu)
        for (i32 s = 0; s < m; s++)
            for (i32 o = 0; o < n_out; o++) y[(i64)s * y_stride + o] = fmaxf(y[(i64)s * y_stride + o], 0.f);
    return;
#endif
    for (i32 s0 = 0; s0 < m; s0 += ROW_BLOCK) {
        i32 s1 = mini(m, s0 + ROW_BLOCK), o = 0;
        for (; o + 16 <= n_out; o += 16)
            for (i32 s = s0, n_tile; s < s1; s += n_tile) {
                const f32 *xs = &x[(i64)s * x_row], *bs = b ? &b[(i64)s * b_stride + o] : 0;
                f32 *ys = &y[(i64)s * y_stride + o];
                n_tile = s1 - s >= TILE_ROWS ? TILE_ROWS : s1 - s >= 2 ? 2 : 1;
                if (n_tile == TILE_ROWS) matmul_tile(&w[o], w_stride, xs, x_row, x_col, n_in,
                                                     bs, b_stride, ys, y_stride, relu, TILE_ROWS);
                else if (n_tile == 2)    matmul_tile(&w[o], w_stride, xs, x_row, x_col, n_in,
                                                     bs, b_stride, ys, y_stride, relu, 2);
                else                     matmul_tile(&w[o], w_stride, xs, x_row, x_col, n_in,
                                                     bs, b_stride, ys, y_stride, relu, 1);
            }
        if (o < n_out)
            for (i32 s = s0; s < s1; s++)
                matmul_tail(&w[o], w_stride, &x[(i64)s * x_row], x_col, n_in,
                            b ? &b[(i64)s * b_stride + o] : 0, &y[(i64)s * y_stride + o], n_out - o, relu);
    }
}

static inline i32 n_linears(Net net) { return net.n_layers + (net.is_rnn ? 2 : 1); }
static inline i32 linear_in(Net net, i32 l) { return l == 0 ? net.n_obs : net.n_hidden; }
static inline i32 linear_out(Net net, i32 l) {
    return l == n_linears(net) - 1 ? N_OUT : net.is_rnn && l > 0 ? 2 * net.n_hidden : net.n_hidden;
}
static inline i32 n_mats(Net net, i32 l) {  // a MinGRU cell stacks linear_z and linear_h in one linear layer
    return net.is_rnn && l > 0 && l < n_linears(net) - 1 ? 2 : 1;
}
static inline i64 wt_offset(Net net, i32 l) {  // l = n_linears: wt's size. i64 k: an i32 trips a false gcc warning
    i64 off = 0;
    for (i64 k = 0; k < l; k++) off += (i64)(linear_in(net, k) + 1) * linear_out(net, k);
    return off;
}
static inline i64 w_offset(Net net, i32 l) {
    i64 off = 0;
    for (i64 k = 0; k < l; k++) off += (i64)linear_in(net, k) * linear_out(net, k);
    return off;
}

static inline void
linear_forward(Net net, i32 l, const f32 *x, i32 x_stride, f32 *y, i32 y_stride, i32 m, i32 relu) {
    i32 n_in = linear_in(net, l), n_out = linear_out(net, l);
    const f32 *wt = &net.wt[wt_offset(net, l)];
    matmul(wt, n_out, x, x_stride, 1, n_in, &wt[n_in * n_out], 0, y, y_stride, n_out, m, relu);
}

// subtracts the mean first, as torch: a near-constant obs feature's 1/std is ~1/sqrt(eps)
static inline void norm_obs(Net net, const f32 *obs, f32 *z) {
    i32 n_obs = net.n_obs;
    if (!net.norm) { memcpy(z, obs, n_obs * sizeof(f32)); return; }
    const f32 *scale = net.norm, *bias = &net.norm[n_obs], *mean = &net.norm[3 * n_obs];
    for (i32 i = 0; i < n_obs; i++) z[i] = (obs[i] - mean[i]) * scale[i] + bias[i];
}

static inline void mlp_forward(Net net, i32 m, f32 *hs, f32 *out) {  // hs starts with layer 0's output
    i32 H = net.n_hidden, L = net.n_layers;
    for (i32 l = 1; l < L; l++)
        linear_forward(net, l, &hs[(l - 1) * H], L * H, &hs[l * H], L * H, m, 1);
    linear_forward(net, L, &hs[(L - 1) * H], L * H, out, N_OUT, m, 0);
}

// h may be h_prev
static inline void mingru_cell(f32 *gates, const f32 *h_prev, f32 keep, f32 *h, i32 H) {
    for (i32 r = 0; r < H; r++) {
        gates[r] = 1.f / (1.f + expf(-fmaxf(gates[r], -80.f)));  // -ffast-math's 1 / inf is nan
        gates[H + r] = tanhf(gates[H + r]);
        h[r] = (1.f - gates[r]) * (h_prev[r] * keep) + gates[r] * gates[H + r];
    }
}

// dh_carry: the later steps' grad on h, becomes the grad on h_prev
static inline void mingru_cell_backward(const f32 *gates, const f32 *h_prev, f32 keep,
                                        const f32 *dh, i32 H, f32 *dh_carry, f32 *dgates) {
    for (i32 r = 0; r < H; r++) {
        f32 dh_sum = dh[r] + dh_carry[r], z = gates[r], h_tilde = gates[H + r];
        dgates[r] = dh_sum * (h_tilde - h_prev[r] * keep) * z * (1.f - z);
        dgates[H + r] = dh_sum * z * (1.f - h_tilde * h_tilde);
        dh_carry[r] = dh_sum * (1.f - z) * keep;
    }
}

// h may be h_prev
static inline void
mingru_forward(Net net, i32 m, const f32 *enc, f32 *gates, const f32 *h_prev, f32 *h, f32 *out) {
    i32 H = net.n_hidden, L = net.n_layers, LH = L * H;
    for (i32 l = 0; l < L; l++) {
        const f32 *x = l ? &h[(l - 1) * H] : enc;
        linear_forward(net, l + 1, x, l ? LH : H, &gates[2 * l * H], 2 * LH, m, 0);
        for (i32 s = 0; s < m; s++) {
            i32 i = s * LH + l * H;
            mingru_cell(&gates[2 * i], &h_prev[i], 1.f, &h[i], H);
        }
    }
    linear_forward(net, L + 1, &h[(L - 1) * H], LH, out, N_OUT, m, 0);
}

static inline void
linear_backward(Net net, i32 l, const f32 *x, i32 x_stride, const f32 *dy, i32 m, f32 *grad, f32 *dx) {
    i32 n_in = linear_in(net, l), n_out = linear_out(net, l);
    f32 *dwt = &grad[wt_offset(net, l)], *db = &dwt[n_in * n_out];
    for (i32 s = 0; s < m; s++)
        for (i32 o = 0; o < n_out; o++) db[o] += dy[s * n_out + o];
    for (i32 s0 = 0; s0 < m; s0 += DW_BLOCK) {  // dwt += x.T @ dy: matmul with dy as w
        i32 n_block = mini(m - s0, DW_BLOCK);
        matmul(&dy[(i64)s0 * n_out], n_out, &x[(i64)s0 * x_stride], 1, x_stride, n_block,
               dwt, n_out, dwt, n_out, n_out, n_in, 0);
    }
    if (dx) matmul(&net.w[w_offset(net, l)], n_in, dy, n_out, 1, n_out, 0, 0, dx, n_in, n_in, m, 0);
}

// Layer 0 on a tile of samples, its obs dense or sparse
#if defined(ENV_HAS_SPARSE_PIXEL_OBS) && !USE_PATCHES
#define SPARSE_CAP (N_OVERLAYS ? N_RAW_OBS : MAX_SPARSE_PIXEL_OBS)  // overlay pixels too, each once
typedef struct { i32 n, idx[SPARSE_CAP]; f32 val[SPARSE_CAP]; } SparseObs;

// An obs is the background but at a few pixels, so layer 0's output is the background's plus a w.T row per pixel
typedef struct {
    Envs envs;
    Net net;
    SparseObs *obs;
    i32 *pixel_slot;         // n_obs -1s between loads
    i32 *n_listed;           // per pixel, layer0_backward's samples that list it
    i32 *ov_start, *ov_idx;  // the overlay rows' nonzero pixels, CSR
    f32 *ov_val;
    f32 *y_bg, *dy_sum;      // the background's output before the relu, layer0_backward's dy summed
    i64 n_samples;           // layer0_backward's samples
} Layer0;

static inline Layer0 layer0_init(Envs envs, Net net, i32 cap, const f32 *copy_from) {  // rendering beats copying
    i32 n_obs = net.n_obs, n_out = linear_out(net, 0);
    Layer0 l0 = {.envs = envs, .net = net,
                 .obs = malloc(cap * sizeof(SparseObs)),
                 .pixel_slot = malloc(n_obs * sizeof(i32)),
                 .n_listed = calloc(n_obs, sizeof(i32))};
    memset(l0.pixel_slot, -1, n_obs * sizeof(i32));
    const f32 *overlays = &envs.background[n_obs];
    i64 nnz = 0;
    for (i64 i = 0; i < (i64)N_OVERLAY_ROWS * n_obs; i++) nnz += overlays[i] != 0.f;
    l0.ov_start = malloc((N_OVERLAY_ROWS + 1) * sizeof(i32));
    l0.ov_idx = malloc(nnz * sizeof(i32));
    l0.ov_val = malloc(nnz * sizeof(f32));
    nnz = 0;
    for (i32 r = 0; r < N_OVERLAY_ROWS; r++) {
        const f32 *row = &overlays[(i64)r * n_obs];
        l0.ov_start[r] = nnz;
        for (i32 i = 0; i < n_obs; i++)
            if (row[i] != 0.f) { l0.ov_idx[nnz] = i; l0.ov_val[nnz++] = row[i]; }
    }
    l0.ov_start[N_OVERLAY_ROWS] = nnz;
    f32 *z = malloc(n_obs * sizeof(f32));
    l0.y_bg = malloc(n_out * sizeof(f32));
    l0.dy_sum = calloc(n_out, sizeof(f32));
    norm_obs(net, envs.background, z);
    linear_forward(net, 0, z, n_obs, l0.y_bg, n_out, 1, 0);
    free(z);
    return l0;
}

static inline void layer0_free(Layer0 *l0) {
    free(l0->obs); free(l0->pixel_slot); free(l0->n_listed); free(l0->ov_start);
    free(l0->ov_idx); free(l0->ov_val); free(l0->y_bg); free(l0->dy_sum);
}

// overlay pixels first, as agent_obs sums them; then the sparse pixels, a repeated idx keeping its last val
static inline void layer0_load(Layer0 *l0, i32 j, Envs src, i64 sample) {
    EnvObsRam *obs_ram = (EnvObsRam*)&src.ram[sample / N_AGENTS_PER_ENV * src.ram_stride];
    i32 agent = sample % N_AGENTS_PER_ENV, idx[MAX_SPARSE_PIXEL_OBS], *slot = l0->pixel_slot;
    f32 val[MAX_SPARSE_PIXEL_OBS];
    SparseObs *obs = &l0->obs[j];
    i32 n = env_sparse_pixel_obs(src.config, obs_ram, agent, idx, val, MAX_SPARSE_PIXEL_OBS);
    obs->n = 0;
    i32 rows[OVERLAYS_REG], n_rows = active_overlay_rows(src.config, obs_ram, agent, rows);
    for (i32 s = 0; s < n_rows; s++)
        for (i32 e = l0->ov_start[rows[s]]; e < l0->ov_start[rows[s] + 1]; e++) {
            i32 i = l0->ov_idx[e];
            if (slot[i] < 0) { slot[i] = obs->n; obs->idx[obs->n] = i; obs->val[obs->n++] = l0->envs.background[i]; }
            obs->val[slot[i]] += l0->ov_val[e];
        }
    for (i32 k = 0; k < n; k++) {
        if (slot[idx[k]] < 0) { slot[idx[k]] = obs->n; obs->idx[obs->n++] = idx[k]; }
        obs->val[slot[idx[k]]] = val[k];
    }
    for (i32 k = 0; k < obs->n; k++) slot[obs->idx[k]] = -1;
}

static inline void layer0_obs(Layer0 *l0, i32 j, f32 *obs) {  // sample j's dense obs
    memcpy(obs, l0->envs.background, l0->net.n_obs * sizeof(f32));
    for (i32 k = 0; k < l0->obs[j].n; k++) obs[l0->obs[j].idx[k]] = l0->obs[j].val[k];
}

static inline void layer0_forward(Layer0 *l0, i32 m, f32 *y, i32 y_stride) {
    Net net = l0->net;
    const f32 *bg = l0->envs.background;
    i32 n_out = linear_out(net, 0);
    for (i32 s = 0; s < m; s++) {
        const SparseObs *obs = &l0->obs[s];
        f32 *ys = &y[(i64)s * y_stride];
        memcpy(ys, l0->y_bg, n_out * sizeof(f32));
        for (i32 j = 0; j < obs->n; j++) {
            i32 i = obs->idx[j];
            f32 z_diff = (obs->val[j] - bg[i]) * (net.norm ? net.norm[i] : 1.f);
            const f32 *row = &net.wt[(i64)i * n_out];  // layer 0's w.T comes first
            for (i32 o = 0; o < n_out; o++) ys[o] += z_diff * row[o];
        }
        for (i32 o = 0; o < n_out; o++) ys[o] = fmaxf(ys[o], 0.f);
    }
}

// the listed pixels' grads, layer0_finish adds the background's. A listed pixel's stats are of its own obs - obs0,
// as a pixel nearly always off the background would cancel n (bg - obs0)^2
static inline void layer0_backward(Layer0 *l0, const f32 *dy, i32 m, f32 *grad, const f32 *obs0) {
    Net net = l0->net;
    const f32 *bg = l0->envs.background;
    i32 n_out = linear_out(net, 0), n_obs = net.n_obs;
    f32 *db = &grad[(i64)n_obs * n_out], *stats = &grad[wt_offset(net, n_linears(net))];
    for (i32 s = 0; s < m; s++) {
        const SparseObs *obs = &l0->obs[s];
        const f32 *dys = &dy[(i64)s * n_out];
        for (i32 o = 0; o < n_out; o++) { db[o] += dys[o]; l0->dy_sum[o] += dys[o]; }
        for (i32 j = 0; j < obs->n; j++) {
            i32 i = obs->idx[j];
            f32 diff = obs->val[j] - bg[i];
            f32 z_diff = net.norm ? diff * net.norm[2 * n_obs + i] : diff;
            f32 *row = &grad[(i64)i * n_out];
            for (i32 o = 0; o < n_out; o++) row[o] += z_diff * dys[o];
            if (net.norm) {
                f32 diff0 = obs->val[j] - obs0[i];
                stats[i] += diff0;
                stats[n_obs + i] += diff0 * diff0;
                l0->n_listed[i]++;
            }
        }
    }
    l0->n_samples += m;
}

static inline void layer0_finish(Layer0 *l0, f32 *grad, const f32 *obs0) {
    Net net = l0->net;
    i32 n_out = linear_out(net, 0), n_obs = net.n_obs;
    f32 *stats = &grad[wt_offset(net, n_linears(net))];
    for (i32 i = 0; i < n_obs; i++) {
        f32 bg = l0->envs.background[i], z = bg, diff = bg - obs0[i];
        if (net.norm) {
            z = (bg - net.norm[3 * n_obs + i]) * net.norm[2 * n_obs + i];
            i64 n_bg = l0->n_samples - l0->n_listed[i];
            stats[i] += n_bg * diff;
            stats[n_obs + i] += n_bg * diff * diff;
        }
        f32 *row = &grad[(i64)i * n_out];
        for (i32 o = 0; o < n_out; o++) row[o] += z * l0->dy_sum[o];
    }
}
#else
typedef struct {
    Net net;
    f32 *obs, *z;          // the tile's obs, layer 0's input
    const f32 *copy_from;  // bufs.obs, if kept: loads copy them instead of re-rendering
} Layer0;

static inline Layer0 layer0_init(Envs envs, Net net, i32 cap, const f32 *copy_from) {
    i64 size = (i64)cap * net.n_obs * sizeof(f32);
    return (Layer0){net, malloc(size), malloc(size), copy_from};
}

static inline void layer0_free(Layer0 *l0) { free(l0->obs); free(l0->z); }

static inline void layer0_load(Layer0 *l0, i32 j, Envs src, i64 sample) {
    i32 n_obs = l0->net.n_obs;
    f32 *obs = &l0->obs[(i64)j * n_obs];
    if (l0->copy_from) { memcpy(obs, &l0->copy_from[sample * n_obs], n_obs * sizeof(f32)); return; }
    EnvObsRam *obs_ram = (EnvObsRam*)&src.ram[sample / N_AGENTS_PER_ENV * src.ram_stride];
    agent_obs(src, obs_ram, sample % N_AGENTS_PER_ENV, obs, n_obs);
}

static inline void layer0_obs(Layer0 *l0, i32 j, f32 *obs) {
    memcpy(obs, &l0->obs[(i64)j * l0->net.n_obs], l0->net.n_obs * sizeof(f32));
}

static inline void layer0_forward(Layer0 *l0, i32 m, f32 *y, i32 y_stride) {
    i32 n_obs = l0->net.n_obs;
    for (i32 j = 0; j < m; j++) norm_obs(l0->net, &l0->obs[(i64)j * n_obs], &l0->z[(i64)j * n_obs]);
    linear_forward(l0->net, 0, l0->z, n_obs, y, y_stride, m, 1);
}

// z: layer 0's input for its weight grad, without the norm's weight and bias
static inline void layer0_backward(Layer0 *l0, const f32 *dy, i32 m, f32 *grad, const f32 *obs0) {
    Net net = l0->net;
    i32 n_obs = net.n_obs;
    f32 *stats = &grad[wt_offset(net, n_linears(net))];
    for (i32 j = 0; j < m; j++) {
        const f32 *obs = &l0->obs[(i64)j * n_obs];
        f32 *z = &l0->z[(i64)j * n_obs];
        if (!net.norm) { memcpy(z, obs, n_obs * sizeof(f32)); continue; }
        for (i32 i = 0; i < n_obs; i++) {
            z[i] = (obs[i] - net.norm[3 * n_obs + i]) * net.norm[2 * n_obs + i];
            f32 diff = obs[i] - obs0[i];
            stats[i] += diff;
            stats[n_obs + i] += diff * diff;
        }
    }
    linear_backward(net, 0, l0->z, n_obs, dy, m, grad, 0);
}

static inline void layer0_finish(Layer0 *l0, f32 *grad, const f32 *obs0) {}
#endif

static inline f32 erfinvf(f32 x) {  // Giles' single-precision erfinv
    static const f32 C[2][9] = {{ 2.81022636e-08f, 3.43273939e-07f, -3.5233877e-06f,
                                 -4.39150654e-06f, 0.00021858087f, -0.00125372503f,
                                 -0.00417768164f,  0.246640727f,    1.50140941f},
                                {-0.000200214257f, 0.000100950558f, 0.00134934322f,
                                 -0.00367342844f,  0.00573950773f, -0.0076224613f,
                                  0.00943887047f,  1.00167406f,     2.83297682f}};
    f32 w = -logf((1.f - x) * (1.f + x)), p = 0.f;
    i32 tail = w >= 5.f;
    w = tail ? sqrtf(w) - 3.f : w - 2.5f;
    for (i32 i = 0; i < 9; i++) p = p * w + C[tail][i];
    return p * x;
}

static inline f32 clip_logstd(f32 x) { return clampf(x, -20.f, 2.f); }

static inline void sample_acts(f32 *out, const f32 *rand, f32 *act) {
    for (i32 j = 0; j < N_CONT_ACTS; j++) {
        f32 std = expf(clip_logstd(out[N_CONT_ACTS + j]));
        act[j] = rand[j] < 1.f ? out[j] + std * 1.41421356f * erfinvf(2.f * rand[j] - 1.f) : out[j];  // rand 1: greedy
    }
    f32 *logits = &out[2 * N_CONT_ACTS];
    for (i32 head = 0; head < N_DISC_ACTS; logits += DISC_CHOICES[head++]) {
        i32 n = DISC_CHOICES[head], a = 0, best = 0;
        f32 max = logits[0], sum = 0.f, cdf = 0.f, r = rand[N_CONT_ACTS + head];
        for (i32 j = 1; j < n; j++) if (logits[j] > max) max = logits[best = j];
        for (i32 j = 0; j < n; j++) sum += (logits[j] = expf(logits[j] - max));  // out is the rollout's scratch
        while (a < n - 1 && (cdf += logits[a] / sum) < r) a++;
        act[N_CONT_ACTS + head] = (f32)(r < 1.f ? a : best);
    }
}

static inline void gae(Bufs bufs, i64 agent, f32 gamma, f32 lambda_) {
    f32 next_value = 0.f, next_adv = 0.f;
    for (i32 s = bufs.n_steps - 1; s >= 0; s--) {
        i64 i = (i64)s * bufs.n_agents + agent;
        f32 discount = s < bufs.n_steps - 1 ? gamma * (1.f - bufs.done[i]) : 0.f;
        bufs.adv[i] = bufs.reward[i] - bufs.value[i] + discount * (next_value + lambda_ * next_adv);
        next_value = bufs.value[i];
        next_adv = bufs.adv[i];
    }
}

// a MinGRU steps bufs.rnn_h[1], which __init__.py's rollout copied to rnn_h[0] first
void run_rollout(Envs envs, Net net, Bufs bufs, f32 gamma, f32 lambda_) {
    i32 n_envs = bufs.n_agents / N_AGENTS_PER_ENV, H = net.n_hidden;
    i32 rnn = NET_RNN && net.is_rnn, LH = rnn * net.n_layers * H;
    i64 n_samples = (i64)bufs.n_steps * bufs.n_agents;
    i32 n_threads = N_THREADS;
    i32 chunk_envs = clampi((n_envs + n_threads - 1) / n_threads, 1, ROLLOUT_AGENTS / N_AGENTS_PER_ENV);
    i32 n_hs = rnn ? H + 2 * LH : net.n_layers * H;  // MinGRU: x0 and gates, MLP: activations
    i32 step_shift = bufs.rand_roll % bufs.n_steps, agent_shift = bufs.rand_roll % bufs.n_agents;
    i32 env_shift = bufs.rand_roll % n_envs;
    #pragma omp parallel for schedule(dynamic, 1) ALL_CORES
    for (i32 e0 = 0; e0 < n_envs; e0 += chunk_envs) {
        i32 e1 = mini(e0 + chunk_envs, n_envs), m = (e1 - e0) * N_AGENTS_PER_ENV;
        i64 agent0 = (i64)e0 * N_AGENTS_PER_ENV;
        Layer0 l0 = layer0_init(envs, net, m, 0);
        f32 *out = malloc(m * N_OUT * sizeof(f32)), *hs = malloc((i64)m * n_hs * sizeof(f32));
        f32 *h = &bufs.rnn_h[(bufs.n_agents + agent0) * LH];
        for (i32 s = 0; s < bufs.n_steps; s++) {
            i64 step0 = (i64)s * bufs.n_agents, k0 = step0 + agent0;
            i64 rand_step = (s - step_shift + bufs.n_steps) % bufs.n_steps;
            for (i32 i = 0; i < m; i++) {
                layer0_load(&l0, i, envs, agent0 + i);
                if (bufs.obs) layer0_obs(&l0, i, &bufs.obs[(k0 + i) * net.n_obs]);
            }
            layer0_forward(&l0, m, hs, rnn ? H : n_hs);
            if (rnn) mingru_forward(net, m, hs, &hs[m * H], h, h, out);
            else     mlp_forward(net, m, hs, out);
            for (i32 i = 0; i < m; i++) {
                i64 k = k0 + i;
                bufs.value[k] = out[i * N_OUT + N_ACT_OUT] * bufs.value_scale + bufs.value_shift;
                i64 rand_k = rand_step * bufs.n_agents + (agent0 + i + agent_shift) % bufs.n_agents;
                sample_acts(&out[i * N_OUT], &bufs.act_rand[rand_k * N_ACT], &bufs.act[k * N_ACT]);
            }
            for (i32 e = e0; e < e1; e++) {
                memcpy(&bufs.env_ram[((i64)s * n_envs + e) * N_RAM_OBS_BYTES],
                       &envs.ram[e * envs.ram_stride], N_RAM_OBS_BYTES);
                step_env(envs, e, &bufs.act[step0 * N_ACT],
                         &bufs.env_rand[(rand_step * n_envs + (e + env_shift) % n_envs) * N_RANDS],
                         &bufs.reward[step0], &bufs.done[step0],
                         &bufs.metrics[METRIC_ENV_COL * n_samples + step0], n_samples);
            }
            if (rnn)
                for (i32 i = 0; i < m; i++)
                    if (bufs.done[k0 + i]) memset(&h[(i64)i * LH], 0, LH * sizeof(f32));
        }
        for (i64 a = agent0; a < agent0 + m; a++) gae(bufs, a, gamma, lambda_);
        layer0_free(&l0);
        free(out); free(hs);
    }
}

static inline Loss make_loss(Bufs bufs, f32 entropy_coef, f32 value_coef) {  // the adv's mean and std, as torch's
    i64 n = (i64)bufs.n_steps * bufs.n_agents;
    f64 adv_mean = 0., adv_var = 0.;  // serial, for determinism
    for (i64 k = 0; k < n; k++) adv_mean += bufs.adv[k];
    adv_mean /= n;
    for (i64 k = 0; k < n; k++) adv_var += (bufs.adv[k] - adv_mean) * (bufs.adv[k] - adv_mean);
    return (Loss){adv_mean, sqrtf(adv_var / (n - 1)), entropy_coef, value_coef};
}

// sample k's dloss / dout, and its loss metrics
static inline void loss_grad(Loss loss, Bufs bufs, i64 k, const f32 *out, f32 *dout) {
    i64 n_samples = (i64)bufs.n_steps * bufs.n_agents;
    const f32 *act = &bufs.act[k * N_ACT];
    f32 adv = bufs.adv[k], inv_n = 1.f / n_samples, prob[N_OUT];
    f32 adv_norm = (adv - loss.adv_mean) / (loss.adv_std + 1e-8f), logp = 0.f, entropy = 0.f;
    for (i32 j = 0; j < N_CONT_ACTS; j++) {
        f32 raw_logstd = out[N_CONT_ACTS + j], logstd = clip_logstd(raw_logstd);
        f32 diff = act[j] - out[j], inv_var = expf(-2.f * logstd), z2 = diff * diff * inv_var;
        dout[j] = -inv_n * adv_norm * diff * inv_var;
        f32 dlogstd = -inv_n * (adv_norm * (z2 - 1.f) + loss.entropy_coef);
        dout[N_CONT_ACTS + j] = raw_logstd == logstd ? dlogstd : 0.f;
        logp -= .5f * (z2 + 2.f * logstd + LOG2PI);
        entropy += .5f * (1.f + LOG2PI + 2.f * logstd);
    }
    for (i32 head = 0, off = 2 * N_CONT_ACTS; head < N_DISC_ACTS; off += DISC_CHOICES[head++]) {
        i32 n = DISC_CHOICES[head], a = (i32)act[N_CONT_ACTS + head];
        f32 max = out[off], sum = 0.f, head_entropy = 0.f;
        for (i32 j = 1; j < n; j++) max = fmaxf(max, out[off + j]);
        for (i32 j = 0; j < n; j++) sum += (prob[j] = expf(out[off + j] - max));
        f32 lse = max + logf(sum);
        for (i32 j = 0; j < n; j++) head_entropy -= (prob[j] /= sum) * (out[off + j] - lse);
        for (i32 j = 0; j < n; j++)
            dout[off + j] = inv_n * (-adv_norm * ((j == a) - prob[j])
                                     + loss.entropy_coef * prob[j] * (out[off + j] - lse + head_entropy));
        logp += out[off + a] - lse;
        entropy += head_entropy;
    }
    f32 value_err = bufs.value[k] + adv - (out[N_ACT_OUT] * bufs.value_scale + bufs.value_shift);
    dout[N_ACT_OUT] = -inv_n * loss.value_coef * value_err / bufs.value_scale;  // PopArt: the loss of the normed output
    bufs.metrics[METRIC_POLICY_LOSS_COL * n_samples + k] = -logp * adv_norm;
    bufs.metrics[METRIC_ENTROPY_COL * n_samples + k] = entropy;
    bufs.metrics[METRIC_VALUE_LOSS_COL * n_samples + k] = .5f * value_err * value_err;
}

static void
mlp_backward_group(Envs envs, Net net, Bufs bufs, Loss loss, i32 group, f32 *group_grad, const f32 *obs0) {
    i32 H = net.n_hidden, L = net.n_layers;
    i64 n = (i64)bufs.n_steps * bufs.n_agents;
    i32 chunk_rows = L > 1 && H >= 192 ? maxi(128, BWD_SAMPLES) : BWD_SAMPLES;  // an H x H dW is rewritten per chunk
    Layer0 l0 = layer0_init(envs, net, chunk_rows, bufs.obs);
    f32 *hs = malloc((i64)chunk_rows * L * H * sizeof(f32)), *out = malloc(chunk_rows * N_OUT * sizeof(f32));
    f32 *dout = malloc(chunk_rows * N_OUT * sizeof(f32));
    f32 *dh = malloc(chunk_rows * H * sizeof(f32)), *dx = malloc(chunk_rows * H * sizeof(f32));
    for (i64 k0 = (i64)group * chunk_rows; k0 < n; k0 += BWD_GROUPS * chunk_rows) {
        i32 m = n - k0 < chunk_rows ? n - k0 : chunk_rows;
        for (i32 s = 0; s < m; s++) layer0_load(&l0, s, envs, k0 + s);
        layer0_forward(&l0, m, hs, L * H);
        mlp_forward(net, m, hs, out);
        for (i32 s = 0; s < m; s++)
            loss_grad(loss, bufs, k0 + s, &out[s * N_OUT], &dout[s * N_OUT]);
        linear_backward(net, L, &hs[(L - 1) * H], L * H, dout, m, group_grad, dh);
        for (i32 l = L - 1; l >= 0; l--) {
            for (i32 s = 0; s < m; s++)
                for (i32 o = 0; o < H; o++) dh[s * H + o] = hs[(s * L + l) * H + o] > 0.f ? dh[s * H + o] : 0.f;
            if (!l) break;
            linear_backward(net, l, &hs[(l - 1) * H], L * H, dh, m, group_grad, dx);
            f32 *tmp = dh; dh = dx; dx = tmp;
        }
        layer0_backward(&l0, dh, m, group_grad, obs0);
    }
    layer0_finish(&l0, group_grad, obs0);
    layer0_free(&l0);
    free(hs); free(out); free(dout); free(dh); free(dx);
}

static inline i64 row_sample(i64 r, i32 m, i32 a0, i32 A) { return (r / m) * A + a0 + r % m; }

static void
mingru_backward_group(Envs envs, Net net, Bufs bufs, Loss loss, i32 group, f32 *group_grad, const f32 *obs0) {
    i32 H = net.n_hidden, L = net.n_layers;
    i32 T = bufs.n_steps, A = bufs.n_agents, LH = L * H;
    i32 chunk_agents = mini((A + BWD_GROUPS - 1) / BWD_GROUPS, RNN_CHUNK);
    i32 block_steps = chunk_agents >= ROW_BLOCK ? 1 : ROW_BLOCK / chunk_agents, max_block = block_steps * chunk_agents;
    i64 max_rows = (i64)T * chunk_agents;
    Layer0 l0 = layer0_init(envs, net, max_block, bufs.obs);
    f32 *enc = malloc(max_rows * H * sizeof(f32)), *gates = malloc(max_rows * 2 * LH * sizeof(f32));
    f32 *hs = malloc(max_rows * LH * sizeof(f32)), *dout = malloc(max_rows * N_OUT * sizeof(f32));
    f32 *out = malloc(max_block * N_OUT * sizeof(f32)), *dgates = malloc(max_block * 2 * H * sizeof(f32));
    f32 *dh = malloc(max_block * H * sizeof(f32)), *dx = malloc(max_block * H * sizeof(f32));
    f32 *carry = malloc(LH * chunk_agents * sizeof(f32));  // [L][chunk_agents][H]
    for (i32 a0 = group * chunk_agents; a0 < A; a0 += BWD_GROUPS * chunk_agents) {
        i32 m = mini(A - a0, chunk_agents);
        i64 rows = (i64)T * m;  // row r: step r / m, agent a0 + r % m
        i32 block_rows = block_steps * m;
        const f32 *h_start = &bufs.rnn_h[(i64)a0 * LH];
        for (i64 r0 = 0; r0 < rows; r0 += block_rows) {
            i32 n_rows = rows - r0 < block_rows ? rows - r0 : block_rows;
            for (i32 j = 0; j < n_rows; j++) layer0_load(&l0, j, envs, row_sample(r0 + j, m, a0, A));
            layer0_forward(&l0, n_rows, &enc[r0 * H], H);
            for (i32 l = 0; l < L; l++) {
                i64 i0 = r0 * LH + l * H;
                f32 *x = l ? &hs[i0 - H] : &enc[r0 * H];
                linear_forward(net, l + 1, x, l ? LH : H, &gates[2 * i0], 2 * LH, n_rows, 0);
                for (i64 r = r0; r < r0 + n_rows; r++) {  // hs is pre-reset: keep zeroes h_prev after a done
                    i64 i = r * LH + l * H, k = row_sample(r, m, a0, A);
                    f32 keep = r >= m ? 1.f - bufs.done[k - A] : 1.f;
                    const f32 *h_prev = r >= m ? &hs[i - m * LH] : &h_start[i];
                    mingru_cell(&gates[2 * i], h_prev, keep, &hs[i], H);
                }
            }
            linear_forward(net, L + 1, &hs[r0 * LH + (L - 1) * H], LH, out, N_OUT, n_rows, 0);
            for (i64 r = r0; r < r0 + n_rows; r++) {
                i64 k = row_sample(r, m, a0, A);
                loss_grad(loss, bufs, k, &out[(r - r0) * N_OUT], &dout[r * N_OUT]);
            }
        }
        memset(carry, 0, LH * chunk_agents * sizeof(f32));
        for (i64 r0 = (rows - 1) / block_rows * block_rows; r0 >= 0; r0 -= block_rows) {
            i32 n_rows = rows - r0 < block_rows ? rows - r0 : block_rows;
            const f32 *h_top = &hs[r0 * LH + (L - 1) * H];
            linear_backward(net, L + 1, h_top, LH, &dout[r0 * N_OUT], n_rows, group_grad, dh);
            for (i32 l = L - 1; l >= 0; l--) {
                for (i64 r = r0 + n_rows - 1; r >= r0; r--) {
                    i64 i = r * LH + l * H, k = row_sample(r, m, a0, A), j = r - r0;
                    f32 keep = r >= m ? 1.f - bufs.done[k - A] : 1.f;
                    const f32 *h_prev = r >= m ? &hs[i - m * LH] : &h_start[i];
                    mingru_cell_backward(&gates[2 * i], h_prev, keep, &dh[j * H], H,
                                         &carry[(l * chunk_agents + r % m) * H], &dgates[j * 2 * H]);
                }
                const f32 *x = l ? &hs[r0 * LH + (l - 1) * H] : &enc[r0 * H];
                linear_backward(net, l + 1, x, l ? LH : H, dgates, n_rows, group_grad, dx);
                f32 *tmp = dh; dh = dx; dx = tmp;  // dh: the cell below's, or the encoder output's
            }
            for (i32 j = 0; j < n_rows; j++) {
                i64 r = r0 + j;
                for (i32 o = 0; o < H; o++) dh[j * H + o] = enc[r * H + o] > 0.f ? dh[j * H + o] : 0.f;
                layer0_load(&l0, j, envs, row_sample(r, m, a0, A));
            }
            layer0_backward(&l0, dh, n_rows, group_grad, obs0);
        }
    }
    layer0_finish(&l0, group_grad, obs0);
    layer0_free(&l0);
    free(enc); free(gates); free(hs); free(dout); free(out); free(dgates); free(dh); free(dx); free(carry);
}

// the norm stats are of obs - obs0, so a feature with a large mean keeps its small variance in f32
void run_backward(Envs envs, Net net, Bufs bufs, f32 entropy_coef, f32 value_coef, f32 *grad) {
    i32 n_obs = net.n_obs;
    Loss loss = make_loss(bufs, entropy_coef, value_coef);
    i64 n_grad = wt_offset(net, n_linears(net)) + (net.norm ? 2 * n_obs : 0);
    f32 *partials = calloc((i64)BWD_GROUPS * n_grad, sizeof(f32)), *obs0 = &grad[n_grad];
    Envs ckpt = envs;  // bufs.env_ram as [n_steps * n_envs] envs: sample k is agent k
    ckpt.n_agents = bufs.n_steps * bufs.n_agents, ckpt.ram = bufs.env_ram, ckpt.ram_stride = N_RAM_OBS_BYTES;
    if (net.norm) agent_obs(ckpt, (EnvObsRam*)ckpt.ram, 0, obs0, n_obs);
    #pragma omp parallel for schedule(dynamic, 1) ALL_CORES
    for (i32 group = 0; group < BWD_GROUPS; group++) {
        f32 *group_grad = &partials[group * n_grad];
        if (NET_RNN && net.is_rnn) mingru_backward_group(ckpt, net, bufs, loss, group, group_grad, obs0);
        else                        mlp_backward_group(ckpt, net, bufs, loss, group, group_grad, obs0);
    }
    #pragma omp parallel for
    for (i64 k = 0; k < n_grad; k++)
        for (i32 group = 0; group < BWD_GROUPS; group++) grad[k] += partials[group * n_grad + k];
    free(partials);
}

// EvalBatchNorm's stats update and the norm's grads, layer 0's rescaled to the raw obs. wb: the norm's weight then
// bias. n_batches counts this one, 0 keeps the stats
void norm_backward(Net net, f32 *grad, i64 n, const f32 *wb, f32 *mean, f32 *var, i32 n_batches) {
    i32 n_obs = net.n_obs, n_out = linear_out(net, 0);
    f32 *sum = &grad[wt_offset(net, n_linears(net))], *sumsq = &sum[n_obs];
    f32 *obs0 = &sumsq[n_obs], *db0 = &grad[n_obs * n_out];
    f32 *d_weight = sum, *d_bias = sumsq;  // the stats' slots get wb's grads
    for (i32 i = 0; i < n_obs && n_batches; i++) {
        f32 diff_mean = sum[i] / n, diff_var = sumsq[i] / n - diff_mean * diff_mean;
        f32 batch_var = fmaxf(diff_var, 0.f) * ((f32)n / (n - 1));
        var[i] += (batch_var - var[i]) / n_batches;
        mean[i] += (obs0[i] + diff_mean - mean[i]) / n_batches;
    }
    for (i32 i = 0; i < n_obs; i++) {
        f32 *dwt = &grad[i * n_out], *wt = &net.wt[i * n_out], dw = 0.f, db = 0.f;
        for (i32 o = 0; o < n_out; o++) { dw += wt[o] * dwt[o]; db += db0[o] * wt[o]; }
        for (i32 o = 0; o < n_out; o++) dwt[o] = dwt[o] * wb[i] + db0[o] * wb[n_obs + i];
        d_weight[i] = dw;
        d_bias[i] = db;
    }
}

static inline void sync_net(Net net, const f32 *wb, const f32 *mean, const f32 *var) {  // web/'s c_net after a step
    for (i32 l = 0; l < n_linears(net); l++) {
        i32 n_in = linear_in(net, l), n_out = linear_out(net, l);
        f32 *wt = &net.wt[wt_offset(net, l)], *w = &net.w[w_offset(net, l)];
        for (i32 o = 0; o < n_out; o++)
            for (i32 i = 0; i < n_in; i++) w[o * n_in + i] = wt[i * n_out + o];
    }
    if (!net.norm) return;
    i32 n_obs = net.n_obs;
    for (i32 i = 0; i < n_obs; i++) {
        f32 inv_std = 1.f / sqrtf(var[i] + 1e-5f);  // BatchNorm1d's eps
        net.norm[i] = wb[i] * inv_std;
        net.norm[n_obs + i] = wb[n_obs + i];
        net.norm[2 * n_obs + i] = inv_std;
        net.norm[3 * n_obs + i] = mean[i];
    }
}
