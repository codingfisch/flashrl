// flash/cuda/optim.cuh's optimizers in f32 on net.h's wt, for frl.flash.cpu and web/.
// - run_adam_step: Adam on all params, or with only_1d on the biases and the norm, which a matrix optimizer leaves.
// - run_mat_step: flash/cuda's run_muon_step or run_anvil2_step, muon_update or anvil2_update per weight matrix.
//   A MinGRU cell's stacked linear_z and linear_h are two matrices, as torch's.
// - Both normalize a matrix's update and orthogonalize it by Newton-Schulz iterations, each a map
//   X -> (a I + b S + c S^2) X with S = X X^T, on X [r][c] (r, c: the smaller and bigger side, so X is w.T if tall).
//   scratch: 2 r (r + c) floats for X, X_next, S and T. The iterations thread (OpenMP) from NS_OMP_MIN
//   multiply-adds per product, below it forks cost more.
// - muon_update: Muon, Nesterov momentum and torch.optim.Muon's quintic map MUON_STEPS times, scaled by
//   lr * sqrt(c) (torch.optim.Muon's adjust_lr_fn='match_rms_adamw' at frl.MuonAdam's 5x lr).
// - anvil2_update: frl.optim.anvil2_update, twin momentum rails, ANVIL2_STEPS tuned maps, then an equalizer that
//   evens out the update's per-lane power along the longer side, with a sign-masked weight decay. Newton-Schulz works
//   on either orientation, as a matrix's update is its transpose's transposed, but ANVIL2's lanes break that for square
//   matrices (torch's w ties on its rows), so anvil2_update takes w.T, as net.h stores it.
// - muon_update and anvil2_update are extern for test_cpu.py's ctypes checks.

#ifndef NS_OMP_MIN
#define NS_OMP_MIN (1 << 18)
#endif
#define MUON_STEPS 5
#define ANVIL2_STEPS 6

static const f32 MUON_MAP[3] = {3.4445f, -4.7750f, 2.0315f};
static const f32 ANVIL2_MAPS[ANVIL2_STEPS][3] = {{3.923798038567f, -6.095026865488f, 3.905234618423f},
                                                {3.278126713798f, -3.328923386476f, 0.989127286973f},
                                                {3.505298394150f, -5.137358782410f, 1.968325560615f},
                                                {2.815058591845f, -3.685181239622f, 1.417196497642f},
                                                {2.245503932403f, -2.443826979899f, 0.963091710461f},
                                                {2.256537145403f, -2.166840097229f, 0.929501253245f}};
// frl.optim.anvil2_rails' defaults: the momentum warms up from BETA_MIN to BETA_MAX, the fast rail engages at ENGAGE
#define ANVIL2_WARMUP      240
#define ANVIL2_ENGAGE      514
#define ANVIL2_BETA_MIN    .85f
#define ANVIL2_BETA_MAX    .93f
#define ANVIL2_FAST_BETA   .85f
#define ANVIL2_FAST_WEIGHT .4385f

static inline i64 x_idx(i64 i, i32 cols, i32 c, i32 tall) {  // w's element i in X [r][c], w.T if tall. Its lane: % c
    return tall ? i % cols * c + i / cols : i;
}

static void newton_schulz_step(f32 **X, f32 **X_next, f32 *S, i32 r, i32 c, const f32 map[3]) {
    const f32 *x = *X;
    f32 *T = &S[r * r], ma = map[0], mb = map[1], mc = map[2];  // locals: map might alias T
    i32 use_omp = (i64)r * r * c >= NS_OMP_MIN;
    #pragma omp parallel for schedule(dynamic, 8) if(use_omp)
    for (i32 i = 0; i < r; i++)
        for (i32 j = 0; j <= i; j++) {
            f32 s = 0.f;
            for (i32 k = 0; k < c; k++) s += x[i * c + k] * x[j * c + k];
            S[i * r + j] = S[j * r + i] = s;
        }
    #pragma omp parallel for schedule(dynamic, 8) if(use_omp)
    for (i32 i = 0; i < r; i++)  // S and T are symmetric: S row j is its column j
        for (i32 j = 0; j <= i; j++) {
            f32 ss = 0.f;
            for (i32 k = 0; k < r; k++) ss += S[i * r + k] * S[j * r + k];
            T[i * r + j] = T[j * r + i] = ma * (i == j) + mb * S[i * r + j] + mc * ss;
        }
    #pragma omp parallel for if(use_omp)
    for (i32 i = 0; i < r; i++) {
        f32 *out = &(*X_next)[i * c];
        for (i32 j = 0; j < c; j++) out[j] = 0.f;
        for (i32 k = 0; k < r; k++) {
            f32 t = T[i * r + k];
            const f32 *xk = &x[k * c];
            for (i32 j = 0; j < c; j++) out[j] += t * xk[j];
        }
    }
    f32 *tmp = *X; *X = *X_next; *X_next = tmp;
}

void muon_update(f32 *w, const f32 *g, f32 *m, i32 rows, i32 cols, f32 lr,
                 f32 momentum, f32 weight_decay, f32 eps, f32 *scratch) {
    i32 r = mini(rows, cols), c = maxi(rows, cols), tall = rows > cols;
    f32 *X = scratch, *X_next = &X[(i64)r * c], *S = &X_next[(i64)r * c];
    // X [r][c]: the Nesterov update, transposed if tall, normalized
    f32 sum_sq = 0.f;
    for (i64 i = 0; i < (i64)rows * cols; i++) {
        m[i] = m[i] * momentum + g[i];
        f32 u = g[i] + m[i] * momentum;
        X[x_idx(i, cols, c, tall)] = u;
        sum_sq += u * u;
    }
    f32 inv_norm = 1.f / fmaxf(sqrtf(sum_sq), eps);
    for (i64 i = 0; i < (i64)r * c; i++) X[i] *= inv_norm;
    for (i32 step = 0; step < MUON_STEPS; step++) newton_schulz_step(&X, &X_next, S, r, c, MUON_MAP);
    f32 decay = 1.f - lr * weight_decay, scale = lr * sqrtf((f32)c);
    for (i64 i = 0; i < (i64)rows * cols; i++)
        w[i] = w[i] * decay - scale * X[x_idx(i, cols, c, tall)];
}

void anvil2_update(f32 *w, const f32 *g, f32 *vel, f32 *lane, i32 rows, i32 cols, i32 t,
                   f32 lr, f32 beta2, f32 slow_beta, f32 weight_decay, f32 *scratch) {
    f32 momentum = ANVIL2_BETA_MIN + fminf(1.f, (f32)t / ANVIL2_WARMUP) * (ANVIL2_BETA_MAX - ANVIL2_BETA_MIN);
    f32 fast_beta = t >= ANVIL2_ENGAGE ? ANVIL2_FAST_BETA : momentum;
    f32 fast_weight = t >= ANVIL2_ENGAGE ? ANVIL2_FAST_WEIGHT : 1.f;
    i32 r = mini(rows, cols), c = maxi(rows, cols), tall = rows > cols;
    f32 *X = scratch, *X_next = &X[(i64)r * c], *S = &X_next[(i64)r * c];
    f32 *fast = vel, *slow = &vel[(i64)rows * cols];
    // X [r][c]: the rails' blend, transposed if tall, normalized
    f32 sum_sq = 0.f;
    for (i64 i = 0; i < (i64)rows * cols; i++) {
        fast[i] += (1.f - fast_beta) * (g[i] - fast[i]);
        slow[i] += (1.f - slow_beta) * (g[i] - slow[i]);
        f32 u = g[i] + momentum * (fast_weight * fast[i] + (1.f - fast_weight) * slow[i] - g[i]);
        X[x_idx(i, cols, c, tall)] = u;
        sum_sq += u * u;
    }
    f32 inv_norm = 1.f / (sqrtf(sum_sq) * 1.05f + 1e-6f);
    for (i64 i = 0; i < (i64)r * c; i++) X[i] *= inv_norm;
    for (i32 step = 0; step < ANVIL2_STEPS; step++) newton_schulz_step(&X, &X_next, S, r, c, ANVIL2_MAPS[step]);
    f32 *gain = X_next;  // c floats, each lane's power and then its gain
    for (i32 l = 0; l < c; l++) gain[l] = 0.f;
    for (i64 i = 0; i < (i64)r * c; i++) gain[i % c] += X[i] * X[i];
    f32 pre = 0.f, post = 0.f;  // the update's norm before and after the gains
    for (i32 l = 0; l < c; l++) {
        f32 power = gain[l] / r;
        lane[l] += (1.f - beta2) * (power - lane[l]);
        gain[l] = 1.f / sqrtf(fmaxf(lane[l], 1e-10f));
        pre += power * r, post += power * r * gain[l] * gain[l];
    }
    f32 scale = lr * sqrtf((f32)c) * sqrtf(pre) / fmaxf(sqrtf(post), 1e-10f), lr_decay = lr * weight_decay;
    for (i64 i = 0; i < (i64)rows * cols; i++) {
        i64 k = x_idx(i, cols, c, tall);
        w[i] -= (slow[i] * w[i] >= 0.f ? w[i] * lr_decay : 0.f) + scale * X[k] * gain[k % c];
    }
}

// grad, adam_m and adam_v as run_backward's grad: wt, then the norm's weight and bias
typedef struct {
    f32 *grad, *adam_m, *adam_v;
    f32 *mat_state;  // the matrix at wt offset k: Muon's momentum at k, ANVIL2's rails at 2 k and lanes at 2 n_wt + k
    f32 *scratch;    // a stacked matrix's w and g copies, then Newton-Schulz's
    f32 b1_pow, b2_pow;
    i32 anvil2_t;
} Optim;

static void adam_take(f32 *p, Optim *o, i64 k, i64 n, f32 lr, f32 b1, f32 b2, f32 eps) {  // zeroes the grads it takes
    f32 *g = &o->grad[k], *m = &o->adam_m[k], *v = &o->adam_v[k], m_corr = 1.f - o->b1_pow, v_corr = 1.f - o->b2_pow;
    for (i64 i = 0; i < n; i++) {
        m[i] = b1 * m[i] + (1.f - b1) * g[i];
        v[i] = b2 * v[i] + (1.f - b2) * g[i] * g[i];
        p[i] -= lr * (m[i] / m_corr) / (sqrtf(v[i] / v_corr) + eps);
        g[i] = 0.f;
    }
}

void run_adam_step(Net net, Optim *o, f32 *norm_wb, f32 lr, f32 b1, f32 b2, f32 eps, i32 only_1d) {
    o->b1_pow *= b1;
    o->b2_pow *= b2;
    for (i32 l = 0; l < n_linears(net); l++) {
        i64 w = wt_offset(net, l), n_w = (i64)linear_in(net, l) * linear_out(net, l);
        if (!only_1d) adam_take(&net.wt[w], o, w, n_w, lr, b1, b2, eps);
        adam_take(&net.wt[w + n_w], o, w + n_w, linear_out(net, l), lr, b1, b2, eps);
    }
    if (norm_wb) adam_take(norm_wb, o, wt_offset(net, n_linears(net)), 2 * net.n_obs, lr, b1, b2, eps);
}

void run_mat_step(Net net, Optim *o, i32 anvil2, f32 lr, f32 momentum,
                  f32 beta2, f32 slow_beta, f32 weight_decay, f32 eps) {
    i64 n_wt = wt_offset(net, n_linears(net));
    for (i32 l = 0; l < n_linears(net); l++) {
        i32 n_in = linear_in(net, l), n_out = linear_out(net, l), n = n_mats(net, l), cols = n_out / n;
        i64 base = wt_offset(net, l), size = (i64)n_in * cols;
        for (i32 s = 0; s < n; s++) {
            f32 *w = &net.wt[base], *g = &o->grad[base], *ns = o->scratch;
            if (n > 1) {  // a stacked matrix's columns, copied out
                w = o->scratch, g = &w[size], ns = &g[size];
                for (i64 i = 0; i < size; i++) {
                    i64 src = base + i / cols * n_out + s * cols + i % cols;
                    w[i] = net.wt[src], g[i] = o->grad[src];
                }
            }
            i64 k = base + s * size;
            if (anvil2) anvil2_update(w, g, &o->mat_state[2 * k], &o->mat_state[2 * n_wt + k], n_in, cols,
                                      o->anvil2_t, lr, beta2, slow_beta, weight_decay, ns);
            else        muon_update(w, g, &o->mat_state[k], n_in, cols, lr, momentum, weight_decay, eps, ns);
            for (i64 i = 0; i < size; i++) {
                i64 dst = base + i / cols * n_out + s * cols + i % cols;  // base + i unless stacked
                if (n > 1) net.wt[dst] = w[i];
                o->grad[dst] = 0.f;
            }
        }
    }
    o->anvil2_t += anvil2;
}
