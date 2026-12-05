// Browser runtime around one env: the policy net (flash/cpu/net.h), its trainer and the play session. A port defines
// ENV_H_FILE, includes common.h, defines cfg, includes this, then writes game_render, info and (if it has a Config
// panel) game_env_set. STEP_HZ, play's steps per second, comes from the Makefile: the env class's FPS, as play.py's.
//
// Training runs in its own wasm instance in env.js's worker: train_start, then train_step per epoch. The page copies
// net_params out of it after each epoch, so they are all that play needs.
//
// Play runs N_PLAY_ENVS envs at once on the same net, each on its own rng stream. `shown` is the one on the canvas,
// which the port draws; the human plays its agent 0 unless the autopilot (use_model) is on. Every other agent, and
// every hidden env, plays greedy model actions.
#define NET_RNN 0
#include "net.h"
#include "optim.h"

#ifndef N_HIDDEN
#define N_HIDDEN 32
#endif
#ifndef N_LAYERS
#define N_LAYERS 1
#endif
#ifndef USE_NORM
#define USE_NORM 1
#endif
#ifndef TURN_BASED
#define TURN_BASED 0  // 1: the human steps on key presses, only the autopilot ticks at STEP_HZ
#endif
#ifndef WEB_METRIC
#define WEB_METRIC 0  // the plotted metric, an index into the env's ENV_METRICS
#endif
#ifndef TRAIN_FRAMESKIP
#define TRAIN_FRAMESKIP 1  // play's model acts every TRAIN_FRAMESKIP frames, counted from its episode's start
#endif
#ifndef TRAIN_CFG_SETUP
#define TRAIN_CFG_SETUP() do {} while (0)  // edits cfg for training only
#endif
#if USE_PATCHES
#ifndef EMBED_DIFF_DIM
#define EMBED_DIFF_DIM 0  // the last EMBED_DIFF_DIM embed dims embed current - previous frame (models.py's)
#endif
#endif
#if USE_PATCHES && N_FRAMES > 1 && EMBED_DIM == EMBED_DIFF_DIM
#define VIEW_DIFF 1  // the agent only sees current - previous frame, so the view shows that
#else
#define VIEW_DIFF 0
#endif
// the view: agent 0's obs before patch embedding, as an image, or a vector if VIEW_H is 1
#ifndef VIEW_C
#if VIEW_DIFF
#define VIEW_C FRAME_C
#define VIEW_H IMG_H
#define VIEW_W IMG_W
#elif USE_PIXELS && defined(IMG_C)
#define VIEW_C IMG_C
#define VIEW_H IMG_H
#define VIEW_W IMG_W
#else
#define VIEW_C 1
#define VIEW_H 1
#define VIEW_W N_RAW_OBS
#endif
#endif
#ifndef VIEW_DECIMALS
#define VIEW_DECIMALS -1  // -1: per cell, 0 until it first shows a fraction, then 2
#endif
#define MAX_AGENTS 4096
#define MAX_STEPS 1024
#define N_PLAY_ENVS 4  // as env.js's

#define N_WT ((N_OBS + 1) * N_HIDDEN + (N_LAYERS - 1) * (N_HIDDEN + 1) * N_HIDDEN + (N_HIDDEN + 1) * N_OUT)
#define N_W  (N_OBS * N_HIDDEN + (N_LAYERS - 1) * N_HIDDEN * N_HIDDEN + N_HIDDEN * N_OUT)

static inline f32 randf(u32 *state) {
    *state = *state * 1103515245 + 12345;
    return *state / 65536 % 32768 / 32768.f;
}

static inline void randf_n(u32 *state, f32 *out, i32 n) {
    for (i32 i = 0; i < n; i++) out[i] = randf(state);
}

// ---- policy net ----

static u32 rng_state = 1;  // init_weights' and training's
static f32 net_params[N_WT + 4 * N_OBS];  // the linear layers' wt, then the norm's
static f32 *const net_wt = net_params;
static f32 net_w[N_W];
static f32 norm_wb[2 * N_OBS], norm_mean[N_OBS], norm_var[N_OBS];  // EvalBatchNorm's weight, bias and stats
static i32 norm_n;
static f32 popart_mean, popart_var = 1.f;  // models.py's PopArtLinear: the value output is (V - mean) / sigma
#if USE_PATCHES
static f32 w_embed[N_FRAMES * PATCH_SIZE * PATCH_SIZE * EMBED_DIM];
#else
static f32 *const w_embed = 0;
#endif
#ifdef ENV_HAS_SPARSE_PIXEL_OBS
static f32 obs_background[(1 + N_OVERLAY_ROWS) * N_OBS];  // common.h's rows table
#else
static f32 *const obs_background = 0;
#endif

static Net policy_net(void) {
    return (Net){N_OBS, N_HIDDEN, 0, N_LAYERS, net_wt, net_w, USE_NORM ? &net_params[N_WT] : 0};
}

#ifdef WEB_SEEDED  // make seeded's builds, for test/web/train.mjs: it sets web_seed
u32 web_seed;
#define SEED web_seed
#else
#define SEED 42  // the page's run
#endif

#ifdef PRETRAINED  // the Makefile's xxd -i of <env>_pretrained.bin, laid out as examples/expert_flash.py writes it
static const u8 pretrained[] __attribute__((aligned(4))) = {
#include PRETRAINED
};
#endif

static void init_weights(void) {
    rng_state = SEED;
    Net net = policy_net();
#ifdef PRETRAINED
    const u8 *p = pretrained;
    for (i32 l = 0; l < n_linears(net); l++) {
        i32 n_in = linear_in(net, l), n_out = linear_out(net, l), g = mini(n_in, 32), n_g = n_in / g;
        const i8 *w = (const i8 *)p;
        const f32 *scale = (const f32 *)(p + n_out * n_in), *b = &scale[n_out * n_g];
        f32 *wt = &net_wt[wt_offset(net, l)];
        for (i32 o = 0; o < n_out; o++)
            for (i32 i = 0; i < n_in; i++) wt[i * n_out + o] = w[o * n_in + i] * scale[o * n_g + i / g];
        memcpy(&wt[n_in * n_out], b, n_out * sizeof(f32));
        p = (const u8 *)&b[n_out];
    }
    const f32 *f = (const f32 *)p;
    memcpy(norm_wb, f, 2 * N_OBS * sizeof(f32));
    memcpy(norm_mean, &f[2 * N_OBS], N_OBS * sizeof(f32));
    memcpy(norm_var, &f[3 * N_OBS], N_OBS * sizeof(f32));
    norm_n = f[4 * N_OBS];  // training's norm updates go on from the pretraining's count
    popart_mean = f[4 * N_OBS + 1];
    popart_var = f[4 * N_OBS + 2];
#else
    for (i32 l = 0; l < n_linears(net); l++) {
        i32 n_in = linear_in(net, l), n_out = linear_out(net, l);
        f32 *wt = &net_wt[wt_offset(net, l)];
        for (i32 o = 0; o < n_out; o++)  // drawn in torch's [n_out][n_in] order
            for (i32 i = 0; i < n_in; i++) wt[i * n_out + o] = (randf(&rng_state) - .5f) * .2f;
        for (i32 o = 0; o < n_out; o++) wt[n_in * n_out + o] = 0.f;
    }
    for (i32 i = 0; i < N_OBS; i++) {
        norm_wb[i] = 1.f;
        norm_wb[N_OBS + i] = 0.f;
        norm_mean[i] = 0.f;
        norm_var[i] = 1.f;
    }
    norm_n = 0;
#endif
    sync_net(net, norm_wb, norm_mean, norm_var);
}

static void init_patch_embed(void) {  // models.PatchEmbed: fixed DCT weights
#if USE_PATCHES
    enum { P2 = PATCH_SIZE * PATCH_SIZE, KEEP = EMBED_DIM - EMBED_DIFF_DIM,
           N_DCT = KEEP > EMBED_DIFF_DIM ? KEEP : EMBED_DIFF_DIM };
    f32 d[PATCH_SIZE][PATCH_SIZE];  // [u][x]
    for (i32 u = 0; u < PATCH_SIZE; u++)
        for (i32 x = 0; x < PATCH_SIZE; x++)
            d[u][x] = cosf(3.14159265f * u * (2 * x + 1) / (2 * PATCH_SIZE)) * sqrtf((u ? 2.f : 1.f) / PATCH_SIZE);
    static f32 dct[N_DCT][P2];  // models.PatchEmbed.dct_basis: the N_DCT lowest-frequency 2D cosines
    i32 k = 0;
    for (i32 sum = 0; k < N_DCT; sum++) {
        for (i32 u = 0; u <= sum && k < N_DCT; u++) {
            i32 v = sum - u;
            if (u >= PATCH_SIZE || v >= PATCH_SIZE) continue;
            for (i32 x = 0; x < PATCH_SIZE; x++)
                for (i32 y = 0; y < PATCH_SIZE; y++) dct[k][x * PATCH_SIZE + y] = d[u][x] * d[v][y];
            k++;
        }
    }
    // the current frame's KEEP coefficients, then EMBED_DIFF_DIM of current - previous frame
    for (i32 f = 0; f < N_FRAMES; f++) {
        for (i32 pix = 0; pix < P2; pix++) {
            for (i32 e = 0; e < EMBED_DIM; e++) {
                f32 w;
                if (e < KEEP) w = f == 0 ? dct[e][pix] : 0.f;
                else w = (f == 0 ? 1.f : -1.f) * dct[e - KEEP][pix];
                w_embed[(f * P2 + pix) * EMBED_DIM + e] = w;
            }
        }
    }
#endif
#ifdef ENV_HAS_SPARSE_PIXEL_OBS
#if USE_PATCHES
    static f32 raw[(1 + N_OVERLAY_ROWS) * N_RAW_OBS];
    run_get_obs_rows(&cfg, raw);
    memset(obs_background, 0, sizeof(obs_background));
    for (i32 row = 0; row <= N_OVERLAY_ROWS; row++) {
        for (i32 pix = 0; pix < N_RAW_OBS; pix++) {
            i32 patch, patch_pix;
            if (!pixel_to_patch(pix, &patch, &patch_pix)) continue;
            for (i32 e = 0; e < EMBED_DIM; e++)
                obs_background[row * N_OBS + patch * EMBED_DIM + e] +=
                    raw[row * N_RAW_OBS + pix] * w_embed[patch_pix * EMBED_DIM + e];
        }
    }
#else
    run_get_obs_rows(&cfg, obs_background);
#endif
#endif
}

static u8 model_act(const f32 *obs) {  // greedy, first discrete head only
    Net net = policy_net();
    f32 z[N_OBS], hs[N_LAYERS * N_HIDDEN], out[N_OUT];
    norm_obs(net, obs, z);
    linear_forward(net, 0, z, N_OBS, hs, N_LAYERS * N_HIDDEN, 1, 1);
    mlp_forward(net, 1, hs, out);
    u8 best = 0;
    for (i32 i = 1; i < N_ACT_OUT; i++)
        if (out[i] > out[best]) best = i;
    return best;
}

f32 *net_params_ptr(void) { return net_params; }
i32 net_n_params(void) { return sizeof(net_params) / sizeof(f32); }

// ---- training ----

#define ADAM_B1 .9f
#define ADAM_B2 .999f
#define ADAM_EPS 1e-8f
#define MUON_MOMENTUM .9f  // frl.MuonAdam's
#define ANVIL2_BETA2 .9f   // frl.Anvil2Adam's
#define ANVIL2_SLOW_BETA .98f

typedef struct {
    i32 n_epochs, optim;
    f32 lr, lr_cooldown, gamma, lambda, entropy_coef, value_coef, sched_end;
} TrainHp;

static TrainHp hp;
static i32 epoch;
static f32 mean_return, mean_metric;
static Envs envs;
static Bufs bufs;
static f32 *running_return;
static f32 *last_metric;  // per agent, NaN until its first value
static f32 net_grad[N_WT + 3 * N_OBS];  // then the norm's obs stats, which norm_backward turns into norm_wb's grads
static f32 adam_m[N_WT + 2 * N_OBS], adam_v[N_WT + 2 * N_OBS];
static f32 mat_state[3 * N_WT];
static f32 newton_schulz_scratch[2 * (N_W + N_HIDDEN * N_HIDDEN)];  // fits any linear layer
static Optim opt = {net_grad, adam_m, adam_v, mat_state, newton_schulz_scratch, 1.f, 1.f};

// The mean over agents of each agent's mean metric this epoch. An agent with no value this epoch (no episode ended)
// counts with its last epoch's, so every epoch has a value.
static f32 epoch_metric(void) {
    i32 n_agents = bufs.n_agents, n = n_agents * bufs.n_steps;
    const f32 *metric = &bufs.metrics[(METRIC_ENV_COL + WEB_METRIC) * n];
    f32 sum = 0.f;
    i32 n_valid = 0;
    for (i32 a = 0; a < n_agents; a++) {
        f32 agent_sum = 0.f;
        i32 agent_n = 0;
        for (i32 i = a; i < n; i += n_agents) {
            if (isnan(metric[i])) continue;
            agent_sum += metric[i];
            agent_n++;
        }
        if (agent_n) last_metric[a] = agent_sum / agent_n;
        if (isnan(last_metric[a])) continue;
        sum += last_metric[a];
        n_valid++;
    }
    return n_valid ? sum / n_valid : NAN;
}

static f32 popart_sigma(void) { return sqrtf(fmaxf(popart_var, 1.f)); }

// PopArt's decoder.update(value + adv): new stats, then the value output row is rescaled so V stays the same
static void popart_update(void) {
    i32 n = bufs.n_agents * bufs.n_steps;
    f64 s = 0., s2 = 0.;
    for (i32 i = 0; i < n; i++) {
        f64 t = bufs.value[i] + bufs.adv[i];
        s += t;
        s2 += t * t;
    }
    f32 mean = s / n, var = (s2 - s * s / n) / maxi(n - 1, 1);
    f32 sigma0 = popart_sigma(), mean0 = popart_mean;
    popart_var += .1f * (var - popart_var);
    popart_mean += .1f * (mean - popart_mean);
    f32 sigma = popart_sigma();
    Net net = policy_net();
    i32 l = n_linears(net) - 1, n_in = linear_in(net, l);
    f32 *wt = &net_wt[wt_offset(net, l)];
    for (i32 i = 0; i < n_in; i++) wt[i * N_OUT + N_ACT_OUT] *= sigma0 / sigma;
    f32 *bias = &wt[n_in * N_OUT + N_ACT_OUT];
    *bias = (*bias * sigma0 + mean0 - popart_mean) / sigma;
    bufs.value_scale = sigma;
    bufs.value_shift = popart_mean;
}

// optim: the weight matrices' optimizer, 0 Adam, 1 Muon, 2 ANVIL2. lr decays linearly to 0 over the last lr_cooldown
// of training. lr and entropy_coef also scale linearly from 1 to sched_end over training (frl.schedule's end).
// The parameter order is HYPERPARAMS' in env.js and hp's in test/train.mjs.
void
train_start(i32 n_epochs, i32 n_agents, i32 optim, f32 lr, i32 n_steps, f32 lr_cooldown,
            f32 gamma, f32 lambda, f32 entropy_coef, f32 value_coef, f32 sched_end) {
    n_agents = clampi(n_agents, N_AGENTS_PER_ENV, MAX_AGENTS) / N_AGENTS_PER_ENV * N_AGENTS_PER_ENV;
    n_steps = clampi(n_steps, 1, MAX_STEPS);
    hp = (TrainHp){maxi(n_epochs, 1), optim, lr, fmaxf(lr_cooldown, 0.f), gamma, lambda, entropy_coef, value_coef,
                   sched_end};
    i64 n = (i64)n_agents * n_steps, n_envs = n_agents / N_AGENTS_PER_ENV;
    envs = (Envs){n_agents, sizeof(EnvRam), &cfg, heap_keep(n_envs * sizeof(EnvRam)), w_embed, obs_background};
    bufs = (Bufs){
        .env_ram  = heap_keep(n_envs * n_steps * N_RAM_OBS_BYTES),
        .obs      = heap_keep(n * N_OBS * sizeof(f32)),
        .act      = heap_keep(n * N_ACT * sizeof(f32)),
        .act_rand = heap_keep(n * N_ACT * sizeof(f32)),
        .env_rand = heap_keep(n_envs * n_steps * N_RANDS * sizeof(f32)),
        .value    = heap_keep(n * sizeof(f32)),
        .adv      = heap_keep(n * sizeof(f32)),
        .reward   = heap_keep(n * sizeof(f32)),
        .done     = heap_keep(n),
        .metrics  = heap_keep((METRIC_ENV_COL + N_METRICS) * n * sizeof(f32)),
        .n_steps  = n_steps,
        .n_agents = n_agents,
    };
    running_return = heap_keep(n_agents * sizeof(f32));
    last_metric = heap_keep(n_agents * sizeof(f32));
    init_weights();
    bufs.value_scale = popart_sigma();  // PRETRAINED's PopArt stats
    bufs.value_shift = popart_mean;
    TRAIN_CFG_SETUP();
    for (i32 e = 0; e < n_envs; e++) {
        f32 rand[N_RANDS];
        randf_n(&rng_state, rand, N_RANDS);
        env_reset(&cfg, &((EnvRam *)envs.ram)[e], rand);
    }
    for (i32 a = 0; a < n_agents; a++) {
        running_return[a] = 0.f;
        last_metric[a] = NAN;
    }
}

i32 train_step(void) {  // 0 after the last epoch
    i32 n_agents = bufs.n_agents, n = n_agents * bufs.n_steps;
    randf_n(&rng_state, bufs.act_rand, n * N_ACT);
    randf_n(&rng_state, bufs.env_rand, bufs.n_steps * (n_agents / N_AGENTS_PER_ENV) * N_RANDS);
    Net net = policy_net();
    run_rollout(envs, net, bufs, hp.gamma, hp.lambda);  // also GAE into bufs.adv

    f32 sum_ended = 0.f, sum_running = 0.f;
    i32 n_ended = 0;
    for (i32 i = 0; i < n; i++) {
        f32 ret = track_return(bufs.reward[i], bufs.done[i], &running_return[i % n_agents]);
        if (!bufs.done[i]) continue;
        sum_ended += ret;
        n_ended++;
    }
    for (i32 a = 0; a < n_agents; a++) sum_running += running_return[a];
    mean_return = n_ended ? sum_ended / n_ended : sum_running / n_agents;  // the unfinished episodes' until one ends
    mean_metric = epoch_metric();

    f32 sched = 1.f + (hp.sched_end - 1.f) * epoch / hp.n_epochs;
    run_backward(envs, net, bufs, sched * hp.entropy_coef, hp.value_coef, net_grad);
    if (USE_NORM) norm_backward(net, net_grad, n, norm_wb, norm_mean, norm_var, ++norm_n);
    popart_update();
    f32 lr = sched * hp.lr * fminf(1.f, (hp.n_epochs - epoch) / (hp.lr_cooldown * hp.n_epochs));
    if (hp.optim != 0)
        run_mat_step(net, &opt, hp.optim == 2, lr, MUON_MOMENTUM, ANVIL2_BETA2, ANVIL2_SLOW_BETA, 0.f, 1e-7f);
    run_adam_step(net, &opt, USE_NORM ? norm_wb : 0, lr, ADAM_B1, ADAM_B2, ADAM_EPS, hp.optim != 0);
    sync_net(net, norm_wb, norm_mean, norm_var);
    epoch++;
    return epoch < hp.n_epochs;
}

i32 train_epoch(void) { return epoch; }
i32 train_n_epochs(void) { return hp.n_epochs; }
i32 train_batch_size(void) { return bufs.n_agents * bufs.n_steps; }  // env steps per epoch
f32 train_mean_return(void) { return mean_return; }
f32 train_metric(void) { return mean_metric; }

// ---- play ----

extern void platform_clear(u32 color);
extern void platform_fill_rect(i32 x, i32 y, i32 w, i32 h, u32 color);
extern void platform_draw_line(i32 x1, i32 y1, i32 x2, i32 y2, i32 w, u32 color);
extern void platform_draw_emoji(i32 x, i32 y, i32 w, i32 h, const char *s);
extern void platform_draw_number(i32 x, i32 y, i32 w, i32 h, u32 color, i32 n);
extern void platform_set_alpha(f32 a);

static inline u32 pack_rgb(const f32 *c) { return ((u32)c[0] << 16) | ((u32)c[1] << 8) | (u32)c[2]; }

typedef struct {
    EnvRam ram;
    EnvRam prev_ram;  // before the last step, to draw in between steps
    u32 rng_state;
    f32 act[N_AGENTS_PER_ENV * N_ACT], reward[N_AGENTS_PER_ENV];
    i8 done[N_AGENTS_PER_ENV];
    i32 n_steps, ep_frame;
    f32 total_reward;
} PlayEnv;

static PlayEnv play_envs[N_PLAY_ENVS];
static PlayEnv *shown = &play_envs[0];
static i32 use_model;
static i32 canvas_w, canvas_h;
static f32 step_acc;  // seconds since the last step

static void info(void);  // the port's

typedef struct { const char *name; f32 value; i32 decimals; } InfoRow;  // env.js reads and formats them
static InfoRow info_rows[16];
static i32 info_n;

static void info_float(const char *name, f32 value, i32 decimals) {
    info_rows[info_n++] = (InfoRow){name, value, decimals};
}

static void info_int(const char *name, i32 value) { info_float(name, value, 0); }

static void reset_env(void) {  // all play envs, after a config change
    for (i32 k = 0; k < N_PLAY_ENVS; k++) {
        PlayEnv *e = &play_envs[k];
        f32 rands[N_RANDS];
        randf_n(&e->rng_state, rands, N_RANDS);
        env_reset(&cfg, &e->ram, rands);
        e->prev_ram = e->ram;
        e->ep_frame = 0;
    }
}

static void play_step(PlayEnv *e) {
    f32 rands[N_RANDS];
    f32 metrics[N_AGENTS_PER_ENV * N_METRICS + 1];  // ignored, + 1 as N_METRICS may be 0
    e->prev_ram = e->ram;
    randf_n(&e->rng_state, rands, N_RANDS);
    env_step(&cfg, &e->ram, e->act, rands, e->reward, e->done, metrics);
    if (e->done[0]) e->prev_ram = e->ram;  // a reset jumps instead of sliding
    e->ep_frame = e->done[0] ? 0 : e->ep_frame + 1;
    e->n_steps++;
    e->total_reward += e->reward[0];
}

static void model_acts(PlayEnv *e, i32 first_agent) {
    if (first_agent >= N_AGENTS_PER_ENV) return;
    f32 obs[N_AGENTS_PER_ENV * N_OBS];
    Envs one = {N_AGENTS_PER_ENV, sizeof(EnvRam), &cfg, (u8 *)&e->ram, w_embed, obs_background};
    run_get_obs(one, obs);
    for (i32 a = first_agent; a < N_AGENTS_PER_ENV; a++) e->act[a * N_ACT] = model_act(&obs[a * N_OBS]);
}

#ifdef FRAME_W
static void fill_frame(f32 row, f32 col, f32 h, f32 w, u32 color) {  // edges round down, so neighbors tile seamlessly
    f32 sx = (f32)canvas_w / FRAME_W, sy = (f32)canvas_h / FRAME_H;
    i32 x0 = col * sx, y0 = row * sy;
    platform_fill_rect(x0, y0, (i32)((col + w) * sx) - x0, (i32)((row + h) * sy) - y0, color);
}
#endif

void game_init(i32 w, i32 h) {
    canvas_w = w;
    canvas_h = h;
    init_patch_embed();
    init_weights();
    for (i32 k = 0; k < N_PLAY_ENVS; k++) play_envs[k].rng_state = 0x9E3779B9u * (k + 1);
    reset_env();
}

void game_resize(i32 w, i32 h) {
    canvas_w = w;
    canvas_h = h;
}

void game_set_model(i32 on) {
    if (on == use_model) return;
    use_model = on;
    step_acc = 0.f;
}

void game_update(f32 dt) {
    step_acc += dt;
    while (step_acc >= 1.f / STEP_HZ) {
        step_acc -= 1.f / STEP_HZ;
        for (i32 k = 0; k < N_PLAY_ENVS; k++) {
            PlayEnv *e = &play_envs[k];
            i32 human = e == shown && !use_model;
            if (human && TURN_BASED) continue;  // the human's presses step it, in game_act
            if (e->ep_frame % TRAIN_FRAMESKIP == 0) model_acts(e, human ? 1 : 0);  // off-phase acts halve Breakout's score
            play_step(e);
        }
    }
}

void game_act(i32 a, i32 press) {  // the human's action: held, or a move on a turn-based press
    if (!TURN_BASED) {
        shown->act[0] = a;
    } else if (press && !use_model) {
        shown->act[0] = a;
        play_step(shown);
    }
}

void game_show_env(i32 k) {
    if (k >= 0 && k < N_PLAY_ENVS) shown = &play_envs[k];
}

InfoRow *game_info_ptr(void) {  // ends at a row with name 0
    info_n = 0;
    info_int("Steps", shown->n_steps);
    info_float("Avg Rew", shown->total_reward / maxi(shown->n_steps, 1), 3);
    info();
    info_int("Action", shown->act[0]);
    info_int("Reward", shown->reward[0]);
    info_int("Done", shown->done[0]);
    info_rows[info_n].name = 0;
    return info_rows;
}

f32 *game_view_ptr(void) {
    static f32 obs[N_RAW_OBS];
    env_ram_obs(&cfg, (EnvObsRam *)&shown->ram, 0, obs);  // EnvObsRam is a prefix of EnvRam
#if VIEW_DIFF
    for (i32 i = 0; i < FRAME_RAW_OBS; i++) obs[i] -= obs[FRAME_RAW_OBS + i];  // frames: current, then previous
#endif
    return obs;
}

#if HAS_PADDLE
static void paddle(f32 span[2]);  // the port's: the human's paddle along its axis, start and end in canvas fractions
#endif

f32 *game_paddle_ptr(void) {  // the paddle's span, for webrl.js's paddle touch modes
    static f32 span[2];
#if HAS_PADDLE
    paddle(span);
#endif
    return span;
}

i32 game_view_c(void) { return VIEW_C; }
i32 game_view_h(void) { return VIEW_H; }
i32 game_view_w(void) { return VIEW_W; }
i32 game_view_decimals(void) { return VIEW_DECIMALS; }
i32 game_view_diff(void) { return VIEW_DIFF; }
