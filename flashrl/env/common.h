// The env layer of every build: completes ENV_H_FILE's env to the full env API, adds the run_* entry points
// (base.py) and the per-agent helpers the backends fuse (step_env, agent_obs, embed_*).
//
// | if                       | the env defines                                                                    |
// |--------------------------|------------------------------------------------------------------------------------|
// | always                   | N_AGENTS_PER_ENV, N_RANDS, N_CONT_ACTS, N_DISC_CHOICES_0/1, N_RAW_OBS, N_RAM_BYTES |
// |                          | N_RAM_OBS_BYTES (optional, default N_RAM_BYTES)                                    |
// |                          | EnvConfig, EnvRam, EnvObsRam (the ram prefix the obs read)                         |
// |                          | env_reset(config, ram, rand), env_render(config, ram)                              |
// |                          | env_step(config, ram, act, rand, reward, done, metrics)                            |
// | obs, one of the next three (common.h derives the others), ... = config, obs_ram, agent_id:                    |
// | no flag                  | env_ram_obs(..., obs): all N_RAW_OBS (the tiny backends don't zero obs)            |
// | ENV_HAS_PIXEL_OBS        | env_pixel_obs(..., pixel_idx, out)                                                 |
// | ENV_HAS_SPARSE_PIXEL_OBS | env_sparse_pixel_obs(..., idx, val, max_n): at most MAX_SPARSE_PIXEL_OBS pixels    |
// |                          | that differ from env_pixel_background (env-defined with pixel obs, else 0)         |
// | ..._WARP (optional)      | env_sparse_pixel_obs_warp: the same, one warp per agent                            |
// | ENV_HAS_OVERLAY_OBS      | env_overlay_rows(..., rows): each overlay's row < N_OVERLAY_ROWS (< 0: none)       |
// | (sparse envs only)       | env_overlay_pixel(config, row, pixel_idx, out): the row on the static background   |
//
// - Overlays: fixed regions that seldom change (scores, lives), kept out of the sparse obs. They share no pixels;
//   env_pixel_background includes the agent's overlays (obs_ram 0: none).
// - Envs.background [1 + N_OVERLAY_ROWS][N_RAW_OBS] (run_get_obs_rows): entry 0 is the static background, entry
//   1 + r overlay row r's change to it. A sparse obs starts as entry 0 plus the entries of its active overlay
//   rows, then its sparse pixels are written over it (patches: embedded as deltas to the background).
// - Patches (USE_PATCHES): obs are a frozen patch embedding (models.py's PatchEmbed), w_embed
//   [N_FRAMES * PATCH_SIZE^2][EMBED_DIM] frame-major; sparse obs embed only their deltas to the background.
// - Frames (N_FRAMES 2): the env's API is renamed frame_* and wrapped. Obs [N_FRAMES][FRAME_RAW_OBS], current
//   frame first (overlay rows likewise). EnvRam = previous frame's obs ram + env ram, so EnvObsRam (its prefix)
//   holds both frames. After a done, both frames are the new episode's first.
// - ram [n_envs][ram_stride], rand [n_envs][N_RANDS], metrics [N_METRICS][metric_stride] with a column per agent.
#include "core.h"
#ifndef ENV_H_FILE
#define ENV_H_FILE "cookie/cookie.h"
#endif
#ifndef USE_PIXELS
#define USE_PIXELS 0
#endif
#ifndef USE_PATCHES
#define USE_PATCHES 0
#endif
#ifndef N_METRICS
#define N_METRICS 0
#endif
#ifndef N_FRAMES
#define N_FRAMES 1
#endif
#ifdef __CUDACC__
#define inline __device__ __host__ inline  // for every later helper in the build, env and backend
#endif
#define MAX_DISC_ACTS 2
#define N_DISC_LOGITS (N_DISC_CHOICES_0 + N_DISC_CHOICES_1)
#define N_DISC_ACTS ((N_DISC_CHOICES_0 > 0) + (N_DISC_CHOICES_1 > 0))
#define N_ACT_OUT (N_DISC_LOGITS + 2 * N_CONT_ACTS)
#define N_ACT (N_CONT_ACTS + N_DISC_ACTS)
#define STATIC_ASSERT(name, cond) typedef char name[(cond) ? 1 : -1]
#define RAM_ASSERT_FITS(type, n) STATIC_ASSERT(type##_fits, sizeof(type) <= (n))  // n may pad or be a prefix

#if N_FRAMES > 1  // renamed for the two-frame wrapper below
#define EnvRam                    FrameRam
#define EnvObsRam                 FrameObsRam
#define env_reset                 frame_reset
#define env_step                  frame_step
#define env_render                frame_render
#define env_ram_obs               frame_ram_obs
#define env_pixel_obs             frame_pixel_obs
#define env_pixel_background      frame_pixel_background
#define env_sparse_pixel_obs      frame_sparse_pixel_obs
#define env_sparse_pixel_obs_warp frame_sparse_pixel_obs_warp
#define env_overlay_rows          frame_overlay_rows
#define env_overlay_pixel         frame_overlay_pixel
#else
#define FRAME_C IMG_C
#endif
#include ENV_H_FILE
#ifndef N_RAM_OBS_BYTES
#define N_RAM_OBS_BYTES N_RAM_BYTES
#endif
#ifndef MAX_SPARSE_PIXEL_OBS
#define MAX_SPARSE_PIXEL_OBS 256
#endif
#if defined(ENV_HAS_OVERLAY_OBS) && !defined(ENV_HAS_SPARSE_PIXEL_OBS)
#error "overlays need sparse pixel obs"
#endif

#if defined(ENV_HAS_SPARSE_PIXEL_OBS) && !defined(ENV_HAS_PIXEL_OBS)
#define ENV_HAS_PIXEL_OBS 1
static inline void
env_pixel_background(EnvConfig *config, EnvObsRam *obs_ram, i32 agent_id, i32 pixel_idx, f32 *out) {
    out[0] = 0.f;
}

static inline void
env_pixel_obs(EnvConfig *config, EnvObsRam *obs_ram, i32 agent_id, i32 pixel_idx, f32 *out) {
    i32 idx[MAX_SPARSE_PIXEL_OBS];
    f32 val[MAX_SPARSE_PIXEL_OBS];
    i32 n = env_sparse_pixel_obs(config, obs_ram, agent_id, idx, val, MAX_SPARSE_PIXEL_OBS);
    out[0] = 0.f;
    for (i32 k = 0; k < n; k++) if (idx[k] == pixel_idx) out[0] = val[k];
}

static inline void env_ram_obs(EnvConfig *config, EnvObsRam *obs_ram, i32 agent_id, f32 *obs) {
    i32 idx[MAX_SPARSE_PIXEL_OBS];
    f32 val[MAX_SPARSE_PIXEL_OBS];
    i32 n = env_sparse_pixel_obs(config, obs_ram, agent_id, idx, val, MAX_SPARSE_PIXEL_OBS);
    for (i32 i = 0; i < N_RAW_OBS; i++) obs[i] = 0.f;
    for (i32 k = 0; k < n; k++) obs[idx[k]] = val[k];
}
#elif defined(ENV_HAS_PIXEL_OBS)
static inline void env_ram_obs(EnvConfig *config, EnvObsRam *obs_ram, i32 agent_id, f32 *obs) {
    for (i32 i = 0; i < N_RAW_OBS; i++) env_pixel_obs(config, obs_ram, agent_id, i, &obs[i]);
}
#endif
#ifndef ENV_HAS_OVERLAY_OBS
#define N_OVERLAYS     0
#define N_OVERLAY_ROWS 0
static inline void env_overlay_rows(EnvConfig *config, EnvObsRam *obs_ram, i32 agent_id, i32 *rows) {}
#endif

#if N_FRAMES > 1
enum { FRAME_RAM_BYTES = N_RAM_BYTES,
       FRAME_OBS_BYTES = N_RAM_OBS_BYTES,
       FRAME_MAX_SPARSE = MAX_SPARSE_PIXEL_OBS,
       FRAME_OVERLAYS = N_OVERLAYS,
       FRAME_OVERLAY_ROWS = N_OVERLAY_ROWS };  // the env's, before the #undefs
#ifndef FRAME_RAW_OBS
#error "N_FRAMES > 1 needs FRAME_RAW_OBS (base.py)"
#endif
STATIC_ASSERT(frame_raw_obs_matches, FRAME_RAW_OBS == N_RAW_OBS);  // a literal, as gemm FUSE_L0 #ifs on it
#ifdef ENV_HAS_PIXEL_OBS
STATIC_ASSERT(frame_c_matches, FRAME_C == IMG_C);
#undef IMG_C
#define IMG_C (2 * FRAME_C)
#endif
#undef EnvRam
#undef EnvObsRam
#undef env_reset
#undef env_step
#undef env_render
#undef env_ram_obs
#undef env_pixel_obs
#undef env_pixel_background
#undef env_sparse_pixel_obs
#undef env_sparse_pixel_obs_warp
#undef env_overlay_rows
#undef env_overlay_pixel
#undef N_RAM_BYTES
#undef N_RAM_OBS_BYTES
#undef N_RAW_OBS
#undef MAX_SPARSE_PIXEL_OBS
#undef N_OVERLAYS
#undef N_OVERLAY_ROWS
#define N_RAM_BYTES          (FRAME_RAM_BYTES + FRAME_OBS_BYTES)
#define N_RAM_OBS_BYTES      (2 * FRAME_OBS_BYTES)
#define N_RAW_OBS            (2 * FRAME_RAW_OBS)
#define MAX_SPARSE_PIXEL_OBS (2 * FRAME_MAX_SPARSE)
#define N_OVERLAYS           (2 * FRAME_OVERLAYS)
#define N_OVERLAY_ROWS       (2 * FRAME_OVERLAY_ROWS)
RAM_ASSERT_FITS(FrameObsRam, FRAME_OBS_BYTES);

typedef struct { u8 prev[FRAME_OBS_BYTES]; FrameRam ram; } EnvRam;
typedef struct { u8 frame[2][FRAME_OBS_BYTES]; } EnvObsRam;
STATIC_ASSERT(frame_ram_layout, FRAME_OBS_BYTES % 4 == 0 && offsetof(EnvRam, ram) == FRAME_OBS_BYTES);  // copy_prev

static inline FrameObsRam *frame_at(EnvObsRam *obs_ram, i32 g) {  // obs_ram 0: the static background
    return obs_ram ? (FrameObsRam *)obs_ram->frame[1 - g] : 0;
}

static inline void copy_prev(EnvRam *ram) {
    for (i32 i = 0; i < FRAME_OBS_BYTES / 4; i++) ((u32 *)ram->prev)[i] = ((const u32 *)&ram->ram)[i];
}

static inline void env_reset(EnvConfig *config, EnvRam *ram, f32 *rand) {
    frame_reset(config, &ram->ram, rand);
    copy_prev(ram);
}

static inline void
env_step(EnvConfig *config, EnvRam *ram, f32 *act, f32 *rand, f32 *reward, i8 *done, f32 *metrics) {
    copy_prev(ram);
    frame_step(config, &ram->ram, act, rand, reward, done, metrics);
    i32 any_done = 0;
    for (i32 a = 0; a < N_AGENTS_PER_ENV; a++) any_done |= done[a];
    if (any_done) copy_prev(ram);
}

static inline void env_render(EnvConfig *config, EnvRam *ram) { frame_render(config, &ram->ram); }

static inline void env_ram_obs(EnvConfig *config, EnvObsRam *obs_ram, i32 agent_id, f32 *obs) {
    for (i32 g = 0; g < 2; g++)
        frame_ram_obs(config, frame_at(obs_ram, g), agent_id, &obs[g * FRAME_RAW_OBS]);
}

#ifdef ENV_HAS_PIXEL_OBS
static inline void
env_pixel_obs(EnvConfig *config, EnvObsRam *obs_ram, i32 agent_id, i32 pixel_idx, f32 *out) {
    i32 g = pixel_idx / FRAME_RAW_OBS, p = pixel_idx - g * FRAME_RAW_OBS;
    frame_pixel_obs(config, frame_at(obs_ram, g), agent_id, p, out);
}
#endif

static inline void env_overlay_rows(EnvConfig *config, EnvObsRam *obs_ram, i32 agent_id, i32 *rows) {
    for (i32 g = 0; g < 2; g++) {
        frame_overlay_rows(config, frame_at(obs_ram, g), agent_id, &rows[g * FRAME_OVERLAYS]);
        for (i32 s = g * FRAME_OVERLAYS; s < (g + 1) * FRAME_OVERLAYS; s++)
            if (rows[s] >= 0) rows[s] += g * FRAME_OVERLAY_ROWS;
    }
}

#ifdef ENV_HAS_OVERLAY_OBS
static inline void env_overlay_pixel(EnvConfig *config, i32 row, i32 pixel_idx, f32 *out) {
    i32 g = pixel_idx / FRAME_RAW_OBS, p = pixel_idx - g * FRAME_RAW_OBS;
    if (row / FRAME_OVERLAY_ROWS == g) frame_overlay_pixel(config, row - g * FRAME_OVERLAY_ROWS, p, out);
    else frame_pixel_background(config, 0, 0, p, out);
}
#endif

#ifdef ENV_HAS_SPARSE_PIXEL_OBS
static inline void
env_pixel_background(EnvConfig *config, EnvObsRam *obs_ram, i32 agent_id, i32 pixel_idx, f32 *out) {
    i32 g = pixel_idx / FRAME_RAW_OBS, p = pixel_idx - g * FRAME_RAW_OBS;
    frame_pixel_background(config, frame_at(obs_ram, g), agent_id, p, out);
}

static inline i32 env_sparse_pixel_obs(EnvConfig *config, EnvObsRam *obs_ram,
                                       i32 agent_id, i32 *idx, f32 *val, i32 max_n) {
    i32 n = 0;
    for (i32 g = 0; g < 2; g++) {
        FrameObsRam *frame = frame_at(obs_ram, g);
        i32 max_g = mini(max_n - n, FRAME_MAX_SPARSE);
        i32 n_g = frame_sparse_pixel_obs(config, frame, agent_id, &idx[n], &val[n], max_g);
        for (i32 j = n; j < n + n_g; j++) idx[j] += g * FRAME_RAW_OBS;
        n += n_g;
    }
    return n;
}

#if defined(__CUDACC__) && defined(ENV_HAS_SPARSE_PIXEL_OBS_WARP)
__device__ __forceinline__ i32
env_sparse_pixel_obs_warp(EnvConfig *config, EnvObsRam *obs_ram, i32 agent_id,
                          i32 lane, i32 *idx, f32 *val, i32 max_n) {
    i32 n = 0;
    #pragma unroll
    for (i32 g = 0; g < 2; g++) {
        FrameObsRam *frame = frame_at(obs_ram, g);
        i32 max_g = mini(max_n - n, FRAME_MAX_SPARSE);
        i32 n_g = frame_sparse_pixel_obs_warp(config, frame, agent_id, lane, &idx[n], &val[n], max_g);
        __syncwarp();
        for (i32 j = n + lane; j < n + n_g; j += WARP_SIZE) idx[j] += g * FRAME_RAW_OBS;
        __syncwarp();
        n += n_g;
    }
    return n;
}
#endif
#endif  // ENV_HAS_SPARSE_PIXEL_OBS
#endif  // N_FRAMES > 1

#if USE_PATCHES
#if EMBED_DIM > 16
#error "EMBED_DIM must be <= 16"
#endif
#ifndef ENV_HAS_PIXEL_OBS
#error "patches need an env with env_pixel_obs (ENV_HAS_PIXEL_OBS)"
#endif
#define PATCHES_PER_AGENT (FRAME_C * N_PATCHES_H * N_PATCHES_W)
#define N_OBS (PATCHES_PER_AGENT * EMBED_DIM)
#else
#define N_OBS N_RAW_OBS
#endif
#define OVERLAYS_REG (N_OVERLAYS ? N_OVERLAYS : 1)

RAM_ASSERT_FITS(EnvObsRam, N_RAM_OBS_BYTES);
STATIC_ASSERT(ram_bytes_u32_aligned, N_RAM_BYTES % 4 == 0 && N_RAM_OBS_BYTES % 4 == 0);

typedef struct {
    i32 n_agents;
    i64 ram_stride;
    EnvConfig *config;
    u8 *ram;
    f32 *w_embed;     // null unless USE_PATCHES
    f32 *background;  // the rows table (run_get_obs_rows); null unless sparse
} Envs;

#ifdef __cplusplus
extern "C" {
extern  // C++ consts have internal linkage
#endif
const i32 env_n_agents_per_env = N_AGENTS_PER_ENV,
          env_n_rands          = N_RANDS,
          env_n_cont_acts      = N_CONT_ACTS,
          env_n_raw_obs        = N_RAW_OBS,
          env_n_obs            = N_OBS,
          env_n_ram_bytes      = N_RAM_BYTES,
          env_n_ram_obs_bytes  = N_RAM_OBS_BYTES,
          env_n_obs_rows       = 1 + N_OVERLAY_ROWS,
          env_disc_choices[MAX_DISC_ACTS] = {N_DISC_CHOICES_0, N_DISC_CHOICES_1};

void run_render(EnvConfig *config, EnvRam *ram) {
    env_render(config, ram);
    fflush(stdout);
}

static inline void
step_env(Envs envs, i32 i, f32 *act, f32 *rand, f32 *reward, i8 *done, f32 *metrics, i32 metric_stride) {
    f32 m_reg[N_AGENTS_PER_ENV * N_METRICS + 1] = {0};  // +1: N_METRICS 0; a metric env_step skips counts as 0
    i32 agent0 = i * N_AGENTS_PER_ENV;
    EnvRam *ram = (EnvRam *)&envs.ram[i * envs.ram_stride];
    env_step(envs.config, ram, &act[agent0 * N_ACT], rand, &reward[agent0], &done[agent0], m_reg);
    for (i32 a = 0; a < N_AGENTS_PER_ENV; a++)
        for (i32 m = 0; m < N_METRICS; m++) metrics[(i64)m * metric_stride + agent0 + a] = m_reg[a * N_METRICS + m];
}

static inline f32 track_return(f32 reward, i8 done, f32 *running) {  // the episode's return at done, else NaN
    f32 ret = running[0] += reward;
    if (!done) return NAN;
    running[0] = 0.f;
    return ret;
}

static inline void agent_returns(i32 agent, i32 n_agents, f32 *reward, i8 *done,
                                 f32 *running_return, f32 *metrics_return, i32 n_steps) {
    f32 running = running_return[agent];
    for (i32 step = 0; step < n_steps; step++) {
        i32 i = step * n_agents + agent;
        metrics_return[i] = track_return(reward[i], done[i], &running);
    }
    running_return[agent] = running;
}

#if USE_PATCHES
static inline i32 pixel_to_patch(i32 pix, i32 *patch, i32 *patch_pix) {
    i32 chan = pix / (IMG_H * IMG_W), chan_pix = pix - chan * (IMG_H * IMG_W), f = chan / FRAME_C;
    i32 row = chan_pix / IMG_W, col = chan_pix - row * IMG_W;
    if (row >= N_PATCHES_H * PATCH_SIZE || col >= N_PATCHES_W * PATCH_SIZE) return 0;
    i32 patch_row = row / PATCH_SIZE, in_row = row - patch_row * PATCH_SIZE;
    i32 patch_col = col / PATCH_SIZE, in_col = col - patch_col * PATCH_SIZE;
    patch[0] = (chan - f * FRAME_C) * (N_PATCHES_H * N_PATCHES_W) + patch_row * N_PATCHES_W + patch_col;
    patch_pix[0] = (f * PATCH_SIZE + in_row) * PATCH_SIZE + in_col;
    return 1;
}

static inline void embed_patch(EnvConfig *config, EnvObsRam *obs_ram, i32 agent_id,
                               f32 *w_embed, i32 patch, i32 first, i32 stride, f32 *sum) {  // sums pixels first::stride
    i32 chan = patch / (N_PATCHES_H * N_PATCHES_W), chan_patch = patch - chan * (N_PATCHES_H * N_PATCHES_W);
    i32 patch_row = chan_patch / N_PATCHES_W, patch_col = chan_patch - patch_row * N_PATCHES_W;
    for (i32 d = 0; d < EMBED_DIM; d++) sum[d] = 0.f;
    for (i32 patch_pix = first; patch_pix < N_FRAMES * PATCH_SIZE * PATCH_SIZE; patch_pix += stride) {
        i32 f = patch_pix / (PATCH_SIZE * PATCH_SIZE), pix = patch_pix - f * (PATCH_SIZE * PATCH_SIZE);
        i32 in_row = pix / PATCH_SIZE, in_col = pix - in_row * PATCH_SIZE;
        i32 row = patch_row * PATCH_SIZE + in_row, col = patch_col * PATCH_SIZE + in_col;
        f32 v;
        env_pixel_obs(config, obs_ram, agent_id, ((chan + f * FRAME_C) * IMG_H + row) * IMG_W + col, &v);
        for (i32 d = 0; d < EMBED_DIM; d++) sum[d] += v * w_embed[patch_pix * EMBED_DIM + d];
    }
}
#endif  // USE_PATCHES

#ifdef ENV_HAS_SPARSE_PIXEL_OBS
void run_get_obs_rows(EnvConfig *config, f32 *out) {
    for (i32 i = 0; i < N_RAW_OBS; i++) env_pixel_background(config, 0, 0, i, &out[i]);
#ifdef ENV_HAS_OVERLAY_OBS
    for (i32 row = 0; row < N_OVERLAY_ROWS; row++) {
        f32 *out_row = &out[(i64)(1 + row) * N_RAW_OBS];
        for (i32 i = 0; i < N_RAW_OBS; i++) {
            env_overlay_pixel(config, row, i, &out_row[i]);
            out_row[i] -= out[i];
        }
    }
#endif
}

static inline i32 active_overlay_rows(EnvConfig *config, EnvObsRam *obs_ram, i32 agent_id, i32 *rows) {
    env_overlay_rows(config, obs_ram, agent_id, rows);
    i32 n = 0;
    for (i32 s = 0; s < N_OVERLAYS; s++) if (rows[s] >= 0) rows[n++] = rows[s];
    return n;
}

static inline f32
overlaid_background(const f32 *background, const i32 *rows, i32 n_rows, i32 n_obs, i32 k) {
    f32 v = background[k];
    for (i32 s = 0; s < n_rows; s++) v += background[(i64)(1 + rows[s]) * n_obs + k];
    return v;
}

static inline void
scatter_sparse_obs(EnvConfig *config, EnvObsRam *obs_ram, i32 agent_id, f32 *w_embed, f32 *obs) {
    i32 idx[MAX_SPARSE_PIXEL_OBS];
    f32 val[MAX_SPARSE_PIXEL_OBS];
    i32 n = env_sparse_pixel_obs(config, obs_ram, agent_id, idx, val, MAX_SPARSE_PIXEL_OBS);
    for (i32 k = 0; k < n; k++) {
#if USE_PATCHES
        i32 patch, patch_pix;
        if (!pixel_to_patch(idx[k], &patch, &patch_pix)) continue;
        f32 background;
        env_pixel_background(config, obs_ram, agent_id, idx[k], &background);
        f32 delta = val[k] - background;
        for (i32 d = 0; d < EMBED_DIM; d++) obs[patch * EMBED_DIM + d] += delta * w_embed[patch_pix * EMBED_DIM + d];
#else
        obs[idx[k]] = val[k];
#endif
    }
}
#endif  // ENV_HAS_SPARSE_PIXEL_OBS

static inline void agent_obs(Envs envs, EnvObsRam *obs_ram, i32 agent_id, f32 *obs, i32 n_obs) {
#ifdef ENV_HAS_SPARSE_PIXEL_OBS
    i32 rows[OVERLAYS_REG], n_rows = active_overlay_rows(envs.config, obs_ram, agent_id, rows);
    for (i32 k = 0; k < n_obs; k++) obs[k] = overlaid_background(envs.background, rows, n_rows, n_obs, k);
    scatter_sparse_obs(envs.config, obs_ram, agent_id, envs.w_embed, obs);
#elif USE_PATCHES
    for (i32 patch = 0; patch < PATCHES_PER_AGENT; patch++)
        embed_patch(envs.config, obs_ram, agent_id, envs.w_embed, patch, 0, 1, &obs[patch * EMBED_DIM]);
#else
    env_ram_obs(envs.config, obs_ram, agent_id, obs);
#endif
}

#ifndef __CUDACC__
#define OMP_PRAGMA(x) _Pragma(#x)
#define OMP_FOR(n) OMP_PRAGMA(omp parallel for schedule(dynamic, 256) if((n) > 1024))

void run_reset(Envs envs, f32 *rand) {
    i32 n_envs = envs.n_agents / N_AGENTS_PER_ENV;
    OMP_FOR(n_envs)
    for (i32 i = 0; i < n_envs; i++) {
        EnvRam *ram = (EnvRam *)&envs.ram[i * envs.ram_stride];
        env_reset(envs.config, ram, &rand[i * N_RANDS]);
    }
}

void run_step(Envs envs, f32 *act, f32 *rand, f32 *reward, i8 *done, f32 *metrics, i32 metric_stride) {
    i32 n_envs = envs.n_agents / N_AGENTS_PER_ENV;
    OMP_FOR(n_envs)
    for (i32 i = 0; i < n_envs; i++)
        step_env(envs, i, act, &rand[i * N_RANDS], reward, done, metrics, metric_stride);
}

void run_update_returns(i32 n_agents, f32 *reward, i8 *done,
                        f32 *running_return, f32 *metrics_return, i32 n_steps) {
    OMP_FOR(n_agents)
    for (i32 agent = 0; agent < n_agents; agent++)
        agent_returns(agent, n_agents, reward, done, running_return, metrics_return, n_steps);
}

void run_get_obs(Envs envs, f32 *obs) {
    OMP_FOR(envs.n_agents)
    for (i32 i = 0; i < envs.n_agents; i++) {
        EnvObsRam *obs_ram = (EnvObsRam *)&envs.ram[i / N_AGENTS_PER_ENV * envs.ram_stride];
        agent_obs(envs, obs_ram, i % N_AGENTS_PER_ENV, &obs[(i64)i * N_OBS], N_OBS);
    }
}
#else  // __CUDACC__
#define ENV_THREADS 64  // per-env/per-agent kernels; THREADS for per-pixel ones
__global__ void reset(Envs envs, f32 *rand) {
    i32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= envs.n_agents / N_AGENTS_PER_ENV) return;
    EnvRam *ram = (EnvRam *)&envs.ram[i * envs.ram_stride];
    env_reset(envs.config, ram, &rand[i * N_RANDS]);
}

void run_reset(Envs envs, f32 *rand) {
    i32 n_envs = envs.n_agents / N_AGENTS_PER_ENV;
    reset<<<CDIV(n_envs, ENV_THREADS), ENV_THREADS>>>(envs, rand);
}

__global__ void step(Envs envs, f32 *act, f32 *rand, f32 *reward, i8 *done, f32 *metrics, i32 metric_stride) {
    i32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < envs.n_agents / N_AGENTS_PER_ENV)
        step_env(envs, i, act, &rand[i * N_RANDS], reward, done, metrics, metric_stride);
}

void run_step(Envs envs, f32 *act, f32 *rand, f32 *reward, i8 *done, f32 *metrics, i32 metric_stride) {
    i32 n_envs = envs.n_agents / N_AGENTS_PER_ENV;
    step<<<CDIV(n_envs, ENV_THREADS), ENV_THREADS>>>(envs, act, rand, reward, done, metrics, metric_stride);
}

__global__ void update_returns(i32 n_agents, f32 *reward, i8 *done,
                               f32 *running_return, f32 *metrics_return, i32 n_steps) {
    i32 agent = blockIdx.x * blockDim.x + threadIdx.x;
    if (agent < n_agents)
        agent_returns(agent, n_agents, reward, done, running_return, metrics_return, n_steps);
}

void run_update_returns(i32 n_agents, f32 *reward, i8 *done,
                        f32 *running_return, f32 *metrics_return, i32 n_steps) {
    update_returns<<<CDIV(n_agents, ENV_THREADS), ENV_THREADS>>>(n_agents, reward, done,
                                                                 running_return, metrics_return, n_steps);
}

__global__ void get_ram_obs(Envs envs, f32 *obs) {
    i32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= envs.n_agents) return;
    EnvObsRam *obs_ram = (EnvObsRam *)&envs.ram[i / N_AGENTS_PER_ENV * envs.ram_stride];
    env_ram_obs(envs.config, obs_ram, i % N_AGENTS_PER_ENV, &obs[(i64)i * N_OBS]);
}

#ifdef ENV_HAS_PIXEL_OBS
__global__ void get_pixel_obs(Envs envs, f32 *obs) {
    i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (i64)envs.n_agents * N_OBS) return;
    i32 agent = (i32)(i / N_OBS), pixel = (i32)(i % N_OBS);
    EnvObsRam *obs_ram = (EnvObsRam *)&envs.ram[agent / N_AGENTS_PER_ENV * envs.ram_stride];
    env_pixel_obs(envs.config, obs_ram, agent % N_AGENTS_PER_ENV, pixel, &obs[i]);
}
#endif

#if USE_PATCHES
__global__ void get_patch_embedded_obs(Envs envs, f32 *obs, i32 n_patches) {  // a warp per patch
    i32 lane = threadIdx.x % WARP_SIZE, global_patch = blockIdx.x * (blockDim.x / WARP_SIZE) + threadIdx.x / WARP_SIZE;
    if (global_patch >= n_patches) return;
    i32 agent = global_patch / PATCHES_PER_AGENT, patch = global_patch - agent * PATCHES_PER_AGENT;
    EnvObsRam *obs_ram = (EnvObsRam *)&envs.ram[agent / N_AGENTS_PER_ENV * envs.ram_stride];
    f32 sum[EMBED_DIM];
    embed_patch(envs.config, obs_ram, agent % N_AGENTS_PER_ENV, envs.w_embed, patch, lane, WARP_SIZE, sum);
    for (i32 d = 0; d < EMBED_DIM; d++) {
        f32 s = warp_sum(sum[d]);
        if (lane == 0) obs[(i64)global_patch * EMBED_DIM + d] = s;
    }
}
#endif

#ifdef ENV_HAS_SPARSE_PIXEL_OBS
__global__ void broadcast_obs(Envs envs, f32 *obs) {
    i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (i64)envs.n_agents * N_OBS) return;
    i32 agent = (i32)(i / N_OBS), k = (i32)(i % N_OBS);
    EnvObsRam *obs_ram = (EnvObsRam *)&envs.ram[agent / N_AGENTS_PER_ENV * envs.ram_stride];
    i32 rows[OVERLAYS_REG], n_rows = active_overlay_rows(envs.config, obs_ram, agent % N_AGENTS_PER_ENV, rows);
    obs[i] = overlaid_background(envs.background, rows, n_rows, N_OBS, k);
}

__global__ void scatter_obs(Envs envs, f32 *obs) {
    i32 agent = blockIdx.x * blockDim.x + threadIdx.x;
    if (agent >= envs.n_agents) return;
    EnvObsRam *obs_ram = (EnvObsRam *)&envs.ram[agent / N_AGENTS_PER_ENV * envs.ram_stride];
    scatter_sparse_obs(envs.config, obs_ram, agent % N_AGENTS_PER_ENV, envs.w_embed, &obs[(i64)agent * N_OBS]);
}
#endif

void run_get_obs(Envs envs, f32 *obs) {
#if defined(ENV_HAS_SPARSE_PIXEL_OBS) && (USE_PATCHES || !defined(ENV_HAS_OVERLAY_OBS))
    i32 n_blocks = (i32)CDIV((i64)envs.n_agents * N_OBS, THREADS);
    broadcast_obs<<<n_blocks, THREADS>>>(envs, obs);
    scatter_obs<<<CDIV(envs.n_agents, ENV_THREADS), ENV_THREADS>>>(envs, obs);
#elif USE_PATCHES
    i32 n_patches = envs.n_agents * PATCHES_PER_AGENT;
    get_patch_embedded_obs<<<CDIV(n_patches, THREADS / WARP_SIZE), THREADS>>>(envs, obs, n_patches);
#elif defined(ENV_HAS_PIXEL_OBS)  // also raw-pixel envs with overlays
    i32 n_blocks = (i32)CDIV((i64)envs.n_agents * N_OBS, THREADS);
    get_pixel_obs<<<n_blocks, THREADS>>>(envs, obs);
#else
    get_ram_obs<<<CDIV(envs.n_agents, ENV_THREADS), ENV_THREADS>>>(envs, obs);
#endif
}
#endif  // __CUDACC__

#ifdef __cplusplus
}
#endif

#ifdef __CUDACC__
#undef inline
#endif
