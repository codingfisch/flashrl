#include "../core.h"

#ifndef N_DISC_CHOICES_0
#define N_DISC_CHOICES_0 3
#endif
#ifndef N_DISC_CHOICES_1
#define N_DISC_CHOICES_1 0
#endif
#define N_CONT_ACTS      0
#define N_AGENTS_PER_ENV 2
#define N_RANDS          2
#ifndef N_RAW_OBS
#define N_RAW_OBS        4
#endif

typedef struct { i32 size_x, size_y, paddle_height; f32 max_dy; } EnvConfig;
typedef struct { f32 paddle0_y, paddle1_y, ball_x, ball_y; } EnvObsRam;
typedef struct { EnvObsRam obs; f32 ball_dx, ball_dy; } EnvRam;
#define N_RAM_OBS_BYTES ((i32)sizeof(EnvObsRam))
#define N_RAM_BYTES     ((i32)sizeof(EnvRam))

static inline void env_reset(EnvConfig *config, EnvRam *ram, f32 *rand) {
    EnvObsRam *obs_ram = &ram->obs;
    ram->ball_dx = -1.f;
    ram->ball_dy = config->max_dy * (2.f * rand[1] - 1.f);
    obs_ram->paddle0_y = obs_ram->paddle1_y = (config->size_y - config->paddle_height) / 2;
    obs_ram->ball_x = (config->size_x - 1) / 2;
    obs_ram->ball_y = config->size_y / 2.f;
}

static inline void
env_step(EnvConfig *config, EnvRam *ram, f32 *act, f32 *rand, f32 *reward, i8 *done, f32 *metrics) {
    EnvObsRam *obs_ram = &ram->obs;
    f32 paddle_h = config->paddle_height;
    f32 paddle_y_max = config->size_y - paddle_h, ball_y_max = config->size_y - 1.f;
    f32 dy0 = (act[0] == 2.f) - (act[0] == 1.f);
    f32 dy1 = (act[N_ACT] == 2.f) - (act[N_ACT] == 1.f);
    obs_ram->paddle0_y = clampf(obs_ram->paddle0_y + dy0, .0f, paddle_y_max);
    obs_ram->paddle1_y = clampf(obs_ram->paddle1_y + dy1, .0f, paddle_y_max);
    obs_ram->ball_x += ram->ball_dx;
    obs_ram->ball_y = clampf(obs_ram->ball_y + ram->ball_dy, .0f, ball_y_max);
    if (obs_ram->ball_y <= .0f || obs_ram->ball_y >= ball_y_max) ram->ball_dy = -ram->ball_dy;
    done[0] = done[1] = 0;
    reward[0] = reward[1] = .0f;
    metrics[0] = metrics[N_METRICS] = NAN;  // hit_rate: 1 on a hit, 0 on a miss, NaN without a paddle contact
    if (obs_ram->ball_x < .0f || obs_ram->ball_x > config->size_x - 1.f) {
        reward[0] = obs_ram->ball_x < .0f ? 1.f : -1.f;
        reward[1] = -reward[0];
        done[0] = done[1] = 1;
        metrics[0] = metrics[N_METRICS] = 0.f;
        env_reset(config, ram, rand);
        return;
    }
    f32 paddle_y = ram->ball_dx > .0f ? obs_ram->paddle0_y : obs_ram->paddle1_y;
    f32 hit_x = ram->ball_dx < .0f ? 1.f : config->size_x - 2.f;
    i32 overlaps = obs_ram->ball_y > paddle_y - 1.f && obs_ram->ball_y < paddle_y + paddle_h;
    if (obs_ram->ball_x == hit_x && overlaps) {
        f32 offset = obs_ram->ball_y + .5f - (paddle_y + paddle_h / 2.f);
        ram->ball_dy += offset + .01f * (rand[0] - .5f);
        ram->ball_dy = clampf(ram->ball_dy, -config->max_dy, config->max_dy);
        ram->ball_dx = -ram->ball_dx;
        metrics[0] = metrics[N_METRICS] = 1.f;
    }
}

#if USE_PIXELS
#define ENV_HAS_SPARSE_PIXEL_OBS 1
#ifndef MAX_SPARSE_PIXEL_OBS
#define MAX_SPARSE_PIXEL_OBS 32  // web/selfplay_pong/selfplay_pong.c default; the .py passes 1 + 2 * paddle_height
#endif
static inline i32 env_sparse_pixel_obs(EnvConfig *config, EnvObsRam *obs_ram,
                                       i32 agent_id, i32 *idx, f32 *val, i32 max_n) {
    i32 w = config->size_x;
    i32 own_y = (i32)(agent_id == 0 ? obs_ram->paddle0_y : obs_ram->paddle1_y);
    i32 other_y = (i32)(agent_id == 0 ? obs_ram->paddle1_y : obs_ram->paddle0_y);
    i32 ball_x = (i32)(agent_id == 1 ? obs_ram->ball_x : w - obs_ram->ball_x - 1.f);
    i32 n = 1, ball = (i32)obs_ram->ball_y * w + ball_x;
    idx[0] = ball; val[0] = 1.f;
    for (i32 y = 0; y < config->paddle_height; y++) {
        i32 own = (own_y + y) * w, other = (other_y + y + 1) * w - 1;
        if (own != ball) { idx[n] = own; val[n++] = 1.f; }
        if (other != ball) { idx[n] = other; val[n++] = 1.f; }
    }
    return n;
}
#else
static inline void env_ram_obs(EnvConfig *config, EnvObsRam *obs_ram, i32 agent_id, f32 *obs) {
    obs[0] = agent_id == 0 ? obs_ram->paddle0_y : obs_ram->paddle1_y;
    obs[1] = agent_id == 0 ? obs_ram->paddle1_y : obs_ram->paddle0_y;
    obs[2] = agent_id == 1 ? obs_ram->ball_x : config->size_x - obs_ram->ball_x - 1.f;
    obs[3] = obs_ram->ball_y;
}
#endif

static inline void env_render(EnvConfig *config, EnvRam *ram) {
    i32 paddle0_y = (i32)ram->obs.paddle0_y, paddle1_y = (i32)ram->obs.paddle1_y;
    i32 ball_x = (i32)ram->obs.ball_x, ball_y = (i32)ram->obs.ball_y;
    i32 paddle_h = config->paddle_height;
    for (i32 y = 0; y < config->size_y; y++) {
        printf("\033[48;5;232m");
        for (i32 x = 0; x < config->size_x; x++) {
            const char *cell = "  ";
            if (x == ball_x && y == ball_y) cell = "🔴";
            else if (x == config->size_x - 1 && y >= paddle0_y && y < paddle0_y + paddle_h) cell = "🔲";
            else if (x == 0 && y >= paddle1_y && y < paddle1_y + paddle_h) cell = "🔲";
            printf("%s", cell);
        }
        printf("\033[0m\n");
    }
}
