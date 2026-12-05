#include "../core.h"

#ifndef N_DISC_CHOICES_0
#define N_DISC_CHOICES_0 5
#endif
#ifndef N_DISC_CHOICES_1
#define N_DISC_CHOICES_1 0
#endif
#define N_CONT_ACTS      0
#define N_AGENTS_PER_ENV 1
#define N_RANDS          1
#ifndef N_RAW_OBS
#define N_RAW_OBS        4
#endif

typedef struct { i32 size_x, size_y, hide_cookie; } EnvConfig;
typedef struct { i8 agent_x, agent_y, cookie_x, cookie_y; i32 step; } EnvObsRam;
typedef struct { EnvObsRam obs; } EnvRam;
#define N_RAM_OBS_BYTES ((i32)sizeof(EnvObsRam))
#define N_RAM_BYTES     ((i32)sizeof(EnvRam))

static inline void env_reset(EnvConfig *config, EnvRam *ram, f32 *rand) {
    EnvObsRam *obs_ram = &ram->obs;
    obs_ram->step = 0;
    obs_ram->agent_x = config->size_x / 2 - 1;
    obs_ram->agent_y = config->size_y / 2 - 1;
    i32 cell = (i32)(rand[0] * (config->size_x * config->size_y));
    obs_ram->cookie_x = cell % config->size_x;
    obs_ram->cookie_y = cell / config->size_x;
    if (obs_ram->cookie_x == obs_ram->agent_x && obs_ram->cookie_y == obs_ram->agent_y)
        obs_ram->cookie_x--;
}

static inline void
env_step(EnvConfig *config, EnvRam *ram, f32 *act, f32 *rand, f32 *reward, i8 *done, f32 *metrics) {
    EnvObsRam *obs_ram = &ram->obs;
    i8 x = obs_ram->agent_x, y = obs_ram->agent_y;
    i8 cookie_x = obs_ram->cookie_x, cookie_y = obs_ram->cookie_y;
    metrics[0] = (act[0] == 1 && x > cookie_x) || (act[0] == 2 && x < cookie_x) ||
                 (act[0] == 3 && y > cookie_y) || (act[0] == 4 && y < cookie_y);
    if      (act[0] == 1) x--;
    else if (act[0] == 2) x++;
    else if (act[0] == 3) y--;
    else if (act[0] == 4) y++;
    i32 found_cookie = (x == cookie_x && y == cookie_y);
    i32 off_grid = x < 0 || y < 0 || x >= config->size_x || y >= config->size_y;
    done[0] = found_cookie || off_grid || obs_ram->step > config->size_x;
    if (done[0]) {
        reward[0] = found_cookie ? 1.f : -1.f;
        env_reset(config, ram, rand);
    } else {
        reward[0] = .0f;
        obs_ram->step++;
        obs_ram->agent_x = x;
        obs_ram->agent_y = y;
    }
}

#if USE_PIXELS
#define ENV_HAS_SPARSE_PIXEL_OBS 1
#define MAX_SPARSE_PIXEL_OBS 2
static inline i32 env_sparse_pixel_obs(EnvConfig *config, EnvObsRam *obs_ram,
                                       i32 agent_id, i32 *idx, f32 *val, i32 max_n) {
    i32 n = 0, agent = obs_ram->agent_y * config->size_x + obs_ram->agent_x;
    i32 cookie = obs_ram->cookie_y * config->size_x + obs_ram->cookie_x;
    if (!config->hide_cookie || obs_ram->step == 0) { idx[n] = cookie; val[n++] = 2.f; }
    if (n == 0 || agent != cookie) { idx[n] = agent; val[n++] = 1.f; }
    return n;
}
#else
static inline void env_ram_obs(EnvConfig *config, EnvObsRam *obs_ram, i32 agent_id, f32 *obs) {
    obs[0] = obs_ram->agent_x;
    obs[1] = obs_ram->agent_y;
    i32 show_cookie = !config->hide_cookie || obs_ram->step == 0;
    obs[2] = show_cookie ? obs_ram->cookie_x : -1.f;
    obs[3] = show_cookie ? obs_ram->cookie_y : -1.f;
}
#endif

static inline void env_render(EnvConfig *config, EnvRam *ram) {
    EnvObsRam *obs_ram = &ram->obs;
    for (i32 y = 0; y < config->size_y; y++) {
        for (i32 x = 0; x < config->size_x; x++) {
            const char *cell = "  ";
            i32 bg = 232;
            if (x == obs_ram->agent_x && y == obs_ram->agent_y) cell = "🪱";
            else if (x == obs_ram->cookie_x && y == obs_ram->cookie_y) {
                if (config->hide_cookie && obs_ram->step > 0) bg = 236;
                else cell = "🍪";
            }
            printf("\033[48;5;%dm%s\033[0m", bg, cell);
        }
        printf("\n");
    }
}
