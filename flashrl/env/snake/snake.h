// N_AGENTS_PER_ENV snakes share a board: a lone snake restarts the episode
// With VIEW, obs holds a window per head
#include "../core.h"
#include <stddef.h>

#ifndef N_DISC_CHOICES_0
#define N_DISC_CHOICES_0 5
#endif
#ifndef N_DISC_CHOICES_1
#define N_DISC_CHOICES_1 0
#endif
#define N_CONT_ACTS      0
#ifndef N_AGENTS_PER_ENV
#define N_AGENTS_PER_ENV 1
#endif
#ifndef N_RANDS
#define N_RANDS          2
#endif
#ifndef N_RAW_OBS
#define N_RAW_OBS        4
#endif

#ifndef BOARD_W
#define BOARD_W          8
#endif
#ifndef BOARD_H
#define BOARD_H          8
#endif
#ifndef N_FOOD
#define N_FOOD           N_AGENTS_PER_ENV
#endif
#ifndef WALLS_KILL
#define WALLS_KILL       1
#endif
#ifndef VIEW
#define VIEW             0  // 0: full board, else an even window side
#endif
#ifndef FOOD_HINT
#define FOOD_HINT        0  // 1: far food shows on the window's border
#endif
#define AREA             (BOARD_W * BOARD_H)
#define VIEW_AREA        (VIEW * VIEW)
#define OBS_CELLS        (VIEW ? VIEW_AREA : AREA)

typedef struct {} EnvConfig;

#define N_WORDS          CDIV(AREA, 32)

typedef struct {
    u32 body[N_WORDS];
    u16 head_x[N_AGENTS_PER_ENV], head_y[N_AGENTS_PER_ENV];
    u16 food_x[N_FOOD], food_y[N_FOOD];
} EnvObsRam;

typedef struct { u32 hunger, length; u16 tail_x, tail_y; u8 direction; } SnakeState;

typedef struct {
    EnvObsRam obs;
    SnakeState snakes[N_AGENTS_PER_ENV];
    u32 food[N_WORDS];
    u32 dir_lo[N_WORDS], dir_hi[N_WORDS];  // 2-bit move toward the head, per body cell
} EnvRam;

#define N_RAM_OBS_BYTES  ((i32)offsetof(EnvRam, snakes))
#define N_RAM_BYTES      ((i32)sizeof(EnvRam))
#define GET_BIT(bits, i) ((i32)((bits)[(i) / 32] >> ((i) % 32)) & 1)
#define SET_BIT(bits, i) ((bits)[(i) / 32] |= 1u << ((i) % 32))
#define CLR_BIT(bits, i) ((bits)[(i) / 32] &= ~(1u << ((i) % 32)))

static inline i32 move_x(u8 direction) { return (direction == 1) - (direction == 0); }
static inline i32 move_y(u8 direction) { return (direction == 3) - (direction == 2); }
static inline i32 wrap(i32 v, i32 n) { return WALLS_KILL ? v : (v % n + n) % n; }
static inline i32 delta(i32 to, i32 from, i32 n) {
    return WALLS_KILL ? to - from : wrap(to - from + n / 2, n) - n / 2;
}

static inline u8 get_direction(EnvRam *ram, i32 cell) {
    return GET_BIT(ram->dir_lo, cell) | GET_BIT(ram->dir_hi, cell) << 1;
}

static inline void set_direction(EnvRam *ram, i32 cell, u8 direction) {
    CLR_BIT(ram->dir_lo, cell), CLR_BIT(ram->dir_hi, cell);
    ram->dir_lo[cell / 32] |= (u32)(direction & 1) << (cell % 32);
    ram->dir_hi[cell / 32] |= (u32)(direction >> 1) << (cell % 32);
}

static inline i32 free_cell(EnvRam *ram, f32 *rand) {
    u32 *body = ram->obs.body, *food = ram->food;
    i32 cell = (i32)(rand[0] * AREA);
    if (!GET_BIT(body, cell) && !GET_BIT(food, cell)) return cell;
    i32 n_free = 0;
    for (i32 i = 0; i < AREA; i++) n_free += !GET_BIT(body, i) && !GET_BIT(food, i);
    if (n_free == 0) return -1;
    i32 k = (i32)(rand[1] * n_free);  // a random try, else the k-th free cell: still uniform
    for (cell = 0; GET_BIT(body, cell) || GET_BIT(food, cell) || k-- > 0; cell++);
    return cell;
}

static inline i32 place_food(EnvRam *ram, i32 f, f32 *rand) {
    i32 cell = free_cell(ram, rand);
    if (cell < 0) return 0;
    ram->obs.food_x[f] = cell % BOARD_W;
    ram->obs.food_y[f] = cell / BOARD_W;
    SET_BIT(ram->food, cell);
    return 1;
}

static inline void spawn_snake(EnvRam *ram, i32 a, i32 cell, u8 direction) {
    SnakeState *s = &ram->snakes[a];
    s->hunger = 0; s->length = 1; s->direction = direction;
    ram->obs.head_x[a] = s->tail_x = cell % BOARD_W;
    ram->obs.head_y[a] = s->tail_y = cell / BOARD_W;
    SET_BIT(ram->obs.body, cell);
}

static inline u8 away_from_walls(i32 cell) {
    i32 x = cell % BOARD_W, y = cell / BOARD_W, dist[4] = {x, BOARD_W - 1 - x, y, BOARD_H - 1 - y};
    u8 direction = 0;
    for (i32 d = 1; d < 4; d++) if (dist[d] > dist[direction]) direction = d;
    return direction;
}

static inline void erase_snake(EnvRam *ram, i32 a) {
    SnakeState *s = &ram->snakes[a];
    i32 x = s->tail_x, y = s->tail_y;
    for (u32 k = 1; k < s->length; k++) {
        CLR_BIT(ram->obs.body, y * BOARD_W + x);
        u8 direction = get_direction(ram, y * BOARD_W + x);
        x = wrap(x + move_x(direction), BOARD_W);
        y = wrap(y + move_y(direction), BOARD_H);
    }
    CLR_BIT(ram->obs.body, y * BOARD_W + x);
}

static inline void env_reset(EnvConfig *config, EnvRam *ram, f32 *rand) {
    for (i32 i = 0; i < N_WORDS; i++) ram->obs.body[i] = ram->food[i] = 0;
    for (i32 a = 0; a < N_AGENTS_PER_ENV; a++)
        spawn_snake(ram, a, BOARD_H / 2 * BOARD_W + (a + 1) * BOARD_W / (N_AGENTS_PER_ENV + 1), 2);
    for (i32 f = 0; f < N_FOOD; f++) place_food(ram, f, &rand[2 * f]);
}

static inline i32 restock(EnvRam *ram, f32 *rand, i32 *eaten, u8 *gone) {  // 0: no room left
    for (i32 a = 0; a < N_AGENTS_PER_ENV; a++) {
        if (eaten[a] < 0) continue;
        CLR_BIT(ram->food, ram->obs.head_y[a] * BOARD_W + ram->obs.head_x[a]);
        if (!place_food(ram, eaten[a], &rand[2 * a])) return 0;
    }
    for (i32 a = 0; a < N_AGENTS_PER_ENV; a++) {
        if (!gone[a]) continue;
        i32 cell = free_cell(ram, &rand[2 * a]);
        if (cell < 0) return 0;
        spawn_snake(ram, a, cell, away_from_walls(cell));
    }
    return 1;
}

static inline void
env_step(EnvConfig *config, EnvRam *ram, f32 *act, f32 *rand, f32 *reward, i8 *done, f32 *metrics) {
    EnvObsRam *obs_ram = &ram->obs;
    u32 *body = ram->obs.body;
    i32 next_x[N_AGENTS_PER_ENV], next_y[N_AGENTS_PER_ENV], eaten[N_AGENTS_PER_ENV];
    u8 crashed[N_AGENTS_PER_ENV], gone[N_AGENTS_PER_ENV];
    for (i32 a = 0; a < N_AGENTS_PER_ENV; a++) {
        SnakeState *s = &ram->snakes[a];
        i32 turn = act[a * N_ACT] - 1;  // -1 keeps going, 0..3 turns unless it reverses
        if (turn >= 0 && (turn ^ 1) != s->direction) s->direction = turn;
        next_x[a] = wrap(obs_ram->head_x[a] + move_x(s->direction), BOARD_W);
        next_y[a] = wrap(obs_ram->head_y[a] + move_y(s->direction), BOARD_H);
        crashed[a] = next_x[a] < 0 || next_y[a] < 0 || next_x[a] >= BOARD_W || next_y[a] >= BOARD_H;
        eaten[a] = -1;
        for (i32 f = 0; f < N_FOOD && eaten[a] < 0; f++)
            if (next_x[a] == obs_ram->food_x[f] && next_y[a] == obs_ram->food_y[f]) eaten[a] = f;
    }
    for (i32 a = 0; a < N_AGENTS_PER_ENV; a++) {
        if (crashed[a] || !GET_BIT(body, next_y[a] * BOARD_W + next_x[a])) continue;
        i32 vacated = 0;  // a tail moves away unless its snake eats
        for (i32 b = 0; b < N_AGENTS_PER_ENV; b++)
            vacated |= eaten[b] < 0 && next_x[a] == ram->snakes[b].tail_x
                                    && next_y[a] == ram->snakes[b].tail_y;
        crashed[a] = !vacated;
    }
    for (i32 a = 0; a < N_AGENTS_PER_ENV; a++) {
        for (i32 b = a + 1; b < N_AGENTS_PER_ENV; b++)
            if (next_x[a] == next_x[b] && next_y[a] == next_y[b]) crashed[a] = crashed[b] = 1;
        gone[a] = crashed[a] || ram->snakes[a].hunger >= 2 * AREA;  // starved: a truncation
        if (gone[a]) eaten[a] = -1;
    }
    for (i32 a = 0; a < N_AGENTS_PER_ENV; a++) {
        SnakeState *s = &ram->snakes[a];
        if (gone[a]) { erase_snake(ram, a); continue; }
        s->hunger = eaten[a] >= 0 ? 0 : s->hunger + 1;
        i32 head = obs_ram->head_y[a] * BOARD_W + obs_ram->head_x[a];
        set_direction(ram, head, s->direction);  // tail reads it at length 1
        if (eaten[a] >= 0) { s->length++; continue; }
        u8 tail_direction = get_direction(ram, s->tail_y * BOARD_W + s->tail_x);
        CLR_BIT(body, s->tail_y * BOARD_W + s->tail_x);
        s->tail_x = wrap(s->tail_x + move_x(tail_direction), BOARD_W);
        s->tail_y = wrap(s->tail_y + move_y(tail_direction), BOARD_H);
    }
    for (i32 a = 0; a < N_AGENTS_PER_ENV; a++) {
        done[a] = gone[a];
        reward[a] = gone[a] ? -crashed[a] : eaten[a] >= 0;
        metrics[a * N_METRICS] = gone[a] ? ram->snakes[a].length : NAN;
        if (gone[a]) continue;
        SET_BIT(body, next_y[a] * BOARD_W + next_x[a]);
        obs_ram->head_x[a] = next_x[a];
        obs_ram->head_y[a] = next_y[a];
    }
    // restock after the heads moved, so food can't land under one
    if ((N_AGENTS_PER_ENV == 1 && gone[0]) || !restock(ram, rand, eaten, gone)) {
        for (i32 a = 0; a < N_AGENTS_PER_ENV; a++) done[a] = 1;
        env_reset(config, ram, rand);
        return;
    }
}

#if USE_PIXELS
#define ENV_HAS_PIXEL_OBS 1

static inline void
env_pixel_obs(EnvConfig *config, EnvObsRam *obs_ram, i32 agent_id, i32 pixel_idx, f32 *obs) {
    i32 hit = 0, channel = pixel_idx / OBS_CELLS, cell = pixel_idx - channel * OBS_CELLS;
#if VIEW
    i32 half_view = VIEW / 2, cx = cell % VIEW - half_view, cy = cell / VIEW - half_view;
    i32 x = obs_ram->head_x[agent_id], y = obs_ram->head_y[agent_id];
    for (i32 f = 0; f < N_FOOD; f++) {
        i32 fx = delta(obs_ram->food_x[f], x, BOARD_W), fy = delta(obs_ram->food_y[f], y, BOARD_H);
        if (FOOD_HINT) {
            fx = clampi(fx, -half_view, half_view - 1);
            fy = clampi(fy, -half_view, half_view - 1);
        }
        hit |= fx == cx && fy == cy;
    }
    x += cx, y += cy;
    i32 wall = WALLS_KILL && (x < 0 || y < 0 || x >= BOARD_W || y >= BOARD_H);
    hit |= wall || GET_BIT(obs_ram->body, wrap(y, BOARD_H) * BOARD_W + wrap(x, BOARD_W));
#else
    if (channel == 1) hit = GET_BIT(obs_ram->body, cell);
    else if (channel == 0)
        for (i32 f = 0; f < N_FOOD; f++)
            hit |= cell == obs_ram->food_y[f] * BOARD_W + obs_ram->food_x[f];
    else
        for (i32 b = 0; b < N_AGENTS_PER_ENV; b++)
            hit |= (b == agent_id) == (channel == 2)
                   && cell == obs_ram->head_y[b] * BOARD_W + obs_ram->head_x[b];
#endif
    obs[0] = hit;
}
#else
static inline void env_ram_obs(EnvConfig *config, EnvObsRam *obs_ram, i32 agent_id, f32 *obs) {
    *obs++ = obs_ram->head_x[agent_id];
    *obs++ = obs_ram->head_y[agent_id];
    for (i32 f = 0; f < N_FOOD; f++) {
        *obs++ = obs_ram->food_x[f];
        *obs++ = obs_ram->food_y[f];
    }
    for (i32 b = 0; b < N_AGENTS_PER_ENV; b++) {
        if (b == agent_id) continue;
        *obs++ = obs_ram->head_x[b];
        *obs++ = obs_ram->head_y[b];
    }
}
#endif

static inline void env_render(EnvConfig *config, EnvRam *ram) {
    static const u8 head_colors[8] = {46, 196, 33, 226, 231, 208, 129, 130};
    static const u8 body_colors[8] = {34, 124, 25, 142, 248, 172, 54, 94};
    static const char *eyes[4] = {": ", " :", "˙˙", ".."};
    EnvObsRam *obs_ram = &ram->obs;
    u8 owner[AREA] = {0};
    for (i32 a = 0; a < N_AGENTS_PER_ENV; a++) {
        SnakeState *s = &ram->snakes[a];
        i32 x = s->tail_x, y = s->tail_y;
        for (u32 k = 1; k < s->length; k++) {
            owner[y * BOARD_W + x] = a + 1;
            u8 direction = get_direction(ram, y * BOARD_W + x);
            x = wrap(x + move_x(direction), BOARD_W);
            y = wrap(y + move_y(direction), BOARD_H);
        }
        owner[y * BOARD_W + x] = a + 1;
    }
    for (i32 y = 0; y < BOARD_H; y++) {
        for (i32 x = 0; x < BOARD_W; x++) {
            i32 a = owner[y * BOARD_W + x] - 1;
            i32 in_view = 0, food = 0;
            for (i32 b = 0; b < N_AGENTS_PER_ENV; b++) {
                i32 wx = delta(x, obs_ram->head_x[b], BOARD_W) + VIEW / 2;
                i32 wy = delta(y, obs_ram->head_y[b], BOARD_H) + VIEW / 2;
                in_view |= VIEW && wx >= 0 && wx < VIEW && wy >= 0 && wy < VIEW;
            }
            for (i32 f = 0; f < N_FOOD; f++)
                food |= x == obs_ram->food_x[f] && y == obs_ram->food_y[f];
            u8 bg = in_view ? 237 : 232;
            const char *text = "  ";
            i32 head = a >= 0 && x == obs_ram->head_x[a] && y == obs_ram->head_y[a];
            if (head) { 
                bg = head_colors[a % 8];
                text = eyes[ram->snakes[a].direction];
            }
            else if (food) text = "🍪";
            else if (a >= 0) bg = body_colors[a % 8];
            printf("\033[38;5;16;48;5;%dm%s\033[0m", bg, text);
        }
        printf("\n");
    }
}
