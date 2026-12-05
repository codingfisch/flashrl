// Atari 2600 Pong, ROM-exact against ALE: the bot's paddle is LEFT, the agent's RIGHT
// ROM y, RAM map, hit windows, serve timing, ENABL: test/parity/ale/atari_rom.md, keep it in sync
#include "../core.h"

#ifndef N_DISC_CHOICES_0
#define N_DISC_CHOICES_0 3
#endif
#ifndef N_DISC_CHOICES_1
#define N_DISC_CHOICES_1 0
#endif
#define N_CONT_ACTS      0
#define N_AGENTS_PER_ENV 1
#define N_RANDS          1
#ifndef N_RAW_OBS
#define N_RAW_OBS        8
#endif

#define FRAME_H              210
#define FRAME_W              160
#define TOP_WALL_ROW          24
#define FIELD_ROW0            34  // between the walls
#define FIELD_ROW1           194
#define BOUNCE_ROW_TOP        31
#define BOUNCE_ROW_BOTTOM    192
#define RESIDUE_W              8  // ALE's black TIA residue at the start of row 0

#define BALL_H                 4
#define BALL_W                 2
#define BALL_ROM_DY        14.f  // ROM y - row
#define SERVE_ROW         114.f
#define SERVE_COL          79.f
#define SERVE_DELAY           62  // raw ticks the ball stays hidden after a point
#define PARK_COL_LEFT       3.f
#define PARK_COL_RIGHT    156.f

#define PADDLE_W               4
#define PADDLE_H              16
#define PADDLE_COL_LEFT       16  // left edges
#define PADDLE_COL_RIGHT  (FRAME_W - PADDLE_COL_LEFT - PADDLE_W)
#define PADDLE_COL(side)  ((side) ? PADDLE_COL_RIGHT : PADDLE_COL_LEFT)
#define PADDLE_ROW_MIN     31.5f
#define PADDLE_ROW_MAX    197.5f
#define PADDLE_ROM_DY       7.f  // ROM y - center row

#define SCORE_ROW              1
#define SCORE_COL(side)   ((side) ? 100 : 20)  // the tens digits
#define SCORE_ONES_DX         16
#define DIGIT_W                3
#define DIGIT_H                5
#define DIGIT_SCALE            4
#define SCORE_H           (DIGIT_H * DIGIT_SCALE)
#define SCORE_W           (SCORE_ONES_DX + DIGIT_W * DIGIT_SCALE)

#define BOT_STEP             2.f
#define BOT_DEADZONE         .5f
#define BOT_OFFSET           7.f
#define BOT_ROW_INIT       14.5f  // off the top until the first serve
#define BOT_PARK_ROW         -7.f
#define BOT_ROW_MIN          37.f
#define BOT_ROW_MAX         199.f

#define KNOB_INIT             50
#define KNOB_MAX             100
#define KERNEL_POT_OTHER     110  // ram4 on the frames the kernel reads the unused paddle

typedef struct { i32 frameskip_min, frameskip_max; f32 repeat_action_probability; i32 win_score; } EnvConfig;

typedef struct {  // sides: 0 the bot's (left), 1 the agent's (right)
    f32 ball_row, ball_col, ball_vel_row, ball_vel_col, paddle_row_left;
    i32 paddle_rom_y_right, score[2];
    i32 ball_phase;  // > 0: the serve's countdown, hidden; 0: in play; -1, -2: parked at a side wall
    i32 kernel_pot;  // ram4: rows below it skip the pot-read branch; it times the ball's ENABL write
} EnvObsRam;

typedef struct {
    EnvObsRam obs;
    i32 frame_parity, last_applied_action, bot_tick, knob;  // knob: paddle controller, 0..KNOB_MAX
} EnvRam;
#define N_RAM_OBS_BYTES ((i32)sizeof(EnvObsRam))
#define N_RAM_BYTES     ((i32)sizeof(EnvRam))

static inline i32 digit_pixel(i32 digit, i32 row, i32 col) {
    static const char glyphs[DIGIT_H][40] = {"### .#. ### ### #.# ### #.. ### ### ###",
                                             "#.# .#. ..# ..# #.# #.. #.. ..# #.# #.#",
                                             "#.# .#. ### .## ### ### ### ..# ### ###",
                                             "#.# .#. #.. ..# ..# ..# #.# ..# #.# ..#",
                                             "### .#. ### ### ..# ### ### ..# ### ..#"};
    return glyphs[row][4 * digit + col] == '#';
}

enum { FIELD, WHITE, LEFT, RIGHT, BALL, LEFT_DIGIT, RIGHT_DIGIT };
static inline const f32 *palette(i32 shape_id) {  // one row per color: duplicate rows round apart on cpu
    static const f32 rgb[4][3] = {{144, 72, 17}, {236, 236, 236}, {213, 130, 74}, {92, 186, 92}};
    return rgb[shape_id < BALL ? shape_id : shape_id - (BALL - WHITE)];
}

static inline i32 paddle_read(i32 knob) {
    static const u8 rom_y[KNOB_MAX + 1] = {
        37, 37, 37, 37, 37, 37, 37, 37, 37, 37, 37, 37, 37, 37, 39, 41, 43, 45, 47, 49, 51, 53, 53, 57, 59,
        59, 63, 65, 65, 67, 71, 71, 73, 77, 77, 79, 81, 83, 85, 87, 89, 91, 93, 95, 97, 99, 101, 103, 105,
        105, 109, 111, 111, 113, 117, 117, 119, 123, 123, 125, 127, 129, 131, 133, 135, 137, 139, 141, 143,
        145, 147, 149, 151, 151, 155, 157, 157, 161, 163, 163, 165, 169, 169, 171, 173, 175, 177, 179, 181,
        183, 185, 187, 189, 191, 193, 195, 197, 197, 201, 203, 203
    };
    return rom_y[knob];
}

static inline i32 rom_y(f32 row, f32 rom_dy) { return (i32)(row + rom_dy + .5f); }

static inline f32 paddle_row_right(i32 y) {  // one lower on odd ROM y
    return clampf(y - 6.5f + (y & 1), PADDLE_ROW_MIN, PADDLE_ROW_MAX);
}

static inline void env_reset(EnvConfig *config, EnvRam *ram, f32 *rand) {
    EnvObsRam *obs_ram = &ram->obs;
    obs_ram->score[0] = obs_ram->score[1] = 0;
    obs_ram->paddle_row_left = BOT_ROW_INIT;
    ram->last_applied_action = 0;
    ram->knob = KNOB_INIT;
    obs_ram->paddle_rom_y_right = paddle_read(KNOB_INIT);
    ram->frame_parity = 1;  // ALE moves the paddle on even ticks of a game
    obs_ram->kernel_pot = KERNEL_POT_OTHER;
    ram->bot_tick = 6;  // ALE's phase of the bot's 7-of-8 gate at a game start
    obs_ram->ball_row = SERVE_ROW;
    obs_ram->ball_col = SERVE_COL;
    obs_ram->ball_phase = SERVE_DELAY - 3;  // a game's first serve comes sooner
    obs_ram->ball_vel_col = -1.f;  // toward the bot
    obs_ram->ball_vel_row = 1.f;  // always down in ALE, anchoring the bot paddle's start row to 115
}

static inline f32 tick(EnvRam *ram, i32 act) {  // one raw frame
    EnvObsRam *obs_ram = &ram->obs;
    i32 rom_y_right = obs_ram->paddle_rom_y_right;
    i32 rom_y_left = rom_y(obs_ram->paddle_row_left, PADDLE_ROM_DY);
    i32 was_serving = obs_ram->ball_phase > 0;
    obs_ram->ball_phase -= was_serving;
    ram->bot_tick = (ram->bot_tick + 1) & 7;
    i32 bot_awake = ram->bot_tick != 0;  // the bot moves on 7 of 8 ticks
    if (was_serving && obs_ram->ball_phase == 0) {
        f32 lead = bot_awake ? 2.f * obs_ram->ball_vel_row : .0f;
        obs_ram->paddle_row_left = obs_ram->ball_row + BOT_OFFSET + lead;
    } else if (obs_ram->ball_phase > 0 && bot_awake)
        obs_ram->paddle_row_left = fmaxf(obs_ram->paddle_row_left - BOT_STEP, BOT_PARK_ROW);
    i32 prev_knob = ram->knob;
    ram->knob = clampi(ram->knob + 3 * ((act == 2) - (act == 1)), 0, KNOB_MAX);
    if (ram->frame_parity == 0)
        obs_ram->paddle_rom_y_right = (obs_ram->paddle_rom_y_right + paddle_read(prev_knob) + 1) >> 1;
    ram->frame_parity ^= 1;
    obs_ram->kernel_pot = ram->frame_parity ? KERNEL_POT_OTHER : paddle_read(ram->knob) + 1;
    f32 prev_row = obs_ram->ball_row, prev_vel_row = obs_ram->ball_vel_row, prev_col = obs_ram->ball_col;
    i32 moving = obs_ram->ball_phase == 0;
    if (moving) {
        obs_ram->ball_row += obs_ram->ball_vel_row;
        obs_ram->ball_col += obs_ram->ball_vel_col;
    }
    i32 hit_top = moving && prev_row <= BOUNCE_ROW_TOP, hit_bottom = moving && prev_row >= BOUNCE_ROW_BOTTOM;
    if (hit_top) {
        obs_ram->ball_row = prev_row + fabsf(prev_vel_row) + 1.f;
        obs_ram->ball_vel_row = fabsf(obs_ram->ball_vel_row);
    }
    if (hit_bottom) {
        obs_ram->ball_row = prev_row - fabsf(prev_vel_row) - 1.f;
        if (obs_ram->ball_vel_row > .0f) obs_ram->ball_vel_row *= -1.f;  // -fabsf would turn a 0 into -0
    }
    i32 ball_y = rom_y(prev_row, BALL_ROM_DY);
    if (moving && !hit_top && !hit_bottom) {  // the wall wins a corner tick outright
        i32 odd = rom_y_right & 1, dy_right = ball_y - rom_y_right, dy_left = ball_y - rom_y_left;
        i32 hit_right = prev_col >= PADDLE_COL_RIGHT - 1 && prev_col <= PADDLE_COL_RIGHT + 3 &&
                        dy_right >= odd - 2 && dy_right <= odd + 15;
        i32 hit_left = !hit_right && prev_col >= PADDLE_COL_LEFT - 1 && prev_col <= PADDLE_COL_LEFT + 3 &&
                       dy_left >= -4 && dy_left <= 14;
        if (hit_right || hit_left) {  // at the ROM's angle
            i32 dy = ((6 + (hit_right ? rom_y_right : rom_y_left) - ball_y) & 0x3F) >> 1;
            if (dy >= 0x10) dy |= ~0x1F;  // sign-extends the 5 bits
            obs_ram->ball_vel_col = hit_right ? -fabsf(obs_ram->ball_vel_col) : fabsf(obs_ram->ball_vel_col);
            obs_ram->ball_vel_row = -dy >> 1;
            obs_ram->ball_col = prev_col + obs_ram->ball_vel_col;
            obs_ram->ball_row = prev_row + obs_ram->ball_vel_row;
        }
    }
    if (!was_serving && bot_awake) {  // only after its serve-time snap to mid-field, so it stays in bounds
        f32 gap = obs_ram->ball_row + BOT_OFFSET - obs_ram->paddle_row_left;
        f32 step = BOT_STEP * ((gap > BOT_DEADZONE) - (gap < -BOT_DEADZONE));
        if (obs_ram->ball_phase == -2) step = -BOT_STEP;  // hides before the point
        f32 next = obs_ram->paddle_row_left + step;
        if ((step > .0f && next > BOT_ROW_MAX) || (step < .0f && next < BOT_ROW_MIN)) step = -step;
        obs_ram->paddle_row_left += step;
    }
    f32 reward = .0f;
    if (obs_ram->ball_phase == -1) obs_ram->ball_phase = -2;
    else if (obs_ram->ball_phase == -2) {
        i32 bot_scored = obs_ram->ball_col >= PARK_COL_RIGHT;
        obs_ram->score[bot_scored ? 0 : 1]++;
        reward = bot_scored ? -1.f : 1.f;
        obs_ram->ball_row = SERVE_ROW;
        obs_ram->ball_col = SERVE_COL;
        obs_ram->ball_phase = SERVE_DELAY;
        obs_ram->ball_vel_col = bot_scored ? 1.f : -1.f;  // toward the side that conceded
        obs_ram->ball_vel_row = obs_ram->ball_vel_row >= .0f ? 1.f : -1.f;
    } else if (obs_ram->ball_col >= PARK_COL_RIGHT || obs_ram->ball_col <= PARK_COL_LEFT) {
        obs_ram->ball_col = obs_ram->ball_col >= PARK_COL_RIGHT ? PARK_COL_RIGHT : PARK_COL_LEFT;
        obs_ram->ball_vel_col = .0f;  // the raw obs' parked signal
        obs_ram->ball_phase = -1;
    }
    return reward;
}

static inline f32 tick_rand(f32 seed, i32 tick_idx) {  // index 0: frameskip, 1..fs: sticky actions
    u32 h = (u32)(seed * 16777216.f) + 0x9E3779B9u * (u32)(tick_idx + 1);
    h ^= h >> 16; h *= 0x7feb352du;
    h ^= h >> 15; h *= 0x846ca68bu;
    h ^= h >> 16;
    return (h >> 8) * (1.f / 16777216.f);
}

static inline void
env_step(EnvConfig *config, EnvRam *ram, f32 *act, f32 *rand, f32 *reward, i8 *done, f32 *metrics) {
    i32 *score = ram->obs.score, lo = config->frameskip_min, hi = config->frameskip_max;
    i32 fs = mini(lo + (i32)((hi - lo) * tick_rand(rand[0], 0)), hi - 1);
    i32 game_over = 0;
    reward[0] = .0f;
    for (i32 i = 0; i < fs && !game_over; i++) {
        if (tick_rand(rand[0], i + 1) >= config->repeat_action_probability)
            ram->last_applied_action = act[0];
        reward[0] += tick(ram, ram->last_applied_action);
        game_over = maxi(score[0], score[1]) >= config->win_score;
    }
    metrics[0] = game_over ? (f32)(score[1] - score[0]) : NAN;
    done[0] = game_over;
    if (game_over) env_reset(config, ram, rand);
}

typedef struct {  // shapes in frame pixels, clipped to the field; boxes are [row0, row1) x [col0, col1)
    f32 ball[3][4];  // its top line, full rows, bottom line
    i32 paddle_row0[2], paddle_row1[2], score[2];  // per side, scores < 0 undrawn
} PixelCtx;

static inline i32 kernel_cycles(EnvObsRam *obs_ram, i32 x0) {  // the head of kernel iteration x0 (ROM y)
    i32 bmi = x0 > obs_ram->kernel_pot ? 3 : 5;  // taken: the pot read charged (the other read always is)
    i32 beq = (u32)(x0 - obs_ram->paddle_rom_y_right) <= 15 ? 3 : 4;  // taken: the player's paddle drawn
    return bmi + beq;
}

static inline i32 enabl_pixel(EnvObsRam *obs_ram, i32 ball_y, i32 off) {  // off: the ball's last line
    if (ball_y & 1) {
        i32 x0 = ball_y + (off ? 3 : -1);
        i32 bot = (u32)(x0 + 2 - rom_y(obs_ram->paddle_row_left, PADDLE_ROM_DY)) <= 15 ? 3 : 4;
        return 3 * (56 + kernel_cycles(obs_ram, x0) + bot) - 68;
    }
    return 3 * (66 + kernel_cycles(obs_ram, ball_y + (off ? 4 : 0))) - 67;  // VDELBL: a pixel later
}

static inline PixelCtx pixel_ctx(EnvObsRam *obs_ram) {  // by value: a pointer puts it in local memory
    PixelCtx c;
    f32 paddle_rows[2] = {obs_ram->paddle_row_left, paddle_row_right(obs_ram->paddle_rom_y_right)};
    for (i32 side = 0; side < 2; side++) {
        i32 top = (i32)(paddle_rows[side] + .5f) - PADDLE_H / 2;
        c.paddle_row0[side] = maxi(top, FIELD_ROW0);  // so the parked bot leaves no trace above
        c.paddle_row1[side] = mini(top + PADDLE_H, FIELD_ROW1);
        c.score[side] = obs_ram->score[side];
    }
    f32 row = obs_ram->ball_row, col = obs_ram->ball_col;
    f32 row_max = obs_ram->ball_phase > 0 ? FIELD_ROW0 : FIELD_ROW1;  // hidden: empty boxes
    i32 ball_y = rom_y(row, BALL_ROM_DY);
    f32 top_col0 = clampf(enabl_pixel(obs_ram, ball_y, 0), col, col + BALL_W);
    f32 bottom_col1 = clampf(enabl_pixel(obs_ram, ball_y, 1), col, col + BALL_W);
    f32 parts[3][4] = {{row - 1, row, top_col0, col + BALL_W}, {row, row + BALL_H - 1, col, col + BALL_W},
                       {row + BALL_H - 1, row + BALL_H, col, bottom_col1}};
    for (i32 p = 0; p < 3; p++) {
        c.ball[p][0] = clampf(parts[p][0], FIELD_ROW0, row_max);
        c.ball[p][1] = clampf(parts[p][1], FIELD_ROW0, row_max);
        c.ball[p][2] = parts[p][2];
        c.ball[p][3] = parts[p][3];
    }
    return c;
}

static inline PixelCtx background_ctx(i32 score_left, i32 score_right) {
    PixelCtx c = {0};
    c.score[0] = score_left;
    c.score[1] = score_right;
    return c;
}

static inline i32 in_box(f32 row, f32 col, f32 row0, f32 row1, f32 col0, f32 col1) {
    return row >= row0 && row < row1 && col >= col0 && col < col1;
}

static inline i32 in_digit(i32 digit, i32 row, i32 col, i32 col0) {
    i32 i = (row - SCORE_ROW) / DIGIT_SCALE, j = (col - col0) / DIGIT_SCALE;
    if (row < SCORE_ROW || col < col0 || i >= DIGIT_H || j >= DIGIT_W) return 0;
    return digit_pixel(digit, i, j);
}

static inline i32 in_score(i32 score, i32 row, i32 col, i32 col0) {
    return in_digit(score % 10, row, col, col0 + SCORE_ONES_DX) ||
           (score >= 10 && in_digit(score / 10, row, col, col0));
}

static inline i32 shape_at(PixelCtx c, i32 row, i32 col) {  // ALE's priority (CTRLPF $15)
    for (i32 side = 0; side < 2; side++)
        if (in_score(c.score[side], row, col, SCORE_COL(side))) return LEFT_DIGIT + side;
    if (row >= TOP_WALL_ROW && (row < FIELD_ROW0 || row >= FIELD_ROW1)) return WHITE;
    for (i32 p = 0; p < 3; p++)
        if (in_box(row, col, c.ball[p][0], c.ball[p][1], c.ball[p][2], c.ball[p][3])) return BALL;
    for (i32 side = 0; side < 2; side++) {
        i32 row0 = c.paddle_row0[side], row1 = c.paddle_row1[side], col0 = PADDLE_COL(side);
        if (in_box(row, col, row0, row1, col0, col0 + PADDLE_W)) return LEFT + side;
    }
    return FIELD;
}

#if USE_PIXELS
static inline f32 coverage(f32 row0, f32 row1, f32 col0, f32 col1, i32 cell_row, i32 cell_col) {
    f32 s = PIXEL_SCALE;
    f32 rows = fminf(row1, (cell_row + 1) * s) - fmaxf(row0, cell_row * s);
    f32 cols = fminf(col1, (cell_col + 1) * s) - fmaxf(col0, cell_col * s);
    return rows > .0f && cols > .0f ? rows * cols / (s * s) : .0f;
}

static inline f32 digit_coverage(i32 digit, i32 digit_col, i32 cell_row, i32 cell_col) {
    i32 row0 = cell_row * PIXEL_SCALE - SCORE_ROW, col0 = cell_col * PIXEL_SCALE - digit_col;
    i32 i0 = clampi(row0 / DIGIT_SCALE, 0, DIGIT_H);  // only the glyph pixels that overlap the cell
    i32 i1 = clampi((row0 + PIXEL_SCALE + DIGIT_SCALE - 1) / DIGIT_SCALE, 0, DIGIT_H);
    i32 j0 = clampi(col0 / DIGIT_SCALE, 0, DIGIT_W);
    i32 j1 = clampi((col0 + PIXEL_SCALE + DIGIT_SCALE - 1) / DIGIT_SCALE, 0, DIGIT_W);
    f32 cov = .0f;
    for (i32 i = i0; i < i1; i++) {
        for (i32 j = j0; j < j1; j++) {
            i32 row = SCORE_ROW + i * DIGIT_SCALE, col = digit_col + j * DIGIT_SCALE;
            if (digit_pixel(digit, i, j))
                cov += coverage(row, row + DIGIT_SCALE, col, col + DIGIT_SCALE, cell_row, cell_col);
        }
    }
    return cov;
}

static inline f32 score_coverage(i32 score, i32 col0, i32 cell_row, i32 cell_col) {
    if (score < 0 || cell_row > (SCORE_ROW + SCORE_H) / PIXEL_SCALE) return .0f;
    f32 cov = digit_coverage(score % 10, col0 + SCORE_ONES_DX, cell_row, cell_col);
    return score >= 10 ? cov + digit_coverage(score / 10, col0, cell_row, cell_col) : cov;
}

static inline f32 shade(i32 shape_id, i32 k) {
    const f32 *c = palette(shape_id);
    return IMG_C == 3 ? c[k] : .299f * c[0] + .587f * c[1] + .114f * c[2];
}

static inline f32 pixel_at(PixelCtx c, i32 k, i32 cell_row, i32 cell_col) {  // area-exact: boxes are disjoint
    f32 field = shade(FIELD, k), white = shade(WHITE, k), v = field;
    for (i32 side = 0; side < 2; side++) {
        f32 row0 = c.paddle_row0[side], row1 = c.paddle_row1[side];
        f32 col0 = PADDLE_COL(side), col1 = col0 + PADDLE_W;
        f32 cov = coverage(row0, row1, col0, col1, cell_row, cell_col);
        for (i32 p = 0; p < 3 && cov > .0f; p++)  // the ball in front
            cov -= coverage(fmaxf(row0, c.ball[p][0]), fminf(row1, c.ball[p][1]),
                            fmaxf(col0, c.ball[p][2]), fminf(col1, c.ball[p][3]), cell_row, cell_col);
        cov += score_coverage(c.score[side], SCORE_COL(side), cell_row, cell_col);
        v += (shade(LEFT + side, k) - field) * cov;
    }
    f32 white_cov = coverage(TOP_WALL_ROW, FIELD_ROW0, 0, FRAME_W, cell_row, cell_col) +
                    coverage(FIELD_ROW1, FRAME_H, 0, FRAME_W, cell_row, cell_col);
    for (i32 p = 0; p < 3; p++)
        white_cov += coverage(c.ball[p][0], c.ball[p][1], c.ball[p][2], c.ball[p][3], cell_row, cell_col);
    v += (white - field) * white_cov;
    v -= field * coverage(0, 1, 0, RESIDUE_W, cell_row, cell_col);
    return v / 127.5f - 1.f;
}

#define ENV_HAS_PIXEL_OBS 1
static inline void
env_pixel_obs(EnvConfig *config, EnvObsRam *obs_ram, i32 agent_id, i32 pixel_idx, f32 *obs) {
    i32 k = pixel_idx / (IMG_H * IMG_W), idx = pixel_idx % (IMG_H * IMG_W);
    obs[0] = pixel_at(pixel_ctx(obs_ram), k, idx / IMG_W, idx % IMG_W);
}

// box cells around ball, paddles and scores; patch builds overlay the scores instead (env/common.h)
#define SPARSE_SCORES (!USE_PATCHES)
#define SPAN_CELLS(len) (((len) + PIXEL_SCALE - 1) / PIXEL_SCALE + 1)  // len pixels at any offset
#define BOX_CELLS(h, w) (SPAN_CELLS(h) * SPAN_CELLS(w))
#define MAX_BOX_CELLS (BOX_CELLS(BALL_H + 1, BALL_W) + 2 * BOX_CELLS(PADDLE_H, PADDLE_W) + \
                          2 * SPARSE_SCORES * BOX_CELLS(SCORE_H, SCORE_W))
#if MAX_BOX_CELLS * IMG_C <= 256 && !DENSE_PIXELS
#define ENV_HAS_SPARSE_PIXEL_OBS 1
#define MAX_SPARSE_PIXEL_OBS (MAX_BOX_CELLS * IMG_C)
#define N_BOXES (3 + 2 * SPARSE_SCORES)

#if USE_PATCHES
#define ENV_HAS_OVERLAY_OBS 1
#define N_OVERLAYS      2
#define N_OVERLAY_ROWS  200   // side * 100 + score, atari_pong.py keeps win_score < 100

static inline void env_overlay_rows(EnvConfig *config, EnvObsRam *obs_ram, i32 agent_id, i32 *rows) {
    for (i32 side = 0; side < 2; side++) rows[side] = side * 100 + obs_ram->score[side];
}

static inline void env_overlay_pixel(EnvConfig *config, i32 row, i32 pixel_idx, f32 *obs) {
    i32 k = pixel_idx / (IMG_H * IMG_W), idx = pixel_idx % (IMG_H * IMG_W);
    i32 side = row / 100, score = row % 100;
    obs[0] = pixel_at(background_ctx(side ? -1 : score, side ? score : -1), k, idx / IMG_W, idx % IMG_W);
}
#endif

static inline void
env_pixel_background(EnvConfig *config, EnvObsRam *obs_ram, i32 agent_id, i32 pixel_idx, f32 *obs) {
    i32 k = pixel_idx / (IMG_H * IMG_W), idx = pixel_idx % (IMG_H * IMG_W);
    PixelCtx c = background_ctx(-1, -1);
#ifdef ENV_HAS_OVERLAY_OBS
    if (obs_ram) c = background_ctx(obs_ram->score[0], obs_ram->score[1]);  // box cells add just their change
#endif
    obs[0] = pixel_at(c, k, idx / IMG_W, idx % IMG_W);
}

static inline void cell_span(f32 pos0, f32 pos1, i32 max_cells, i32 *c0, i32 *c1) {  // under [pos0, pos1)
    c0[0] = clampi((i32)floorf(pos0 / PIXEL_SCALE), 0, max_cells);
    c1[0] = pos1 > pos0 ? clampi((i32)ceilf(pos1 / PIXEL_SCALE), c0[0], max_cells) : c0[0];
}

// {row0, row1, col0, col1} cell boxes; off: each box's first slot, a slot being one (cell, channel)
static inline void sparse_boxes(PixelCtx c, i32 boxes[N_BOXES][4], i32 off[N_BOXES + 1]) {
    cell_span(c.ball[0][0], c.ball[2][1], IMG_H, &boxes[0][0], &boxes[0][1]);
    cell_span(c.ball[1][2], c.ball[1][3], IMG_W, &boxes[0][2], &boxes[0][3]);
    for (i32 side = 0; side < 2; side++) {
        i32 *paddle = boxes[1 + side], col0 = PADDLE_COL(side);
        cell_span(c.paddle_row0[side], c.paddle_row1[side], IMG_H, &paddle[0], &paddle[1]);
        cell_span(col0, col0 + PADDLE_W, IMG_W, &paddle[2], &paddle[3]);
#if SPARSE_SCORES
        i32 *score = boxes[3 + side];
        cell_span(SCORE_ROW, SCORE_ROW + SCORE_H, IMG_H, &score[0], &score[1]);
        cell_span(SCORE_COL(side), SCORE_COL(side) + SCORE_W, IMG_W, &score[2], &score[3]);
#endif
    }
    off[0] = 0;
    for (i32 s = 0; s < N_BOXES; s++)
        off[s + 1] = off[s] + (boxes[s][1] - boxes[s][0]) * (boxes[s][3] - boxes[s][2]) * IMG_C;
}

// slot m's cell and channel (channels innermost); 0 if an earlier box has the cell
static inline i32
sparse_slot(i32 boxes[N_BOXES][4], i32 off[N_BOXES + 1], i32 m, i32 *k, i32 *cell_row, i32 *cell_col) {
    i32 s = 0, row0 = boxes[0][0], col0 = boxes[0][2], w = boxes[0][3] - boxes[0][2], m0 = 0;
    for (i32 b = 1; b < N_BOXES; b++)  // constant indices only: the boxes stay in registers, not local memory
        if (m >= off[b]) {
            s = b; row0 = boxes[b][0]; col0 = boxes[b][2]; w = boxes[b][3] - boxes[b][2]; m0 = off[b];
        }
    m -= m0;
    i32 cell = m / IMG_C;
    k[0] = m - cell * IMG_C;
    cell_row[0] = row0 + cell / w;
    cell_col[0] = col0 + cell % w;
    for (i32 t = 0; t < N_BOXES - 1; t++)
        if (t < s && cell_row[0] >= boxes[t][0] && cell_row[0] < boxes[t][1] &&
            cell_col[0] >= boxes[t][2] && cell_col[0] < boxes[t][3])
            return 0;
    return 1;
}

static inline i32 env_sparse_pixel_obs(EnvConfig *config, EnvObsRam *obs_ram,
                                       i32 agent_id, i32 *out_idx, f32 *out_val, i32 max_n) {
    PixelCtx c = pixel_ctx(obs_ram);
    i32 boxes[N_BOXES][4], off[N_BOXES + 1];
    sparse_boxes(c, boxes, off);
    i32 n = 0;
    for (i32 m = 0; m < off[N_BOXES] && n < max_n; m++) {
        i32 k, cell_row, cell_col;
        if (!sparse_slot(boxes, off, m, &k, &cell_row, &cell_col)) continue;
        out_idx[n] = (k * IMG_H + cell_row) * IMG_W + cell_col;
        out_val[n++] = pixel_at(c, k, cell_row, cell_col);
    }
    return n;
}

#ifdef __CUDACC__
#define ENV_HAS_SPARSE_PIXEL_OBS_WARP 1
__device__ __forceinline__ i32
env_sparse_pixel_obs_warp(EnvConfig *config, EnvObsRam *obs_ram, i32 agent_id,
                          i32 lane, i32 *out_idx, f32 *out_val, i32 max_n) {
    PixelCtx c = pixel_ctx(obs_ram);
    i32 boxes[N_BOXES][4], off[N_BOXES + 1];
    sparse_boxes(c, boxes, off);
    i32 n = 0;
    for (i32 m0 = 0; m0 < off[N_BOXES]; m0 += WARP_SIZE) {  // lanes on 32 slots, compacted in slot order
        i32 k, cell_row, cell_col;
        i32 keep = m0 + lane < off[N_BOXES] && sparse_slot(boxes, off, m0 + lane, &k, &cell_row, &cell_col);
        u32 kept = __ballot_sync(0xffffffffu, keep);
        i32 at = n + __popc(kept & ((1u << lane) - 1));
        if (keep && at < max_n) {
            out_idx[at] = (k * IMG_H + cell_row) * IMG_W + cell_col;
            out_val[at] = pixel_at(c, k, cell_row, cell_col);
        }
        n += __popc(kept);
    }
    __syncwarp();
    return mini(n, max_n);
}
#endif
#endif  // sparse
#else
static inline void env_ram_obs(EnvConfig *config, EnvObsRam *obs_ram, i32 agent_id, f32 *obs) {
    obs[0] = 2.f * obs_ram->ball_row / FRAME_H - 1.f;
    obs[1] = 2.f * obs_ram->ball_col / FRAME_W - 1.f;
    obs[2] = obs_ram->ball_vel_row / 3.f;
    obs[3] = obs_ram->ball_vel_col;
    obs[4] = 2.f * paddle_row_right(obs_ram->paddle_rom_y_right) / FRAME_H - 1.f;
    obs[5] = 2.f * obs_ram->paddle_row_left / FRAME_H - 1.f;
    obs[6] = (f32)obs_ram->score[1] / config->win_score;
    obs[7] = (f32)obs_ram->score[0] / config->win_score;
}
#endif

static inline void env_render(EnvConfig *config, EnvRam *ram) {  // braille: a cell's max shape id colors it
    PixelCtx c = pixel_ctx(&ram->obs);
    const i32 px = 2;  // frame pixels per dot side
    f32 row = px * floorf(ram->obs.ball_row / px + .5f), col = px * floorf(ram->obs.ball_col / px + .5f);
    i32 side = col > FRAME_W / 2;
    f32 col0 = PADDLE_COL(side), col1 = col0 + PADDLE_W;  // one braille cell wide
    i32 front = side ? ram->obs.ball_col <= col0 + 3 : ram->obs.ball_col >= col0 - 1;  // tick's hit window
    if (col + 2 * BALL_W > col0 && col < col1)  // kept out of the paddle's cells: in front while hittable
        col = front == side ? col0 - 2 * BALL_W : col1;
    f32 row_max = ram->obs.ball_phase > 0 ? FIELD_ROW0 : FIELD_ROW1;  // dot-aligned, 2 dots wide: square on TV
    f32 ball[4] = {clampf(row, FIELD_ROW0, row_max), clampf(row + BALL_H, FIELD_ROW0, row_max), col, col + 2 * BALL_W};
    for (i32 p = 0; p < 3; p++)
        for (i32 i = 0; i < 4; i++) c.ball[p][i] = ball[i];
    const f32 *bg = palette(FIELD);
    for (i32 r = 0; r * 4 * px < FRAME_H; r++) {
        printf("\033[48;2;%d;%d;%dm", (int)bg[0], (int)bg[1], (int)bg[2]);
        i32 fg_id = -1;
        for (i32 c0 = 0; c0 * 2 * px < FRAME_W; c0++) {
            i32 bits = 0, shape_max = 0;
            for (i32 sr = 0; sr < 4; sr++) {
                for (i32 sc = 0; sc < 2; sc++) {
                    for (i32 dr = 0; dr < px; dr++) {
                        for (i32 dc = 0; dc < px; dc++) {
                            i32 row = (4 * r + sr) * px + dr, col = (2 * c0 + sc) * px + dc;
                            i32 shape_id = row < FRAME_H && col < FRAME_W ? shape_at(c, row, col) : FIELD;
                            if (shape_id == FIELD) continue;
                            bits |= 1 << (sr < 3 ? sr + 3 * sc : 6 + sc);  // braille dot order
                            shape_max = maxi(shape_max, shape_id);
                        }
                    }
                }
            }
            if (!bits) { printf(" "); continue; }
            if (fg_id != shape_max) {
                const f32 *fg = palette(shape_max);
                printf("\033[38;2;%d;%d;%dm", (int)fg[0], (int)fg[1], (int)fg[2]);
                fg_id = shape_max;
            }
            printf("\xe2%c%c", 0xA0 | bits >> 6, 0x80 | (bits & 0x3F));
        }
        printf("\033[0m\n");
    }
}
