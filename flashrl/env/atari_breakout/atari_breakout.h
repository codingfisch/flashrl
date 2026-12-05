// Atari 2600 Breakout, lockstep-exact against ALE-v5 on every frame
// Frame order, RAM map, measurements: test/parity/ale/atari_rom.md, keep it in sync
// $Fxxx: ROM address, ramNN: ALE RAM byte, [M]: measured
#include "../core.h"

#ifndef N_DISC_CHOICES_0
#define N_DISC_CHOICES_0 4
#endif
#ifndef N_DISC_CHOICES_1
#define N_DISC_CHOICES_1 0
#endif
#define N_CONT_ACTS      0
#define N_AGENTS_PER_ENV 1
#define N_RANDS          1
#ifndef N_RAW_OBS
#define N_RAW_OBS          117  // 9 scalars + 108 bricks
#endif

#define FRAME_H               210
#define FRAME_W               160
#define TOP_WALL_ROW0          17
#define FIELD_ROW0             32  // below the top wall
#define FIELD_COL0              8  // between the side walls
#define FIELD_COL1            152
#define LEFT_FOOT_ROW1        196  // the side walls' colored feet, from PADDLE_ROW0
#define RIGHT_FOOT_ROW1       195

#define BALL_H                  4
#define BALL_W                  2
#define LIFE_LOSS_ROW         216  // [M] $F3DB: ram101 >= 208 at frame START
#define BALL_PARK_ROW       227.f  // pre-launch, below the field
#define BALL_LAST_ROW         195  // [M] cut mid-scanline ($F65D, $F5D0)
#define RENDER_SPLIT_ROW       92  // [M] drawn rows (the TIA's) gain +1 below
#define BALL_SPEED_ROW_MAX 3.375f  // [M] fastest row speed in $F7DC

#define BRICK_ROW0             57
#define BRICK_COL0              8
#define BRICK_H                 6
#define BRICK_W                 8
#define BRICK_ROW(ri)     (BRICK_ROW0 + (ri) * BRICK_H)
#define BRICK_COL(ci)     (BRICK_COL0 + (ci) * BRICK_W)
#define N_BRICK_ROWS            6
#define N_BRICK_COLS           18
#define FULL_BRICK_ROW    ((1u << N_BRICK_COLS) - 1)
#define BRICK_HIT_ROW_ORIGIN   58  // [M] $F4C8
#define BRICK_HIT_COL_ORIGIN    8  // [M] $F4E2
#define BRICK_TOPWALL_ROW      48  // [M] $F4AD: rows above take the top-wall path

#define PADDLE_ROW0           189
#define PADDLE_H                4
#define PADDLE_W               16
#define PADDLE_W_NARROW        12  // [M] from a top-wall hit ($F4B1) to a life loss
#define PADDLE_COL_INIT        99
#define PADDLE_TARGET_INIT     44  // [M] ALE resets with ram70 = 88
#define PADDLE_RAW_TO_COL     (-47)  // [M] paddle_col = ram72 - 47
#define PADDLE_RAW_MIN         55
#define PADDLE_RAW_MAX        191
#define PADDLE_DELTA        23000  // [M] ALE's paddle resistance step (ale_state.hpp)
#define PADDLE_RES_MIN      27450  // the clamps are OFF the step lattice
#define PADDLE_RES_MAX     790196
#define PADDLE_RES_INIT    408823

#define SCORE_ROW               5
#define PLAYER_COL            136
#define N_DIGITS                4  // PixelCtx.digit: lives, ones, tens, hundreds
#define DIGIT_COL(i)      ((i) ? 36 + (3 - (i)) * 16 : 100)
#define DIGIT_W                 3
#define DIGIT_H                 5
#define DIGIT_SCALE_H           2
#define DIGIT_SCALE_W           4

#define LIVES_INIT           5
#define MAX_SCORE             864  // two full walls: the ROM refills once, at WALL_SCORE
#define WALL_SCORE            432
#define SPEED_LEVEL_MAX        12  // [M] $F47F caps the paddle-hit counter

#define PLAYER_GLYPH 10  // after digits 0-9: the player-1 indicator, a left-aligned bar
static inline i32 digit_pixel(i32 digit, i32 row, i32 col) {  // statics are function-local for CUDA
    static const char glyphs[DIGIT_H][44] = {"### .#. ### ### #.# ### #.. ### ### ### #..",
                                             "#.# .#. ..# ..# #.# #.. #.. ..# #.# #.# #..",
                                             "#.# .#. ### .## ### ### ### ..# ### ### #..",
                                             "#.# .#. #.. ..# ..# ..# #.# ..# #.# ..# #..",
                                             "### .#. ### ### ..# ### ### ..# ### ..# #.."};
    return glyphs[row][4 * digit + col] == '#';
}

enum { BLACK, GRAY, TEAL, RED, BRICK };  // BRICK + brick row
static inline const f32 *palette(i32 shape_id) {
    static const f32 rgb[9][3] = {{0, 0, 0}, {142, 142, 142}, {66, 158, 130}, {200, 72, 72}, {198, 108, 58},
                                  {180, 122, 48}, {162, 162, 42}, {72, 160, 72}, {66, 72, 200}};
    return rgb[shape_id - (shape_id >= BRICK)];  // brick row 0 is RED
}

typedef struct {
    i32 frameskip_min, frameskip_max;
    f32 repeat_action_probability;
    i32 fire_reset, max_episode_frames;
    i32 episodic_life;  // done on every life loss, but reset only at game over (Baselines' EpisodicLifeEnv)
} EnvConfig;

typedef struct {
    f32 ball_row, ball_col, ball_vel_row, ball_vel_col;  // LINEAR rows (ram101 + 8)
    i32 paddle_res, frame_count;  // ALE's analog paddle resistance; ram90 (& 3 picks the serve)
    u32 bricks[N_BRICK_ROWS];  // bit ci: brick (row, ci) stands
    i16 score, hud_score, paddle_raw;  // paddle_raw: ram72
    u8 lives, hud_lives, pre_launch, paddle_w;
    u8 refill_pending, ball_row_frac, ball_col_frac;  // ram94 bit 7: rebuild the wall next frame; ram102/100
    u8 paddle_target, brick_lock, speed_level;  // ram70 / 2; ram107 bit 7; ram107 bits 0-5
    u8 last_hit_offset;  // ram109 (0 or 2)
} EnvObsRam;

typedef struct {
    EnvObsRam obs;
    i32 last_applied_action;
    u32 step, n_frames;
} EnvRam;
#define N_RAM_OBS_BYTES ((i32)sizeof(EnvObsRam))
#define N_RAM_BYTES     ((i32)sizeof(EnvRam))

static inline i32 ram70_for(i32 res) {  // [M] paddle resistance -> ram70
    static const u8 ram70[101] = {  // 3 lattices of step PADDLE_DELTA, from RES_MIN, RES_MAX, RES_INIT
        0, 0, 0, 0, 0, 0, 0, 0, 0, 12, 12, 16, 18, 18, 22, 24, 24, 26, 28, 30, 32, 34, 34, 38, 40,
        40, 44, 46, 46, 48, 50, 52, 54, 56, 58, 60, 62, 64, 66, 68, 68, 72, 74, 74, 76, 80, 80, 82,
        84, 86, 88, 90, 92, 94, 96, 98, 100, 102, 104, 106, 108, 108, 112, 114, 114, 116, 120, 120,
        122, 126, 126, 128, 130, 132, 134, 136, 138, 140, 142, 144, 146, 148, 150, 152, 154, 154,
        158, 160, 160, 164, 166, 166, 168, 172, 172, 174, 178, 178, 180, 182, 184
    };
    i32 d = res - PADDLE_RES_MIN, step = d / PADDLE_DELTA, r = d - step * PADDLE_DELTA;
    return ram70[3 * step + (r == 0 ? 0 : r == (PADDLE_RES_MAX - PADDLE_RES_MIN) % PADDLE_DELTA ? 1 : 2)];
}

static inline void speed_lookup(i32 speed_level, i32 hit_offset, f32 *row_speed, f32 *col_speed) {
    static const f32 speeds[20] = {1.5f, 1, 1, 1.5f,  1.5f, 2, .5f, 2,  2, 1, 2, 1,  2, 2, 2, 2,
                                   2, 3.375f, 2, 3.375f};
    i32 y = (speed_level & 0x3C) + hit_offset;  // $F7DC via sub_F6A8: (ram107 & 0x3C) + ram109
    col_speed[0] = speeds[y]; row_speed[0] = speeds[y + 1];
}

static inline i32 drawn_row(f32 row) { i32 r = row + .5f; return r + (r >= RENDER_SPLIT_ROW); }

static inline i32 paddle_col(const EnvObsRam *obs_ram) { return obs_ram->paddle_raw + PADDLE_RAW_TO_COL; }

static inline i32 fixed_step(f32 vel, u8 *frac) {  // an axis of the ROM's 16-bit accumulator
    i32 whole = (i32)floorf(vel), f = frac[0] + lrintf((vel - whole) * 256.f);
    frac[0] = f & 0xFF;
    return whole + (f > 0xFF);
}

static inline i32 brick_at(const EnvObsRam *obs_ram, i32 ri, i32 ci) { return obs_ram->bricks[ri] >> ci & 1; }

static inline i32 touches_brick(const EnvObsRam *obs_ram, i32 row0, i32 col0) {  // TIA latch: any brick
    i32 c0 = col0 - BRICK_COL0, c1 = c0 + BALL_W - 1, ci0 = maxi(c0, 0) / BRICK_W;
    u32 cols = c1 < 0 || ci0 >= N_BRICK_COLS ? 0 : (2u << mini(c1 / BRICK_W, N_BRICK_COLS - 1)) - (1u << ci0);
    u32 rows = 0;
    for (i32 ri = 0; ri < N_BRICK_ROWS; ri++)  // linear: row 92 is drawn at 92 either way
        if (row0 + BALL_H > BRICK_ROW(ri) && row0 < BRICK_ROW(ri) + BRICK_H) rows |= obs_ram->bricks[ri];
    return (rows & cols) != 0;
}

static inline f32 tick(EnvConfig *config, EnvRam *ram, i32 action) {  // 0 NOOP, 1 FIRE, 2 RIGHT, 3 LEFT
    EnvObsRam *obs_ram = &ram->obs;
    f32 reward = .0f;
    obs_ram->hud_score = obs_ram->score;  // [M] the HUD lags one frame
    obs_ram->hud_lives = obs_ram->lives;
    i32 launch = obs_ram->pre_launch && (action == 1 || (config->fire_reset && action >= 0));
    if (launch) {  // fire_reset: any action serves
        static const f32 serve_col[4] = {78.f, 80.f, 142.f, 16.f}, serve_vel_col[4] = {-1.f, 1.f, -1.f, 1.f};
        i32 serve = obs_ram->frame_count & 3;  // [M] ram90 & 3 picks one of four serves
        obs_ram->ball_row = 121.f;
        obs_ram->ball_col = serve_col[serve];
        obs_ram->ball_vel_row = 1.f;  // until the first paddle hit
        obs_ram->ball_vel_col = serve_vel_col[serve];
        obs_ram->pre_launch = 0;  // [M] $F401-$F418: the fractions carry over
    }
    i32 refill = obs_ram->refill_pending;  // $F41E: refill frames skip collisions, not the move
    if (refill) {
        obs_ram->refill_pending = 0;
        for (i32 ri = 0; ri < N_BRICK_ROWS; ri++) obs_ram->bricks[ri] = FULL_BRICK_ROW;
    }
    i32 in_play = !obs_ram->pre_launch, lost = in_play && obs_ram->ball_row >= LIFE_LOSS_ROW;
    if (lost) {  // $F3D7-$F3F1
        obs_ram->lives--;  // sub_F1E1: the ball stays put, the fractions survive
        obs_ram->paddle_w = PADDLE_W;  // sub_F1E1 clears ram97
        if (obs_ram->lives > 0) {
            obs_ram->pre_launch = 1;
            obs_ram->ball_row = BALL_PARK_ROW;
            obs_ram->speed_level = 0;
            obs_ram->brick_lock = 0;
        }
    }
    if (in_play && !lost && !refill) {
        if (obs_ram->ball_row <= FIELD_ROW0) {
            obs_ram->brick_lock = 0;  // $F4BE AND #$3F
            obs_ram->paddle_w = PADDLE_W_NARROW;  // $F4B1 STA ram97 = #$80
            obs_ram->ball_vel_row = fabsf(obs_ram->ball_vel_row);
        }
        i32 row0 = obs_ram->ball_row, col0 = obs_ram->ball_col;
        static const i32 brick_value[N_BRICK_ROWS] = {7, 7, 4, 4, 1, 1};  // [M]
        if (!obs_ram->brick_lock && row0 >= BRICK_TOPWALL_ROW) {  // $F4AB-$F502
            i32 ri = maxi(row0 - BRICK_HIT_ROW_ORIGIN, 0) / BRICK_H;  // ONE cell, from the ball's origin
            i32 carry = ri == 0;  // $F4D8-$F4E2: makes row 0 read a pixel further left
            i32 ci = mini(maxi(col0 - BRICK_HIT_COL_ORIGIN - carry, 0) / BRICK_W, N_BRICK_COLS - 1);
            // $F4A4 BIT CXBLPF: gated on touching ANY brick, breaks the ORIGIN cell's
            u32 col_bits = 0;  // static indices keep bricks in registers
            for (i32 r = 0; r < N_BRICK_ROWS; r++) col_bits |= (obs_ram->bricks[r] >> ci & 1) << r;
            if (col_bits >> ri & 1 && touches_brick(obs_ram, row0, col0)) {
                for (i32 r = 0; r < N_BRICK_ROWS; r++) obs_ram->bricks[r] &= r == ri ? ~(1u << ci) : ~0u;
                obs_ram->score += brick_value[ri];
                reward += brick_value[ri];
                obs_ram->brick_lock = 1;  // $F540, ram107 bit 7: one brick per trip
                if (ri < 3) {
                    obs_ram->speed_level = 0x10;  // $F51E-$F528 forces the COUNTER past the cap
                    obs_ram->last_hit_offset = 0;
                }
                f32 row_speed, col_speed;
                speed_lookup(obs_ram->speed_level, obs_ram->last_hit_offset, &row_speed, &col_speed);
                obs_ram->ball_vel_row = copysignf(row_speed, -obs_ram->ball_vel_row);  // [M] no side hits
                obs_ram->ball_vel_col = copysignf(col_speed, obs_ram->ball_vel_col);
            }
        }
        i32 paddle_left = paddle_col(obs_ram);  // last frame's ($F42A-$F542 precede $F58D)
        if (obs_ram->ball_vel_row > .0f && obs_ram->ball_row + BALL_H >= PADDLE_ROW0  // drawn rows decide
                && drawn_row(obs_ram->ball_row) < PADDLE_ROW0 + PADDLE_H
                && obs_ram->ball_col + BALL_W > paddle_left
                && obs_ram->ball_col < paddle_left + obs_ram->paddle_w) {
            i32 hit_off = paddle_left + (obs_ram->paddle_w >> 1) - 2 - (i32)obs_ram->ball_col;
            if (hit_off == 0) obs_ram->ball_col += obs_ram->ball_vel_col < .0f ? 4.f : -4.f;  // $F440-$F44B
            i32 dist = clampi(maxi(hit_off, -hit_off), 1, 8);
            obs_ram->last_hit_offset = ((dist + 3) & 4) >> 1;  // $F438-$F479: alternates in BLOCKS OF FOUR
            obs_ram->brick_lock = 0;  // $F47D AND #$3F
            obs_ram->speed_level += obs_ram->speed_level < SPEED_LEVEL_MAX;
            f32 row_speed, col_speed;
            speed_lookup(obs_ram->speed_level, obs_ram->last_hit_offset, &row_speed, &col_speed);
            obs_ram->ball_vel_row = -row_speed;
            obs_ram->ball_vel_col = hit_off & 0x80 ? col_speed : -col_speed;  // $F44F-$F453: offset bit 7
            if (obs_ram->score == WALL_SCORE) obs_ram->refill_pending = 1;  // $F494-$F4A2: EXACTLY 432
        }
        if (obs_ram->ball_col < FIELD_COL0)  // $F542, after the paddle; no clamp: ball_col reaches 6..154
            obs_ram->ball_vel_col = fabsf(obs_ram->ball_vel_col);
        if (obs_ram->ball_col + BALL_W > FIELD_COL1)
            obs_ram->ball_vel_col = -fabsf(obs_ram->ball_vel_col);
    }
    if (in_play && !lost && !launch) {
        obs_ram->ball_row += fixed_step(obs_ram->ball_vel_row, &obs_ram->ball_row_frac);
        obs_ram->ball_col += fixed_step(obs_ram->ball_vel_col, &obs_ram->ball_col_frac);
    }
    i32 t1 = 2 * obs_ram->paddle_target + 0x14;  // $F6E9-$F706, after collisions: ram72 eases to LAST frame's
    i32 t2 = ((t1 & 0xFF) ^ 0xFF) + obs_ram->paddle_raw + (t1 > 0xFF);
    obs_ram->paddle_raw = clampi(((t2 & 0xFF) >> 1) | ((t2 > 0xFF) << 7), PADDLE_RAW_MIN, PADDLE_RAW_MAX);
    i32 delta = PADDLE_DELTA * ((action == 3) - (action == 2));
    obs_ram->paddle_res = clampi(obs_ram->paddle_res + delta, PADDLE_RES_MIN, PADDLE_RES_MAX);
    obs_ram->paddle_target = ram70_for(obs_ram->paddle_res) / 2;
    obs_ram->frame_count++;  // the serve reads ram90 BEFORE this frame's increment
    return reward;
}

static inline f32 tick_rand(f32 seed, i32 tick_idx) {  // index 0: frameskip, 1..fs: sticky actions
    u32 h = (u32)(seed * 16777216.f) + 0x9E3779B9u * (u32)(tick_idx + 1);
    h ^= h >> 16; h *= 0x7feb352du;
    h ^= h >> 15; h *= 0x846ca68bu;
    h ^= h >> 16;
    return (h >> 8) * (1.f / 16777216.f);
}

static inline void env_reset(EnvConfig *config, EnvRam *ram, f32 *rand) {
    *ram = (EnvRam){0};
    EnvObsRam *obs_ram = &ram->obs;
    obs_ram->ball_row = BALL_PARK_ROW;
    obs_ram->ball_col = 78.f;
    obs_ram->ball_vel_row = 1.f;
    obs_ram->ball_vel_col = -1.f;
    obs_ram->paddle_res = PADDLE_RES_INIT;
    for (i32 ri = 0; ri < N_BRICK_ROWS; ri++) obs_ram->bricks[ri] = FULL_BRICK_ROW;
    obs_ram->paddle_raw = PADDLE_COL_INIT - PADDLE_RAW_TO_COL;
    obs_ram->lives = obs_ram->hud_lives = LIVES_INIT;
    obs_ram->pre_launch = 1;
    obs_ram->paddle_w = PADDLE_W;
    obs_ram->paddle_target = PADDLE_TARGET_INIT;
    ram->last_applied_action = -1;  // ALE's NOOP until the first action: sticky actions can repeat it
}

static inline void
env_step(EnvConfig *config, EnvRam *ram, f32 *act, f32 *rand, f32 *reward, i8 *done, f32 *metrics) {
    EnvObsRam *obs_ram = &ram->obs;
    i32 lo = config->frameskip_min, hi = config->frameskip_max, prev_lives = obs_ram->lives;
    i32 fs = mini(lo + (i32)((hi - lo) * tick_rand(rand[0], 0)), hi - 1);
    reward[0] = .0f;
    for (i32 i = 0; i < fs && obs_ram->lives > 0; i++) {
        if (tick_rand(rand[0], i + 1) >= config->repeat_action_probability)
            ram->last_applied_action = act[0];
        reward[0] += tick(config, ram, ram->last_applied_action);
        ram->n_frames++;
    }
    ram->step++;
    i32 game_over = obs_ram->lives <= 0
                    || (config->max_episode_frames > 0 && ram->n_frames >= (u32)config->max_episode_frames);
    done[0] = game_over || (config->episodic_life && obs_ram->lives < prev_lives);
    metrics[0] = done[0] ? obs_ram->score : NAN;
    if (game_over) env_reset(config, ram, rand);
}

typedef struct {  // shapes in frame pixels, clipped to the field; boxes are [row0, row1) x [col0, col1)
    i32 ball[4], ball_cut_col1;  // ball_cut_col1: where row BALL_LAST_ROW ends
    i32 paddle_col0, paddle_col1;
    i32 digit[N_DIGITS];  // < 0 undrawn
    const u32 *bricks;  // 0: the full wall
} PixelCtx;

static inline void hud_digits(const EnvObsRam *obs_ram, i32 *digit) {
    i32 s = obs_ram->hud_score;
    digit[0] = obs_ram->hud_lives % 10; digit[1] = s % 10; digit[2] = (s / 10) % 10; digit[3] = s / 100;
}

static inline PixelCtx pixel_ctx(const EnvObsRam *obs_ram) {  // by value: a pointer puts it in local memory
    PixelCtx c;
    i32 row0 = (i32)(obs_ram->ball_row + .5f), col0 = (i32)floorf(obs_ram->ball_col);
    c.ball_cut_col1 = row0 & 1 ? 46 : 56;  // [M] by the ball row's parity
    row0 += row0 > RENDER_SPLIT_ROW;  // drawn rows: five when the ball straddles the split (92 drawn twice)
    i32 row1 = mini(drawn_row(obs_ram->ball_row + (BALL_H - 1)), BALL_LAST_ROW) + 1;
    c.ball[0] = maxi(row0, FIELD_ROW0);
    c.ball[1] = obs_ram->pre_launch ? c.ball[0] : row1;
    c.ball[2] = maxi(col0, FIELD_COL0);
    c.ball[3] = mini(col0 + BALL_W, FIELD_COL1);
    c.paddle_col0 = maxi(paddle_col(obs_ram), FIELD_COL0);  // the side walls are in front
    c.paddle_col1 = mini(paddle_col(obs_ram) + obs_ram->paddle_w, FIELD_COL1);
    hud_digits(obs_ram, c.digit);
    c.bricks = obs_ram->bricks;
    return c;
}

static inline i32 ball_shape(i32 row) {  // [M] the ball's color by drawn row
    if (row < BRICK_ROW0) return GRAY;
    if (row < BRICK_ROW(N_BRICK_ROWS)) return BRICK + (row - BRICK_ROW0) / BRICK_H;
    return RED;
}

static inline i32 ball_col1(PixelCtx c, i32 row) {
    return row == BALL_LAST_ROW ? mini(c.ball[3], c.ball_cut_col1) : c.ball[3];
}

static inline i32 in_box(i32 row, i32 col, i32 row0, i32 row1, i32 col0, i32 col1) {
    return row >= row0 && row < row1 && col >= col0 && col < col1;
}

static inline i32 in_digit(i32 digit, i32 row, i32 col, i32 col0) {
    i32 i = (row - SCORE_ROW) / DIGIT_SCALE_H, j = (col - col0) / DIGIT_SCALE_W;
    if (row < SCORE_ROW || col < col0 || i >= DIGIT_H || j >= DIGIT_W) return 0;
    return digit_pixel(digit, i, j);
}

static inline i32 shape_at(PixelCtx c, i32 row, i32 col) {  // front to back
    if (in_digit(PLAYER_GLYPH, row, col, PLAYER_COL)) return GRAY;
    for (i32 i = 0; i < N_DIGITS; i++)
        if (c.digit[i] >= 0 && in_digit(c.digit[i], row, col, DIGIT_COL(i))) return GRAY;
    if (in_box(row, col, PADDLE_ROW0, RIGHT_FOOT_ROW1, FIELD_COL1, FRAME_W)) return RED;
    if (in_box(row, col, PADDLE_ROW0, LEFT_FOOT_ROW1, 0, FIELD_COL0)) return TEAL;
    i32 walls = row >= TOP_WALL_ROW0 && row < PADDLE_ROW0;
    if (walls && (row < FIELD_ROW0 || col < FIELD_COL0 || col >= FIELD_COL1)) return GRAY;
    if (in_box(row, col, c.ball[0], c.ball[1], c.ball[2], ball_col1(c, row))) return ball_shape(row);
    if (in_box(row, col, PADDLE_ROW0, PADDLE_ROW0 + PADDLE_H, c.paddle_col0, c.paddle_col1)) return RED;
    i32 ri = (row - BRICK_ROW0) / BRICK_H, ci = (col - BRICK_COL0) / BRICK_W;
    i32 in_wall = row >= BRICK_ROW0 && col >= BRICK_COL0 && ri < N_BRICK_ROWS && ci < N_BRICK_COLS;
    return in_wall && (!c.bricks || c.bricks[ri] >> ci & 1) ? BRICK + ri : BLACK;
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
    i32 i0 = clampi(row0 / DIGIT_SCALE_H, 0, DIGIT_H);  // only the glyph pixels that overlap the cell
    i32 i1 = clampi((row0 + PIXEL_SCALE + DIGIT_SCALE_H - 1) / DIGIT_SCALE_H, 0, DIGIT_H);
    i32 j0 = clampi(col0 / DIGIT_SCALE_W, 0, DIGIT_W);
    i32 j1 = clampi((col0 + PIXEL_SCALE + DIGIT_SCALE_W - 1) / DIGIT_SCALE_W, 0, DIGIT_W);
    f32 cov = .0f;
    for (i32 i = i0; i < i1; i++) {
        for (i32 j = j0; j < j1; j++) {
            i32 row = SCORE_ROW + i * DIGIT_SCALE_H, col = digit_col + j * DIGIT_SCALE_W;
            if (digit_pixel(digit, i, j))
                cov += coverage(row, row + DIGIT_SCALE_H, col, col + DIGIT_SCALE_W, cell_row, cell_col);
        }
    }
    return cov;
}

static inline f32 shade(i32 shape_id, i32 k) {
    const f32 *c = palette(shape_id);
    return IMG_C == 3 ? c[k] : .299f * c[0] + .587f * c[1] + .114f * c[2];
}

static inline f32
behind_ball(PixelCtx c, f32 ball_cov, i32 row0, i32 row1, i32 col0, i32 col1, i32 cell_row, i32 cell_col) {
    f32 cov = coverage(row0, row1, col0, col1, cell_row, cell_col);
    if (ball_cov > .0f && cov > .0f)
        cov -= coverage(maxi(row0, c.ball[0]), mini(row1, c.ball[1]), maxi(col0, c.ball[2]),
                        mini(col1, c.ball[3]), cell_row, cell_col);
    return cov;
}

static inline f32 pixel_at(PixelCtx c, i32 k, i32 cell_row, i32 cell_col) {  // area-exact: disjoint, on black
    f32 gray = coverage(TOP_WALL_ROW0, FIELD_ROW0, 0, FRAME_W, cell_row, cell_col) +
               coverage(FIELD_ROW0, PADDLE_ROW0, 0, FIELD_COL0, cell_row, cell_col) +
               coverage(FIELD_ROW0, PADDLE_ROW0, FIELD_COL1, FRAME_W, cell_row, cell_col);
    if (cell_row <= (SCORE_ROW + DIGIT_H * DIGIT_SCALE_H) / PIXEL_SCALE) {
        gray += digit_coverage(PLAYER_GLYPH, PLAYER_COL, cell_row, cell_col);
        for (i32 i = 0; i < N_DIGITS; i++)
            if (c.digit[i] >= 0) gray += digit_coverage(c.digit[i], DIGIT_COL(i), cell_row, cell_col);
    }
    f32 teal = coverage(PADDLE_ROW0, LEFT_FOOT_ROW1, 0, FIELD_COL0, cell_row, cell_col);
    f32 v = shade(GRAY, k) * gray + shade(TEAL, k) * teal;
    f32 ball_cov = coverage(c.ball[0], c.ball[1], c.ball[2], c.ball[3], cell_row, cell_col);
    for (i32 row = c.ball[0]; ball_cov > .0f && row < c.ball[1]; row++) {
        f32 cov = coverage(row, row + 1, c.ball[2], ball_col1(c, row), cell_row, cell_col);
        v += shade(ball_shape(row), k) * cov;
    }
    f32 red = coverage(PADDLE_ROW0, RIGHT_FOOT_ROW1, FIELD_COL1, FRAME_W, cell_row, cell_col) +
              behind_ball(c, ball_cov, PADDLE_ROW0, PADDLE_ROW0 + PADDLE_H,
                          c.paddle_col0, c.paddle_col1, cell_row, cell_col);
    v += shade(RED, k) * red;
    i32 ri0 = maxi((cell_row * PIXEL_SCALE - BRICK_ROW0) / BRICK_H, 0);
    i32 ri1 = mini(((cell_row + 1) * PIXEL_SCALE - BRICK_ROW0) / BRICK_H, N_BRICK_ROWS - 1);
    i32 ci0 = maxi((cell_col * PIXEL_SCALE - BRICK_COL0) / BRICK_W, 0);
    i32 ci1 = mini(((cell_col + 1) * PIXEL_SCALE - BRICK_COL0) / BRICK_W, N_BRICK_COLS - 1);
    for (i32 ri = ri0; ri <= ri1; ri++) {
        f32 cov = .0f;
        for (i32 ci = ci0; ci <= ci1; ci++)
            if (!c.bricks || c.bricks[ri] >> ci & 1)
                cov += behind_ball(c, ball_cov, BRICK_ROW(ri), BRICK_ROW(ri) + BRICK_H,
                                   BRICK_COL(ci), BRICK_COL(ci) + BRICK_W, cell_row, cell_col);
        v += shade(BRICK + ri, k) * cov;
    }
    return v / 127.5f - 1.f;
}

#define ENV_HAS_PIXEL_OBS 1
static inline void
env_pixel_obs(EnvConfig *config, EnvObsRam *obs_ram, i32 agent_id, i32 pixel_idx, f32 *obs) {
    i32 k = pixel_idx / (IMG_H * IMG_W), idx = pixel_idx % (IMG_H * IMG_W);
    obs[0] = pixel_at(pixel_ctx(obs_ram), k, idx / IMG_W, idx % IMG_W);
}

// ball and paddle cells only; HUD digits and removed bricks overlay the full wall (env/common.h)
#define SPAN_CELLS(len) (((len) + PIXEL_SCALE - 1) / PIXEL_SCALE + 1)  // len pixels at any offset
#define BOX_CELLS(h, w) (SPAN_CELLS(h) * SPAN_CELLS(w))
#define MAX_BOX_CELLS (BOX_CELLS(BALL_H + 1, BALL_W) + BOX_CELLS(PADDLE_H, PADDLE_W))
#if MAX_BOX_CELLS * IMG_C <= 256
#define ENV_HAS_SPARSE_PIXEL_OBS 1
#define MAX_SPARSE_PIXEL_OBS (MAX_BOX_CELLS * IMG_C)
#define N_BOXES 2
#define ENV_HAS_OVERLAY_OBS 1
#define BRICK_GROUP     4                     // a brick overlay: this many columns of one brick row
#define GROUPS_PER_ROW  ((N_BRICK_COLS + BRICK_GROUP - 1) / BRICK_GROUP)
#define N_BRICK_GROUPS  (N_BRICK_ROWS * GROUPS_PER_ROW)
#define N_OVERLAYS      (N_DIGITS + N_BRICK_GROUPS)  // PixelCtx.digit's, then one per brick group
#define BRICK_OVERLAY0  40  // digit i's row: 10 * i + digit; group g's: this + (g << BRICK_GROUP)
#define N_OVERLAY_ROWS  (BRICK_OVERLAY0 + (N_BRICK_GROUPS << BRICK_GROUP))  // + its removed bricks' mask

static inline PixelCtx background_ctx(const EnvObsRam *obs_ram) {  // no ball or paddle; 0: full wall, no HUD
    PixelCtx c = {0};
    for (i32 i = 0; i < N_DIGITS; i++) c.digit[i] = -1;
    c.bricks = obs_ram ? obs_ram->bricks : 0;
    if (obs_ram) hud_digits(obs_ram, c.digit);
    return c;
}

static inline void env_overlay_rows(EnvConfig *config, EnvObsRam *obs_ram, i32 agent_id, i32 *rows) {
    hud_digits(obs_ram, rows);
    for (i32 i = 0; i < N_DIGITS; i++) rows[i] += 10 * i;
    for (i32 g = 0; g < N_BRICK_GROUPS; g++) {  // a group without removed bricks has none (the background's)
        i32 ri = g / GROUPS_PER_ROW, ci = g % GROUPS_PER_ROW * BRICK_GROUP;
        u32 removed = (~obs_ram->bricks[ri] & FULL_BRICK_ROW) >> ci & ((1u << BRICK_GROUP) - 1);
        rows[N_DIGITS + g] = removed ? BRICK_OVERLAY0 + (g << BRICK_GROUP) + (i32)removed : -1;
    }
}

static inline void env_overlay_pixel(EnvConfig *config, i32 row, i32 pixel_idx, f32 *obs) {
    i32 k = pixel_idx / (IMG_H * IMG_W), idx = pixel_idx % (IMG_H * IMG_W);
    PixelCtx c = background_ctx(0);
    if (row < BRICK_OVERLAY0) c.digit[row / 10] = row % 10;
    obs[0] = pixel_at(c, k, idx / IMG_W, idx % IMG_W);
    if (row >= BRICK_OVERLAY0) {  // the full wall but the group's removed bricks
        i32 g = (row - BRICK_OVERLAY0) >> BRICK_GROUP, removed = row - BRICK_OVERLAY0 - (g << BRICK_GROUP);
        i32 ri = g / GROUPS_PER_ROW, ci = g % GROUPS_PER_ROW * BRICK_GROUP;
        f32 cov = .0f;
        for (; removed && ci < N_BRICK_COLS; ci++, removed >>= 1)
            if (removed & 1) cov += coverage(BRICK_ROW(ri), BRICK_ROW(ri) + BRICK_H, BRICK_COL(ci),
                                             BRICK_COL(ci) + BRICK_W, idx / IMG_W, idx % IMG_W);
        obs[0] -= shade(BRICK + ri, k) / 127.5f * cov;
    }
}

static inline void
env_pixel_background(EnvConfig *config, EnvObsRam *obs_ram, i32 agent_id, i32 pixel_idx, f32 *obs) {
    i32 k = pixel_idx / (IMG_H * IMG_W), idx = pixel_idx % (IMG_H * IMG_W);
    obs[0] = pixel_at(background_ctx(obs_ram), k, idx / IMG_W, idx % IMG_W);
}

static inline void cell_span(f32 pos0, f32 pos1, i32 max_cells, i32 *c0, i32 *c1) {  // under [pos0, pos1)
    c0[0] = clampi((i32)floorf(pos0 / PIXEL_SCALE), 0, max_cells);
    c1[0] = pos1 > pos0 ? clampi((i32)ceilf(pos1 / PIXEL_SCALE), c0[0], max_cells) : c0[0];
}

// {row0, row1, col0, col1} cell boxes; off: each box's first slot, a slot being one (cell, channel)
static inline void sparse_boxes(PixelCtx c, i32 boxes[N_BOXES][4], i32 off[N_BOXES + 1]) {
    cell_span(c.ball[0], c.ball[1], IMG_H, &boxes[0][0], &boxes[0][1]);
    cell_span(c.ball[2], c.ball[3], IMG_W, &boxes[0][2], &boxes[0][3]);
    cell_span(PADDLE_ROW0, PADDLE_ROW0 + PADDLE_H, IMG_H, &boxes[1][0], &boxes[1][1]);
    cell_span(c.paddle_col0, c.paddle_col1, IMG_W, &boxes[1][2], &boxes[1][3]);
    off[0] = 0;
    for (i32 s = 0; s < N_BOXES; s++)
        off[s + 1] = off[s] + (boxes[s][1] - boxes[s][0]) * (boxes[s][3] - boxes[s][2]) * IMG_C;
}

// slot m's cell and channel (channels innermost); 0 if the ball's box has the cell
static inline i32
sparse_slot(i32 boxes[N_BOXES][4], i32 off[N_BOXES + 1], i32 m, i32 *k, i32 *cell_row, i32 *cell_col) {
    i32 s = m >= off[1], row0 = s ? boxes[1][0] : boxes[0][0], col0 = s ? boxes[1][2] : boxes[0][2];
    i32 w = s ? boxes[1][3] - boxes[1][2] : boxes[0][3] - boxes[0][2];  // constant indices: in registers
    m -= s ? off[1] : 0;
    i32 cell = m / IMG_C;
    k[0] = m - cell * IMG_C;
    cell_row[0] = row0 + cell / w;
    cell_col[0] = col0 + cell % w;
    return !s || !(cell_row[0] >= boxes[0][0] && cell_row[0] < boxes[0][1] &&
                   cell_col[0] >= boxes[0][2] && cell_col[0] < boxes[0][3]);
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
    obs[2] = obs_ram->ball_vel_row / BALL_SPEED_ROW_MAX;
    obs[3] = obs_ram->ball_vel_col / 2.f;
    obs[4] = 2.f * paddle_col(obs_ram) / FRAME_W - 1.f;
    obs[5] = 2.f * (obs_ram->paddle_res - PADDLE_RES_MIN) / (PADDLE_RES_MAX - PADDLE_RES_MIN) - 1.f;
    obs[6] = obs_ram->paddle_w == PADDLE_W_NARROW;
    obs[7] = (f32)obs_ram->score / MAX_SCORE;
    obs[8] = (f32)obs_ram->lives / LIVES_INIT;
    for (i32 ri = 0; ri < N_BRICK_ROWS; ri++)
        for (i32 ci = 0; ci < N_BRICK_COLS; ci++)
            obs[9 + ri * N_BRICK_COLS + ci] = !brick_at(obs_ram, ri, ci);
}
#endif

static inline void env_render(EnvConfig *config, EnvRam *ram) {  // sextants: a cell's first lit dot colors it
    PixelCtx c = pixel_ctx(&ram->obs);
    const i32 px = 2, h = 3 * px, w = 2 * px, phase = BRICK_ROW0 % h;  // dots as tall as bricks, aligned
    i32 row = px * (i32)floorf((drawn_row(ram->obs.ball_row) + phase) / (f32)px + .5f) - phase;
    i32 col = px * (i32)floorf(ram->obs.ball_col / px + .5f);  // the ball dot-aligned: constant size
    c.ball[0] = maxi(row, FIELD_ROW0);
    c.ball[1] = ram->obs.pre_launch ? c.ball[0] : maxi(mini(row + BALL_H, BALL_LAST_ROW + 1), c.ball[0]);
    c.ball[2] = maxi(col, FIELD_COL0);
    c.ball[3] = mini(col + BALL_W, FIELD_COL1);
    for (i32 r = 1; r * h - phase < LEFT_FOOT_ROW1; r++) {
        printf("\033[48;2;0;0;0m");
        const f32 *fg = 0;
        for (i32 c0 = 0; c0 * w < FRAME_W; c0++) {
            i32 bits = 0;
            const f32 *rgb = 0;
            for (i32 dot = 0; dot < 6; dot++) {
                for (i32 dr = 0; dr < px; dr++) {
                    for (i32 dc = 0; dc < px; dc++) {
                        i32 row = r * h - phase + dot / 2 * px + dr, col = c0 * w + dot % 2 * px + dc;
                        i32 shape_id = row >= 0 && row < FRAME_H ? shape_at(c, row, col) : BLACK;
                        if (shape_id == BLACK) continue;
                        if (!bits) rgb = palette(shape_id);
                        bits |= 1 << dot;
                    }
                }
            }
            if (!bits) { printf(" "); continue; }
            if (fg != rgb) {
                printf("\033[38;2;%d;%d;%dm", (int)rgb[0], (int)rgb[1], (int)rgb[2]);
                fg = rgb;
            }
            print_sextant(bits);
        }
        printf("\033[0m\n");
    }
}
