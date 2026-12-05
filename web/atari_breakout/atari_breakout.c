// atari_breakout_pixels.wasm (the Makefile's -DUSE_PIXELS=1): 52x40 pixels in 8x8 patches, else the 117 ram values
#if USE_PIXELS
#define USE_PATCHES  1
#define PIXEL_SCALE  4
#define IMG_C        1
#define IMG_H        (210 / PIXEL_SCALE)  // FRAME_H
#define IMG_W        (160 / PIXEL_SCALE)  // FRAME_W
#define N_RAW_OBS    (IMG_C * IMG_H * IMG_W)
#define PATCH_SIZE   8
#define EMBED_DIM    8
#define N_PATCHES_H  (IMG_H / PATCH_SIZE)
#define N_PATCHES_W  (IMG_W / PATCH_SIZE)
#define N_HIDDEN     64
#define N_LAYERS     2
#else
#define N_HIDDEN     64
#endif
#define N_METRICS 1  // score, as flashrl/env/atari_breakout/atari_breakout.py's ENV_METRICS
#define ENV_H_FILE "atari_breakout/atari_breakout.h"
#include "common.h"

// as atari_breakout.py's defaults, except play: unskipped at 60Hz
static EnvConfig cfg = {.frameskip_min = 1, .frameskip_max = 2, .repeat_action_probability = .25f,
                        .fire_reset = 1, .max_episode_frames = 108000};
#define TRAIN_FRAMESKIP 4
#define TRAIN_CFG_SETUP() do { cfg.frameskip_min = TRAIN_FRAMESKIP; cfg.frameskip_max = TRAIN_FRAMESKIP + 1; } while (0)
#define HAS_PADDLE 1
#include "webrl.h"

static void paddle(f32 span[2]) {  // the drawn part, the side walls in front
    i32 col = paddle_col(&shown->ram.obs);
    span[0] = (f32)clampi(col, FIELD_COL0, FIELD_COL1) / FRAME_W;
    span[1] = (f32)clampi(col + shown->ram.obs.paddle_w, FIELD_COL0, FIELD_COL1) / FRAME_W;
}

void game_env_set(i32 idx, f32 val) {
    if (idx == 0) cfg.fire_reset = val;
    if (idx == 1) cfg.repeat_action_probability = val;
    reset_env();
}

static void draw_glyph(i32 d, i32 row, i32 col, u32 color) {
    for (i32 i = 0; i < DIGIT_H; i++)
        for (i32 j = 0; j < DIGIT_W; j++)
            if (digit_pixel(d, i, j))
                fill_frame(row + i * DIGIT_SCALE_H, col + j * DIGIT_SCALE_W, DIGIT_SCALE_H, DIGIT_SCALE_W, color);
}

void game_render(void) {
    EnvRam *ram = &shown->ram;
    u32 color_wall = pack_rgb(palette(GRAY)), color_red = pack_rgb(palette(RED));
    platform_clear(pack_rgb(palette(BLACK)));
    PixelCtx c = pixel_ctx(&ram->obs);  // the env's own boxes, clipped to the field
    for (i32 ri = 0; ri < N_BRICK_ROWS; ri++) {
        u32 color = pack_rgb(palette(BRICK + ri));
        for (i32 ci = 0; ci < N_BRICK_COLS; ci++)
            if (brick_at(&ram->obs, ri, ci)) fill_frame(BRICK_ROW(ri), BRICK_COL(ci), BRICK_H, BRICK_W, color);
    }
    fill_frame(PADDLE_ROW0, paddle_col(&ram->obs), PADDLE_H, ram->obs.paddle_w, color_red);
    for (i32 r = c.ball[0]; r < c.ball[1]; r++) {  // color per row, row BALL_LAST_ROW cut mid-scanline
        i32 col1 = ball_col1(c, r);
        u32 color = pack_rgb(palette(ball_shape(r)));
        if (col1 > c.ball[2]) fill_frame(r, c.ball[2], 1, col1 - c.ball[2], color);
    }
    fill_frame(TOP_WALL_ROW0, 0, FIELD_ROW0 - TOP_WALL_ROW0, FRAME_W, color_wall);  // last: over the paddle
    fill_frame(TOP_WALL_ROW0, 0, PADDLE_ROW0 - TOP_WALL_ROW0, FIELD_COL0, color_wall);
    fill_frame(TOP_WALL_ROW0, FIELD_COL1, PADDLE_ROW0 - TOP_WALL_ROW0, FRAME_W - FIELD_COL1, color_wall);
    fill_frame(PADDLE_ROW0, 0, LEFT_FOOT_ROW1 - PADDLE_ROW0, FIELD_COL0, pack_rgb(palette(TEAL)));
    fill_frame(PADDLE_ROW0, FIELD_COL1, RIGHT_FOOT_ROW1 - PADDLE_ROW0, FRAME_W - FIELD_COL1, color_red);
    i32 score = ram->obs.score, digit[N_DIGITS] = {ram->obs.lives, score % 10, score / 10 % 10, score / 100};
    for (i32 i = 0; i < N_DIGITS; i++) draw_glyph(digit[i], SCORE_ROW, DIGIT_COL(i), color_wall);
    draw_glyph(PLAYER_GLYPH, SCORE_ROW, PLAYER_COL, color_wall);
}

static void info(void) {
    EnvRam *ram = &shown->ram;
    i32 bricks_left = 0;
    for (i32 r = 0; r < N_BRICK_ROWS; r++)
        for (i32 c = 0; c < N_BRICK_COLS; c++) bricks_left += brick_at(&ram->obs, r, c);
    info_int("Score", ram->obs.score);
    info_int("Lives", ram->obs.lives);
    info_float("Ball Row", ram->obs.ball_row, 1);
    info_float("Ball Col", ram->obs.ball_col, 1);
    info_int("Paddle Col", paddle_col(&ram->obs));
    info_int("Bricks Left", bricks_left);
    info_int("Ep Step", ram->step);
}
