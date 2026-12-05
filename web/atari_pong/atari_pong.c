// atari_pong_pixels.wasm (the Makefile's -DUSE_PIXELS=1): 52x40 pixels in 8x8 patches, else the 8 ram values
#if USE_PIXELS
#define USE_PATCHES  1
#define PIXEL_SCALE  4  // 39 s to 50% points won in node vs 64 s at 2 with 16x16 patches, same cost
#define IMG_C        1
#define IMG_H        (210 / PIXEL_SCALE)  // FRAME_H
#define IMG_W        (160 / PIXEL_SCALE)  // FRAME_W
#define N_RAW_OBS    (IMG_C * IMG_H * IMG_W)
#define PATCH_SIZE   8
#define EMBED_DIM    8
#define N_PATCHES_H  (IMG_H / PATCH_SIZE)
#define N_PATCHES_W  (IMG_W / PATCH_SIZE)
#define N_HIDDEN     64
#else
#define N_LAYERS     2
#endif
#define N_METRICS    1  // points_diff, as flashrl/env/atari_pong/atari_pong.py's ENV_METRICS
#define ENV_H_FILE "atari_pong/atari_pong.h"
#include "common.h"

static EnvConfig cfg = {.win_score = 21, .frameskip_min = 1, .frameskip_max = 2};  // play: unskipped at 60Hz
#define TRAIN_FRAMESKIP 4
#define TRAIN_CFG_SETUP() do { cfg.repeat_action_probability = .25f;  /* atari_pong.py's defaults */ \
                               cfg.frameskip_min = TRAIN_FRAMESKIP; cfg.frameskip_max = TRAIN_FRAMESKIP + 1; } while (0)
#define HAS_PADDLE 1
#include "webrl.h"

static void paddle(f32 span[2]) {  // the right paddle where its knob puts it: it lags, so touch would overshoot it
    f32 row = paddle_row_right(paddle_read(shown->ram.knob) + 1);  // rom y averages toward paddle_read(knob) + 1
    span[0] = fmaxf(row - PADDLE_H / 2, FIELD_ROW0) / FRAME_H;  // the drawn part, as pixel_ctx's
    span[1] = fminf(row + PADDLE_H / 2, FIELD_ROW1) / FRAME_H;
}

void game_env_set(i32 idx, f32 val) {
    if (idx == 0) cfg.repeat_action_probability = val;  // play only: TRAIN_CFG_SETUP sets training's
    reset_env();
}

static void draw_digit(i32 digit, i32 row, i32 col, u32 color) {
    for (i32 i = 0; i < DIGIT_H; i++)
        for (i32 j = 0; j < DIGIT_W; j++)
            if (digit_pixel(digit, i, j))
                fill_frame(row + i * DIGIT_SCALE, col + j * DIGIT_SCALE, DIGIT_SCALE, DIGIT_SCALE, color);
}

void game_render(void) {
    EnvRam *ram = &shown->ram;
    u32 color_wall = pack_rgb(palette(WHITE));
    platform_clear(pack_rgb(palette(FIELD)));
    PixelCtx c = pixel_ctx(&ram->obs);  // the env's own boxes, clipped to the field
    for (i32 side = 0; side < 2; side++) {
        u32 color = pack_rgb(palette(LEFT + side));
        i32 h = c.paddle_row1[side] - c.paddle_row0[side], score = ram->obs.score[side];
        if (h > 0) fill_frame(c.paddle_row0[side], PADDLE_COL(side), h, PADDLE_W, color);
        draw_digit(score % 10, SCORE_ROW, SCORE_COL(side) + SCORE_ONES_DX, color);
        if (score >= 10) draw_digit(score / 10, SCORE_ROW, SCORE_COL(side), color);
    }
    for (i32 p = 0; p < 3; p++) {
        f32 *b = c.ball[p];
        if (b[1] > b[0] && b[3] > b[2]) fill_frame(b[0], b[2], b[1] - b[0], b[3] - b[2], color_wall);
    }
    fill_frame(TOP_WALL_ROW, 0, FIELD_ROW0 - TOP_WALL_ROW, FRAME_W, color_wall);
    fill_frame(FIELD_ROW1, 0, FRAME_H - FIELD_ROW1, FRAME_W, color_wall);
}

static void info(void) {
    EnvRam *ram = &shown->ram;
    info_int("Score L", ram->obs.score[0]);
    info_int("Score R", ram->obs.score[1]);
    info_float("Ball Row", ram->obs.ball_row, 1);
    info_float("Ball Col", ram->obs.ball_col, 1);
    info_float("Paddle L", ram->obs.paddle_row_left, 1);
    info_float("Paddle R", paddle_row_right(ram->obs.paddle_rom_y_right), 1);
}
