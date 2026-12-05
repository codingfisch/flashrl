// selfplay_pong_pixels.wasm (the Makefile's -DUSE_PIXELS=1): the board as pixels, so its size is fixed at build time
#define N_METRICS 1  // hit_rate, as flashrl/env/selfplay_pong/selfplay_pong.py's ENV_METRICS
#if USE_PIXELS
#define GRID_W         16
#define GRID_H         8
#define N_RAW_OBS      (GRID_W * GRID_H)
#define VIEW_C         1
#define VIEW_H         GRID_H
#define VIEW_W         GRID_W
#else
#define VIEW_DECIMALS  2  // ball y starts whole, at size_y / 2
#endif
#define ENV_H_FILE "selfplay_pong/selfplay_pong.h"
#include "common.h"
static EnvConfig cfg = {.size_x = 16, .size_y = 8, .paddle_height = 3, .max_dy = 1.f};
#define HAS_PADDLE 1
#include "webrl.h"

static i32 cell_px(void) { return mini(canvas_w / cfg.size_x, canvas_h / cfg.size_y); }  // a board cell's size, px

static void paddle(f32 span[2]) {  // the right one, the human's
    i32 cell = cell_px();
    f32 y0 = (canvas_h - cell * cfg.size_y) / 2 + shown->ram.obs.paddle0_y * cell;
    span[0] = y0 / canvas_h;
    span[1] = (y0 + cfg.paddle_height * cell) / canvas_h;
}

void game_env_set(i32 idx, f32 val) {
    if (idx == 0 && !USE_PIXELS) cfg.size_x = val;
    if (idx == 1 && !USE_PIXELS) cfg.size_y = val;
    if (idx == 2) cfg.max_dy = val;
    if (idx == 3) cfg.paddle_height = val;
    cfg.paddle_height = clampi(cfg.paddle_height, 1, cfg.size_y);
    reset_env();
}

void game_render(void) {
    EnvRam *ram = &shown->ram;
    EnvRam *prev_ram = &shown->prev_ram;
    platform_clear(0x1C1C1C);  // the panels' color, so the field stands out from the page
    i32 cell = cell_px();
    i32 origin_x = (canvas_w - cell * cfg.size_x) / 2;
    i32 origin_y = (canvas_h - cell * cfg.size_y) / 2;
    for (i32 i = 0; i < cfg.paddle_height; i++) {
        i32 left = (i32)ram->obs.paddle1_y + i, right = (i32)ram->obs.paddle0_y + i;
        platform_draw_emoji(origin_x, origin_y + left * cell, cell, cell, "🔲");
        platform_draw_emoji(origin_x + (cfg.size_x - 1) * cell, origin_y + right * cell, cell, cell, "🔲");
    }
    f32 t = fminf(step_acc * STEP_HZ, 1.f);  // the ball slides from its last position, 0..1 of the way to the next step
    f32 x0 = prev_ram->obs.ball_x, y0 = prev_ram->obs.ball_y;
    f32 x1 = ram->obs.ball_x, y1 = ram->obs.ball_y;
    i32 ball_x = (x0 + (x1 - x0) * t) * cell, ball_y = (y0 + (y1 - y0) * t) * cell;
    platform_draw_emoji(origin_x + ball_x, origin_y + ball_y, cell, cell, "🔴");
}

static void info(void) {
    EnvRam *ram = &shown->ram;
    info_float("Paddle L", ram->obs.paddle1_y, 1);
    info_float("Paddle R", ram->obs.paddle0_y, 1);
    info_float("Ball X", ram->obs.ball_x, 1);
    info_float("Ball Y", ram->obs.ball_y, 1);
    info_float("Ball dX", ram->ball_dx, 2);
    info_float("Ball dY", ram->ball_dy, 2);
    info_int("Act R", shown->act[1]);
}
