// cookie_pixels.wasm (the Makefile's -DUSE_PIXELS=1): the grid as pixels, so its size is fixed at build time
#define N_METRICS 1  // good_act, as flashrl/env/cookie/cookie.py's ENV_METRICS
#if USE_PIXELS
#define GRID_SIZE      8
#define N_RAW_OBS      (GRID_SIZE * GRID_SIZE)
#define VIEW_C         1
#define VIEW_H         GRID_SIZE
#define VIEW_W         GRID_SIZE
#endif
#define ENV_H_FILE "cookie/cookie.h"
#include "common.h"
#define TURN_BASED 1
static EnvConfig cfg = {.size_x = 8, .size_y = 8};
#include "webrl.h"

void game_env_set(i32 idx, f32 val) {
    if (idx == 0 && !USE_PIXELS) cfg.size_x = val;
    if (idx == 1 && !USE_PIXELS) cfg.size_y = val;
    if (idx == 2) cfg.hide_cookie = val;
    reset_env();
}

void game_render(void) {
    EnvRam *ram = &shown->ram;
    platform_clear(0x181818);
    i32 line = canvas_w / cfg.size_x / 32 + 1;  // grid line width, ~1/32 of a cell
    i32 cell = mini((canvas_w - line) / cfg.size_x, (canvas_h - line) / cfg.size_y);  // room for the last line
    i32 origin_x = (canvas_w - cell * cfg.size_x - line) / 2;
    i32 origin_y = (canvas_h - cell * cfg.size_y - line) / 2;
    for (i32 x = 0; x <= cfg.size_x; x++)
        platform_fill_rect(origin_x + x * cell, origin_y, line, cfg.size_y * cell + line, 0x2A2A2A);
    for (i32 y = 0; y <= cfg.size_y; y++)
        platform_fill_rect(origin_x, origin_y + y * cell, cfg.size_x * cell + line, line, 0x2A2A2A);
    platform_draw_emoji(origin_x + ram->obs.agent_x * cell, origin_y + ram->obs.agent_y * cell, cell, cell, "🪱");
    if (cfg.hide_cookie && ram->obs.step > 0) platform_set_alpha(.3f);  // hidden from the agent: faded
    platform_draw_emoji(origin_x + ram->obs.cookie_x * cell, origin_y + ram->obs.cookie_y * cell, cell, cell, "🍪");
    platform_set_alpha(1.f);
}

static void info(void) {
    EnvRam *ram = &shown->ram;
    info_int("Agent X", ram->obs.agent_x);
    info_int("Agent Y", ram->obs.agent_y);
    info_int("Cookie X", ram->obs.cookie_x);
    info_int("Cookie Y", ram->obs.cookie_y);
    info_int("Ep Step", ram->obs.step);
}
