#define USE_PIXELS      1  // the head window: body and walls around it, which coordinates alone don't show
#define BOARD_W         8  // as snake.py's defaults (its CONFIGS' 8x8): view (8 - 1) // 2 * 2
#define BOARD_H         8
#define VIEW            6
#define IMG_C           1  // snake.h's one grid
#define IMG_H           VIEW
#define IMG_W           VIEW
#define N_RAW_OBS       (IMG_C * IMG_H * IMG_W)
#define N_METRICS       1  // length, as flashrl/env/snake/snake.py's ENV_METRICS
#define ENV_H_FILE "snake/snake.h"
#include "common.h"
static EnvConfig cfg;
#include "webrl.h"

static i32 best_len;

void game_render(void) {
    EnvRam *ram = &shown->ram;
    platform_clear(0x181818);
    i32 cell = mini(canvas_w / BOARD_W, canvas_h / BOARD_H);
    i32 origin_x = (canvas_w - cell * BOARD_W) / 2, origin_y = (canvas_h - cell * BOARD_H) / 2;
    i32 gap = cell / 10 + 1, size = cell - 2 * gap;
    platform_fill_rect(origin_x, origin_y, cell * BOARD_W, cell * BOARD_H, 0x202020);
    i32 x0 = ram->obs.head_x[0] - VIEW / 2, y0 = ram->obs.head_y[0] - VIEW / 2;
    i32 x1 = x0 + VIEW, y1 = y0 + VIEW;
    x0 = maxi(x0, 0); y0 = maxi(y0, 0); x1 = mini(x1, BOARD_W); y1 = mini(y1, BOARD_H);
    platform_fill_rect(origin_x + x0 * cell, origin_y + y0 * cell, (x1 - x0) * cell, (y1 - y0) * cell,
                       0x282828);
    platform_draw_emoji(origin_x + ram->obs.food_x[0] * cell, origin_y + ram->obs.food_y[0] * cell, cell, cell, "🍪");
    SnakeState *s = &ram->snakes[0];
    i32 x = s->tail_x, y = s->tail_y;
    for (u32 k = 1; k < s->length; k++) {  // tail to head, each segment joined to the next across the gap
        u8 direction = get_direction(ram, y * BOARD_W + x);
        i32 nx = x + move_x(direction), ny = y + move_y(direction);
        i32 lx = mini(nx, x), ly = mini(ny, y);
        platform_fill_rect(origin_x + lx * cell + gap, origin_y + ly * cell + gap,
                           size + (nx != x) * cell, size + (ny != y) * cell, 0x2E8B3E);
        x = nx; y = ny;
    }
    i32 hx = origin_x + x * cell + gap, hy = origin_y + y * cell + gap;
    platform_fill_rect(hx, hy, size, size, 0x5BD16A);
    i32 dx = move_x(s->direction), dy = move_y(s->direction), eye = size / 5 + 1;
    for (i32 side = -1; side <= 1; side += 2)  // either side of the heading, a bit ahead of the center
        platform_fill_rect(hx + size / 2 + dx * size / 5 - dy * side * size / 4 - eye / 2,
                           hy + size / 2 + dy * size / 5 + dx * side * size / 4 - eye / 2, eye, eye, 0x101010);
}

static void info(void) {
    EnvRam *ram = &shown->ram;
    i32 len = ram->snakes[0].length;
    best_len = maxi(best_len, len);
    info_int("Length", len);
    info_int("Best", best_len);
    info_int("Hunger", ram->snakes[0].hunger);
}
