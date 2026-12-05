#define N_METRICS 3  // score, max_tile and win, as flashrl/env/g2048/g2048.py's ENV_METRICS
#define WEB_METRIC 2  // win: the page's "reach 512"
#ifdef PRETRAINED  // examples/expert_flash.py's net, keep N_HIDDEN/N_LAYERS in sync
#define N_HIDDEN 256
#define N_LAYERS 4
#define WIN_EXP 11
#else
#define N_HIDDEN 128
#define N_LAYERS 2
#define WIN_EXP 9  // 512: 2048 is out of reach in a page-length run
#endif
#define BOARD_N 4  // the header's board is a fixed 4x4
#define VIEW_C 1  // the agent's view: the board's 16 obs as it lies, not a vector
#define VIEW_H BOARD_N
#define VIEW_W BOARD_N
#define ENV_H_FILE "g2048/g2048.h"
#include "common.h"
#define TURN_BASED 1
static EnvConfig cfg = {.win_exp = WIN_EXP};
#include "webrl.h"

static u32 tile_bg(i32 exp) {
    static const u32 bg[12] = {
        0xCDC1B4, 0xEEE4DA, 0xEDE0C8, 0xF2B179, 0xF59563, 0xF67C5F,
        0xF65E3B, 0xEDCF72, 0xEDCC61, 0xEDC850, 0xEDC53F, 0xEDC22E,
    };
    return exp < 12 ? bg[exp] : 0x3C3A32;
}

void game_render(void) {
    EnvRam *ram = &shown->ram;
    platform_clear(0xBBADA0);
    i32 cell = mini(canvas_w, canvas_h) / BOARD_N;
    i32 origin_x = (canvas_w - cell * BOARD_N) / 2;
    i32 origin_y = (canvas_h - cell * BOARD_N) / 2;
    i32 gap = maxi(cell / 12, 2);
    i32 tile_size = cell - 2 * gap;
    for (i32 y = 0; y < BOARD_N; y++) {
        for (i32 x = 0; x < BOARD_N; x++) {
            i32 exp = ram->obs.board[y * BOARD_N + x];
            i32 px = origin_x + x * cell + gap, py = origin_y + y * cell + gap;
            platform_fill_rect(px, py, tile_size, tile_size, tile_bg(exp));
            if (exp > 0)
                platform_draw_number(px, py, tile_size, tile_size, exp <= 2 ? 0x776E65 : 0xF9F6F2, 1 << exp);
        }
    }
}

static void info(void) {
    EnvRam *ram = &shown->ram;
    i32 max_tile = 0;
    for (i32 i = 0; i < BOARD_N * BOARD_N; i++) max_tile = maxi(max_tile, ram->obs.board[i]);
    info_int("Score", ram->score);
    info_int("Max Tile", 1 << max_tile);
}
