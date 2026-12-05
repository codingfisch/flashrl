#include "../core.h"

#ifndef N_DISC_CHOICES_0
#define N_DISC_CHOICES_0 4
#endif
#ifndef N_DISC_CHOICES_1
#define N_DISC_CHOICES_1 0
#endif
#define N_CONT_ACTS      0
#define N_AGENTS_PER_ENV 1
#define N_RANDS          3
#ifndef N_RAW_OBS
#define N_RAW_OBS        16
#endif

typedef struct { i32 win_exp; } EnvConfig;  // win: a game reached tile 1 << win_exp

typedef struct { u8 board[16]; } EnvObsRam;  // board holds tile exponents, 0: empty
typedef struct { EnvObsRam obs; i32 score; } EnvRam;
#define N_RAM_OBS_BYTES ((i32)sizeof(EnvObsRam))
#define N_RAM_BYTES     ((i32)sizeof(EnvRam))

typedef struct { u64 lo; u16 hi; } Board;  // exponent bits 0-3 in lo, bit 4 in hi

static inline u8 get_cell(Board b, i32 i) {
    return ((b.lo >> (4 * i)) & 0xF) | (((b.hi >> i) & 1) << 4);
}

static inline Board set_cell(Board b, i32 i, u8 v) {
    b.lo = (b.lo & ~((u64)0xF << (4 * i))) | ((u64)(v & 0xF) << (4 * i));
    b.hi = (b.hi & ~(1u << i)) | ((v >> 4) << i);
    return b;
}

static inline void
slide_line(Board *board, i32 start, i32 stride, i32 *score, u8 old_max, i32 *merged_max) {
    u8 tiles[4] = {0};
    i32 n_tiles = 0;
    for (i32 i = 0; i < 4; i++) {
        u8 tile = get_cell(*board, start + i * stride);
        if (tile) tiles[n_tiles++] = tile;
    }
    for (i32 i = 0; i < 3; i++)
        if (tiles[i] && tiles[i] == tiles[i + 1]) {
            if (tiles[i] == old_max) merged_max[0] = 1;
            tiles[i]++;
            score[0] += 1 << tiles[i];
            tiles[++i] = 0;
        }
    i32 out = 0;
    for (i32 i = 0; i < 4; i++)
        if (tiles[i]) *board = set_cell(*board, start + out++ * stride, tiles[i]);
    for (i32 i = out; i < 4; i++) *board = set_cell(*board, start + i * stride, 0);
}

static inline i32 move_board(Board *board, u8 dir, i32 *score, u8 old_max, i32 *merged_max) {
    Board before = *board;
    for (i32 i = 0; i < 4; i++) {
        i32 start, stride;
        if      (dir == 0) { start = i * 4;     stride =  1; }
        else if (dir == 1) { start = i * 4 + 3; stride = -1; }
        else if (dir == 2) { start = i;         stride =  4; }
        else               { start = 12 + i;    stride = -4; }
        slide_line(board, start, stride, score, old_max, merged_max);
    }
    return board->lo != before.lo || board->hi != before.hi;
}

static inline u8 add_tile(Board *board, f32 pos_rand, f32 val_rand) {
    i32 n_empty = 0;
    for (i32 i = 0; i < 16; i++)
        if (!get_cell(*board, i)) n_empty++;
    if (!n_empty) return 0;
    i32 idx = mini((i32)(pos_rand * n_empty), n_empty - 1);
    i32 k = 0;
    u8 tile = val_rand < .9f ? 1 : 2;
    for (i32 i = 0; i < 16; i++)
        if (!get_cell(*board, i) && k++ == idx) {
            *board = set_cell(*board, i, tile);
            return tile;
        }
    return 0;
}

static inline i32 has_moves(Board board) {
    for (i32 i = 0; i < 16; i++) {
        u8 tile = get_cell(board, i);
        if (!tile) return 1;
        if (i % 4 < 3 && tile == get_cell(board, i + 1)) return 1;
        if (i / 4 < 3 && tile == get_cell(board, i + 4)) return 1;
    }
    return 0;
}

static inline void env_reset(EnvConfig *config, EnvRam *ram, f32 *rand) {
    Board board = {0, 0};
    add_tile(&board, rand[0], .0f);
    add_tile(&board, rand[1], .0f);
    for (i32 i = 0; i < 16; i++) ram->obs.board[i] = get_cell(board, i);
    ram->score = 0;
}

static inline void
env_step(EnvConfig *config, EnvRam *ram, f32 *act, f32 *rand, f32 *reward, i8 *done, f32 *metrics) {
    Board board = {0, 0};
    u8 old_max = 0;
    for (i32 i = 0; i < 16; i++) {
        board = set_cell(board, i, ram->obs.board[i]);
        old_max = maxi(old_max, ram->obs.board[i]);
    }
    i32 merged_max = 0;
    if (!move_board(&board, act[0], &ram->score, old_max, &merged_max) && has_moves(board)) {
        u8 fallback = (u8)(rand[2] * 4);
        for (i32 i = 1; i <= 4; i++)
            if (move_board(&board, (fallback + i) % 4, &ram->score, old_max, &merged_max)) break;
    }
    u8 new_max = maxi(old_max + merged_max, add_tile(&board, rand[0], rand[1]));
    for (i32 i = 0; i < 16; i++) ram->obs.board[i] = get_cell(board, i);
    done[0] = !has_moves(board);
    reward[0] = done[0] ? -1.f : new_max > old_max;
    metrics[0] = done[0] ? ram->score : NAN;  // the game's
    metrics[1] = done[0] ? 1 << new_max : NAN;
    metrics[2] = done[0] ? new_max >= config->win_exp : NAN;
    if (done[0]) env_reset(config, ram, rand);
}

static inline void env_ram_obs(EnvConfig *config, EnvObsRam *obs_ram, i32 agent_id, f32 *obs) {
    for (i32 i = 0; i < 16; i++) obs[i] = obs_ram->board[i];
}

static inline void env_render(EnvConfig *config, EnvRam *ram) {
    static const u8 bg[] = {16, 229, 215, 208, 202, 196, 160, 124, 88, 52, 220, 226};
    static const u8 fg[] = {16, 232, 232, 232, 255, 255, 255, 255, 255, 255, 232, 232};
    static const char *label[] = {"      ", "  2   ", "  4   ", "  8   ", "  16  ", "  32  ",
                                  "  64  ", " 128  ", " 256  ", " 512  ", " 1024 ", " 2048 ",
                                  " 4096 ", " 8192 ", "16384 ", "32768 ", "65536 ", "131072"};
    for (i32 row = 0; row < 12; row++) {
        for (i32 col = 0; col < 4; col++) {
            u8 tile = ram->obs.board[row / 3 * 4 + col], color = mini(tile, 11);
            const char *text = row % 3 == 1 ? label[tile] : label[0];
            printf("\033[38;5;%d;48;5;%dm%s\033[0m", fg[color], bg[color], text);
        }
        printf("\n");
    }
}
