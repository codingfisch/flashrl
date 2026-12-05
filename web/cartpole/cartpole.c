// cartpole_pixels.wasm (the Makefile's -DUSE_PIXELS=1): gym's 600x400 screen at 24x16 (cartpole.py's pixel_scale 25),
// only the frame diff, as a still frame hides the velocities, in 8x8 patches of its 6 lowest DCT coefficients
// (models.PatchEmbed's embed_dim 0, embed_diff_dim 6), into a 64x3 net: near 460 upright in ~2.2 s at 8 threads
#define N_METRICS 1  // upright, as flashrl/env/cartpole/cartpole.py's ENV_METRICS
#if USE_PIXELS
#define IMG_C                1
#define IMG_H                16
#define IMG_W                24
#define N_RAW_OBS            (IMG_C * IMG_H * IMG_W)
#define MAX_SPARSE_PIXEL_OBS 30  // cartpole.py's max_sparse_pixels at pixel_scale 25 and the default pole
#define N_FRAMES             2
#define FRAME_C              1
#define FRAME_RAW_OBS        (IMG_H * IMG_W)
#define USE_PATCHES          1
#define PATCH_SIZE           8
#define N_PATCHES_H          (IMG_H / PATCH_SIZE)
#define N_PATCHES_W          (IMG_W / PATCH_SIZE)
#define EMBED_DIFF_DIM       6
#define EMBED_DIM            EMBED_DIFF_DIM  // the diff only
#define N_HIDDEN             64
#define N_LAYERS             3
#endif
#define ENV_H_FILE "cartpole/cartpole.h"
#include "common.h"
static EnvConfig cfg = {
    .gravity = 9.8f, .masscart = 1.f, .masspole = .1f, .length = .5f, .force_mag = 10.f, .tau = .02f,
    .x_threshold = 2.4f, .theta_threshold = .20944f, .max_steps = 500,
};
#include "webrl.h"
#if N_FRAMES > 1
#define CART shown->ram.ram  // the two-frame ram: the previous frame's obs ram, then the env's
#else
#define CART shown->ram
#endif

void game_env_set(i32 idx, f32 val) {
    if (idx == 0) cfg.length = val;
    if (idx == 1) cfg.masspole = val;
    if (idx == 2) cfg.gravity = val;
    if (idx == 3) cfg.masscart = val;
    if (idx == 4) cfg.force_mag = val;
    if (idx == 5) cfg.tau = fmaxf(val, .005f);  // never 0
    reset_env();
}

void game_render(void) {  // gym's look: cartpole.h's geometry and gym's colors
    platform_clear(0xFFFFFF);
    Cart cart = cart_at(&cfg, &CART.obs);
    f32 k = canvas_w / GYM_W, x = .5f * canvas_w + cart.x * k, y = canvas_h - GYM_CART_Y * k;  // k: px per gym px
    f32 hw = GYM_CART_HW * k, hh = GYM_CART_HH * k, pivot_y = y - GYM_AXLE_DY * k, axle_r = .5f * GYM_POLE_W * k;
    f32 tip_x = x + cart.sinth * cart.pole_len * k, tip_y = pivot_y - cart.costh * cart.pole_len * k;
    platform_draw_line(0, y, canvas_w, y, 2.f * k + .5f, 0x000000);
    platform_fill_rect(x - hw, y - hh, 2.f * hw, 2.f * hh, 0x000000);
    platform_draw_line(x, pivot_y, tip_x, tip_y, GYM_POLE_W * k, 0xCA9865);
    platform_fill_rect(x - axle_r, pivot_y - axle_r, 2.f * axle_r, 2.f * axle_r, 0x8184CB);
}

static void info(void) {
    info_float("Cart X", CART.obs.x, 2);
    info_float("Cart Vel", CART.obs.x_dot, 2);
    info_float("Pole Ang", CART.obs.theta, 3);
    info_float("Pole Vel", CART.obs.theta_dot, 2);
    info_int("Ep Step", CART.step);
}
