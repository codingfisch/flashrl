// gymnasium's CartPole-v1
#include "../core.h"

#ifndef N_DISC_CHOICES_0
#define N_DISC_CHOICES_0 2
#endif
#ifndef N_DISC_CHOICES_1
#define N_DISC_CHOICES_1 0
#endif
#ifndef N_CONT_ACTS
#define N_CONT_ACTS      0
#endif
#define N_AGENTS_PER_ENV 1
#define N_RANDS          4
#ifndef N_RAW_OBS
#define N_RAW_OBS        4
#endif

#define GYM_W       600.f
#define GYM_H       400.f
#define GYM_CART_Y  100.f
#define GYM_CART_HW 25.f
#define GYM_CART_HH 15.f
#define GYM_POLE_W  10.f
#define GYM_AXLE_DY 7.5f   // the pole's pivot above the cart's center

typedef struct {
    f32 gravity, masscart, masspole, length, force_mag, tau;
    f32 x_threshold, theta_threshold;
    i32 max_steps, n_cols, n_rows;
} EnvConfig;

typedef struct { f32 x, x_dot, theta, theta_dot; } EnvObsRam;
typedef struct { EnvObsRam obs; i32 step; } EnvRam;
#define N_RAM_OBS_BYTES ((i32)sizeof(EnvObsRam))
#define N_RAM_BYTES     ((i32)sizeof(EnvRam))

static inline void env_reset(EnvConfig *config, EnvRam *ram, f32 *rand) {
    EnvObsRam *obs_ram = &ram->obs;
    ram->step = 0;
    obs_ram->x         = (rand[0] - .5f) * .1f;
    obs_ram->x_dot     = (rand[1] - .5f) * .1f;
    obs_ram->theta     = (rand[2] - .5f) * .1f;
    obs_ram->theta_dot = (rand[3] - .5f) * .1f;
}

static inline void
env_step(EnvConfig *config, EnvRam *ram, f32 *act, f32 *rand, f32 *reward, i8 *done, f32 *metrics) {
#if N_CONT_ACTS
    f32 force = act[0] * config->force_mag;
#else
    f32 force = act[0] ? config->force_mag : -config->force_mag;
#endif
    EnvObsRam *obs_ram = &ram->obs;
    f32 theta = obs_ram->theta, theta_dot = obs_ram->theta_dot, masspole = config->masspole;
    f32 total_mass = config->masscart + masspole, costh = cosf(theta), sinth = sinf(theta);
    f32 pole_ml = masspole * config->length;
    f32 base_acc = (force + pole_ml * theta_dot * theta_dot * sinth) / total_mass;
    f32 inertia = config->length * (4.f / 3.f - masspole * costh * costh / total_mass);
    f32 theta_acc = (config->gravity * sinth - costh * base_acc) / inertia;
    f32 x_acc = base_acc - pole_ml * theta_acc * costh / total_mass;
    obs_ram->x         += config->tau * obs_ram->x_dot;
    obs_ram->x_dot     += config->tau * x_acc;
    obs_ram->theta     += config->tau * theta_dot;
    obs_ram->theta_dot += config->tau * theta_acc;
    ram->step++;
    i32 fell = fabsf(obs_ram->x) > config->x_threshold;
    fell |= fabsf(obs_ram->theta) > config->theta_threshold;
    done[0] = fell || ram->step >= config->max_steps;
    metrics[0] = done[0] ? ram->step : NAN;
    reward[0] = fell ? -1.f : 0.f;
    if (done[0]) env_reset(config, ram, rand);
}

typedef struct { f32 x, pole_len, sinth, costh; } Cart;  // in gym px, x from the screen's center
typedef struct { f32 cart, pole, track; } Cover;          // the shares of a pixel each covers

static inline Cart cart_at(EnvConfig *config, EnvObsRam *obs_ram) {
    f32 scale = GYM_W / (2.f * config->x_threshold);
    f32 theta = obs_ram->theta;
    return (Cart){obs_ram->x * scale, 2.f * config->length * scale, sinf(theta), cosf(theta)};
}

static inline f32 box_cover(f32 c, f32 lo, f32 hi, f32 px) {
    return clampf(fminf(hi, c + .5f * px) - fmaxf(lo, c - .5f * px), .0f, px) / px;
}

static inline f32 track_cover(f32 gy, f32 px) {
    return box_cover(gy, GYM_CART_Y - .5f, GYM_CART_Y + .5f, px);
}

static inline Cover cover(Cart cart, f32 gx, f32 gy, f32 px) {
    f32 dx = gx - cart.x, dy = gy - GYM_CART_Y - GYM_AXLE_DY;
    f32 along = dx * cart.sinth + dy * cart.costh;  // turned as the pole
    f32 across = dx * cart.costh - dy * cart.sinth;
    f32 half_w = .5f * GYM_POLE_W;
    f32 cart_x = box_cover(dx, -GYM_CART_HW, GYM_CART_HW, px);
    f32 cart_y = box_cover(gy, GYM_CART_Y - GYM_CART_HH, GYM_CART_Y + GYM_CART_HH, px);
    f32 pole_across = box_cover(across, -half_w, half_w, px);
    f32 pole_along = box_cover(along, -half_w, cart.pole_len - half_w, px);
    return (Cover){cart_x * cart_y, pole_across * pole_along, track_cover(gy, px)};
}

#if USE_PIXELS
// box-filtered (antialiased): smooth in the state, so cpu/cuda rounding can't flip pixels
#define ENV_HAS_PIXEL_OBS 1
#define ENV_HAS_SPARSE_PIXEL_OBS 1
#define PX          (GYM_W / IMG_W)
#define CART_SHADE  (16.f / 23)
#define POLE_SHADE  1.f
#define TRACK_SHADE (8.f / 23)

static inline f32 shade(Cover c) {  // gym's paint order: cart, pole, track
    f32 s = c.cart * CART_SHADE;
    s += c.pole * (POLE_SHADE - s);
    return s + c.track * (TRACK_SHADE - s);
}

// exact in f32, so only the cart's x rounds: cpu/cuda agree with or without fma
static inline f32 pixel_gx(i32 col) { return (col + .5f - .5f * IMG_W) * PX; }
static inline f32 pixel_gy(i32 row) { return GYM_H - (row + .5f) * PX; }
static inline f32 pixel_col(f32 gx) { return gx / PX + .5f * IMG_W - .5f; }
static inline f32 pixel_row(f32 gy) { return (GYM_H - gy) / PX - .5f; }

static inline void
env_pixel_obs(EnvConfig *config, EnvObsRam *obs_ram, i32 agent_id, i32 pixel_idx, f32 *obs) {
    f32 gx = pixel_gx(pixel_idx % IMG_W), gy = pixel_gy(pixel_idx / IMG_W);
    obs[0] = shade(cover(cart_at(config, obs_ram), gx, gy, PX));
}

static inline void
env_pixel_background(EnvConfig *config, EnvObsRam *obs_ram, i32 agent_id, i32 pixel_idx, f32 *obs) {
    obs[0] = track_cover(pixel_gy(pixel_idx / IMG_W), PX) * TRACK_SHADE;
}

// the pixels within PX / 2 of cart or pole: cartpole.py's MAX_SPARSE_PIXEL_OBS bounds them

static inline i32 env_sparse_pixel_obs(EnvConfig *config, EnvObsRam *obs_ram,
                                       i32 agent_id, i32 *idx, f32 *val, i32 max_n) {
    Cart cart = cart_at(config, obs_ram);
    f32 r = .5f * PX, cart_hw = GYM_CART_HW + r, cart_hh = GYM_CART_HH + r;
    f32 pole_ha = .5f * cart.pole_len + r, pole_hc = .5f * GYM_POLE_W + r;  // half along, across
    f32 mid = .5f * (cart.pole_len - GYM_POLE_W);
    f32 sin_abs = fabsf(cart.sinth), cos_abs = fabsf(cart.costh);
    f32 pole_x = cart.x + mid * cart.sinth, pole_y = GYM_CART_Y + GYM_AXLE_DY + mid * cart.costh;
    f32 pole_hw = pole_ha * sin_abs + pole_hc * cos_abs;
    f32 pole_hh = pole_ha * cos_abs + pole_hc * sin_abs;
    f32 top = fmaxf(pole_y + pole_hh, GYM_CART_Y + cart_hh);
    f32 bottom = fminf(pole_y - pole_hh, GYM_CART_Y - cart_hh);
    i32 row0 = clampi((i32)floorf(pixel_row(top)), 0, IMG_H - 1);
    i32 row1 = clampi((i32)ceilf(pixel_row(bottom)), 0, IMG_H - 1);
    i32 n = 0;
    for (i32 row = row0; row <= row1; row++) {
        f32 gy = pixel_gy(row), background = track_cover(gy, PX) * TRACK_SHADE;
        f32 x0 = 1e9f, x1 = -1e9f;
        if (fabsf(gy - GYM_CART_Y) <= cart_hh) {
            x0 = cart.x - cart_hw;
            x1 = cart.x + cart_hw;
        }
        if (fabsf(gy - pole_y) <= pole_hh) {
            x0 = fminf(x0, pole_x - pole_hw);
            x1 = fmaxf(x1, pole_x + pole_hw);
        }
        if (x0 > x1) continue;
        i32 col0 = clampi((i32)floorf(pixel_col(x0)), 0, IMG_W - 1);
        i32 col1 = clampi((i32)ceilf(pixel_col(x1)), 0, IMG_W - 1);
        for (i32 col = col0; col <= col1 && n < max_n; col++) {
            f32 s = shade(cover(cart, pixel_gx(col), gy, PX));
            if (s == background) continue;
            idx[n] = row * IMG_W + col;
            val[n++] = s;
        }
    }
    return n;
}
#else
static inline void env_ram_obs(EnvConfig *config, EnvObsRam *obs_ram, i32 agent_id, f32 *obs) {
    obs[0] = obs_ram->x;
    obs[1] = obs_ram->x_dot;
    obs[2] = obs_ram->theta;
    obs[3] = obs_ram->theta_dot;
}
#endif

static inline void env_render(EnvConfig *config, EnvRam *ram) {
    const i32 w = config->n_cols, h = config->n_rows;
    const f32 dot_w = GYM_W / (2 * w), dot_h = 2.f * GYM_W / (3 * w);  // terminal cells are 1:2
    Cart cart = cart_at(config, &ram->obs);
    for (i32 r = 0; r < h; r++) {
        printf("\033[48;2;255;255;255m");
        f32 fg = -1;
        for (i32 c = 0; c < w; c++) {
            i32 bits = 0, is_pole = 0;
            f32 pole = 0;
            for (i32 dot = 0; dot < 6; dot++) {
                f32 gx = (2 * c + dot % 2 + .5f) * dot_w - .5f * GYM_W;
                f32 gy = (3 * (h - r) - dot / 2 - .5f) * dot_h;  // bottom-aligned: crops the sky
                Cover cov = cover(cart, gx, gy, dot_h);
                if (cov.cart + cov.pole + cov.track == 0) continue;
                if (!bits) is_pole = cov.pole > 0 && cov.track == 0;  // gym draws the track last
                bits |= 1 << dot;
                pole = fmaxf(pole, cov.pole);
            }
            if (!bits) { printf(" "); continue; }
            f32 ink = is_pole ? fminf(1, 2 * pole) : 0;
            if (fg != ink) {
                f32 white = ink > 0 ? 255 * (1 - ink) : 0;
                i32 red = white + 202 * ink, green = white + 152 * ink, blue = white + 101 * ink;
                printf("\033[38;2;%d;%d;%dm", red, green, blue);
                fg = ink;
            }
            print_sextant(bits);
        }
        printf("\033[0m\n");
    }
}
