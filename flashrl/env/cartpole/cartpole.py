import math
import struct
from ..base import EnvBase, h_defines


class Cartpole(EnvBase):
    ENV_METRICS = ('upright',)
    KEY_MAP = {'a': 0, 'd': 1}
    FPS = 50
    TARGET = {'metric': 'upright', 'threshold': 475}
    CONFIGS = {  # 16/16 seeds solved, web's hparams, 2026-10-24
        'state': {'n_agents': 1024, 'n_hidden': 32, 'lr': .01, 'lambda_': .98, 'cooldown': .2,
                  'n_epochs': 40},  # 0.012 s, still 8/8 at 800 epochs
        'pixels': {'env_kwargs': {'use_pixels': True, 'prev_frame': True},
                   'embed': {'embed_dim': 0, 'embed_diff_dim': 6}, 'n_agents': 1024, 'n_layers': 2,
                   'n_steps': 256, 'gamma': .9999, 'lambda_': .98, 'optim': 'muon', 'cooldown': .5,
                   'n_epochs': 700},  # the frame diff only, 8/8 seeds >= 475 (median 498) in 5 s, 2026-10-25
    }

    def __init__(self, n_agents=4096, continuous=False, gravity=9.8, masscart=1., masspole=.1, length=.5,
                 force_mag=10., tau=.02, x_threshold=2.4, theta_threshold=math.radians(12), max_steps=500,
                 n_cols=40, n_rows=10, pixel_scale=25, use_pixels=False, key_map=None, **kwargs):
        config_bytes = struct.pack('8f3i', gravity, masscart, masspole, length, force_mag,
                                   tau, x_threshold, theta_threshold, max_steps, n_cols, n_rows)
        if continuous and key_map is None: key_map = {'a': -1., 'd': 1.}
        pixel_shape, macros = None, {}
        if use_pixels:
            gym_w, gym_h, cart_hw, cart_hh, pole_w = h_defines(__file__, 'GYM_W', 'GYM_H', 'GYM_CART_HW',
                                                               'GYM_CART_HH', 'GYM_POLE_W')
            h, w = gym_h / pixel_scale, gym_w / pixel_scale
            assert h.is_integer() and w.is_integer(), f'{gym_w:g}x{gym_h:g} / pixel_scale must be whole'
            pixel_shape = (1, int(h), int(w))
            p = pixel_scale  # bounds cartpole.h's env_sparse_pixel_obs
            along, across = length * gym_w / x_threshold + p, pole_w + p
            box_w = along * math.sin(theta_threshold) + across * math.cos(theta_threshold)
            n_cart = math.ceil(2 * cart_hw / p + 1) * math.ceil(2 * cart_hh / p + 1)
            n_pole = math.ceil(box_w / p) * math.ceil(math.hypot(along, across) / p)
            macros = {'MAX_SPARSE_PIXEL_OBS': min(n_cart + n_pole, math.prod(pixel_shape))}
        super().__init__(n_agents=n_agents, use_pixels=use_pixels, key_map=key_map, n_rows=n_rows,
                         config_bytes=config_bytes, disc_acts=() if continuous else 2, n_cont_acts=int(continuous),
                         pixel_shape=pixel_shape, macros=macros, **kwargs)
