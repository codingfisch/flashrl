import struct
from ..base import EnvBase


class SelfplayPong(EnvBase):
    ENV_METRICS = ('hit_rate',)
    KEY_MAP = {'w': 1, 's': 2}
    FPS = 12
    PLAY_TIME = 50  # a trained rally never ends
    TARGET = {'metric': 'hit_rate', 'threshold': .99}  # ~100 hits per rally
    CONFIGS = {
        'state': {'n_hidden': 32, 'lr': .02, 'n_steps': 64, 'cooldown': .2,
                  'n_epochs': 80},  # 0.027 s, 16/16, web's hparams, 2026-10-24
        'pixels': {'env_kwargs': {'use_pixels': True}, 'n_hidden': 32, 'lr': .01, 'n_steps': 64, 'cooldown': .2,
                   'n_epochs': 80},  # 0.084 s, 24/24, web's hparams, 2026-10-24
    }

    def __init__(self, n_agents=4096, size_x=16, size_y=8, max_dy=1., paddle_height=3, use_pixels=False, **kwargs):
        config_bytes = struct.pack('iiif', size_x, size_y, paddle_height, max_dy)
        super().__init__(n_agents=n_agents, use_pixels=use_pixels, n_rows=size_y,
                         config_bytes=config_bytes, pixel_shape=(1, size_y, size_x),
                         macros={'MAX_SPARSE_PIXEL_OBS': 1 + 2 * paddle_height} if use_pixels else {}, **kwargs)
