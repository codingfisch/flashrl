import struct
from ..base import EnvBase


class Cookie(EnvBase):
    ENV_METRICS = ('good_act',)
    KEY_MAP = {'a': 1, 'd': 2, 'w': 3, 's': 4}
    FPS = 5
    PLAY_TIME = 5
    TARGET = {'metric': 'good_act'}
    CONFIGS = {  # 8/8 seeds within the budget
        'state': {'n_hidden': 32, 'lr': .02, 'n_steps': 32, 'cooldown': .2, 'n_epochs': 50,
                  'threshold': .99},  # 0.011 s, 16/16, web's hparams, 2026-10-24
        'hide': {'env_kwargs': {'hide_cookie': True}, 'net': 'mingru', 'n_hidden': 16, 'optim': 'muon', 'gamma': .9,
                 'n_steps': 32, 'n_epochs': 1650, 'threshold': .99},  # 0.4 s
        'pixels': {'env_kwargs': {'use_pixels': True}, 'n_hidden': 128, 'lr': .002, 'gamma': .999, 'lambda_': .98,
                   'entropy_coef': .02, 'n_steps': 32, 'n_epochs': 300, 'threshold': .97},  # 0.26 s, 8/8, 2026-10-26
    }

    def __init__(self, n_agents=4096, size_x=8, size_y=8, hide_cookie=False, use_pixels=False, **kwargs):
        config_bytes = struct.pack('iii', size_x, size_y, hide_cookie)
        super().__init__(n_agents=n_agents, use_pixels=use_pixels, n_rows=size_y,
                         config_bytes=config_bytes, pixel_shape=(1, size_y, size_x), **kwargs)
