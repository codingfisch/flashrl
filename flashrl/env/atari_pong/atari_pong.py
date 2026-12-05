import struct
from ..base import EnvBase, h_defines


class AtariPong(EnvBase):
    ENV_METRICS = ('points_diff',)  # the game's score minus the bot's
    KEY_MAP = {'w': 1, 's': 2}
    FPS = 60  # the Atari's frames/s; an instance's steps/s divides it by its mean frameskip: the original speed
    TARGET = {'metric': 'points_diff', 'threshold': 13}  # Karpathy's Pong video
    CONFIGS = {  # 2026-11-05: 41/48 seeds >= 13 points, median 16.3, worst 10; 200 epochs: 47/48 >= 16
        'pixels': {'env_kwargs': {'use_pixels': True, 'pixel_scale': 4, 'frameskip': 4},
                   'embed': {'patch_size': 8, 'embed_dim': 8}, 'n_hidden': 128, 'n_layers': 2, 'lr': .005,
                   'sched_end': .5, 'cooldown': .2,
                   'n_epochs': 150},
        'ram': {'env_kwargs': {'use_pixels': False, 'frameskip': 4}, 'n_hidden': 32, 'n_layers': 2, 'lr': .02,
                'n_steps': 64, 'cooldown': 1., 'n_epochs': 210},  # 0.09 s
    }

    def __init__(self, n_agents=4096, win_score=21, frameskip=4, repeat_action_probability=.25,
                 pixel_scale=8, use_rgb=False, use_pixels=True, **kwargs):
        assert not use_rgb or use_pixels, 'use_rgb needs use_pixels=True'
        assert win_score < 100, 'the scores draw two digits'  # also atari_pong.h's N_OVERLAY_ROWS
        lo, hi = frameskip if isinstance(frameskip, tuple) else (frameskip, frameskip + 1)
        assert 1 <= lo < hi, f'frameskip must be an int or (lo, hi) with 1 <= lo < hi, got {frameskip}'
        self.FPS = self.FPS / ((lo + hi - 1) / 2)  # skips lo..hi-1 frames a step
        self.pixel_scale = pixel_scale
        config_bytes = struct.pack('iifi', lo, hi, repeat_action_probability, win_score)
        frame_h, frame_w = h_defines(__file__, 'FRAME_H', 'FRAME_W')
        pixel_shape = (3 if use_rgb else 1, frame_h // pixel_scale, frame_w // pixel_scale)
        macros = {'PIXEL_SCALE': pixel_scale} if use_pixels else {}
        super().__init__(n_agents=n_agents, use_pixels=use_pixels, n_rows=27,  # braille rows
                         config_bytes=config_bytes, pixel_shape=pixel_shape, macros=macros, **kwargs)
