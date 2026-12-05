import struct
from ..base import EnvBase, h_defines


class AtariBreakout(EnvBase):
    ENV_METRICS = ('score',)
    KEY_MAP = {'a': 3, 'd': 2, ' ': 1}
    FPS = 60  # the Atari's frames/s; an instance's steps/s divides it by its mean frameskip: the original speed
    TARGET = {'metric': 'score', 'threshold': 100}
    CONFIGS = {  # pixels: AtariPong's + long credit assignment (2026-10-29); ram: defaults (2026-11-06)
        'pixels': {'env_kwargs': {'use_pixels': True, 'pixel_scale': 4, 'frameskip': 4},
                   'embed': {'patch_size': 8, 'embed_dim': 8}, 'n_hidden': 128, 'n_layers': 2, 'lr': .005,
                   'gamma': .9999, 'lambda_': .98, 'n_steps': 256, 'sched_end': .5, 'cooldown': .2,
                   'n_epochs': 350},  # 4.5 s, 45/48 seeds >= 100
        'ram': {'env_kwargs': {'use_pixels': False, 'frameskip': 4}, 'n_epochs': 5664},  # 19 s, 7/8, median 395
    }

    def __init__(self, n_agents=4096, fire_reset=True, max_episode_frames=108000, episodic_life=False,
                 frameskip=4, repeat_action_probability=.25, pixel_scale=8, use_rgb=False, use_pixels=True,
                 **kwargs):
        assert not use_rgb or use_pixels, 'use_rgb needs use_pixels=True'
        lo, hi = frameskip if isinstance(frameskip, tuple) else (frameskip, frameskip + 1)
        assert 1 <= lo < hi, f'frameskip must be an int or (lo, hi) with 1 <= lo < hi, got {frameskip}'
        self.FPS = self.FPS / ((lo + hi - 1) / 2)  # skips lo..hi-1 frames a step
        self.pixel_scale = pixel_scale
        config_bytes = struct.pack('iifiii', lo, hi, repeat_action_probability, fire_reset,
                                   max_episode_frames, episodic_life)  # max_episode_frames 0: off
        frame_h, frame_w = h_defines(__file__, 'FRAME_H', 'FRAME_W')
        pixel_shape = (3 if use_rgb else 1, frame_h // pixel_scale, frame_w // pixel_scale)
        macros = {'PIXEL_SCALE': pixel_scale} if use_pixels else {}
        super().__init__(n_agents=n_agents, use_pixels=use_pixels, n_rows=33,  # sextant rows
                         config_bytes=config_bytes, pixel_shape=pixel_shape, macros=macros, **kwargs)
