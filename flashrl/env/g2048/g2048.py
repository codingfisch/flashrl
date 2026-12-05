import struct
from ..base import EnvBase


class G2048(EnvBase):
    ENV_METRICS = ('score', 'max_tile', 'win')
    KEY_MAP = {'a': 0, 'd': 1, 'w': 2, 's': 3}
    FPS = 30
    TARGET = {'metric': 'win'}  # share of games reaching win_tile; GPU-only (~35+ min on the CPU even with CPU_RULE)
    CONFIGS = {
        'state': {'n_layers': 4, 'n_hidden': 192, 'n_agents': 8192, 'lr': .002, 'n_steps': 512, 'gamma': .9995,
                  'lambda_': .9, 'entropy_coef': .002, 'cooldown': .2, 'n_epochs': 680,
                  'threshold': .7},  # ~40 s, greedy win .77/.70/.76 (3 seeds), 2026-10-30
    }

    def __init__(self, n_agents=4096, win_tile=2048, **kwargs):
        config_bytes = struct.pack('i', win_tile.bit_length() - 1)
        super().__init__(n_agents=n_agents, n_rows=12, config_bytes=config_bytes, **kwargs)
