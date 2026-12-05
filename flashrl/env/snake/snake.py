from ..base import EnvBase


class Snake(EnvBase):
    ENV_METRICS = ('length',)
    KEY_MAP = {'a': 1, 'd': 2, 'w': 3, 's': 4}
    FPS = 8
    TARGET = {'metric': 'length'}
    CONFIGS = {
        '8x8': {'n_hidden': 32, 'lr': .02, 'n_steps': 64, 'cooldown': .2, 'n_epochs': 240,
                'threshold': 25},  # 0.24 s, 4/4, web's hparams and threshold, one-grid obs 2026-10-26
        '32x32': {'env_kwargs': {'size_x': 32, 'size_y': 32, 'view': 8, 'n_agents_per_env': 4}, 'n_hidden': 128,
                  'n_layers': 2, 'optim': 'muon', 'n_epochs': 460, 'threshold': 25},  # 6 s, 4/4, heads 1 2026-10-28
    }

    def __init__(self, n_agents=4096, size_x=8, size_y=8, n_agents_per_env=1, n_food=None, view=None,
                 food_hint=False, walls_kill=True, use_pixels=True, **kwargs):
        n_food = n_agents_per_env if n_food is None else n_food
        assert size_x >= n_agents_per_env, 'snakes start side by side in one row'
        assert size_x * size_y >= n_agents_per_env + n_food, 'no room for the snakes and food'
        if view is None:  # obs size independent of the board
            view = min(10, (min(size_x, size_y) - 1) // 2 * 2) if use_pixels else 0
        assert view % 2 == 0 and view >= 0, 'view must be even and >= 0'
        assert not view or use_pixels, 'view needs use_pixels'
        assert walls_kill or view <= min(size_x, size_y), 'a wrapping view must fit the board'
        assert view or not food_hint, 'food_hint needs a view window'
        macros = {'BOARD_W': size_x, 'BOARD_H': size_y, 'VIEW': view, 'N_FOOD': n_food,
                  'N_RANDS': 2 * max(n_agents_per_env, n_food), 'WALLS_KILL': int(walls_kill),
                  'FOOD_HINT': int(food_hint)}
        multi = n_agents_per_env > 1  # adds an other-heads channel to the full board
        pixel_shape = (1, view, view) if view else (3 + multi, size_y, size_x)
        super().__init__(n_agents=n_agents, use_pixels=use_pixels, n_rows=size_y,
                         config_bytes=b'', n_raw_obs=2 * (n_agents_per_env + n_food),
                         pixel_shape=pixel_shape, n_agents_per_env=n_agents_per_env, macros=macros, **kwargs)
