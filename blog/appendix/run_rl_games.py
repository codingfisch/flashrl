# pip install "rl_games @ git+https://github.com/Denys88/rl_games@8b63c3c" envpool tensorboard torch==2.14.1
# (torch 2.15 + triton 3.9 does not learn)
import sys
import yaml
import rl_games
import subprocess
import statistics
from pathlib import Path
from rl_games.torch_runner import Runner
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
RUNS = Path(__file__).parent / 'rl_games_runs'
PONG_CONFIG = Path(rl_games.__file__).parent / 'configs/atari/ppo_pong_envpool.yaml'
CONFIGS = {'default': ({}, 20), 'sticky': ({'repeat_action_probability': .25}, 16)}


def train(name, seed):
    config = yaml.safe_load(PONG_CONFIG.read_text())
    cfg = config['params']['config']
    env_cfg = cfg['env_config']
    config['params']['seed'] = env_cfg['seed'] = seed
    env_cfg.update(CONFIGS[name][0])  # sticky actions are ALE v5's default, envpool's is 0
    cfg['max_lr'] = 1e-2  # rl_games 2.0 lowered adaptive lr's ceiling to 1e-3, this restores it
    cfg['train_dir'] = str(RUNS)
    cfg['full_experiment_name'] = f'{name}_s{seed}'
    runner = Runner()
    runner.load(config)
    runner.run({'train': True})


def load(name, seed):
    events = EventAccumulator(str(RUNS / f'{name}_s{seed}' / 'summaries'))
    events.Reload()
    rewards = events.Scalars('rewards/time')  # step is seconds since training start
    return [r.value for r in rewards], [r.step for r in rewards]


def first(points, seconds, target):
    return next((s for x, s in zip(points, seconds) if x >= target), float('inf'))


if len(sys.argv) == 3:
    train(sys.argv[1], int(sys.argv[2]))
    sys.exit()
median = statistics.median
for name, (_, score_to_win) in CONFIGS.items():
    runs = []
    for seed in range(1, 17):
        subprocess.run([sys.executable, __file__, name, str(seed)], check=True)
        runs.append(load(name, seed))
    final = [p[-1] for p, _ in runs]  # rl_games logs a running mean over the last games
    print(f'Pong with rl_games ({name}), median of 16 seeds:\n'
          f'  beats the computer  {median(first(*r, .01) for r in runs):6.2f} s\n'
          f'  16 points           {median(first(*r, 16) for r in runs):6.2f} s\n'
          f'  training done       {median(s[-1] for _, s in runs):6.2f} s\n'
          f'  final points        {median(final):6.1f}    (worst {min(final):.1f}, '
          f'{sum(f >= score_to_win for f in final)}/16 seeds >= {score_to_win})')
    print('final points per seed:', ' '.join(f'{f:.1f}' for f in final))
