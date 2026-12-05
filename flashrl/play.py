import os
import re
import sys
import torch
import termios
from tty import setraw
from select import select
from contextlib import nullcontext
from tempfile import TemporaryFile
from shutil import get_terminal_size
from time import perf_counter, sleep
from unicodedata import east_asian_width
PANEL_W = 40
PANEL_H = 36
FRAME_W = 140


@torch.no_grad()
def play(env, net=None, interact=False, episodes=None, fps=None, seconds=None, env_idx=0, pbar=None, speed=1):
    if interact and env_idx is None: env_idx = 0
    fps = fps or env.FPS
    seconds = env.PLAY_TIME if seconds is None else seconds
    max_steps = round(seconds * fps) if seconds else float('inf')  # 0: one whole episode
    episodes = episodes or (float('inf') if seconds else 1)
    n_cols = int(min(episodes, max_steps))  # an episode lasts >= 1 step
    nb = 'ipykernel' in sys.modules
    if interact and (nb or not sys.stdin.isatty()): raise NotImplementedError('interact needs a terminal')
    if nb: from IPython.display import display
    if interact: print('Press keys to act, m for model act, +/- for speed, q to quit')
    render, n = env_idx is not None, env.n_agents_per_env
    agents = slice(env_idx * n, (env_idx+1) * n) if render else slice(None)
    with torch.device(env.device):
        if net is not None:
            rnn_h = torch.zeros(env.n_agents, net.n_layers, net.n_hidden * net.is_rnn)
        act =     torch.zeros(env.n_agents, env.n_act)
        reward =  torch.zeros(env.n_agents)
        done =    torch.zeros(env.n_agents, dtype=torch.int8)
        metrics = torch.zeros(env.n_env_metrics, env.n_agents)
        returns = torch.zeros(env.n_agents, n_cols)
        episode = torch.zeros(env.n_agents, dtype=torch.int32)
    i, handle, t_next, draw_at, key = 0, None, perf_counter(), 0, 'm'
    keys = interact or (render and not nb and sys.stdin.isatty())  # watching: +/- for speed, q to quit
    while episode[agents].min() < episodes and i < max_steps:
        drawn = render and i >= draw_at
        if drawn:
            header = play_header(episode[agents].min().item() + 1, i + 1, speed,
                                 f'/{episodes}' * (episodes < max_steps))
            if pbar is not None:
                pbar.side = [header] + beside_lines(env)
                pbar.refresh()
            elif nb:
                frame = {'text/plain': header + '\n' + render_ansi(env, env_idx)}
                handle = handle or display(frame, raw=True, display_id=True)
                handle.update(frame, raw=True)
            else:
                print(f'\033[{env.n_rows + 1}A' * (i > 0) + header, end='     \n')
                env.render(env_idx)
        act.zero_()
        if net is not None:
            obs = env.get_obs(env.ram, embed=getattr(net, 'embed', None))
            if net.is_rnn: output, rnn_h = net(obs, rnn_h)
            else:          output = net(obs)
            act[:, :env.n_cont_acts] = output[:, :env.n_cont_acts].clip(-1, 1)
            for h, logits_h in enumerate(output[:, 2*env.n_cont_acts:-1].split(env.disc_acts, -1)):
                act[:, env.n_cont_acts + h] = logits_h.argmax(-1)
        if drawn:
            key = '' if interact else 'm'
            t_next += 1 / (fps * min(speed, 1))
            if not keys: sleep(max(0, t_next - perf_counter()))
            else:
                k = get_pressed_key(max(0, t_next - perf_counter()))
                speed *= 2 ** (k.count('+') - k.count('-'))
                if 'q' in k: break
                if interact and (k := k.replace('+', '').replace('-', '')): key = k[-1]
            draw_at = i + max(1, round(speed))
        if key != 'm':
            if env.n_disc_acts:
                v = env.key_map.get(key, 0)
                head, a = v if isinstance(v, tuple) else (0, v)
                act[agents, env.n_cont_acts + head] = a
            elif env.n_cont_acts:
                act[agents, :env.n_cont_acts] = 0
                act[agents, 0] = env.key_map.get(key, 0.0)
        env.step(act, torch.rand(env.n_envs, env.n_rands, device=env.device), reward, done, metrics)
        if net is not None and net.is_rnn: rnn_h = rnn_h * (1 - done.view(-1, 1, 1))
        active = episode < n_cols
        returns[torch.arange(env.n_agents), episode.clamp(max=n_cols - 1)] += reward * active
        episode += done.bool() & active
        i += 1
    return returns


def play_header(episode, step, speed, total=''):  # total: e.g. '/3'
    speed_label = f' | {"⏩" if speed > 1 else "🐢"} {speed:g}x' * (speed != 1)
    return f'Episode {episode}{total} | step {step}{speed_label}'


def get_pressed_key(timeout):
    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)
    try:
        setraw(fd, termios.TCSANOW)
        return os.read(fd, 64).decode(errors='replace') if select([fd], [], [], timeout)[0] else ''
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)


def render_ansi(env, env_idx):
    sys.stdout.flush()
    saved = os.dup(1)
    with TemporaryFile() as f:
        os.dup2(f.fileno(), 1)
        try:
            env.render(env_idx)
        finally:
            os.dup2(saved, 1)
            os.close(saved)
        f.seek(0)
        return f.read().decode(errors='replace')


def play_beside(env, net, bufs, pbar, fps, seconds=None):
    seconds = env.PLAY_TIME if seconds is None else seconds
    t_next = perf_counter()
    t_end = t_next + (seconds or float('inf'))
    while t_next < t_end:
        step_beside(env, net, bufs, pbar, speed=fps / env.FPS)
        if not seconds and bufs['done'][0, 0]: break  # env 0's game resets after its last step
        t_next += 1 / fps
        wait = max(0, t_next - perf_counter())
        if sys.stdin.isatty():
            k = get_pressed_key(wait)
            fps *= 2 ** (k.count('+') - k.count('-'))  # +/-: speed
        else: sleep(wait)


def step_beside(env, net, bufs, pbar, n_steps=1, speed=1):
    from .flash import rollout
    stream = bufs.setdefault('side_stream', torch.cuda.Stream() if env.device != 'cpu' else None)  # render syncs
    with torch.cuda.stream(stream) if stream else nullcontext():
        n, episode = bufs.setdefault('side_count', torch.zeros(2, dtype=torch.int32, device=env.device)).tolist()
        pbar.side = [play_header(episode + 1, n + 1, speed)] + beside_lines(env)
        pbar.refresh()
        for _ in range(n_steps):
            rollout(env, net, bufs)
            bufs['side_count'][1] += bufs['done'][0, 0]
        bufs['side_count'][0] += n_steps


def beside_lines(env):
    cols, rows = get_terminal_size()
    cols, h = min(cols, FRAME_W), min(rows - 4, PANEL_H)
    return render_grid(env, h, min(PANEL_W, cols // 2))


def render_grid(env, max_h, max_w):
    first = render_ansi(env, 0).splitlines()
    h, w = len(first), max(map(width, first))
    n_rows, n_cols = max(1, (max_h + 1) // (h + 1)), max(1, (max_w + 1) // (w + 1))
    while n_rows * n_cols > env.n_envs and n_cols > 1: n_cols -= 1
    while n_rows * n_cols > env.n_envs: n_rows -= 1
    tiles = [first] + [render_ansi(env, i).splitlines() for i in range(1, n_rows * n_cols)]
    tiles = [[line + ' ' * (w - width(line)) for line in t + [''] * (h - len(t))] for t in tiles]
    lines = []
    for r in range(n_rows):
        row = tiles[r * n_cols:(r + 1) * n_cols]
        lines += [''] * (r > 0) + [' '.join(t[i] for t in row) for i in range(h)]
    return lines


def width(line):
    return sum(1 + (east_asian_width(c) in 'WF') for c in re.sub(r'\x1b\[[0-9;]*m', '', line))
