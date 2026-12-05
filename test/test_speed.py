# common.train's ns per agent-step vs ~/.cache/flashrl/speed_<gpu>.txt (per machine, not in the repo), on the
# workloads users run, each with the backend jit picks for it and each stressing a different part of the code:
# - a timing runs MIN_MS worth of epochs, so launch-bound workloads (~0.3ms epochs) time cleanly;
#   the min of REPS counts
# - the cases interleave, shuffled per rep, so a case's reps follow different cases' power draw,
#   which moves the boost clock
# - a baseline takes each case's median over ROUNDS rounds with fresh setups: one round can be off
#   by up to 17%, and some cases' speed depends on the instance (g2048 mlp: two modes 4% apart)
# - a case slower than its baseline runs once more, fresh: a regression persists, a slow moment
#   (cookie: +37%) does not
# - other compute processes on the GPU show up as NOTES (no baseline store)
import os
import re
import torch
import pytest
import random
import subprocess
import flashrl as frl
from pathlib import Path
from typing import NamedTuple
from conftest import read_baseline
from common import Config, make_env, make_net, train
from flashrl.jit import CACHE_DIR
REPS = int(os.environ.get('SPEED_REPS', 7))  # the baseline needs the same number
ROUNDS = 5 if os.environ.get('UPDATE_BASELINE') == '1' else 1
MIN_MS = 5
PONG = dict(use_pixels=1, pixel_scale=2, repeat_action_probability=.25, frameskip=4)
BREAKOUT = dict(use_pixels=1, pixel_scale=4, repeat_action_probability=.25, frameskip=4, fire_reset=1)
SNAKE = dict(size_x=32, size_y=32, view=8, n_agents_per_env=4)
GPU = re.sub(r'\W+', '_', torch.cuda.get_device_name()).lower()
REPORT = dict(title='speed', unit='ns per agent-step', baseline=CACHE_DIR/f'speed_{GPU}.txt',
              change=1.05, trend=1.15, fmt='.3g', store='.4e')  # idle GPU: within 4%
METRICS = {}  # 'speed/backend/workload' -> ns per agent-step
NOTES = []


class Workload(NamedTuple):
    Env: type
    env: dict
    n_agents: int
    n_steps: int
    nets: dict  # 'mlp'/'mingru' -> net kwargs
    optim: str = 'muon'
    n_runs: int = 1
    embed: dict = None  # PatchEmbed kwargs


WORKLOADS = {  # examples/' and train.py's, at their sizes
    'cookie':        Workload(frl.env.Cookie, {}, 4096, 32, {'mlp': dict(n_hidden=32)}),
    'cookie_hidden': Workload(frl.env.Cookie, dict(hide_cookie=True), 4096, 32,
                              {'mingru': dict(n_hidden=32)}),
    'cookie_runs4':  Workload(frl.env.Cookie, {}, 4 * 4096, 32, {'mlp': dict(n_hidden=64)},
                              'adam', 4),  # train.py
    'cartpole':      Workload(frl.env.Cartpole, {}, 4096, 128,
                              {'mlp': dict(n_hidden=32, use_norm=False)}),
    'snake':         Workload(frl.env.Snake, SNAKE, 4096, 128,
                              {'mingru': dict(n_hidden=64, n_layers=2)}),
    'pong':          Workload(frl.env.AtariPong, PONG, 4096, 128,
                              {'mlp': dict(n_hidden=128, n_layers=2)},
                              embed=dict(patch_size=16, embed_dim=4)),
    'breakout':      Workload(frl.env.AtariBreakout, BREAKOUT, 4096, 256,
                              {'mlp': dict(n_hidden=128, n_layers=2), 'mingru': dict(n_hidden=128, n_layers=1)},
                              'anvil2', embed=dict(patch_size=8, embed_dim=8)),
    'g2048':         Workload(frl.env.G2048, {}, 16384, 512,
                              {'mlp': dict(n_hidden=192, n_layers=4), 'mingru': dict(n_hidden=64, n_layers=2)},
                              'anvil2'),
}


def make_env_net(config, backend):  # above CASES, which calls it at import
    w = WORKLOADS[config]
    cfg = Config(w.Env, w.env, w.n_agents, n_layers=1, embed=w.embed)  # the nets' default n_layers
    cfg = cfg._replace(**w.nets[backend.split('-')[0]])
    env = make_env(cfg)
    torch.manual_seed(0)
    return env, make_net(cfg, backend, env).to(env.device)


CASES = []
for config, w in WORKLOADS.items():
    for arch in w.nets:
        tiny = frl.flash.cuda.uses_tiny(*make_env_net(config, arch), w.n_steps, w.n_runs)
        CASES.append((config, f'{arch}-{"tiny" if tiny else "gemm"}'))


def build(config, backend):
    w = WORKLOADS[config]
    frl.flash.cuda.jit_net(*make_env_net(config, backend), n_steps=w.n_steps, n_runs=w.n_runs)


@pytest.mark.parametrize('config, backend', CASES)
def test_speed(config, backend, timings):
    t = timings[config, backend]
    if isinstance(t, Exception):
        raise t
    METRICS[f'speed/{backend}/{config}'] = t
    assert t > 0


@pytest.fixture(scope='session')
def timings(request):  # case -> ns per step, or its setup error
    selected = [(item.callspec.params['config'], item.callspec.params['backend'])
                for item in request.session.items if item.module.__name__ == __name__]
    others = other_procs()
    budget = torch.cuda.memory_allocated() + torch.cuda.mem_get_info()[0] // 2
    rounds = [measure(selected, budget) for _ in range(ROUNDS)]
    out = {}
    for case, t in rounds[0].items():
        if isinstance(t, Exception):
            out[case] = t
        else:
            out[case] = sorted(r[case] for r in rounds)[ROUNDS // 2]  # the median
    baseline = read_baseline(REPORT['baseline'])
    slow = []
    for case, t in out.items():
        limit = REPORT['change'] * baseline.get(f'speed/{case[1]}/{case[0]}', float('inf'))
        if not isinstance(t, Exception) and t > limit:
            slow.append(case)
    if ROUNDS == 1 and slow:
        for case, t in measure(slow, budget).items():
            out[case] = min(t, out[case])
    others |= other_procs()
    NOTES.extend(f'shared the GPU with pid {pid}: {cmd}' for pid, cmd in others.items())
    return out


def measure(cases, budget):  # one round, in groups that fit in memory
    setups = {}
    out = {}
    for case in cases:
        try:
            w = WORKLOADS[case[0]]
            env, net = make_env_net(*case)
            bufs = frl.get_buffers(env, net, w.n_steps)
            frl.flash.setup_flash(env, net, bufs, n_runs=w.n_runs, optim=w.optim)
            env.reset(bufs['env_rand'][0])
            setups[case] = env, net, bufs
        except Exception as e:  # raised by its own test
            out[case] = e
        if torch.cuda.memory_allocated() > budget:
            out |= time_group(setups)
            setups.clear()
    return out | time_group(setups)


def time_group(setups):  # one sync at the end
    epochs = {}
    for case, (env, net, bufs) in setups.items():  # call 1: lazy init; call 2: sets epochs per timing
        for _ in range(2):
            start, end = timed_train(env, net, bufs, 1)
        end.synchronize()
        epochs[case] = max(1, round(MIN_MS / start.elapsed_time(end)))
    events = {case: [] for case in setups}
    for rep in range(REPS):
        order = list(setups)
        random.Random(rep).shuffle(order)
        for case in order:
            events[case].append(timed_train(*setups[case], epochs[case]))
    torch.cuda.synchronize()
    out = {}
    for case, evs in events.items():
        n_agent_steps = setups[case][2]['value'].numel()  # bufs' value: [step, agent]
        out[case] = min(s.elapsed_time(e) for s, e in evs) * 1e6 / epochs[case] / n_agent_steps
    return out


def timed_train(env, net, bufs, epochs):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    train(env, net, bufs, epochs=epochs, check=False)  # no per-epoch sync in the timing
    end.record()
    return start, end


def other_procs():  # small contexts (editors, browsers) launch no real work
    uuid = f'GPU-{torch.cuda.get_device_properties(0).uuid}'
    query = ['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,used_memory',
             '--format=csv,noheader,nounits']
    out = subprocess.run(query, capture_output=True, text=True).stdout
    procs = {}
    for line in out.splitlines():
        if line.count(', ') != 2:
            continue
        gpu, pid, mem = line.split(', ')
        if gpu != uuid or int(pid) == os.getpid() or int(mem) < 256:
            continue
        try:
            cmd = Path(f'/proc/{pid}/cmdline').read_text(errors='replace').replace('\0', ' ')
        except OSError:
            cmd = '?'
        procs[int(pid)] = ' '.join(cmd.split())
    return procs
