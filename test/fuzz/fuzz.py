import os
import random
import struct
import flashrl as frl
from types import SimpleNamespace
from flashrl.env.base import EnvBase
import common  # not from-import: common imports Fuzz from here, so it is half-loaded when this runs
FUZZ_PINNED = list(range(8))
FUZZ_SLOW = FUZZ_PINNED[2:]  # --full only


class Fuzz(EnvBase):  # every shape is a jit macro (see fuzz.h)
    ENV_METRICS = ('hits',)

    def __init__(self, n_agents=4096, n_raw_obs=7, disc_acts=(3,), n_cont_acts=0,
                 n_agents_per_env=1, n_rands=1, n_ram_bytes=None, done_rate=.05, max_steps=64,
                 reward_scale=1., device=None, **kwargs):
        macros = {'N_RANDS': n_rands, 'FUZZ_RAM_BYTES': n_ram_bytes or 4 * n_agents_per_env + 4}
        config_bytes = struct.pack('fif', done_rate, max_steps, reward_scale)
        super().__init__(n_agents=n_agents, device=device, n_rows=1,
                         config_bytes=config_bytes, n_raw_obs=n_raw_obs, disc_acts=disc_acts,
                         n_cont_acts=n_cont_acts, n_agents_per_env=n_agents_per_env, macros=macros,
                         **kwargs)


def fuzz_config(seed):  # biased to tile boundaries
    rng = random.Random(seed)
    pick = rng.choice
    widths = [w for k in range(1, 13) for w in (16 * k - 1, 16 * k, 16 * k + 1)] + [129, 194, 200, 256]
    n_cont_acts = pick([0, 0, 0, 1, 2, 3])
    n_heads = pick([0, 1, 2] if n_cont_acts else [1, 2])
    disc_acts = tuple(pick([2, 3, 5, 15, 16, 17, 33]) for _ in range(n_heads))
    n_agents_per_env = pick([1, 2, 4, 8])
    # n_raw_obs >= 2: a 1-obs env is unrealistic, its norm.weight grad one near-cancelling sum
    env = dict(n_raw_obs=pick(list(range(2, 9)) + widths[:24]), disc_acts=disc_acts,
               n_cont_acts=n_cont_acts, n_agents_per_env=n_agents_per_env,
               n_rands=rng.randint(1, 5), n_ram_bytes=4 * n_agents_per_env + 4 + pick([0, 0, 4, 100]),
               done_rate=pick([0., .01, .05, .3, 1.]), max_steps=pick([1, 2, 7, 64, 1000]))
    n_hidden = pick(widths[:12] if rng.random() < .5 else widths)  # half small, where tiny fits
    n_agents = 16 * pick([1, 2, 3, 13, 64, 65])
    cfg = common.Config(Fuzz, env, n_agents=n_agents, n_hidden=n_hidden, n_layers=rng.randint(1, 5),
                        use_norm=rng.random() < .8, warmup=pick([0, 0, 1]),
                        n_steps=pick([1, 2, 7, 17] + [16, 32, 64] * 2), n_runs=rng.randint(1, 3),
                        n_agents_per_run=16 * pick([1, 3, 13]))
    # >= 1024 samples per run, like real batches: fewer leave the backward's fp16 noise unaveraged
    min_steps = -(-1024 // min(cfg.n_agents, cfg.n_agents_per_run))
    cfg = cfg._replace(n_steps=max(cfg.n_steps, min_steps))
    # skip the tiny builds uses_tiny would not pick (forced, they raise), single-run or test_runs_*
    backends = [b for b in common.BACKENDS if b.endswith('gemm') or tiny_fits(cfg, b)]
    return cfg._replace(backends=backends)


def tiny_fits(cfg, backend):  # no tiny_rules broken, alone or as test_runs_*' batch
    env = cfg.env
    net = SimpleNamespace(n_obs=env['n_raw_obs'], embed=None, n_hidden=cfg.n_hidden,
                          n_layers=cfg.n_layers, use_norm=cfg.use_norm, is_rnn=backend == 'mingru-tiny')
    n_output = sum(env['disc_acts']) + 2 * env['n_cont_acts'] + 1
    for n_agents, n_runs in [(cfg.n_agents, 1), (cfg.n_runs * cfg.n_agents_per_run, cfg.n_runs)]:
        shapes = SimpleNamespace(n_output=n_output, n_agents_per_env=env['n_agents_per_env'],
                                 n_ram_obs_bytes=4 * env['n_agents_per_env'],  # fuzz.h's
                                 n_ram_bytes=env['n_ram_bytes'], n_agents=n_agents)
        for broken, _ in frl.flash.cuda.tiny_rules(shapes, net, cfg.n_steps, n_runs):
            if broken:
                return False
    return True


def fuzz_seeds(seeds, n, start):
    return [int(s) for s in seeds.split(',') if s] + [(start + i) % 10 ** 6 for i in range(n)]


def fuzz_name(seed):  # fixed width, so -k fuzz000001 does not match fuzz000012
    return f'fuzz{seed:06d}'


# below fuzz_seeds and fuzz_name, which build them
FUZZ_SEEDS = FUZZ_PINNED + fuzz_seeds(os.environ.get('FUZZ_SEED', ''),
                                      int(os.environ.get('FUZZ_N', 0)),
                                      int(os.environ.get('FUZZ_START', random.randrange(10 ** 6))))
FUZZ = {fuzz_name(s): s for s in FUZZ_SEEDS}
