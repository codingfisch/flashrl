# env builds alone, without nets (vs live gymnasium and ALE: test/parity):
# - test_cpu_cuda: cpu build == cuda build, teacher-forced: each step starts both builds from
#   the ram the cuda build left
# - test_invariants: no writes past N_RAM_BYTES, no reads past N_RAM_OBS_BYTES, and the pre-reset
#   ram does not matter
# - test_pixel_obs: get_obs and the patch embedding == probe_obs' pixel-by-pixel obs, on one ram
# - test_frames: a frames env's obs == its single-frame env's current and previous obs, where a
#   new episode repeats its first
# - test_atari_frameskip_sticky: a decision with a drawn frameskip and sticky actions == ALE-v5's
#   semantics, replayed on a frameskip=1 build: skip from [lo, hi), each raw frame repeats the last
#   applied action with p=sticky_p
# - test_atari_max_episode_frames: ALE-v5's cap (108000 frames there) ends a game that never serves
import os
import sys
import torch
import ctypes
import pytest
import inspect
import numpy as np
import flashrl as frl
from pathlib import Path
from flashrl.env.base import embed_key
from common import CONFIGS, PATCHES, make_env, make_embed, assert_equal, rel_err, tick_rand
sys.path.insert(0, str(Path(__file__).parents[1]))  # train.py
import train
N_AGENTS, N_STEPS = 512, 128
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
# not atari_pong_gray16/_rgb: atari_pong_gray's code, which test_jit and test_pixel_obs run
ENVS = ['cookie', 'cookie_pixels', 'selfplay_pong', 'selfplay_pong_pixels', 'cartpole',
        'cartpole_pixels', 'continuous', 'cartpole_frames', 'snake', 'snake_full', 'snake_view',
        'snake_hint', 'snake_multi', 'snake_multi_full', 'snake_wrap', 'snake_ram', 'atari_pong',
        'atari_pong_gray', 'atari_pong_frames', 'atari_breakout', 'atari_breakout_gray',
        'atari_breakout_frames', 'g2048', 'fuzz']
PIXEL_ENVS = ['cookie_pixels', 'selfplay_pong_pixels', 'cartpole_pixels', 'snake', 'snake_full',
              'snake_view', 'snake_hint', 'snake_multi', 'snake_multi_full', 'snake_wrap',
              'atari_pong_gray', 'atari_pong_rgb', 'atari_pong_frames', 'atari_breakout_gray',
              'atari_breakout_frames_patches']
FLOAT_RAM = ['selfplay_pong', 'selfplay_pong_pixels', 'cartpole', 'continuous', 'cartpole_pixels',
             'cartpole_frames']  # fast-math physics: cpu, cuda ~1 ulp apart
FRAMES = {'atari_pong_frames': 'atari_pong_gray',
          'atari_pong_frames_patches': 'sparse',
          'atari_breakout_frames_patches': 'atari_breakout_gray_patches',
          'cartpole_frames': 'cartpole'}  # frames config -> its single-frame config
# cpu only with patches: test_cpu_cuda ties the other frames envs' cpu obs to cuda's
FRAMES_CASES = []
for config in FRAMES:
    FRAMES_CASES.append((config, DEVICE))
    if CONFIGS[config].embed and DEVICE == 'cuda':
        FRAMES_CASES.append((config, 'cpu'))
SKIP_ENVS = [Env for Env in frl.env.ENVS.values() if 'frameskip' in inspect.signature(Env).parameters]
SKIP_KW = {'AtariPong': dict(win_score=2)}  # short games, so episodes end within the test
NOOP = {'AtariBreakout': -1}  # reset's last applied action, else 0
SKIPS = [(4, 0.), ((1, 4), .25), ((2, 5), .5), (6, 1.)]  # 1.: the request never applies
SKIP_AGENTS, SKIP_DECISIONS = 128, 300
PROBE_H = frl.jit.CACHE_DIR/'env_probe.h'  # compiled after env/common.h into an env's cpu build
PROBE_SRC = r'''
#ifdef ENV_HAS_PIXEL_OBS
void probe_obs(i32 n_envs, EnvConfig *config, u8 *ram, i32 stride, f32 *obs) {  // pixel by pixel
    for (i32 e = 0; e < n_envs; e++)
        for (i32 a = 0; a < N_AGENTS_PER_ENV; a++, obs += N_RAW_OBS)
            for (i32 k = 0; k < N_RAW_OBS; k++)
                env_pixel_obs(config, (EnvObsRam*)&ram[(i64)e * stride], a, k, &obs[k]);
}
#endif
'''
METRICS = {}  # 'env/check/config' -> mismatch, reported against baseline.txt by conftest.py


def build(config, _):
    env = new_env(config)
    env.lib  # the property builds the env's lib
    if config in PIXEL_ENVS:
        probe_lib(env)
    if config in PIXEL_ENVS or CONFIGS[config].embed:
        env.embed_lib(embed_key(pixel_embed(env, config)))


@pytest.mark.skipif(DEVICE == 'cpu', reason='no CUDA GPU')
@pytest.mark.parametrize('config', ENVS)
def test_cpu_cuda(config):
    cpu = new_env(config, 'cpu')
    cuda = new_env(config)
    n_ram_bytes = cuda.n_ram_bytes  # ram_stride is padded
    obs_err = 0.
    for i, (acts, rand) in enumerate(random_steps(cuda, N_STEPS + 1)):
        if i == 0:
            cpu.reset(rand)
            cuda.reset(rand.cuda())
        else:
            steps = zip(['reward', 'done'], step(cpu, acts, rand), step(cuda, acts, rand))
            for key, x_cpu, x_cuda in steps:
                assert_equal(x_cuda.cpu(), x_cpu, f'{key} at step {i}')
        ram_cpu = cpu.ram[:, :n_ram_bytes]
        ram_cuda = cuda.ram[:, :n_ram_bytes].cpu()
        if config in FLOAT_RAM:  # per f32; small ints are denormals, so they must match exactly
            f_cpu, f_cuda = ram_cpu.view(torch.float32), ram_cuda.view(torch.float32)
            normal = f_cuda.abs() >= torch.finfo(torch.float32).tiny
            exact = ram_cpu.view(torch.int32) == ram_cuda.view(torch.int32)
            same = exact | (normal & f_cpu.isclose(f_cuda, 1e-5, 1e-6))
        else:
            same = ram_cpu == ram_cuda
        assert torch.all(same), f'ram differs at step {i}'
        cpu.ram.copy_(cuda.ram)  # also the next step's start
        obs_err = max(obs_err, rel_err(cpu.get_obs(cpu.ram), cuda.get_obs(cuda.ram).cpu()))
    METRICS[f'env/cpu_cuda/{config}'] = obs_err
    assert obs_err <= 1e-6  # pixel obs: ulp noise only


@pytest.mark.parametrize('config', ENVS)
def test_invariants(config):
    env = new_env(config)
    n_ram_bytes = env.n_ram_bytes
    stride = -(-n_ram_bytes // 16) * 16 + 16  # >= 16 canary bytes per env
    env.ram_stride = stride
    rand = next(random_steps(env))[1].to(env.device)
    rams = {}
    for fill in [0x00, 0xff]:  # canaries, and the pre-reset ram must not matter
        env.ram = env.ram.new_full((env.n_envs, stride), fill)
        rams[fill] = env.ram
        env.reset(rand)  # may skip bytes it never reads (padding)
    for i, (acts, rand) in enumerate(random_steps(env, seed=1)):
        out = {}
        for fill, ram in rams.items():
            env.ram = ram
            reward, done = step(env, acts, rand)
            out[fill] = (reward, done, env.get_obs(env.ram))
            assert env.ram[:, n_ram_bytes:].eq(fill).all(), f'wrote past N_RAM_BYTES at step {i}'
        for x_zeros, x_ones in zip(out[0x00], out[0xff]):
            assert_equal(x_ones, x_zeros, f'pre-reset ram matters at step {i}')
        reward, done, obs = out[0x00]
        assert torch.all(reward.isfinite()), f'reward not finite at step {i}'
        assert torch.all((done == 0) | (done == 1)), f'done not in {{0, 1}} at step {i}'
        assert torch.all(obs.isfinite()), f'obs not finite at step {i}'
        snapshot = env.ram[:, :env.n_ram_obs_bytes].contiguous()  # what the rollout stores per step
        assert_equal(env.get_obs(snapshot), obs, f'obs read past N_RAM_OBS_BYTES at step {i}')


@pytest.mark.parametrize('config', PIXEL_ENVS)
def test_pixel_obs(config):
    env = new_env(config)
    embed = pixel_embed(env, config)
    lib = probe_lib(env)
    config_cpu = env.config.cpu()  # a local keeps the cpu copy alive during the calls
    pixel_err = patches_err = 0.
    for acts, rand in random_steps(env, N_STEPS // 4):
        step(env, acts, rand)
        ram = env.ram.cpu()
        dense = torch.empty(env.n_agents, *env.obs_shape)
        lib.probe_obs(env.n_envs, config_cpu.data_ptr(), ram.data_ptr(), ram.shape[1], dense.data_ptr())
        pixel_err = max(pixel_err, rel_err(env.get_obs(env.ram).cpu(), dense))
        patches = env.get_obs(env.ram, embed=embed)
        patches_err = max(patches_err, rel_err(patches, embed(dense.to(env.device))))
    METRICS[f'env/pixel/{config}'] = pixel_err
    METRICS[f'env/patches/{config}'] = patches_err
    assert pixel_err <= 2e-6
    assert patches_err <= 1e-5


@pytest.mark.parametrize('config, device', FRAMES_CASES)
def test_frames(config, device):
    single_config = FRAMES[config]
    env = new_env(config, device)
    single = new_env(single_config, device)
    embed = make_embed(CONFIGS[config], env)
    single_embed = make_embed(CONFIGS[single_config], single)
    err_sq = ref_sq = 0.
    for i, (acts, rand) in enumerate(random_steps(env)):
        if i == 0:
            env.reset(rand.to(device))
            single.reset(rand.to(device))
        else:
            reward, done = step(env, acts, rand)
            single_reward, single_done = step(single, acts, rand)
            assert_equal(reward, single_reward, f'frames change the reward at step {i}')
            assert_equal(done, single_done, f'frames change done at step {i}')
        obs = single.get_obs(single.ram, embed=single_embed).flatten(1)
        prev = obs if i == 0 else torch.where(done.bool()[:, None], obs, cur)
        cur = obs
        if embed is not None:  # per patch: current coefficients, then embed_diff_dim of the diff
            c = cur.view(len(cur), -1, single_embed.embed_dim)
            p = prev.view(len(prev), -1, single_embed.embed_dim)
            ref = torch.cat([c, (c - p)[..., :embed.embed_diff_dim]], 2).flatten(1)
        else:
            ref = torch.cat([cur, prev], 1)
        err_sq += (env.get_obs(env.ram, embed=embed).flatten(1) - ref).square().sum().item()
        ref_sq += ref.square().sum().item()
    err = (err_sq / ref_sq) ** .5  # over the run: a diff's coefficients can be all zero for a step
    METRICS[f'env/frames/{config}/{device}'] = err
    assert err <= 1e-5  # a diff's cancellation scales up the frames' ulp noise


@pytest.mark.parametrize('frameskip, sticky_p', SKIPS)
@pytest.mark.parametrize('Env', SKIP_ENVS, ids=[Env.__name__ for Env in SKIP_ENVS])
def test_atari_frameskip_sticky(Env, frameskip, sticky_p):
    if isinstance(frameskip, int):
        lo, hi = frameskip, frameskip + 1
    else:
        lo, hi = frameskip
    kw = SKIP_KW.get(Env.__name__, {})
    env_skip = Env(SKIP_AGENTS, device='cpu', frameskip=frameskip,
                   repeat_action_probability=sticky_p, **kw)
    env_raw = Env(SKIP_AGENTS, device='cpu', frameskip=1, repeat_action_probability=0, **kw)
    zeros = torch.zeros(SKIP_AGENTS, 1)  # the raw build's rand: skip 1, never sticky
    env_skip.reset(zeros)
    env_raw.reset(zeros)
    noop = NOOP.get(Env.__name__, 0)
    rng = np.random.RandomState(0)
    last = np.full(SKIP_AGENTS, noop)
    n_sticky = n_frames = n_differ = n_done = 0
    skips = set()
    for _ in range(SKIP_DECISIONS):
        requested = rng.randint(sum(env_skip.disc_acts), size=SKIP_AGENTS)
        seeds = rng.rand(SKIP_AGENTS).astype(np.float32)
        acts = torch.tensor(requested, dtype=torch.float32)[:, None]
        reward, done = step(env_skip, acts, torch.tensor(seeds)[:, None])
        skip, applied, sticky = ale_replay(seeds, requested, last, lo, hi, sticky_p)
        skips |= set(skip.tolist())
        raw_reward = torch.zeros(SKIP_AGENTS)
        raw_done = torch.zeros(SKIP_AGENTS, dtype=torch.bool)
        for i in range(hi - 1):  # all agents step; those past their skip or done get their ram back
            active = torch.tensor(i < skip) & ~raw_done
            kept = env_raw.ram.clone()
            r, d = step(env_raw, torch.tensor(applied[i], dtype=torch.float32)[:, None], zeros)
            env_raw.ram[~active] = kept[~active]
            raw_reward += torch.where(active, r, 0.)
            raw_done |= active & d.bool()
            last = np.where(active.numpy(), applied[i], last)
            n_sticky += sticky[i][active.numpy()].sum()
            n_differ += (applied[i] != requested)[active.numpy()].sum()
            n_frames += active.sum().item()
        assert_equal(reward, raw_reward, 'reward')
        assert_equal(done.bool(), raw_done, 'done')
        assert_equal(env_skip.ram[:, :env_skip.n_ram_obs_bytes], env_raw.ram[:, :env_raw.n_ram_obs_bytes], 'ram')
        last[raw_done.numpy()] = noop
        n_done += raw_done.sum().item()
    assert skips == set(range(lo, hi)), skips
    tol = 5 * (sticky_p * (1 - sticky_p) * n_frames) ** .5 + 1  # 5 sigma of the binomial
    assert abs(n_sticky - sticky_p * n_frames) <= tol, n_sticky
    assert (n_differ > 0) == (sticky_p > 0), n_differ  # sticky acts happened
    assert n_done or sticky_p == 1, n_done  # sticky_p 1: all NOOP (Breakout never serves)


def ale_replay(seeds, requested, last, lo, hi, sticky_p):  # skip per agent, applied action per frame
    skip = lo + (np.float32(hi - lo) * tick_rand(seeds, 0)).astype(np.int64)
    skip = np.minimum(skip, hi - 1)
    sticky = np.stack([tick_rand(seeds, i + 1) < np.float32(sticky_p) for i in range(hi - 1)])
    applied = []
    for i in range(hi - 1):
        last = np.where(sticky[i], last, requested)
        applied.append(last)
    return skip, np.stack(applied), sticky


def test_atari_max_episode_frames():
    env = frl.env.AtariBreakout(1, device='cpu', frameskip=4, fire_reset=False, max_episode_frames=50,
                                repeat_action_probability=0)
    env.reset(torch.zeros(1, 1))
    dones = []
    for _ in range(26):
        _, done = step(env, torch.zeros(1, 1), torch.zeros(1, 1))
        dones.append(done.item())
    assert dones == [0] * 12 + [1] + [0] * 12 + [1], dones  # 13 decisions x 4 frames >= 50


def test_config_keys():  # parser.set_defaults would take a typo'd TARGET/CONFIGS key silently
    # demo: an env without defaults
    known = vars(train.parse_args(['--env', 'demo'])).keys() | {'metric', 'threshold'}
    for name, Env in frl.env.ENVS.items():
        for config in [Env.TARGET, *Env.CONFIGS.values()]:
            assert set(config) <= known, f'{name} TARGET/CONFIGS: unknown keys {set(config) - known}'


def new_env(config, device=DEVICE):
    return make_env(CONFIGS[config], N_AGENTS, device)


def pixel_embed(env, config):
    return frl.PatchEmbed(env, **(CONFIGS[config].embed or PATCHES))


def probe_lib(env):
    if not PROBE_H.exists() or PROBE_H.read_text() != PROBE_SRC:  # threads race: rename into place
        PROBE_H.parent.mkdir(parents=True, exist_ok=True)
        tmp = PROBE_H.with_name(f'{PROBE_H.name}_{os.urandom(4).hex()}')
        tmp.write_text(PROBE_SRC)
        tmp.replace(PROBE_H)
    lib = env.build_lib(device='cpu', srcs=[PROBE_H])
    i32, ptr = ctypes.c_int32, ctypes.c_void_p
    lib.probe_obs.argtypes = [i32, ptr, ptr, i32, ptr]
    return lib


def random_steps(env, n_steps=N_STEPS, seed=0):
    gen = torch.Generator().manual_seed(seed)
    for _ in range(n_steps):
        acts = torch.zeros(env.n_agents, env.n_act)
        acts[:, :env.n_cont_acts] = torch.randn(env.n_agents, env.n_cont_acts, generator=gen)
        for h, dim in enumerate(env.disc_acts):
            acts[:, env.n_cont_acts + h] = torch.randint(dim, (env.n_agents,), generator=gen)
        yield acts, torch.rand(env.n_envs, env.n_rands, generator=gen)


def step(env, acts, rand):
    acts, rand = acts.to(env.device), rand.to(env.device)  # kept alive until the step is done
    reward = torch.empty(env.n_agents, device=env.device)
    done = torch.empty(env.n_agents, dtype=torch.int8, device=env.device)
    metrics = torch.empty(env.n_env_metrics, env.n_agents, device=env.device)
    env.step(acts, rand, reward, done, metrics)
    return reward, done
