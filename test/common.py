import torch
import numpy as np
import flashrl as frl
from typing import NamedTuple
from ctypes import c_int64, sizeof
from types import MappingProxyType
from flashrl.flash.cuda import net_to_buffers
from fuzz.fuzz import Fuzz
# shared by many configs, so read-only: tuples and MappingProxyType (which ** and | still take)
BACKENDS = ('mingru-gemm', 'mingru-tiny', 'mlp-gemm', 'mlp-tiny')
GEMM = ('mingru-gemm', 'mlp-gemm')
NO_DICT = MappingProxyType({})
PIXELS = MappingProxyType(dict(use_pixels=True, pixel_scale=8))
PATCHES = MappingProxyType(dict(patch_size=4, embed_dim=8))  # pinned: PatchEmbed's defaults move
Cookie, Cartpole, Snake = frl.env.Cookie, frl.env.Cartpole, frl.env.Snake
Pong, Breakout = frl.env.AtariPong, frl.env.AtariBreakout
SNAKE = MappingProxyType(dict(n_agents_per_env=4, size_x=16, size_y=16, view=8))
NO_STORE = MappingProxyType({'GEMM_OBS_STORE_MAX_MB': 0})  # backward re-renders obs from the ram


class Config(NamedTuple):
    Env: type
    env: dict = NO_DICT
    n_agents: int = 1024
    n_hidden: int = 32
    n_layers: int = 2
    use_norm: bool = True
    warmup: int = 0  # rollouts before the one under test
    n_steps: int = 16
    n_runs: int = 3  # test_runs_*: runs per batch
    n_agents_per_run: int = 208  # 16 * 13: every power-of-2 tile > 16 misaligns run offsets
    backends: tuple = BACKENDS
    macros: dict = NO_DICT
    embed: dict = None  # PatchEmbed kwargs


CONFIGS = {  # each module lists the ones it runs, test_cuda adds the Fuzz samples
    # envs
    'cookie':          Config(Cookie),
    'cookie_pixels':   Config(Cookie, dict(use_pixels=True)),
    'selfplay_pong':   Config(frl.env.SelfplayPong),  # N_AGENTS_PER_ENV 2
    'selfplay_pong_pixels': Config(frl.env.SelfplayPong, dict(use_pixels=True)),  # sparse raw x0
    'cartpole':        Config(Cartpole),
    'cartpole_pixels': Config(Cartpole, dict(use_pixels=True)),
    'continuous':      Config(Cartpole, dict(continuous=True)),
    'cartpole_frames': Config(Cartpole, dict(prev_frame=True)),  # ram obs stack, tiny's ram_s too
    'snake':           Config(Snake),  # head window, N_RAM_OBS_BYTES < N_RAM_BYTES
    'snake_full':      Config(Snake, dict(view=0)),  # full-board pixels
    'snake_view':      Config(Snake, dict(size_x=96, size_y=80, view=10)),  # area > u16 ptr range / 10
    'snake_hint':      Config(Snake, dict(size_x=32, size_y=32, view=8, food_hint=True)),  # food on the border
    'snake_multi':     Config(Snake, dict(n_agents_per_env=4, size_x=16, size_y=16)),  # 4 windows
    'snake_multi_full': Config(Snake, dict(n_agents_per_env=2, size_x=12, size_y=12, view=0)),  # other-heads channel
    'snake_wrap':      Config(Snake, dict(n_agents_per_env=2, size_x=12, size_y=10, food_hint=True, walls_kill=False)),
    'snake_ram':       Config(Snake, dict(n_agents_per_env=2, n_food=3, use_pixels=False)),  # env_ram_obs
    'atari_pong':      Config(Pong, dict(use_pixels=False)),
    'atari_pong_gray': Config(Pong, PIXELS, backends=GEMM),  # raw sparse x0
    'atari_pong_gray16': Config(Pong, dict(use_pixels=True, pixel_scale=16)),  # n_obs 130: mingru-tiny
    'atari_pong_rgb':  Config(Pong, dict(PIXELS, use_rgb=True), backends=GEMM),  # multi-channel sparse
    'atari_pong_frames': Config(Pong, dict(PIXELS, prev_frame=True), backends=GEMM),  # dense pixel_obs
    'atari_breakout':  Config(Breakout, dict(use_pixels=False)),
    'atari_breakout_gray': Config(Breakout, PIXELS),
    'atari_breakout_frames': Config(Breakout, dict(PIXELS, prev_frame=True)),
    'g2048':           Config(frl.env.G2048),
    'fuzz':            Config(Fuzz, dict(disc_acts=(4, 5), n_cont_acts=2, n_agents_per_env=4,
                                         n_rands=3, n_ram_bytes=40)),
    # patch embeddings
    'patches':     Config(Cookie, dict(use_pixels=True), backends=GEMM, embed=PATCHES),  # sparse
    'snake_patches': Config(Snake, backends=GEMM, embed=PATCHES),  # dense
    'patches_multi': Config(Snake, SNAKE, backends=GEMM, embed=PATCHES),  # agent_id > 0, 3 channels
    'patches_ram': Config(Snake, SNAKE, backends=GEMM, macros=NO_STORE, embed=PATCHES),
    'sparse':      Config(Pong, PIXELS, backends=GEMM, embed=PATCHES),  # scores as overlays
    'sparse_h128': Config(Pong, PIXELS, n_hidden=128, backends=GEMM, embed=PATCHES),  # CHAIN_K0 > 64
    'sparse_h128_ram': Config(Pong, PIXELS, n_hidden=128, backends=GEMM, macros=NO_STORE, embed=PATCHES),
    'sparse_ram':  Config(Pong, PIXELS, backends=GEMM, macros=NO_STORE, embed=PATCHES),
    'atari_breakout_gray_patches': Config(Breakout, PIXELS, backends=GEMM, embed=PATCHES),
    'sparse_breakout': Config(Breakout, dict(use_pixels=True), backends=GEMM,
                              embed=PATCHES),  # removed bricks sparse, HUD digits overlays
    'sparse_breakout_ram': Config(Breakout, dict(use_pixels=True), backends=GEMM, macros=NO_STORE,
                                  embed=PATCHES),  # rollout checkpoints the ram
    'atari_pong_frames_patches': Config(Pong, dict(PIXELS, prev_frame=True), backends=GEMM,
                                        embed=PATCHES),  # 2 diff coefficients
    'atari_breakout_frames_patches': Config(Breakout, dict(PIXELS, prev_frame=True), backends=GEMM,
                                            embed=PATCHES | dict(embed_diff_dim=4)),  # full diff
    'sparse_frames': Config(Pong, dict(PIXELS, prev_frame=True), backends=GEMM,
                            embed=PATCHES | dict(embed_diff_dim=4),  # the full diff
                            warmup=1),  # both frames' cells in a patch, history across rollouts
    'sparse_frames_ram': Config(Pong, dict(PIXELS, prev_frame=True), backends=GEMM, macros=NO_STORE,
                                embed=PATCHES),  # bwd re-renders from 2 frames of ram
    'sparse_frames_breakout': Config(Breakout, dict(use_pixels=True, prev_frame=True),
                                     backends=GEMM, embed=PATCHES),  # a partial diff
    # nets and rollouts
    'multi_head': Config(Fuzz, dict(n_raw_obs=21, disc_acts=(5, 5), n_agents_per_env=8)),
    'no_norm':    Config(Cartpole, use_norm=False),
    'layers3':    Config(Cartpole, n_layers=3),
    'hidden200':  Config(Cartpole, n_hidden=200, backends=('mlp-gemm',)),  # > MLP_CHAIN_MAX
    'rand_roll':  Config(Cartpole, warmup=1),  # rand_roll 1, rnn_h carried over
    'long':       Config(Cartpole, n_steps=128),  # accumulation over a long horizon
    'cookie_pixels_s64': Config(Cookie, dict(use_pixels=True), n_hidden=128, n_layers=1, n_steps=64),  # tiny GAE regs
}
# configs whose builds cover every kernel family: obs kinds (ram, pixels, dense and sparse patches,
# frames), multi-agent envs, two heads, gemm without the chain (test_jit's stubs, cubins.py's hashes)
STUB_CONFIGS = ('cartpole', 'selfplay_pong', 'multi_head', 'hidden200', 'cartpole_frames', 'atari_pong_gray',
                'atari_pong_frames', 'patches', 'patches_multi', 'sparse', 'sparse_frames')


def build_config(cfg, backend, n_runs=1):  # the build setup_flash makes, so prebuilds hit it
    env = make_env(cfg, n_runs * cfg.n_agents)
    return frl.flash.cuda.jit_net(env, make_net(cfg, backend, env), n_steps=cfg.n_steps,
                                  n_runs=n_runs, use_tiny=backend.endswith('tiny'))


def setup_runs(env, nets, cfg, backend, optim):  # nets[r] as run r of one batch; env not reset yet
    bufs = frl.get_buffers(env, nets[0], cfg.n_steps)
    frl.flash.setup_flash(env, nets[0], bufs, n_runs=len(nets), optim=optim,
                          use_tiny=backend.endswith('tiny'))
    for r, net in enumerate(nets):
        net_to_buffers(net, bufs, run_id=r)
    return bufs


def train(env, net, bufs, epochs, lr=.01, b1=.9, b2=.999, eps=1e-5, gamma=.99, lambda_=.95,
          entropy_coef=.01, value_coef=.5, check=True):  # train.py's loop; check syncs every epoch
    n_runs = bufs['n_runs']
    n_steps = bufs['value'].shape[0]
    out = []
    for _ in range(epochs):
        frl.flash.rollout(env, net, bufs, gamma, lambda_)
        frl.flash.backward(env, net, bufs, entropy_coef, value_coef)
        frl.flash.opt_step(net, bufs, lr, b1, b2, eps)
        out.append(bufs['metrics_mean'].clone())
        if check:
            ref = bufs['metrics'].view(len(env.metrics), n_steps, n_runs, -1).nanmean((1, 3))
            torch.testing.assert_close(out[-1], ref, rtol=1e-5, atol=1e-5, equal_nan=True)
    return dict(zip(env.metrics, torch.stack(out, 1)))


def struct_offsets(env, device, srcs, structs, path):  # name -> C's, ctypes' {field: offset, sizeof}
    lines = ['#ifdef __cplusplus', '#define EXPORT extern "C"', '#else', '#define EXPORT', '#endif']
    for name, cls in structs.items():
        offsets = ', '.join([f'offsetof({name}, {f})' for f, _ in cls._fields_] + [f'sizeof({name})'])
        lines.append(f'EXPORT const i64 offsets_{name}[] = {{{offsets}}};')
    path.write_text('\n'.join(lines) + '\n')
    lib = env.build_lib(device=device, srcs=[*srcs, path])
    out = {}
    for name, cls in structs.items():
        keys = [f for f, _ in cls._fields_] + ['sizeof']
        c = (c_int64 * len(keys)).in_dll(lib, f'offsets_{name}')
        py = [getattr(cls, f).offset for f, _ in cls._fields_] + [sizeof(cls)]
        out[name] = dict(zip(keys, c)), dict(zip(keys, py))
    return out


def make_net(cfg, backend, env):
    embed = make_embed(cfg, env)
    n_obs = env.n_obs if embed is None else embed.n_obs
    Net = frl.MinGRU if backend.startswith('mingru') else frl.MLP
    return Net(n_obs, env.n_output, cfg.n_hidden, cfg.n_layers, cfg.use_norm, embed)


def make_embed(cfg, env):
    return frl.PatchEmbed(env, **cfg.embed) if cfg.embed else None


def make_env(cfg, n_agents=None, device=None):
    env = cfg.Env(n_agents or cfg.n_agents, device=device, **cfg.env)
    env.macros = env.macros | cfg.macros
    return env


def assert_equal(x, ref, name):
    torch.testing.assert_close(x, ref, rtol=0, atol=0, msg=lambda m: f'{name}: {m}')


def rel_err(x, ref):
    return ((x - ref).norm() / ref.norm().clamp(min=1e-30)).item()


def muon_ref(w, m, g, lr, momentum, weight_decay):  # Muon in w's dtype -> new w and m
    m = m * momentum + g
    x = g + momentum * m  # nesterov
    x = x / x.norm()
    tall = w.shape[0] > w.shape[1]
    if tall:
        x = x.T
    for _ in range(5):  # newton-schulz, the quintic coefficients of torch.optim.Muon and flash
        a = x @ x.T
        x = 3.4445 * x + (-4.7750 * a + 2.0315 * a @ a) @ x
    update = x.T if tall else x
    return w * (1 - lr * weight_decay) - lr * max(w.shape) ** .5 * update, m


def tick_rand(seed, i):  # atari_*.h's tick_rand, elementwise over seed ([()]: a scalar stays one)
    mask = np.uint64(0xFFFFFFFF)
    h = (np.asarray(seed, np.float32) * np.float32(16777216.0)).astype(np.uint64)
    h = (h + np.uint64(0x9E3779B9 * (i + 1))) & mask
    h ^= h >> np.uint64(16)
    h = (h * np.uint64(0x7feb352d)) & mask
    h ^= h >> np.uint64(15)
    h = (h * np.uint64(0x846ca68b)) & mask
    h ^= h >> np.uint64(16)
    return ((h >> np.uint64(8)).astype(np.float32) * np.float32(1.0 / 16777216.0))[()]
