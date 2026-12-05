# frl.flash.cpu's fused C rollout and backward == main.py's torch code, on cpu builds of the envs:
# - test_vs_torch: both in lockstep. Both Adam steps take torch's grads, since Adam would turn
#   rounding in ~0 grads into lr steps
# - test_grads_f64, test_norm_update: where C is more exact than torch's float32, it is checked
#   against float64. The norm update's rounding would flip sampled acts, so test_vs_torch skips it
# - test_store_obs: the obs re-rendered from env_ram in the backward == the stored obs, bit for bit
# - test_flash_api: setup_flash (weights in bufs, optim.h's steps) == frl.flash on the net's own
#   params, stepped by torch's optimizers
# - test_muon_update, test_anvil2_update: optim.h vs float64 references, 3 steps to advance momenta
# - test_struct_offsets: __init__.py's ctypes structs == the C structs, field by field
# ReLU zeros: float32 summation order decides the sign of a near-zero pre-activation, flipping a
# whole sample's grad contribution, so clear_relu_zeros shifts those biases away from zero
import copy
import torch
import pytest
import flashrl as frl
from pathlib import Path
from functools import cache
from ctypes import c_float, c_int32, c_void_p
from common import CONFIGS, make_env, make_embed, make_net, assert_equal, muon_ref, struct_offsets
N_EPOCHS = 2
# (n_agents, n_steps). On cpu, few agents x many steps: 3-agent MinGRU tiles with partial step
# blocks and partial 128-sample MLP tiles; wide (test_vs_torch only) has full 32-agent tiles and
# 64-agent rollout chunks instead
SHAPES = {'deep': (72, 100), 'wide': (1024, 8)}
ENVS = ['cookie', 'selfplay_pong', 'cartpole', 'snake_multi', 'atari_pong', 'atari_breakout',
        'g2048', 'continuous', 'fuzz',
        'snake', 'snake_full',  # pixel window, full-board pixels
        'atari_breakout_gray',  # sparse pixels with overlays (HUD digits, removed bricks)
        'cookie_pixels', 'atari_pong_gray16', 'atari_pong_rgb', 'atari_pong_gray',  # sparse pixels
        'snake_patches',  # dense patches
        'patches', 'atari_breakout_gray_patches', 'sparse',  # sparse patches
        'cartpole_frames', 'atari_pong_frames', 'atari_pong_frames_patches']  # 2 frames
NETS = {'h64': ('mlp', dict(n_hidden=64, n_layers=1)),  # backend prefix, Config net fields
        'h20_l3_nonorm': ('mlp', dict(n_hidden=20, n_layers=3, use_norm=False)),
        'h192_l2': ('mlp', dict(n_hidden=192, n_layers=2)),  # 128-sample backward tiles
        'gru_h32': ('mingru', dict(n_hidden=32, n_layers=1)),
        'gru_h24_l2_nonorm': ('mingru', dict(n_hidden=24, n_layers=2, use_norm=False))}
MLPS = [k for k, (backend, _) in NETS.items() if backend == 'mlp']
GRUS = [k for k, (backend, _) in NETS.items() if backend == 'mingru']
# net.h compiles per env, but only sparse obs and the act types change its code; the other envs
# differ in n_obs (layer 0's tails), so they get one MLP and one MinGRU, rotating through the nets
# and shapes. The core envs get every net, alternating shapes, so each core env and net meets both
CORE_ENVS = ['cartpole', 'selfplay_pong', 'continuous', 'fuzz', 'atari_pong_gray', 'cookie_pixels']
SHAPE_NAMES = list(SHAPES)
CASES = []
for i, config in enumerate(CORE_ENVS):
    for j, net in enumerate(NETS):
        CASES.append((config, net, SHAPE_NAMES[(i + j) % 2]))
for i, config in enumerate(config for config in ENVS if config not in CORE_ENVS):
    CASES.append((config, MLPS[i % len(MLPS)], SHAPE_NAMES[i % 2]))
    CASES.append((config, GRUS[i % len(GRUS)], SHAPE_NAMES[1 - i % 2]))
# the grads depend on the net and the act types only
GRAD_ENVS = ['cartpole', 'selfplay_pong', 'continuous', 'fuzz', 'atari_pong_gray16']
# the norm's stats depend on the obs kind: ram, sparse pixels, dense and sparse patches, 2 frames
NORM_ENVS = CORE_ENVS + ['snake_patches', 'sparse', 'atari_pong_frames_patches']
OPTIM_SHAPES = [(120, 32), (32, 32), (32, 5), (5, 32), (64, 200)]


def build(config, _):  # one cpu build per env serves every shape
    env = make_env(CONFIGS[config], SHAPES['deep'][0], 'cpu')
    frl.flash.cpu.net_lib(env, make_embed(CONFIGS[config], env))


@pytest.mark.parametrize('config, net_name, shape', CASES)
def test_vs_torch(config, net_name, shape):
    setups = [setup(config, net_name, shape=shape) for _ in range(2)]
    ref_env, ref_net, ref, ref_opt = setups[0]
    out_env, out_net, out, out_opt = setups[1]
    n_cont = out_env.n_cont_acts  # erfinv rounding (~1e-6) moves continuous acts, float env state
    exact_keys = ['reward', 'done'] if n_cont else ['reward', 'done', 'env_ram']
    for _ in range(N_EPOCHS):
        for algo, (env, net, bufs, opt) in zip((frl, frl.flash), setups):
            algo.rollout(env, net, bufs)
            opt.zero_grad()
            clear_relu_zeros(net, bufs['obs'])
            algo.backward(env, net, bufs, obs_norm=False)
        for key in exact_keys:
            assert_equal(out[key], ref[key], key)
        assert_equal(out['act'][..., n_cont:], ref['act'][..., n_cont:], 'act')
        torch.testing.assert_close(out['act'][..., :n_cont], ref['act'][..., :n_cont], rtol=1e-5, atol=1e-5)
        for key in ['obs', 'value', 'adv', 'metrics', 'rnn_h']:
            tol = 1e-3 if n_cont and key == 'obs' else 1e-4  # float state drifts 2.5e-4 in 100 steps
            torch.testing.assert_close(out[key], ref[key], rtol=tol, atol=tol, equal_nan=True, msg=key)
        for p_ref, p in zip(ref_net.parameters(), out_net.parameters()):  # torch's grads: ~1e-3 exact
            assert (p.grad - p_ref.grad).norm() <= 1e-3 * p_ref.grad.norm() + 1e-7
            p.grad.copy_(p_ref.grad)
        ref_opt.step()
        out_opt.step()
    assert hasattr(out_env.lib, 'run_backward')  # the C path ran


@pytest.mark.parametrize('net_name', NETS)
@pytest.mark.parametrize('config', GRAD_ENVS)
def test_grads_f64(config, net_name):  # on its own rollout
    env, out_net, bufs, _ = train(frl.flash, config, net_name, obs_norm=True)
    out_net.zero_grad()
    clear_relu_zeros(out_net, bufs['obs'])
    frl.flash.backward(env, out_net, bufs, obs_norm=False, value_norm=False)
    ref_net = copy.deepcopy(out_net).double()
    ref_net.zero_grad()
    bufs64 = {}
    for k, v in bufs.items():
        is_float = torch.is_tensor(v) and v.is_floating_point()
        bufs64[k] = v.double() if is_float else v
    frl.backward(env, ref_net, bufs64, obs_norm=False, value_norm=False)
    for key, p_ref in ref_net.named_parameters():
        p = out_net.get_parameter(key)
        assert (p.grad.double() - p_ref.grad).norm() <= 1e-4 * p_ref.grad.norm() + 1e-9, key


@pytest.mark.parametrize('config', NORM_ENVS)
def test_norm_update(config):  # one update from the initial stats makes running mean/var the obs'
    _, net, bufs, _ = train(frl.flash, config, 'h64', n_epochs=1, obs_norm=True)
    obs = bufs['obs'].flatten(0, 1).flatten(1).double()
    assert net.norm.num_batches_tracked == 1
    torch.testing.assert_close(net.norm.running_mean.double(), obs.mean(0), rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(net.norm.running_var.double(), obs.var(0), rtol=1e-3, atol=1e-6)


@pytest.mark.parametrize('net_name', ['h64', 'gru_h32'])  # re-render per env, backward per net type
@pytest.mark.parametrize('config', ENVS)
def test_store_obs(config, net_name):
    _, ref_net, ref, ref_grads = train(frl.flash, config, net_name, obs_norm=True, clear_zeros=False)
    _, out_net, out, grads = train(frl.flash, config, net_name, obs_norm=True, store_obs=False, clear_zeros=False)
    for key in ['env_ram', 'act', 'reward', 'done', 'value', 'adv', 'metrics', 'rnn_h']:
        torch.testing.assert_close(out[key], ref[key], rtol=0, atol=0, equal_nan=True, msg=key)
    for g_ref, g in zip(ref_grads, grads):
        assert_equal(g, g_ref, 'grad')
    out_state = out_net.state_dict()
    for key, t_ref in ref_net.state_dict().items():
        assert_equal(out_state[key], t_ref, key)  # incl. the norm's stats


@pytest.mark.parametrize('optim', ['adam', 'muon', 'anvil2'])
@pytest.mark.parametrize('net_name', ['h64', 'h20_l3_nonorm', 'gru_h32', 'gru_h24_l2_nonorm'])
@pytest.mark.parametrize('config', ['cartpole', 'continuous'])
def test_flash_api(config, net_name, optim):
    setups = [setup(config, net_name) for _ in range(2)]
    ref_env, ref_net, ref, _ = setups[0]
    out_env, out_net, out, _ = setups[1]
    lr = 1e-3
    mats = [p for p in ref_net.parameters() if p.ndim > 1]
    if optim == 'anvil2':
        ref_opt = frl.Anvil2Adam(ref_net, lr=lr)
    else:
        adam_params = [p for p in ref_net.parameters() if p.ndim == 1 or optim == 'adam']
        ref_opt = torch.optim.Adam(adam_params, lr, eps=1e-5)
    moms = [torch.zeros_like(p, dtype=torch.float64) for p in mats]  # muon_ref's, not torch's bf16 one
    frl.flash.setup_flash(out_env, out_net, out, optim=optim)
    for _ in range(N_EPOCHS):
        for env, net, bufs, _ in setups:
            frl.flash.rollout(env, net, bufs)
        for key in ['act', 'reward', 'done', 'value', 'adv', 'rnn_h']:
            assert_equal(out[key], ref[key], key)
        ref_net.zero_grad()
        for env, net, bufs, _ in setups:
            frl.flash.backward(env, net, bufs)
        # run_backward's grad layout: per linear layer w.T then b, then the norm's weight and bias
        grads = []
        for ws, bs in frl.flash.cpu.linear_layers(ref_net):
            grads.append(torch.cat([w.grad for w in ws]).T.flatten())
            grads.append(torch.cat([b.grad for b in bs]))
        if ref_net.use_norm:
            grads += [ref_net.norm.weight.grad, ref_net.norm.bias.grad]
        g_ref = torch.cat(grads)
        g = out['net_grad'][:g_ref.numel()]
        assert (g - g_ref).norm() <= 1e-5 * g_ref.norm()
        g.copy_(g_ref)  # both steps take the same grads
        out_state = out_net.state_dict()
        for key, t_ref in ref_net.state_dict().items():
            torch.testing.assert_close(out_state[key], t_ref, rtol=1e-5, atol=1e-7, msg=key)  # norm stats, PopArt
        before = {key: p.detach().clone() for key, p in ref_net.named_parameters()}
        ref_opt.step()
        if optim == 'muon':
            with torch.no_grad():
                for p, m in zip(mats, moms):
                    w, m[:] = muon_ref(p.double(), m, p.grad.double(), lr, .9, 0.)
                    p.copy_(w)
            frl.flash.muon_step(out_net, out, lr=lr)
        if optim == 'anvil2':
            frl.flash.anvil2_step(out_net, out, lr=lr)
        frl.flash.adam_step(out_net, out, lr=lr, eps=1e-5, only_1d=optim != 'adam')
        assert not out['net_grad'].any()  # every step zeroes the grads it took
        for key, p_ref in ref_net.named_parameters():
            p = out_net.get_parameter(key)
            assert (p - p_ref).norm() <= 1e-3 * (p_ref - before[key]).norm() + 1e-7, key
        out_net.load_state_dict(ref_net.state_dict())  # into out's bufs (views): rollouts stay equal


def train(algo, config, net_name, n_epochs=N_EPOCHS, obs_norm=False, store_obs=True, clear_zeros=True):
    env, net, bufs, opt = setup(config, net_name, store_obs)
    for _ in range(n_epochs):
        algo.rollout(env, net, bufs)
        opt.zero_grad()
        if clear_zeros:
            clear_relu_zeros(net, bufs['obs'])
        algo.backward(env, net, bufs, obs_norm=obs_norm)
        grads = [p.grad.clone() for p in net.parameters()]
        opt.step()
    return env, net, bufs, grads


def setup(config, net_name, store_obs=True, shape='deep'):
    n_agents, n_steps = SHAPES[shape]
    backend, net_fields = NETS[net_name]
    cfg = CONFIGS[config]._replace(**net_fields)
    env = make_env(cfg, n_agents, 'cpu')
    torch.manual_seed(0)
    net = make_net(cfg, backend, env)
    bufs = frl.get_buffers(env, net, n_steps)
    if not store_obs:
        bufs['obs'] = torch.zeros(0)  # C re-renders them
    env.reset(bufs['env_rand'][0])
    return env, net, bufs, torch.optim.Adam(net.parameters(), lr=1e-3)


@torch.no_grad()
def clear_relu_zeros(net, obs, rel=1e-5):
    ref = copy.deepcopy(net).double()
    x = obs.flatten(0, 1).flatten(1).double()
    x = ref.norm(x) if net.use_norm else x
    if type(net) is frl.MLP:
        layers = zip(net.encoder, ref.encoder)
    else:
        layers = [(net.encoder, ref.encoder)]
    for layer, ref_layer in layers:
        pre = ref_layer(x)
        scale = pre.abs().amax(0)
        shift = 2 * rel * scale * ((pre.abs() < rel * scale).any(0))
        layer.bias += shift.float()
        ref_layer.bias += shift
        x = ref_layer(x).relu()


@pytest.mark.parametrize('shape', OPTIM_SHAPES)
def test_muon_update(shape):
    lib = optim_lib()
    torch.manual_seed(0)
    w = torch.randn(shape)
    m = torch.zeros(shape)
    scratch = torch.zeros(2 * min(shape) * sum(shape))
    ref_w, ref_m = w.double(), m.double()
    w0 = ref_w.clone()
    lr, momentum, weight_decay = .01, .9, .1
    for _ in range(3):
        g = torch.randn(shape)
        lib.muon_update(w.data_ptr(), g.data_ptr(), m.data_ptr(), *shape,
                        lr, momentum, weight_decay, 1e-7, scratch.data_ptr())
        ref_w, ref_m = muon_ref(ref_w, ref_m, g.double(), lr, momentum, weight_decay)
    torch.testing.assert_close(m.double(), ref_m, rtol=1e-5, atol=1e-5)
    assert (w.double() - ref_w).norm() <= 1e-4 * (ref_w - w0).norm()  # relative to the update


@pytest.mark.parametrize('t0', [0, 512])  # 512: steps 512-514 cross the rails' engage step
@pytest.mark.parametrize('shape', OPTIM_SHAPES)
def test_anvil2_update(shape, t0):  # optim.h on w.T, as net.h stores it
    lib = optim_lib()
    torch.manual_seed(0)
    w = torch.randn(shape)
    vel = torch.zeros(2, *shape)
    lane = torch.zeros(max(shape))
    rows, cols = shape
    scratch = torch.zeros(2 * min(shape) * sum(shape))
    ref_w = w.T.double().contiguous()  # torch's orientation, which square matrices tell apart
    ref_vel = torch.zeros(2, cols, rows, dtype=torch.float64)
    ref_lane = torch.zeros((cols, 1) if cols >= rows else (1, rows), dtype=torch.float64)
    w0 = ref_w.clone()
    lr, beta2, slow_beta, weight_decay = .01, .9, .95, .1
    for t in range(t0, t0 + 3):
        g = torch.randn(shape)
        lib.anvil2_update(w.data_ptr(), g.data_ptr(), vel.data_ptr(), lane.data_ptr(), rows, cols, t,
                          lr, beta2, slow_beta, weight_decay, scratch.data_ptr())
        frl.optim.anvil2_update(ref_w, g.T.double(), ref_vel, ref_lane, t,
                                lr, beta2, weight_decay, slow_beta)
    torch.testing.assert_close(vel.mT.double(), ref_vel, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(lane.double(), ref_lane.flatten(), rtol=1e-4, atol=1e-7)
    assert (w.T.double() - ref_w).norm() <= 1e-4 * (ref_w - w0).norm()  # relative to the update


@cache
def optim_lib():  # optim.h (web/'s muon_update and anvil2_update) in net_lib's build of any env
    lib = frl.flash.cpu.net_lib(make_env(CONFIGS['cartpole'], SHAPES['deep'][0], 'cpu'))
    i, p, f = c_int32, c_void_p, c_float
    lib.muon_update.argtypes = [p, p, p, i, i, f, f, f, f, p]
    lib.anvil2_update.argtypes = [p, p, p, p, i, i, i, f, f, f, f, p]
    return lib


def test_struct_offsets(tmp_path):
    cpu = frl.flash.cpu
    srcs = [Path(cpu.__file__).parent/'net.h', Path(cpu.__file__).parent/'optim.h']
    structs = {'Envs': frl.env.base.C_Envs, 'Bufs': cpu.C_Bufs, 'Net': cpu.C_Net, 'Optim': cpu.C_Optim}
    env = make_env(CONFIGS['cookie'], 64, device='cpu')
    for name, (c, py) in struct_offsets(env, 'cpu', srcs, structs, tmp_path/'offsets.c').items():
        assert py == c, name
