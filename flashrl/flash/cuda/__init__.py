import os
import copy
import re
import math
import torch
from pathlib import Path
from ctypes import byref, c_float, c_int32, c_void_p, Structure, CDLL

from ...env.base import ENV_DIR, c_envs, ptr, embed_key
from ... import jit
from ...jit import build, build_cubins, nvcc
from ...models import EvalBatchNorm
from ...optim import anvil2_rails
FLASH_DIR = Path(__file__).parent.resolve()
MIN_CAPABILITY = (8, 6)  # RTX 30 series (sm_86) or newer
TINY_MLP_BWD_SAMPLES = 128  # mirrors tiny_mlp.cuh's BWD_SAMPLES
RUN_CONFIG_KEYS = ['gamma', 'lambda_', 'entropy_coef', 'value_coef', 'lr', 'b1', 'b2', 'eps',
                   'muon_momentum', 'weight_decay', 'norm_eps', 'muon_eps']
BUF_KEYS = ['env_ram', 'act', 'metrics', 'reward', 'done', 'value', 'adv', 'rnn_h', 'act_rand',
            'env_rand', 'running_return', 'adv_mean', 'adv_std', 'value_var', 'value_mean', 'block_sums',
            'adv_block_counter', 'value_target_sums', 'metrics_mean', 'metric_slots', 'metric_counter']
PARAM_KEYS = ['w', 'b', 'dw', 'db', 'w_res', 'b_res']
NET_KEYS = ['norm_mean', 'norm_var', 'norm_sum', 'norm_sumsq', 'norm_count', 'block_dw', 'block_db',
            'block_norm_sum', 'block_norm_sumsq', 'layer_in', 'layer_h', 'patches_store', 'grad_h',
            'grad_out', 'bwd_x0', 'bwd_h']
ADAM_KEYS = ['m_w', 'v_w', 'm_b', 'v_b', 'betas']
SHARED_KEYS = ['net_w', 'net_b', 'net_w_res', 'net_b_res', 'value_var', 'value_mean', 'norm_mean',
               'norm_var', 'norm_count']  # setup_flash's share_weights: what rollouts read of the training run


class C_Buffers(Structure):
    _fields_ = [(k, c_int32) for k in ['rand_roll', 'n_runs', 'n_steps']] + \
               [(k, c_void_p) for k in BUF_KEYS]


class C_Net(Structure):
    _fields_ = [(k, c_int32) for k in ['is_rnn', 'n_obs', 'n_hidden', 'n_layers', 'n_output',
                                        'w_size', 'b_size']] + \
               [(k, c_void_p) for k in PARAM_KEYS + NET_KEYS]


class C_Adam(Structure):
    _fields_ = [(k, c_void_p) for k in ADAM_KEYS]


class C_Muon(Structure):
    _fields_ = [(k, c_void_p) for k in ['m_w', 'scratch']]


class C_Anvil2(Structure):
    _fields_ = [(k, c_float) for k in ['momentum', 'fast_beta', 'fast_weight', 'slow_beta',
                                        'beta2']] + \
               [(k, c_void_p) for k in ['vel', 'lane', 'scratch']]


def c_bufs(bufs):
    n_steps = bufs['value'].shape[0]
    return C_Buffers(bufs['rand_roll'], bufs['n_runs'], n_steps, *[ptr(bufs[k]) for k in BUF_KEYS])


def c_net(net, bufs):
    return C_Net(is_rnn=net.is_rnn, n_obs=net.n_obs, n_hidden=net.n_hidden, n_layers=net.n_layers,
                 n_output=net.decoder.out_features, w_size=bufs['w_size'], b_size=bufs['b_size'],
                 **{k: ptr(bufs[f'net_{k}']) for k in PARAM_KEYS}, **{k: ptr(bufs[k]) for k in NET_KEYS})


def c_adam(bufs):
    return C_Adam(*[ptr(bufs[f'adam_{k}']) for k in ADAM_KEYS])


def c_muon(bufs):
    return C_Muon(ptr(bufs['muon_m_w']), ptr(bufs['mat_scratch']))


def split_params(net):
    return [p for p in net.parameters() if p.ndim > 1], [p for p in net.parameters() if p.ndim == 1]


def flash_supported():  # (ok, reason): can the flash backend run on this machine?
    if not torch.cuda.is_available():
        return False, 'no CUDA GPU or CUDA-enabled PyTorch'
    if torch.cuda.get_device_capability() < MIN_CAPABILITY:
        return False, 'needs an RTX 30 series (sm_86) or newer GPU'
    try: nvcc()
    except RuntimeError as e: return False, str(e)
    return True, ''


def jit_net(env, net, n_steps=16, n_runs=1, use_tiny=None):  # env's build plus net's kernels; None: uses_tiny
    ok, why = flash_supported() if jit.ARCH == 'native' else (True, '')  # else cross-compiles
    if env.device == 'cuda' and not ok:
        raise RuntimeError(f'flash backend unavailable: {why}')
    if use_tiny is None: use_tiny = uses_tiny(env, net, n_steps, n_runs)
    core = [ENV_DIR/'core.h', FLASH_DIR/'core.h']
    optim = CDLL(str(build([FLASH_DIR/'optim.cuh'], core, {}, env.device)))  # macro-free: one for all nets
    variant = 'tiny' if use_tiny else 'gemm'
    net_arch = 'mingru' if net.is_rnn else 'mlp'
    gemm = [] if use_tiny else [FLASH_DIR/'gemm.cuh', FLASH_DIR/'gemm_common.cuh']
    deps = [FLASH_DIR/'core.h', FLASH_DIR/'common.h'] + gemm  # build_lib() adds env/core.h
    macros = {'N_HIDDEN': net.n_hidden, 'N_LAYERS': net.n_layers, 'USE_NORM': int(net.use_norm),
              'IS_RNN': int(net.is_rnn), 'USE_TINY': int(use_tiny),
              'POPART_MIN_VAR': f'{net.decoder.min_var!r}f', 'CHAIN_F16_ACC': int(net.f16_acc)}
    if use_tiny: macros['N_STEPS'] = n_steps  # sizes tiny's register arrays; gemm reads bufs.n_steps
    if net.embed is not None: macros |= net.embed.macros
    src = FLASH_DIR/f'{variant}_{net_arch}.cuh'
    cubins = [] if use_tiny else gemm_cubins([src, *gemm], core)
    if cubins: macros['GEMM_KERNEL_EXTERN'] = 1
    lib = env.build_lib(srcs=[src], deps=deps, macros=macros, cubins=cubins)
    i, p = c_int32, c_void_p
    for k in ['run_adam_step', 'run_muon_step', 'run_anvil2_step']:
        setattr(lib, k, getattr(optim, k))
    lib.run_rollout.argtypes     = [p, p, p, p]
    lib.run_backward.argtypes    = [p, p, p, p, i, i]
    lib.run_adam_step.argtypes   = [p, p, p, i, i]
    lib.run_muon_step.argtypes   = [p, p, p, i]
    lib.run_anvil2_step.argtypes = [p, p, p, i]
    return lib


def gemm_cubins(srcs, core):
    launch = r'gemm_launch<(\d+), (\d+), (\d+)>'
    combos = sorted({m for f in srcs for m in re.findall(launch, f.read_text())})
    macro_sets = [dict(GEMM_A_T=a, GEMM_B_T=b, GEMM_EPI=e) for a, b, e in combos]
    return build_cubins(FLASH_DIR/'gemm.cuh', core, macro_sets)


# Net shape rules, one (broken, message) per line: run rules run in setup_flash; tiny rules decide
# uses_tiny, and raise in setup_flash when USE_TINY=1 forces tiny
def run_rules(env, net, n_runs):
    n_obs = env.n_obs if net.embed is None else net.embed.n_obs
    return [(env.n_agents % (16 * n_runs) != 0, 'n_agents must be a multiple of 16 * n_runs'),  # tiny_mlp's obs groups
            (8 % env.n_agents_per_env != 0, 'n_agents_per_env must divide 8'),  # tiny's agent groups, gemm's blocks
            (net.n_obs != n_obs, f'net wants {net.n_obs} inputs, obs have {n_obs}'),
            (net.use_norm and not isinstance(net.norm, EvalBatchNorm),
             'flash implements EvalBatchNorm only')]


def tiny_rules(env, net, n_steps, n_runs):
    smem, smem_max = tiny_smem(env, net), torch.cuda.get_device_properties(0).shared_memory_per_block
    return [(net.embed is not None, 'tiny has no embed'),
            (smem > smem_max, f'tiny needs {smem} bytes of smem'),
            (net.is_rnn and env.n_output > 16, 'tiny mingru needs n_output <= 16'),  # a single output tile
            (net.is_rnn and n_steps % 2 != 0, 'tiny mingru needs an even n_steps'),  # its backward's 2-step chunks
            (not net.is_rnn and net.n_layers < 1, 'tiny mlp needs a hidden layer'),
            (not net.is_rnn and env.n_agents // n_runs * n_steps % TINY_MLP_BWD_SAMPLES != 0,
             f'tiny mlp needs agents per run * n_steps divisible by {TINY_MLP_BWD_SAMPLES}')]


def uses_tiny(env, net, n_steps, n_runs):
    if 'USE_TINY' in os.environ: return int(os.environ['USE_TINY']) > 0
    max_scale = 1 + max(0, math.log2(n_steps / 64)) / 4  # tiny mingru slower above it (2-6x at 128x2)
    if net.is_rnn and net.n_layers * (net.n_hidden / 72) ** 2 > max_scale: return False
    return not any(broken for broken, _ in tiny_rules(env, net, n_steps, n_runs))


def cdiv16(a):
    return (a + 15) // 16


def tiny_smem(env, net):  # bytes of the larger tiny kernel's __shared__ arrays (tiny_mlp/mingru.cuh)
    M = K = 16
    N = 8  # agents per block
    n_obs, L, h, out, norm = net.n_obs, net.n_layers, net.n_hidden, env.n_output, int(net.use_norm)
    h_rows, out_tiles = 16 * cdiv16(h), cdiv16(out)
    if net.is_rnn:
        C, obs_stride, w_s = 2 * N, n_obs, 0  # CHUNK_SIZE; rollout's obs_f32_s is unpadded, no w_s
        train = (2 * M * C                               # dloss_s
                 + 2 * (4 * L + 3) * h_rows * C          # rnn_h/z/ht/h_s, h0/dh0/dh_s
                 + 2 * n_obs * C + 4 * n_obs * C         # obs_s, obs_f32_s
                 + 2 * min(h_rows // 16, 4) * M * K)     # w_tiles_s: BWD_WARPS tiles
    else:
        obs_stride = n_obs + (8 if n_obs % 32 == 0 else 0)
        w_s = 2 * ((L - 1) * h_rows + 16 * out_tiles) * h_rows
        train = (w_s + 2 * M * K                         # w_s, stage_s
                 + 4 * (2 * norm * n_obs + L * h + out)  # db_s
                 + 2 * out_tiles * M * K                 # dloss_s
                 + -(-2 * N // env.n_agents_per_env) * env.n_ram_obs_bytes  # ram_s
                 + 4 * 2 * N * obs_stride                # obs_s
                 + 4 * (n_obs * h + h * out))            # dw_s
    train += 16 * norm * n_obs                           # feat_sum/sumsq_s, norm_scale/shift_s
    rollout = (w_s + 2 * M * K + 2 * out_tiles * M * N + 4 * N  # w_s, stage_s/w_tile_s, output_s, value_s
               + N // env.n_agents_per_env * env.n_ram_bytes    # ram_s
               + 4 * N * obs_stride + 8 * norm * n_obs)         # obs_s/obs_f32_s, norm_scale/shift_s
    return max(train, rollout) + 64  # ptxas's padding before the __align__(16) arrays, <= 12 B each


def setup_flash(env, net, bufs, n_runs=1, optim='anvil2', share_weights=None, use_tiny=None):
    n_steps = bufs['value'].shape[0]
    if use_tiny is None:
        use_tiny = uses_tiny(env, net, n_steps, n_runs)  # forced tiny: its blockers are errors
    rules = run_rules(env, net, n_runs) + (tiny_rules(env, net, n_steps, n_runs) if use_tiny else [])
    if errors := [msg for broken, msg in rules if broken]: raise ValueError('; '.join(errors))
    bufs['n_runs'], bufs['optim'] = n_runs, optim
    bufs.pop('obs', None)  # the torch path's: flash renders obs itself
    lib = bufs['lib'] = jit_net(env, net, n_steps=n_steps, n_runs=n_runs, use_tiny=use_tiny)
    env.lib, env.lib_embed = lib, embed_key(net.embed)
    agents_per_run = env.n_agents // n_runs
    bs_per_run = agents_per_run * n_steps
    bufs['running_return'] = torch.zeros(env.n_agents, device=env.device)
    n_rollout_sums = c_int32.in_dll(lib, 'n_rollout_sums').value
    bufs['block_sums'] = torch.zeros(n_runs * (agents_per_run // 8) * n_rollout_sums, device=env.device)
    bufs['value_target_sums'] = torch.zeros(n_runs, 2, device=env.device)
    bufs['adv_block_counter'] = torch.zeros(n_runs, dtype=torch.int32, device=env.device)
    bufs['metrics_mean'] = torch.zeros(len(env.metrics), n_runs, device=env.device)
    bufs['metric_slots'] = torch.zeros(2 * n_steps * len(env.metrics) * n_runs, device=env.device)
    bufs['metric_counter'] = torch.zeros(1, dtype=torch.int32, device=env.device)
    for k in ['adv_mean', 'adv_std']:
        bufs[k] = torch.zeros(n_runs, device=env.device)
    bufs['value_var'] = net.decoder.running_var.to(env.device).repeat(n_runs)  # PopArt, as net.decoder's
    bufs['value_mean'] = net.decoder.running_mean.to(env.device).repeat(n_runs)
    bufs['adam_betas'] = torch.ones(n_runs, 2, device=env.device)  # b1^t, b2^t for Adam's bias correction
    bufs['run_config'] = {k: (0.,) * n_runs for k in RUN_CONFIG_KEYS}  # run_configs' columns, one value per run
    bufs['run_configs'] = torch.zeros(n_runs, len(RUN_CONFIG_KEYS), device=env.device)
    bwd_blocks_per_run = agents_per_run // 8 if net.is_rnn else bs_per_run // TINY_MLP_BWD_SAMPLES
    mats, vecs = split_params(net)
    w_size = bufs['w_size'] = sum(p.numel() for p in mats)
    b_size = bufs['b_size'] = sum(p.numel() for p in vecs)
    if not use_tiny:
        dw_mult = lib.gemm_dw_split_k()
        db_mult = 0  # the dW GEMMs keep db's partials in block_dw
        x0_mult = 1 + c_int32.in_dll(lib, 'gemm_x0_lo').value  # x0's lo half after its hi
        chunk_rows = lib.bwd_chunk_rows(agents_per_run, n_steps)
        if net.is_rnn:  # gemm_mingru.cuh's run_rollout/run_backward lay these out
            h, n_layers = net.n_hidden, net.n_layers
            sizes = {'layer_h': agents_per_run * (1 + n_layers) * h,  # encoder output, state
                     'grad_h': chunk_rows * h,
                     'grad_out': chunk_rows * max(2 * h, env.n_output),
                     'bwd_x0': x0_mult * chunk_rows * net.n_obs,
                     'bwd_h': chunk_rows * (1 + n_layers * 3) * h}  # encoder output, layer outputs, gates
        else:
            # MLP_CHAIN keeps every layer's dout for dW/db: bwd_h's last layer holds one, grad_h the rest
            n_douts = max(1, net.n_layers - 1) if c_int32.in_dll(lib, 'mlp_chain').value else 1
            sizes = {'layer_h': 2 * agents_per_run * net.n_hidden,  # 2: the GEMM layers' ping-pong
                     'grad_h': n_douts * chunk_rows * net.n_hidden,
                     'grad_out': chunk_rows * env.n_output,
                     'bwd_x0': x0_mult * chunk_rows * net.n_obs,
                     'bwd_h': net.n_layers * chunk_rows * net.n_hidden}
        sizes['layer_in'] = x0_mult * agents_per_run * net.n_obs
        store_size = bs_per_run * net.n_obs if net.embed is not None else 0
        store_max = c_int32.in_dll(lib, 'gemm_obs_store_max_mb').value << 20
        sizes['patches_store'] = store_size if n_runs * store_size * 2 <= store_max else 0  # used if non-null
        if sizes['patches_store'] and not net.is_rnn:
            sizes['bwd_x0'] = 0  # the MLP backward reads the store directly
    else:
        dw_mult = db_mult = bwd_blocks_per_run
        sizes = dict.fromkeys(NET_KEYS[NET_KEYS.index('layer_in'):], 0)
    n_slices = n_steps + 1 if use_tiny else 2  # core.h's rnn_h layout, the C code finds the carry by it
    if net.is_rnn and bufs['rnn_h'].shape[0] != n_slices:
        rnn_h = torch.zeros(n_slices, env.n_agents, net.n_layers, net.n_hidden, device=env.device)
        rnn_h[-1] = bufs['rnn_h'][-1]  # keep a carry an earlier rollout may have left there
        bufs['rnn_h'] = rnn_h
    for k, size in sizes.items():
        bufs[k] = torch.zeros(n_runs * size, device=env.device, dtype=torch.float16)
    bufs['block_dw'] = torch.zeros(n_runs * dw_mult * w_size, device=env.device)
    bufs['block_db'] = torch.zeros(n_runs * db_mult * b_size, device=env.device)
    norm_slots = norm_obs = norm_features = 0
    if net.use_norm:
        norm_obs = net.n_obs
        norm_features = net.norm.num_features
        if use_tiny:
            norm_slots = bwd_blocks_per_run
        elif bufs['patches_store'].numel():
            norm_slots = lib.roll_norm_slot_stride(agents_per_run)
        else:
            norm_slots = lib.bwd_norm_slot_stride(agents_per_run, n_steps)
    for k in ['block_norm_sum', 'block_norm_sumsq']:
        bufs[k] = torch.zeros(n_runs * norm_slots * norm_obs, device=env.device)
    bufs['norm_count'] = torch.zeros(n_runs if net.use_norm else 0, device=env.device, dtype=torch.int32)
    for k in ['norm_mean', 'norm_var', 'norm_sum', 'norm_sumsq']:
        bufs[k] = torch.zeros(n_runs * norm_features, device=env.device)
    for k, size in [('w', w_size), ('b', b_size)]:
        bufs[f'net_{k}'] = torch.zeros(n_runs * size, device=env.device, dtype=torch.float16)
        bufs[f'net_{k}_res'] = torch.zeros(n_runs * size, device=env.device)
        bufs[f'net_d{k}'] = torch.zeros(n_runs * size, device=env.device)
        bufs[f'adam_m_{k}'] = torch.zeros(n_runs * size, device=env.device)
        bufs[f'adam_v_{k}'] = torch.zeros(n_runs * size, device=env.device)
    if optim == 'muon':
        bufs['muon_m_w'] = torch.zeros(n_runs * w_size, device=env.device)
    if optim != 'adam':
        shapes = [(p.shape[0], p.numel() // p.shape[0]) for p in mats]
        scratch_size = sum(2 * min(s) * sum(s) for s in shapes)  # S, T [r, r] and two X [r, c] per matrix
        bufs['mat_scratch'] = torch.zeros(n_runs * scratch_size, device=env.device)
    if optim == 'anvil2':
        bufs['anvil2_vel'] = torch.zeros(2 * n_runs * w_size, device=env.device)
        bufs['anvil2_lane'] = torch.zeros(n_runs * sum(max(s) for s in shapes), device=env.device)
        bufs['anvil2_t'] = 0
    if share_weights is not None: bufs.update({k: share_weights[k] for k in SHARED_KEYS})
    else:
        net_to_buffers(net, bufs, run_id=0)
        fresh = copy.deepcopy(net)
        with torch.random.fork_rng():  # runs r > 0 from their own init, the caller's RNG untouched
            for r in range(1, n_runs):
                for m in fresh.modules():
                    if isinstance(m, torch.nn.Linear): m.reset_parameters()
                net_to_buffers(fresh, bufs, run_id=r)
    update_run_config(bufs, norm_eps=net.norm.eps if net.use_norm else 0.)
    return bufs


@torch.no_grad()
def net_to_buffers(net, bufs, run_id=None):  # run_id None: every run
    n_runs = bufs['n_runs']
    runs = slice(None) if run_id is None else run_id
    for k, params in zip(['w', 'b'], split_params(net)):
        if params:
            vec = torch.cat([p.flatten() for p in params])
            bufs[f'net_{k}'].view(n_runs, -1)[runs] = vec
            bufs[f'net_{k}_res'].view(n_runs, -1)[runs] = vec - vec.half().float()
    bufs['value_var'][runs], bufs['value_mean'][runs] = net.decoder.running_var, net.decoder.running_mean
    if net.use_norm:
        bufs['norm_mean'].view(n_runs, -1)[runs] = net.norm.running_mean
        bufs['norm_var'].view(n_runs, -1)[runs] = net.norm.running_var
        for k in ['norm_sum', 'norm_sumsq']:
            bufs[k].view(n_runs, -1)[runs] = 0
        bufs['norm_count'][runs] = int(net.norm.num_batches_tracked.item())


@torch.no_grad()
def buffers_to_net(bufs, net, run_id=0):
    n_runs = bufs['n_runs']
    for k, params in zip(['w', 'b'], split_params(net)):
        if params:
            vec = bufs[f'net_{k}'].view(n_runs, -1)[run_id].float() \
                  + bufs[f'net_{k}_res'].view(n_runs, -1)[run_id]
            for p, v in zip(params, vec.split([p.numel() for p in params])):
                p.copy_(v.view_as(p))
    net.decoder.running_var.copy_(bufs['value_var'][run_id])
    net.decoder.running_mean.copy_(bufs['value_mean'][run_id])
    if net.use_norm:
        net.norm.running_mean.copy_(bufs['norm_mean'].view(n_runs, -1)[run_id])
        net.norm.running_var.copy_(bufs['norm_var'].view(n_runs, -1)[run_id])
        net.norm.num_batches_tracked.fill_(int(bufs['norm_count'][run_id].item()))


def update_run_config(bufs, **kwargs):
    new = {k: tuple(v) if isinstance(v, (list, tuple)) else (v,) * bufs['n_runs']
           for k, v in kwargs.items()}
    if any(bufs['run_config'][k] != v for k, v in new.items()):
        bufs['run_config'].update(new)
        rows = [[bufs['run_config'][k][r] for k in RUN_CONFIG_KEYS] for r in range(bufs['n_runs'])]
        bufs['run_configs'].copy_(torch.tensor(rows, pin_memory=True), non_blocking=True)


def rollout(env, net, bufs, gamma, lambda_):
    update_run_config(bufs, gamma=gamma, lambda_=lambda_)
    bufs['lib'].run_rollout(byref(c_envs(env, net.embed)), byref(c_bufs(bufs)),
                            byref(c_net(net, bufs)), ptr(bufs['run_configs']))
    bufs['rand_roll'] += 1
    return bufs


def backward(env, net, bufs, entropy_coef, value_coef, obs_norm, value_norm):
    structs = [byref(c) for c in (c_envs(env, net.embed), c_bufs(bufs), c_net(net, bufs))]
    update_run_config(bufs, entropy_coef=entropy_coef, value_coef=value_coef)
    bufs['lib'].run_backward(*structs, ptr(bufs['run_configs']), int(obs_norm), int(value_norm))


def adam_step(net, bufs, lr, b1, b2, eps, only_1d):
    update_run_config(bufs, lr=lr, b1=b1, b2=b2, eps=eps)
    bufs['lib'].run_adam_step(byref(c_adam(bufs)), ptr(bufs['run_configs']),
                              byref(c_net(net, bufs)), bufs['n_runs'], int(only_1d))


def muon_step(net, bufs, lr, momentum, weight_decay, eps):
    update_run_config(bufs, lr=lr, muon_momentum=momentum, weight_decay=weight_decay, muon_eps=eps)
    bufs['lib'].run_muon_step(byref(c_muon(bufs)), ptr(bufs['run_configs']),
                              byref(c_net(net, bufs)), bufs['n_runs'])


def anvil2_step(net, bufs, lr, beta2, weight_decay, slow_beta):
    update_run_config(bufs, lr=lr, weight_decay=weight_decay)
    c_anvil2 = C_Anvil2(*anvil2_rails(bufs['anvil2_t']), slow_beta, beta2,
                        ptr(bufs['anvil2_vel']), ptr(bufs['anvil2_lane']), ptr(bufs['mat_scratch']))
    bufs['lib'].run_anvil2_step(byref(c_anvil2), ptr(bufs['run_configs']),
                                byref(c_net(net, bufs)), bufs['n_runs'])
    bufs['anvil2_t'] += 1
