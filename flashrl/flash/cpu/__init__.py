import torch
from pathlib import Path
from ctypes import POINTER, Structure, byref, c_float, c_int32, c_int64, c_void_p

from ...env.base import C_Envs, c_envs, ptr, embed_key
from ...models import MLP, MinGRU
from ... import main
BUF_KEYS = ['env_ram', 'obs', 'act', 'act_rand', 'env_rand', 'value', 'adv', 'reward', 'done', 'metrics', 'rnn_h']


class C_Bufs(Structure):
    _fields_ = [(k, c_int32) for k in ['n_steps', 'n_agents', 'rand_roll']] + \
               [(k, c_float) for k in ['value_scale', 'value_shift']] + [(k, c_void_p) for k in BUF_KEYS]


class C_Net(Structure):
    _fields_ = [(k, c_int32) for k in ['n_obs', 'n_hidden', 'is_rnn', 'n_layers']] + \
               [(k, c_void_p) for k in ['wt', 'w', 'norm']]


class C_Optim(Structure):
    _fields_ = [(k, c_void_p) for k in ['grad', 'adam_m', 'adam_v', 'mat_state', 'scratch']] + \
               [('b1_pow', c_float), ('b2_pow', c_float), ('anvil2_t', c_int32)]


def linear_layers(net):
    if type(net) is MLP:
        return [([layer.weight], [layer.bias]) for layer in [*net.encoder, net.decoder]]
    cells = [([z.weight, h.weight], [z.bias, h.bias]) for z, h in zip(net.rnns[::2], net.rnns[1::2])]
    return [([net.encoder.weight], [net.encoder.bias]), *cells, ([net.decoder.weight], [net.decoder.bias])]


def w_and_norm(net):
    w = torch.cat([torch.cat(ws).flatten() for ws, _ in linear_layers(net)])
    if not net.use_norm: return w, None
    inv_std = (net.norm.running_var + net.norm.eps).rsqrt()
    return w, torch.cat([net.norm.weight * inv_std, net.norm.bias, inv_std, net.norm.running_mean])


def wt_views(net, vec):
    pairs, off = [], 0
    for ws, bs in linear_layers(net):
        rows, n_in = [w.shape[0] for w in ws], ws[0].shape[1]
        n_w = n_in * sum(rows)
        pairs += [*zip(ws, vec[off:off + n_w].view(n_in, -1).T.split(rows)),
                  *zip(bs, vec[off + n_w:off + n_w + sum(rows)].split(rows))]
        off += n_w + sum(rows)
    return pairs


@torch.no_grad()
def c_net(net, wt=None, wt_only=False):  # wt: setup_flash's weights, else net's copied. wt_only: all optim.h reads
    if wt is None:
        wt = torch.cat([t for ws, bs in linear_layers(net) for t in (torch.cat(ws).T.flatten(), torch.cat(bs))])
    w, norm = (None, None) if wt_only else w_and_norm(net)
    c = C_Net(n_obs=net.n_obs, n_hidden=net.n_hidden, is_rnn=net.is_rnn, n_layers=net.n_layers,
              wt=ptr(wt), w=ptr(w), norm=ptr(norm))
    c.tensors = wt, w, norm  # alive as long as the pointers
    return c


def c_bufs(bufs, net):
    return C_Bufs(*bufs['done'].shape, bufs['rand_roll'], net.decoder.sigma.item(),
                  net.decoder.running_mean.item(), *[ptr(bufs[k]) for k in BUF_KEYS])


def uses_c(env, net):
    return type(net) in (MLP, MinGRU) and env.device == 'cpu'


def net_lib(env, embed=None):
    key = embed_key(embed)
    libs = env.__dict__.setdefault('cpu_net_libs', {})
    if key not in libs:
        srcs = [Path(__file__).parent/'net.h', Path(__file__).parent/'optim.h']
        lib = libs[key] = env.build_lib(device='cpu', srcs=srcs, macros=key)
        i, f, p, o = c_int32, c_float, c_void_p, POINTER(C_Optim)
        lib.run_rollout.argtypes   = [C_Envs, C_Net, C_Bufs, f, f]
        lib.run_backward.argtypes  = [C_Envs, C_Net, C_Bufs, f, f, p]
        lib.norm_backward.argtypes = [C_Net, p, c_int64, p, p, p, i]
        lib.run_adam_step.argtypes = [C_Net, o, p, f, f, f, f, i]
        lib.run_mat_step.argtypes  = [C_Net, o, i, f, f, f, f, f, f]
    env.lib, env.lib_embed = libs[key], key
    return libs[key]


def rollout(env, net, bufs, gamma, lambda_):
    if not uses_c(env, net):
        return main.rollout(env, net, bufs, gamma, lambda_)
    if net.is_rnn: bufs['rnn_h'][0] = bufs['rnn_h'][-1]
    c = c_net(net, bufs.get('net_wt'))
    net_lib(env, net.embed).run_rollout(c_envs(env, net.embed), c, c_bufs(bufs, net), gamma, lambda_)
    bufs['rand_roll'] += 1
    bufs['metrics'][main.CORE_METRICS.index('reward')] = bufs['reward']
    bufs['metrics'][main.CORE_METRICS.index('done')] = bufs['done']
    env.calc_return(bufs)  # run_rollout ran main.gae
    bufs['metrics_mean'] = bufs['metrics'].nanmean((1, 2))[:, None]  # [metric, run], as flash/cuda's
    return bufs


def backward(env, net, bufs, entropy_coef, value_coef, obs_norm, value_norm):
    if not uses_c(env, net):
        return main.backward(env, net, bufs, entropy_coef, value_coef, obs_norm, value_norm)
    flash = 'net_grad' in bufs  # setup_flash's: grads set in bufs, else added to net's params as main.backward's
    lib, c = net_lib(env, net.embed), c_net(net, bufs.get('net_wt'))
    n_wt = c.tensors[0].numel()
    grad = bufs['net_grad'].zero_() if flash else torch.zeros(n_wt + 3 * net.n_obs)  # run_backward adds into it
    lib.run_backward(c_envs(env, net.embed), c, c_bufs(bufs, net), entropy_coef, value_coef, ptr(grad))
    bufs['metrics_mean'] = bufs['metrics'].nanmean((1, 2))[:, None]  # with the losses
    norm_grad = grad[n_wt:n_wt + 2 * net.n_obs].view(2, -1)  # the norm's weight and bias, after norm_backward
    if net.use_norm:
        if obs_norm: net.norm.num_batches_tracked += 1
        n_batches = int(net.norm.num_batches_tracked) if obs_norm else 0
        norm_wb = bufs['norm_wb'] if 'norm_wb' in bufs else torch.cat([net.norm.weight, net.norm.bias]).detach()
        lib.norm_backward(c, ptr(grad), bufs['done'].numel(), ptr(norm_wb), ptr(net.norm.running_mean),
                          ptr(net.norm.running_var), n_batches)
    if value_norm: net.decoder.update(bufs['value'] + bufs['adv'])
    if flash:
        if not obs_norm: norm_grad.zero_()  # flash's obs_norm=False freezes the norm's params
        grad[n_wt + 2 * net.n_obs:] = 0  # obs0: steps zero only the grads they take
        return
    pairs = wt_views(net, grad) + (list(zip([net.norm.weight, net.norm.bias], norm_grad)) if net.use_norm else [])
    for p, g in pairs:
        p.grad = g if p.grad is None else p.grad + g


@torch.no_grad()
def setup_flash(env, net, bufs, n_runs=1, optim='anvil2', share_weights=None, use_tiny=None):
    if n_runs > 1 or not uses_c(env, net):
        raise ValueError('frl.flash on the cpu trains one run (n_runs=1) of an MLP or MinGRU')
    if (env.background is not None and net.embed is None) or bufs['obs'].numel() * 4 > 1 << 30:
        bufs['obs'] = torch.zeros(0)  # sparse-obs nets don't read them; C re-renders those past 1 GiB
    bufs.update(lib=net_lib(env, net.embed), n_runs=1, optim=optim)
    if share_weights is not None:  # net's params are already views of its net_wt
        bufs['net_wt'] = share_weights['net_wt']
        return bufs
    wt = c_net(net, wt_only=True).tensors[0]
    bufs['net_wt'] = wt
    for p, view in wt_views(net, wt): p.data = view
    if net.use_norm:
        bufs['norm_wb'] = torch.cat([net.norm.weight, net.norm.bias])
        net.norm.weight.data, net.norm.bias.data = bufs['norm_wb'].view(2, -1)
    for k in ['net_grad', 'adam_m', 'adam_v']: bufs[k] = torch.zeros(wt.numel() + 3 * net.n_obs)
    shapes = [(w.shape[1], w.shape[0]) for ws, _ in linear_layers(net) for w in ws]
    bufs['mat_state'] = torch.zeros(3 * wt.numel())
    bufs['optim_scratch'] = torch.zeros(max(2 * min(s) * sum(s) + 2 * s[0] * s[1] for s in shapes))
    bufs['c_optim'] = C_Optim(*[ptr(bufs[k]) for k in ['net_grad', 'adam_m', 'adam_v', 'mat_state', 'optim_scratch']],
                              b1_pow=1., b2_pow=1.)
    return bufs


def adam_step(net, bufs, lr, b1, b2, eps, only_1d):
    bufs['lib'].run_adam_step(c_net(net, bufs['net_wt'], wt_only=True), byref(bufs['c_optim']),
                              ptr(bufs.get('norm_wb')), lr, b1, b2, eps, int(only_1d))


def muon_step(net, bufs, lr, momentum, weight_decay, eps):
    bufs['lib'].run_mat_step(c_net(net, bufs['net_wt'], wt_only=True), byref(bufs['c_optim']),
                             0, lr, momentum, 0., 0., weight_decay, eps)


def anvil2_step(net, bufs, lr, beta2, weight_decay, slow_beta):
    bufs['lib'].run_mat_step(c_net(net, bufs['net_wt'], wt_only=True), byref(bufs['c_optim']),
                             1, lr, 0., beta2, slow_beta, weight_decay, 0.)


def buffers_to_net(bufs, net, run_id=0):  # nothing to copy: net's params are views of bufs' weights
    pass
