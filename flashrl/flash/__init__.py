import torch
import shutil
import functools
from pathlib import Path
from . import cuda, cpu
from ..optim import OPTIMS


@functools.cache  # warn once
def pick_backend(backend=None):
    ok, why = cuda.flash_supported()
    if ok or backend == 'torch': return backend or 'flash', None
    backend = backend or ('torch' if torch.cuda.is_available() and shutil.which('nvcc') else 'flash')
    device = 'cpu' if backend == 'flash' else None
    print(f"⚠️  flash on the GPU unavailable ({why}), using {backend} on the {device or 'GPU'}")
    return backend, device


# share_weights: a training run's bufs, whose weights (and n_runs) these bufs' rollouts use, e.g. for greedy eval
def setup_flash(env, net, bufs, n_runs=1, optim='anvil2', share_weights=None, **kwargs):
    if optim not in OPTIMS: raise ValueError(f'optim must be one of {OPTIMS}')
    if share_weights is not None: n_runs = share_weights['n_runs']
    return _impl(bufs).setup_flash(env, net, bufs, n_runs, optim, share_weights, **kwargs)


def rollout(env, net, bufs, gamma=.99, lambda_=.95):
    return _impl(bufs).rollout(env, net, bufs, gamma, lambda_)


# sets grads (no accum. across calls) unlike backward obs_norm=False freezes the norm's params
def backward(env, net, bufs, entropy_coef=.01, value_coef=.5, obs_norm=True, value_norm=True):
    return _impl(bufs).backward(env, net, bufs, entropy_coef, value_coef, obs_norm, value_norm)


def opt_step(net, bufs, lr=.005, b1=.9, b2=.999, eps=1e-5):
    adam_step(net, bufs, lr, b1, b2, eps, only_1d=bufs['optim'] != 'adam')
    if bufs['optim'] == 'muon': muon_step(net, bufs, lr, momentum=b1)
    if bufs['optim'] == 'anvil2': anvil2_step(net, bufs, lr)


def adam_step(net, bufs, lr=.005, b1=.9, b2=.999, eps=1e-5, only_1d=False):
    return _impl(bufs).adam_step(net, bufs, lr, b1, b2, eps, only_1d)


def muon_step(net, bufs, lr=.005, momentum=.9, weight_decay=0., eps=1e-7):
    check_optim(bufs, 'muon')
    return _impl(bufs).muon_step(net, bufs, lr, momentum, weight_decay, eps)


def anvil2_step(net, bufs, lr=.005, beta2=.9, weight_decay=0., slow_beta=.98):
    check_optim(bufs, 'anvil2')
    return _impl(bufs).anvil2_step(net, bufs, lr, beta2, weight_decay, slow_beta)


def save(bufs, net, path):
    n_runs = bufs['n_runs']
    for r in range(n_runs):
        buffers_to_net(bufs, net, run_id=r)
        torch.save(net.state_dict(), Path(path).with_suffix(f'.r{r}.pt' if n_runs > 1 else '.pt'))


def buffers_to_net(bufs, net, run_id=0):
    return _impl(bufs).buffers_to_net(bufs, net, run_id)


def check_optim(bufs, optim):
    if bufs['optim'] != optim:
        raise ValueError(f"{optim}_step needs setup_flash(optim='{optim}'), got optim='{bufs['optim']}'")


def _impl(bufs):
    return cuda if bufs['value'].is_cuda else cpu
