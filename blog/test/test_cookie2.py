# Checks cookie2.py against PyTorch (cookie1.py) and writes the reference data in data/ used by the C/CUDA tests
# "python test_cookie2.py" runs the default config, "python test_cookie2.py all" runs all configs
import sys
import copy
import argparse
import torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cookie1 import CEnv, Net, backward
from cookie2 import DEVICE, MyNet, MyAdam, get_buffers, rollout, gae, my_backward
DATA_DIR = Path(__file__).resolve().parent / 'data'

def rel_error(a, b):
    return ((a - b).norm() / b.norm()).item()

def mma_layout(t):  # only needed for cookie4.cu
    s, n = t.shape[:2]
    t = t.cpu().reshape(s, n // 8, 8, *t.shape[2:])
    return t.permute(1, 0, 2, *range(3, t.dim())).numpy()

def fval(v):
    c = '32' if v < 1e-4 else '33' if v < 1e-3 else '31'
    return f'\033[{c}m{v:.0e}\033[0m'

def pct(v):
    c = '32' if v < .01 else '33' if v < 1. else '31'
    return f'\033[{c}m{v:.2f}%\033[0m'

def test(n_agents=4096, use_pixels=False, n_hidden=32, lr=.1, n_steps=32, device=DEVICE,
         gamma=.99, lambda_=.95, entropy_coef=.01, value_coef=.5, data_dir=None):
    torch.manual_seed(42)

    env = CEnv(n_agents, use_pixels)
    net = Net(env.n_obs, env.n_acts + 1, n_hidden).to(device)
    for p in net.parameters(): p.data = p.data.half().float()
    my_net = MyNet(env.n_obs, env.n_acts + 1, n_hidden, device=device)
    my_net.w0 = net.encoder.weight.data.T.clone()
    my_net.b0 = net.encoder.bias.data.clone()
    my_net.w1 = net.decoder.weight.data.T.clone()
    my_net.b1 = net.decoder.bias.data.clone()
    if data_dir is not None:
        data_dir.mkdir(exist_ok=True, parents=True)
        net.encoder.weight.data.cpu().numpy().tofile(data_dir / 'initial_w0.bin')
        net.encoder.bias.data.cpu().numpy().tofile(data_dir / 'initial_b0.bin')
        net.decoder.weight.data.cpu().numpy().tofile(data_dir / 'initial_w1.bin')
        net.decoder.bias.data.cpu().numpy().tofile(data_dir / 'initial_b1.bin')
    print('TEST 1: Rollout')
    bufs = get_buffers(env, n_steps, device=device)
    my_bufs = copy.deepcopy(bufs)
    if data_dir is not None:
        bufs['env_rand'].cpu().numpy().tofile(data_dir / 'env_rand.bin')
        bufs['act_rand'].cpu().numpy().tofile(data_dir / 'act_rand.bin')
    env.reset(bufs['env_rand'][0].cpu())
    rollout(env, net, bufs, n_steps, device=device)
    env.reset(bufs['env_rand'][0].cpu())
    rollout(env, my_net, my_bufs, n_steps, device=device)
    for k in ['ram', 'act', 'reward', 'done']:
        print(f'  {k} mismatches: {pct(100 * (bufs[k] != my_bufs[k]).float().mean().item())}')
    print(f'  value median error: {fval((bufs["value"] - my_bufs["value"]).abs().median().item())}')
    gae(bufs, gamma, lambda_)
    if data_dir is not None:
        bufs['ram'].cpu().numpy().tofile(data_dir / 'ram.bin')
        for k in ['act', 'reward', 'done', 'value', 'adv']:
            bufs[k].cpu().numpy().tofile(data_dir / f'{k}.bin')
        # for cookie4.cu: create MMA layout with groups of N=8 versions of buffers
        mma_layout(bufs['ram']).tofile(data_dir / 'ram_n8.bin')
        for k in ['act', 'reward', 'done', 'value', 'adv']:
            mma_layout(bufs[k]).tofile(data_dir / f'{k}_n8.bin')
    print('TEST 2: Backward')
    adam = torch.optim.Adam(net.parameters(), lr)
    adam.zero_grad()
    backward(env, net, bufs, entropy_coef=entropy_coef, value_coef=value_coef)
    my_backward(env, my_net, bufs, entropy_coef=entropy_coef, value_coef=value_coef, device=device)
    my_grads = [p.grad for p in my_net.parameters()]
    grads = [net.encoder.weight.grad.T, net.encoder.bias.grad,
             net.decoder.weight.grad.T, net.decoder.bias.grad]
    for i, name in enumerate(['w0', 'b0', 'w1', 'b1']):
        print(f'  {name} rel error: {fval(rel_error(my_grads[i], grads[i]))}')
    if data_dir is not None:
        net.encoder.weight.grad.cpu().numpy().tofile(data_dir / 'dw0.bin')
        net.encoder.bias.grad.cpu().numpy().tofile(data_dir / 'db0.bin')
        net.decoder.weight.grad.cpu().numpy().tofile(data_dir / 'dw1.bin')
        net.decoder.bias.grad.cpu().numpy().tofile(data_dir / 'db1.bin')
    print('TEST 3: Adam (2 steps)')
    param_inits = [net.encoder.weight.data.T.clone(), net.encoder.bias.data.clone(),
                   net.decoder.weight.data.T.clone(), net.decoder.bias.data.clone()]
    my_adam = MyAdam(my_net.parameters(), lr)
    for p, grad in zip(my_net.parameters(), grads): p.grad = grad.clone()
    my_adam.step()
    adam.step()
    step1_params = [p.data.clone() for p in net.parameters()]
    adam.zero_grad()
    backward(env, net, bufs, entropy_coef=entropy_coef, value_coef=value_coef)
    grads = [net.encoder.weight.grad.T, net.encoder.bias.grad,
             net.decoder.weight.grad.T, net.decoder.bias.grad]
    for p, grad in zip(my_net.parameters(), grads): p.grad = grad.clone()
    my_adam.step()
    adam.step()
    param_updates = [net.encoder.weight.data.T - param_inits[0], net.encoder.bias.data - param_inits[1],
                     net.decoder.weight.data.T - param_inits[2], net.decoder.bias.data - param_inits[3]]
    my_param_updates = [my_net.w0 - param_inits[0], my_net.b0 - param_inits[1],
                        my_net.w1 - param_inits[2], my_net.b1 - param_inits[3]]
    for i, name in enumerate(['w0', 'b0', 'w1', 'b1']):
        print(f'  {name} step rel error: {fval(rel_error(my_param_updates[i], param_updates[i]))}')
    if data_dir is not None:
        net.encoder.weight.grad.cpu().numpy().tofile(data_dir / 'd2w0.bin')
        net.encoder.bias.grad.cpu().numpy().tofile(data_dir / 'd2b0.bin')
        net.decoder.weight.grad.cpu().numpy().tofile(data_dir / 'd2w1.bin')
        net.decoder.bias.grad.cpu().numpy().tofile(data_dir / 'd2b1.bin')
        net.encoder.weight.data.cpu().numpy().tofile(data_dir / 'trained_w0.bin')
        net.encoder.bias.data.cpu().numpy().tofile(data_dir / 'trained_b0.bin')
        net.decoder.weight.data.cpu().numpy().tofile(data_dir / 'trained_w1.bin')
        net.decoder.bias.data.cpu().numpy().tofile(data_dir / 'trained_b1.bin')
        for name, p, p1 in zip(['w0', 'b0', 'w1', 'b1'], net.parameters(), step1_params):
            p16 = p1.half().float() - (p1 - p.data)
            p16.half().float().cpu().numpy().tofile(data_dir / f'trained_f16_{name}.bin')

if __name__ == '__main__':
    CONFIGS = {'default':  dict(n_steps=32, n_hidden=32, use_pixels=False),
               'pixels':   dict(n_steps=32, n_hidden=32, use_pixels=True),
               'steps16':  dict(n_steps=16, n_hidden=32, use_pixels=False),
               'hidden64': dict(n_steps=32, n_hidden=64, use_pixels=False)}

    p = argparse.ArgumentParser()
    p.add_argument('config', nargs='?', default='default', choices=[*CONFIGS, 'all'])
    config = p.parse_args().config
    names = CONFIGS if config == 'all' else [config]
    for name in names:
        print(f'--- File: cookie2.py, Config: {name} ---')
        test(device='cpu', data_dir=DATA_DIR / name, **CONFIGS[name])
