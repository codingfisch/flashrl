# pong.py and the post's CPU variant, 16 seeds each, without the progress bar
# python run_flashrl.py [cpu]  (cpu is also the default without a GPU)
import sys
import torch
import platform
import statistics
import flashrl as frl
from time import perf_counter
GPU = dict(device='cuda', n_agents=4096, n_hidden=128, n_layers=2, n_steps=128, n_epochs=150, max_lr=.005)
CPU = dict(device='cpu', n_agents=128, n_hidden=64, n_layers=1, n_steps=256, n_epochs=1000, max_lr=.002)


def train(seed, device, n_agents, n_hidden, n_layers, n_steps, n_epochs, max_lr):
    torch.manual_seed(seed)
    env = frl.env.AtariPong(n_agents, pixel_scale=4, device=device)
    embed = frl.PatchEmbed(env, patch_size=8, embed_dim=8)
    net = frl.MLP.from_env(env, embed=embed, n_hidden=n_hidden, n_layers=n_layers)
    bufs = frl.get_buffers(env, net, n_steps)
    frl.flash.setup_flash(env, net, bufs, optim='anvil2')
    env.reset(bufs['env_rand'][0])
    points, seconds, t0 = [], [], perf_counter()
    for i in range(n_epochs):
        lr, entropy_coef = frl.schedule(i / n_epochs, lr=max_lr)
        frl.flash.rollout(env, net, bufs, lambda_=.98)
        frl.flash.backward(env, net, bufs, entropy_coef)
        frl.flash.opt_step(net, bufs, lr=lr)
        points.append(bufs['metrics_mean'][env.metrics.index('points_diff'), 0].item())
        seconds.append(perf_counter() - t0)
    return points, seconds


def cpu_name():
    try:
        return next(l.split(':')[1].strip() for l in open('/proc/cpuinfo') if l.startswith('model name'))
    except (OSError, StopIteration):
        return platform.processor()


def first(points, seconds, target):
    return next((s for x, s in zip(points, seconds) if x >= target), float('inf'))


config = CPU if sys.argv[1:] == ['cpu'] or not torch.cuda.is_available() else GPU
device_name = cpu_name() if config['device'] == 'cpu' else torch.cuda.get_device_name()
runs = [train(seed, **config) for seed in range(1, 17)]
final = [statistics.mean(p[-(len(p) // 10):]) for p, _ in runs]  # mean of the last 10% of epochs
median = statistics.median
print(f'Pong on {device_name} ({config["device"]}), median of 16 seeds:\n'
      f'  beats the computer  {median(first(*r, .01) for r in runs):6.2f} s\n'
      f'  16 points           {median(first(*r, 16) for r in runs):6.2f} s\n'
      f'  training done       {median(s[-1] for _, s in runs):6.2f} s\n'
      f'  final points        {median(final):6.1f}    (worst {min(final):.1f}, '
      f'{sum(f >= 16 for f in final)}/16 seeds >= 16)')
print('final points per seed:', ' '.join(f'{f:.1f}' for f in final))
