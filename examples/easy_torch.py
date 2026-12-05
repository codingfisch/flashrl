import torch
import flashrl as frl
from tplt import tqdm
from pathlib import Path

env = frl.env.Cookie(n_agents:=4*1024)
net = frl.MLP.from_env(env, n_hidden=32, n_layers=1)
bufs = frl.get_buffers(env, net, n_steps:=32)
env.reset(bufs['env_rand'][0])
opt = frl.Anvil2Adam(net, lr:=.01)
metric = env.ENV_METRICS[0]
for i in (pbar:=tqdm(range(n_epochs:=80), log='logs')):
    opt.lr, entropy_coef = frl.schedule(i / n_epochs, lr, .01)
    frl.rollout(env, net, bufs, gamma=.99, lambda_=.95)
    opt.zero_grad()
    frl.backward(env, net, bufs, entropy_coef)
    opt.step()
    log = dict(zip(env.metrics, bufs['metrics_mean'][:, 0]))
    sps = n_agents * n_steps * pbar.speed / 1e6
    pbar.desc = f'{metric}: {log[metric]:.3f} | {sps:.1f}M steps/s'
    pbar.plots = [metric, 'return']
    pbar.log(**log)
torch.save(net.state_dict(), Path(pbar.log_path).with_suffix('.pt'))
frl.play(env, net)
