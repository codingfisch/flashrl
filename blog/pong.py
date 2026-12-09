import torch
import flashrl as frl
from tplt import tqdm
torch.manual_seed(42)

env = frl.env.AtariPong(n_agents:=4096, pixel_scale=4)
embed = frl.PatchEmbed(env, patch_size=8, embed_dim=8)
net = frl.MLP.from_env(env, embed=embed, n_hidden=128, n_layers=2)
bufs = frl.get_buffers(env, net, n_steps:=128)
frl.flash.setup_flash(env, net, bufs, optim='anvil2')
env.reset(bufs['env_rand'][0])
for i in (pbar:=tqdm(range(n_epochs:=150), plot_rows=env.n_rows+1)):
    lr, entropy_coef = frl.schedule(i / n_epochs, lr=.005)
    frl.flash.rollout(env, net, bufs, lambda_=.98)
    frl.flash.backward(env, net, bufs, entropy_coef)
    frl.flash.opt_step(net, bufs, lr=lr)
    pbar.log(**dict(zip(env.metrics, bufs['metrics_mean'])))
    pbar.plots = ['points_diff']
    pbar.desc = f'{n_agents * n_steps * pbar.speed / 1e6:.1f}M steps/s'
frl.flash.buffers_to_net(bufs, net)
env.reset(bufs['env_rand'][0])
frl.play(env, net, pbar=pbar)
