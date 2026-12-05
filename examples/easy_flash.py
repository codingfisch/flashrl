import flashrl as frl
from tplt import tqdm

env = frl.env.Cookie(n_agents:=4*1024)
net = frl.MLP.from_env(env, n_hidden=32, n_layers=1)
bufs = frl.get_buffers(env, net, n_steps:=32)
env.reset(bufs['env_rand'][0])
frl.flash.setup_flash(env, net, bufs, optim='anvil2')
metric = env.ENV_METRICS[0]
for i in (pbar:=tqdm(range(n_epochs:=80), log='logs')):
    lr, entropy_coef = frl.schedule(i / n_epochs, .01, .01)
    frl.flash.rollout(env, net, bufs, gamma=.99, lambda_=.95)
    frl.flash.backward(env, net, bufs, entropy_coef)
    frl.flash.opt_step(net, bufs, lr=lr)
    log = dict(zip(env.metrics, bufs['metrics_mean'][:, 0]))
    sps = n_agents * n_steps * pbar.speed / 1e6
    pbar.desc = f'{metric}: {log[metric]:.3f} | {sps:.1f}M steps/s'
    pbar.plots = [metric, 'return']
    pbar.log(**log)
frl.flash.save(bufs, net, pbar.log_path)
frl.flash.buffers_to_net(bufs, net)
frl.play(env, net)
