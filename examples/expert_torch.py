# expert_flash.py's G2048 schedule on the torch backend: autograd in 32-step chunks keeps VRAM below 7 GB
import torch
import flashrl as frl
from tplt import tqdm
from pathlib import Path
torch.manual_seed(42)

# epochs * [(n_steps, lambda_)]
schedule = 200 * [(512, .9)] + 400 * [(1024, .95)] + 2600 * [(2048, .98)]
env = frl.env.G2048(n_agents=16*1024)
net = frl.MLP.from_env(env, n_hidden=256, n_layers=4)
opt = frl.Anvil2Adam(net, lr:=.002)
bufs = frl.get_buffers(env, net, schedule[0][0])
bufs['obs'] = bufs['obs'][:1].clone().expand_as(bufs['obs'])
env.reset(bufs['env_rand'][0])
eval_env = frl.env.G2048()
eval_bufs = frl.get_buffers(eval_env, net, n_steps=256, greedy=True)
eval_env.reset(eval_bufs['env_rand'][0])
for i, (n_steps, lambda_) in enumerate(pbar:=tqdm(schedule, log='logs')):
    if n_steps != len(bufs['value']):
        bufs = frl.get_buffers(env, net, n_steps) | {'rand_roll': bufs['rand_roll']}
        bufs['obs'] = bufs['obs'][:1].clone().expand_as(bufs['obs'])
    opt.lr = lr * (1 - i / len(schedule))
    entropy_coef = .01 * (1 - i / len(schedule) / 2)
    opt.zero_grad()
    with torch.autocast('cuda', torch.bfloat16, cache_enabled=False):
        frl.graph_rollout(env, net, bufs, gamma=.9995, lambda_=lambda_)
        for t in range(0, n_steps, 32):
            s = slice(t, t + 32)
            chunk = {k: bufs[k][s] for k in ['act', 'done', 'value', 'adv']} | {'metrics': bufs['metrics'][:, s]}
            chunk['obs'] = env.get_obs(bufs['env_ram'][s].flatten(end_dim=1)).unflatten(0, (32, -1))
            frl.backward(env, net, chunk, entropy_coef, value_norm=False)
        frl.graph_rollout(eval_env, net, eval_bufs)
    for p in net.parameters(): p.grad /= n_steps // 32
    opt.step()
    log = dict(zip(env.metrics, bufs['metrics'].nanmean((1, 2))))
    log |= {k: v for k, v in zip(env.metrics, eval_bufs['metrics'].nanmean((1, 2)))
            if k not in frl.LOSS_METRICS}
    sps = env.n_agents * n_steps * pbar.speed / 1e6
    pbar.desc = f'max_tile: {log["max_tile"]:.1f} | n_steps {n_steps} | {sps:.1f}M steps/s'
    pbar.plots = ['max_tile', 'score']
    pbar.log(**log)
torch.save(net.state_dict(), Path(pbar.log_path).with_suffix('.pt'))
frl.play(env, net, episodes=2, fps=40)

env = frl.env.G2048(n_agents=16*1024)
bufs = frl.get_buffers(env, net, n_steps=1024, greedy=True)
torch.manual_seed(0)
bufs['env_rand'].uniform_()
env.reset(bufs['env_rand'][0])
tiles = torch.full((env.n_agents,), float('nan'), device=env.device)
for _ in range(60):  # 60k moves cap
    with torch.autocast('cuda', torch.bfloat16, cache_enabled=False):
        frl.graph_rollout(env, net, bufs)
    for m in bufs['metrics'][env.metrics.index('max_tile')]:
        tiles = torch.where(tiles.isnan(), m, tiles)
    if not tiles.isnan().any(): break
print({2 ** k: (tiles >= 2 ** k).float().mean().item() for k in (11, 13, 14, 15)})
