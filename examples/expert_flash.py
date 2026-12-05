# G2048 to >70% 16k tile in ~22 min (RTX 5090)
# "expert" since it uses n_steps/lambda schedule, greedy-sampled eval and int8 export
import torch
import flashrl as frl
from tplt import tqdm
from pathlib import Path
torch.manual_seed(42)

# epochs * [(n_steps, lambda_)]
schedule = 200 * [(512, .9)] + 400 * [(1024, .95)] + 2600 * [(2048, .98)]
env = frl.env.G2048(n_agents=16*1024)
net = frl.MLP.from_env(env, n_hidden=256, n_layers=4, f16_acc=True)
bufs = frl.get_buffers(env, net, schedule[0][0])
frl.flash.setup_flash(env, net, bufs)
env.reset(bufs['env_rand'][0])
eval_env = frl.env.G2048()
eval_bufs = frl.get_buffers(eval_env, net, n_steps=256, greedy=True)
frl.flash.setup_flash(eval_env, net, eval_bufs, share_weights=bufs)
eval_env.reset(eval_bufs['env_rand'][0])
for i, (n_steps, lambda_) in enumerate(pbar:=tqdm(schedule, log='logs')):
    if n_steps != len(bufs['value']):
        old, bufs = bufs, frl.get_buffers(env, net, n_steps)
        frl.flash.setup_flash(env, net, bufs)
        bufs |= {k: v for k, v in old.items() if k in ['rand_roll', 'anvil2_t']
                 or torch.is_tensor(v) and v.shape == bufs[k].shape}
    lr = .002 * (1 - i / len(schedule))
    entropy_coef = .01 * (1 - i / len(schedule) / 2)
    frl.flash.rollout(env, net, bufs, gamma=.9995, lambda_=lambda_)
    frl.flash.backward(env, net, bufs, entropy_coef, value_norm=False)
    frl.flash.opt_step(net, bufs, lr)
    frl.flash.rollout(eval_env, net, eval_bufs)
    log = dict(zip(env.metrics, bufs['metrics_mean'][:, 0]))
    log |= {k: v for k, v in zip(env.metrics, eval_bufs['metrics_mean'][:, 0])
            if k not in frl.LOSS_METRICS}
    sps = env.n_agents * n_steps * pbar.speed / 1e6
    pbar.desc = f'max_tile: {log["max_tile"]:.1f} | n_steps {n_steps} | {sps:.1f}M steps/s'
    pbar.plots = ['max_tile', 'score']
    pbar.log(**log)
frl.flash.save(bufs, net, pbar.log_path)
frl.play(env, net, episodes=2, fps=40)

net.requires_grad_(False).cpu()
parts = []
for layer in [*net.encoder, net.decoder]:
    weight = layer.weight.unflatten(1, (-1, min(32, layer.in_features)))
    scale = (weight.abs().amax(2, keepdim=True) / 127).half().float()
    weight = (weight / scale).round().clamp(-127, 127)
    parts += [weight.to(torch.int8), scale[..., 0], layer.bias]
    layer.weight.copy_((weight * scale).flatten(1))  # the eval below plays the int8 net
parts += [*net.norm.state_dict().values(), net.decoder.running_mean, net.decoder.running_var]
data = b''.join((p if p.dtype == torch.int8 else p.float()).numpy().tobytes() for p in parts)
Path(pbar.log_path).with_suffix('.bin').write_bytes(data)
# Path('web/g2048/g2048_pretrained.bin').write_bytes(data)  # uncomment to update the web demo

env = frl.env.G2048(n_agents=16*1024)
bufs = frl.get_buffers(env, net.cuda(), n_steps=1024, greedy=True)
torch.manual_seed(0)
bufs['env_rand'].uniform_()
bufs['rand_roll'] = 0  # same games for every run, so schedules rank fairly
frl.flash.setup_flash(env, net, bufs)
env.reset(bufs['env_rand'][0])
tiles = torch.full((env.n_agents,), float('nan'), device=env.device)
for _ in range(60):  # 60k moves cap
    frl.flash.rollout(env, net, bufs)
    for m in bufs['metrics'][env.metrics.index('max_tile')]:
        tiles = torch.where(tiles.isnan(), m, tiles)
    if not tiles.isnan().any(): break
print({2 ** k: (tiles >= 2 ** k).float().mean().item() for k in (11, 13, 14, 15)})
