import torch
import ale_py
import flashrl as frl
import gymnasium as gym
from tplt import tqdm
torch.manual_seed(42)

def perm_test(a, b, n_perm=1000):
    pooled = torch.cat([a, b])
    obs = (a.mean() - b.mean()).abs()
    perms = torch.argsort(torch.rand(n_perm, len(pooled)), dim=1)
    shuffled = pooled[perms]
    diffs = (shuffled[:, :len(a)].mean(1) - shuffled[:, len(a):].mean(1)).abs()
    return (diffs >= obs).float().mean()

ale_kwargs = dict(repeat_action_probability=.25, frameskip=4)
env = frl.env.AtariBreakout(n_agents:=4096, pixel_scale=4, **ale_kwargs)
embed = frl.PatchEmbed(env, patch_size=8, embed_dim=8)
net = frl.MLP.from_env(env, embed=embed, n_hidden=128, n_layers=2)
bufs = frl.get_buffers(env, net, n_steps:=256)
frl.flash.setup_flash(env, net, bufs)
env.reset(bufs['env_rand'][0])
for i in (pbar:=tqdm(range(n_epochs:=350))):
    lr, entropy_coef = frl.schedule(i / n_epochs, lr=.005)
    frl.flash.rollout(env, net, bufs, gamma=.9999)
    frl.flash.backward(env, net, bufs, entropy_coef)
    frl.flash.opt_step(net, bufs, lr=lr)
    log = dict(zip(env.metrics, bufs['metrics'].nanmean((1, 2))))
    sps = n_agents * n_steps * pbar.speed / 1e6
    pbar.desc = f'Return: {log["return"]:.1f} | {sps:.1f}M steps/s'
    pbar.log(**log)
    pbar.plots = ['return', 'score']
frl.flash.buffers_to_net(bufs, net)
env.reset(bufs['env_rand'][0])

net.eval()
torch.set_grad_enabled(False)
frl_returns = frl.play(env, net, episodes=1, env_idx=None)[:, 0].cpu()

n_episodes = 64
gym.register_envs(ale_py)
# Always holding FIRE serves on the exact raw frame fire_reset does (verified return-for-return)
LUMA = torch.tensor([.299, .587, .114], device=env.device)
OURS_TO_ALE = torch.tensor([1, 1, 11, 12])  # FIRE, FIRE, RIGHTFIRE, LEFTFIRE
ale_env = gym.vector.AsyncVectorEnv([lambda: gym.make('ALE/Breakout-v5', full_action_space=True, **ale_kwargs)
                                     for _ in range(n_episodes)], copy=False, context='fork')
frame, _ = ale_env.reset()
gym_returns = torch.zeros(n_episodes)
active = torch.ones(n_episodes, dtype=bool)
pbar = tqdm(total=n_episodes, desc='ALE episodes', unit='ep')
while active.any():
    gray = torch.from_numpy(frame).to(env.device).float() @ LUMA
    pixels = torch.nn.functional.avg_pool2d(gray[:, None], env.pixel_scale) / 127.5 - 1
    logit = net(embed(pixels))
    act = OURS_TO_ALE[logit[:, :-1].argmax(-1).cpu()].numpy()
    frame, reward, terminated, truncated, _ = ale_env.step(act)
    done = torch.from_numpy(terminated | truncated)
    gym_returns += torch.from_numpy(reward) * active
    pbar.update(int((active & done).sum()))
    active &= ~done

p = perm_test(frl_returns, gym_returns)
print(f'frl {frl_returns.mean():.1f} ± {frl_returns.std():.1f} | '
      f'gym {gym_returns.mean():.1f} ± {gym_returns.std():.1f} | '
      f'permutation test p = {p:.2f}')
frl.play(env, net, episodes=1, fps=50)
