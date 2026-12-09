# Appendix "Transfer to Real Atari Pong": pong.py's net (seeds 1-3, no progress bar) in AtariPong (4096 games)
# vs. the real ALE (32 games, the post's "WIN REAL ATARI PONG" lines with 32 instead of 8 games)
import torch
import statistics
import ale_py
import flashrl as frl
import gymnasium as gym
gym.register_envs(ale_py)

frl_points, ale_points = [], []
for seed in (1, 2, 3):
    torch.manual_seed(seed)
    env = frl.env.AtariPong(n_agents:=4096, pixel_scale=4)
    embed = frl.PatchEmbed(env, patch_size=8, embed_dim=8)
    net = frl.MLP.from_env(env, embed=embed, n_hidden=128, n_layers=2)
    bufs = frl.get_buffers(env, net, n_steps:=128)
    frl.flash.setup_flash(env, net, bufs, optim='anvil2')
    env.reset(bufs['env_rand'][0])
    for i in range(n_epochs:=150):
        lr, entropy_coef = frl.schedule(i / n_epochs, lr=.005)
        frl.flash.rollout(env, net, bufs, lambda_=.98)
        frl.flash.backward(env, net, bufs, entropy_coef)
        frl.flash.opt_step(net, bufs, lr=lr)
    frl.flash.buffers_to_net(bufs, net)
    env.reset(bufs['env_rand'][0])
    net.eval()
    frl_returns = frl.play(env, net, episodes=1, env_idx=None)[:, 0]

    ale = gym.make_vec('ALE/Pong-v5', num_envs=(n_games:=32), vectorization_mode='async')
    luma = torch.tensor([.299, .587, .114], device=env.device)  # ALE's RGB -> AtariPong's gray
    to_ale = torch.tensor([0, 2, 3])  # NOOP, UP, DOWN
    returns, playing = torch.zeros(n_games), torch.ones(n_games, dtype=torch.bool)
    frame, _ = ale.reset()
    with torch.no_grad():
        while playing.any():
            gray = torch.tensor(frame, device=env.device).float() @ luma
            pixels = torch.nn.functional.avg_pool2d(gray[:, None], env.pixel_scale) / 127.5 - 1
            act = net(embed(pixels))[:, :-1].argmax(1)
            frame, reward, terminated, truncated, _ = ale.step(to_ale[act.cpu()].numpy())
            returns += torch.tensor(reward) * playing
            playing &= ~torch.tensor(terminated | truncated)
    ale.close()
    frl_points.append(frl_returns.float().mean().item())
    ale_points.append(returns.mean().item())
median = statistics.median
print(f'Pong transfer on {torch.cuda.get_device_name()} (cuda), final net of pong.py, median of 3 seeds:\n'
      f'  AtariPong points    {median(frl_points):6.1f}    (worst {min(frl_points):.1f})\n'
      f'  real ALE points     {median(ale_points):6.1f}    (worst {min(ale_points):.1f})')
print('AtariPong points per seed:', ' '.join(f'{p:.1f}' for p in frl_points))
print('real ALE points per seed: ', ' '.join(f'{p:.1f}' for p in ale_points))
