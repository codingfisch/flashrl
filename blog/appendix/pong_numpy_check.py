# pong_numpy.py's env vs flashrl's AtariPong (atari_pong.h): same actions and rands, RAM and embedded obs each step
# python pong_numpy_check.py [n_agents] [n_steps]
import sys
import torch
import numpy as np
import flashrl as frl
from pong_numpy import Pong, get_obs, STATE, PATCH, EMBED_DIM, SCALE
n_agents, n_steps = (int(a) for a in (sys.argv[1:] or [256, 3000]))
torch.manual_seed(0)
ref = frl.env.AtariPong(n_agents, pixel_scale=SCALE, device='cpu')
embed = frl.PatchEmbed(ref, patch_size=PATCH, embed_dim=EMBED_DIM)
env = Pong(n_agents)
ref.reset(torch.rand(n_agents, 1))
reward, done, metrics = torch.zeros(n_agents), torch.zeros(n_agents, dtype=torch.int8), torch.zeros(1, n_agents)
n_games, max_obs_err = 0, 0.
for t in range(n_steps):
    ram = ref.ram[:, :4 * len(STATE)].view(torch.int32).numpy()
    for i, k in enumerate(STATE):
        want = ram[:, i].view(np.float32) if i < 5 else ram[:, i]
        bad = np.flatnonzero(env.s[k] != want)
        assert not len(bad), f'step {t} {k}: agent {bad[0]} numpy {env.s[k][bad[0]]} vs flashrl {want[bad[0]]}'
    max_obs_err = max(max_obs_err, np.abs(get_obs(env) - ref.get_obs(ref.ram, embed=embed).numpy()).max())
    act = torch.multinomial(torch.tensor([.2, .4, .4]), n_agents, replacement=True)  # biased: some rallies
    rand = torch.rand(n_agents)
    ref.step(act.float()[:, None], rand[:, None], reward, done, metrics)
    r, d, points = env.step(act.numpy(), rand.numpy())
    assert (r == reward.numpy()).all() and (d == done.numpy().astype(bool)).all(), f'step {t}: reward or done'
    assert np.array_equal(points, metrics[0].numpy(), equal_nan=True), f'step {t}: points'
    n_games += d.sum()
print(f'{n_agents} agents x {n_steps} steps, {n_games} games: RAM identical, max obs error {max_obs_err:.2e}')
