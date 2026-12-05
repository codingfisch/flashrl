import math
import pytest
import torch
import numpy as np
import gymnasium as gym
import flashrl as frl
N_STEPS = 50
INIT_OBS = [0.02, 0.01, 0.02, 0.005]
DEFAULT = dict(gravity=9.8, masscart=1.0, masspole=0.1, length=0.5, force_mag=10.0, tau=0.02,
               x_threshold=2.4, theta_threshold=12 * math.pi / 180)
PARAM_GRID = {  # each param at 2 other values, the others at DEFAULT's: is it wired up
    'gravity': [8.0, 12.0],
    'masscart': [0.5, 2.0],
    'masspole': [0.05, 0.2],
    'length': [0.25, 1.0],
    'force_mag': [5.0, 20.0],
    'tau': [0.01, 0.04],
    'x_threshold': [1.5, 4.0],
    'theta_threshold': [0.1, 0.4],
}
CASES = {'defaults': DEFAULT}
for param, values in PARAM_GRID.items():
    for value in values:
        CASES[f'{param}={value:g}'] = DEFAULT | {param: value}


# continuous: actions 0/1 as forces -1/+1, which act * force_mag makes the discrete ones
@pytest.mark.parametrize('continuous', [False, True])
@pytest.mark.parametrize('case', CASES)
def test_cartpole(case, continuous):
    cfg = CASES[case]
    ref = gym.make('CartPole-v1')  # with cfg's params, at INIT_OBS
    ref.reset(seed=0)
    raw = ref.unwrapped
    for key in ['gravity', 'masscart', 'masspole', 'length', 'force_mag', 'tau', 'x_threshold']:
        setattr(raw, key, cfg[key])
    raw.theta_threshold_radians = cfg['theta_threshold']
    raw.total_mass = raw.masscart + raw.masspole  # derived in __init__
    raw.polemass_length = raw.masspole * raw.length
    raw.state = np.array(INIT_OBS, dtype=np.float32).astype(np.float64)  # ours starts in f32
    env = frl.env.Cartpole(n_agents=1, continuous=continuous, device='cpu', **cfg)
    env.reset(torch.zeros(env.n_envs, env.n_rands))
    obs = env.ram[0, :16].view(torch.float32)  # EnvObsRam: x, x_dot, theta, theta_dot
    obs[:] = torch.tensor(INIT_OBS)
    act, rand = torch.zeros(1, env.n_act), torch.zeros(1, env.n_rands)
    reward, done = torch.empty(1), torch.empty(1, dtype=torch.int8)
    metrics = torch.empty(env.n_env_metrics, 1)
    for t in range(N_STEPS):
        action = t % 2
        ref_obs, _, terminated, truncated, _ = ref.step(action)
        ref_done = terminated or truncated
        act[0, 0] = 2 * action - 1 if continuous else action
        env.step(act, rand, reward, done, metrics)
        msg = f'step {t}: done={done[0]} reward={reward[0]} expected done={ref_done}'
        assert done[0] == ref_done and reward[0] == -ref_done, msg  # gym's reward: +1 per step
        if ref_done:
            break
        err = (obs - torch.from_numpy(ref_obs)).abs().max().item()
        assert err <= 1e-4, f'step {t}: obs={obs.tolist()} expected={ref_obs.tolist()} err={err:.2e}'
    ref.close()
