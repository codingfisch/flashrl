import torch
LOSS_METRICS = ['policy_loss', 'entropy', 'value_loss']
CORE_METRICS = ['reward', 'done', 'return', *LOSS_METRICS]


def get_buffers(env, net, n_steps=128, greedy=False):
    obs_shape = env.obs_shape if getattr(net, 'embed', None) is None else (net.embed.n_obs,)
    with torch.device(env.device):
        return {'env_ram':  env.ram.new_zeros(n_steps, env.n_envs, env.n_ram_obs_bytes),
                'obs':      torch.zeros(n_steps, env.n_agents, *obs_shape),
                'act':      torch.zeros(n_steps, env.n_agents, env.n_act),
                'reward':   torch.zeros(n_steps, env.n_agents),
                'done':     torch.zeros(n_steps, env.n_agents, dtype=torch.int8),
                'value':    torch.zeros(n_steps, env.n_agents),
                'adv':      torch.zeros(n_steps, env.n_agents),
                'act_rand': torch.ones(n_steps, env.n_agents, env.n_act) if greedy else
                            torch.rand(n_steps, env.n_agents, env.n_act).clip_(1e-7, 1-1e-7),
                'env_rand': torch.rand(n_steps, env.n_envs, env.n_rands),
                'metrics':  torch.zeros(len(env.metrics), n_steps, env.n_agents),
                'rnn_h':    torch.zeros(2, env.n_agents, net.n_layers, net.n_hidden * net.is_rnn),
                'rand_roll': 0}


def rollout(env, net, bufs, gamma=.99, lambda_=.95):
    shifts = (bufs['rand_roll'], -bufs['rand_roll'])
    act_rand = bufs['act_rand'].roll(shifts, dims=(0, 1))
    env_rand = bufs['env_rand'].roll(shifts, dims=(0, 1))
    if net.is_rnn: bufs['rnn_h'][0] = bufs['rnn_h'][-1]
    rnn_h, embed = bufs['rnn_h'][-1], getattr(net, 'embed', None)
    for i in range(bufs['value'].shape[0]):
        obs = env.get_obs(env.ram, out=bufs['obs'][i], embed=embed)
        with torch.no_grad():
            if net.is_rnn: output, rnn_h = net(obs, rnn_h)
            else:          output = net(obs)
        cont_rand, disc_rand = act_rand[i].split([env.n_cont_acts, env.n_disc_acts], -1)
        cont_act, disc_act = bufs['act'][i].split([env.n_cont_acts, env.n_disc_acts], -1)
        if env.n_cont_acts:
            mean = output[:, :env.n_cont_acts]
            std = output[:, env.n_cont_acts:2*env.n_cont_acts].clip(-20, 2).exp()
            randn = ((2 * cont_rand - 1).erfinv() * 2**.5).where(cont_rand < 1, 0)
            cont_act[:] = mean + std * randn
        if env.n_disc_acts:
            logits = output[:, 2*env.n_cont_acts:-1]
            for h, logits_h in enumerate(logits.split(env.disc_acts, -1)):
                act = (logits_h.softmax(-1).T.cumsum(0)[:-1] < disc_rand[:, h]).sum(0)
                disc_act[:, h] = act.where(disc_rand[:, h] < 1, logits_h.argmax(-1))
        bufs['value'][i] = output[:, -1]
        bufs['env_ram'][i].copy_(env.ram[:, :env.n_ram_obs_bytes])
        metrics_i = bufs['metrics'][len(CORE_METRICS):, i]
        env.step(bufs['act'][i], env_rand[i], bufs['reward'][i], bufs['done'][i], metrics_i)
        if net.is_rnn: rnn_h = rnn_h * (1 - bufs['done'][i].view(-1, 1, 1))
    if net.is_rnn: bufs['rnn_h'][-1] = rnn_h
    bufs['rand_roll'] += 1
    bufs['metrics'][CORE_METRICS.index('reward')] = bufs['reward']
    bufs['metrics'][CORE_METRICS.index('done')] = bufs['done']
    env.calc_return(bufs)
    gae(bufs, gamma, lambda_)
    return bufs


def gae(bufs, gamma=.99, lambda_=.95):
    coef = (gamma * lambda_) * (1. - bufs['done'])
    bufs['adv'][:] = bufs['reward'] - bufs['value']
    bufs['adv'][:-1].addcmul_(coef[:-1], bufs['value'][1:], value=1 / lambda_)
    for t in range(len(coef) - 2, -1, -1):
        bufs['adv'][t].addcmul_(coef[t], bufs['adv'][t + 1])


def backward(env, net, bufs, entropy_coef=.01, value_coef=.5, obs_norm=True, value_norm=True):
    if net.is_rnn: output, _ = net.forward_steps(bufs['obs'], bufs['rnn_h'][0], bufs['done'])
    else:          output = net(bufs['obs'].flatten(end_dim=1)).view(*bufs['done'].shape, -1)
    logp, entropy = 0, 0
    if env.n_cont_acts:
        mean = output[..., :env.n_cont_acts]
        var = (2 * output[..., env.n_cont_acts:2*env.n_cont_acts].clip(-20, 2)).exp()
        logscale = .5 * (2 * torch.pi * var).log()
        entropy = (.5 + logscale).sum(-1)
        act = bufs['act'][..., :env.n_cont_acts]
        logp = -(.5 * (act - mean).pow(2) / var + logscale).sum(-1)
    if env.n_disc_acts:
        logits = output[..., 2*env.n_cont_acts:-1]
        for h, logits_h in enumerate(logits.split(env.disc_acts, -1)):
            logp_disc = logits_h.log_softmax(-1)
            entropy = entropy - (logp_disc * logp_disc.exp()).sum(-1)
            act_disc = bufs['act'][..., env.n_cont_acts + h, None].long()
            logp = logp + logp_disc.gather(-1, act_disc)[..., 0]
    policy_loss = -logp * (bufs['adv'] - bufs['adv'].mean()) / (bufs['adv'].std() + 1e-8)
    value_loss = .5 * (bufs['value'] + bufs['adv'] - output[..., -1]).pow(2)
    bufs['metrics'][CORE_METRICS.index('policy_loss')] = policy_loss
    bufs['metrics'][CORE_METRICS.index('entropy')] = entropy
    bufs['metrics'][CORE_METRICS.index('value_loss')] = value_loss
    loss = (policy_loss - entropy_coef * entropy + value_coef * value_loss).mean()
    loss.backward()
    if net.use_norm and obs_norm: net.norm.update(bufs['obs'])
    if value_norm: net.decoder.update(bufs['value'] + bufs['adv'])
