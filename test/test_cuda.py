# flash vs the torch reference; each test runs only the configs that reach its code (cases(), with
# the Fuzz samples by default):
# - test_stages: one rollout, then each stage teacher-forced on flash's outputs of the previous
#   one: env replay -> rollout values and acts -> gae -> backward losses, grads and norm update
# - test_optim_step: three steps on the reference's grads, so bias corrections and momenta advance
#   (anvil2: steps 512-514 cross its twin rails' engage step). optim.cuh is one build for every
#   backend, so only the param shapes matter
# - test_train_reference: one train epoch vs the reference on that epoch's own rollout
# - test_greedy_eval: greedy eval bufs on the training bufs' weights, after a train epoch moved them
# - test_runs_train: run r of an n_runs batch == run r alone, each run with its own weights, norm
#   stats, hparams and rands
# - test_learn: default hparams lift every backend's score far above random's, median seed over the
#   last half since cartpole's default lr oscillates
import copy
import torch
import pytest
import flashrl as frl
from common import (BACKENDS, GEMM, CONFIGS as COMMON_CONFIGS, make_env,
                    make_net, build_config, setup_runs, train, assert_equal, rel_err, muon_ref)
from fuzz.fuzz import FUZZ, FUZZ_PINNED, FUZZ_SLOW, fuzz_config
# common.CONFIGS' that reach flash's code
HAND = ['cartpole', 'continuous', 'selfplay_pong', 'selfplay_pong_pixels', 'multi_head', 'no_norm',
        'layers3', 'hidden200', 'rand_roll', 'long', 'cookie_pixels_s64', 'patches', 'patches_multi',
        'patches_ram', 'sparse', 'sparse_ram', 'sparse_h128', 'sparse_h128_ram', 'sparse_breakout', 'sparse_breakout_ram',
        'atari_pong_gray', 'atari_pong_rgb', 'cartpole_frames', 'sparse_frames', 'sparse_frames_ram', 'sparse_frames_breakout', 'atari_pong_frames']
CONFIGS = COMMON_CONFIGS | {name: fuzz_config(s) for name, s in FUZZ.items()}
NO_BASELINE = {name for name, s in FUZZ.items() if s not in FUZZ_PINNED}
NO_TREND = {'train'}  # its 3-epoch trajectories diverge chaotically, seed noise > the trend ratio
METRICS = {}  # 'stage/backend/config/name' -> mismatch
FLOORS = {}
# test_runs_train: each run's hparams
HPARAMS = [dict(gamma=.99, lambda_=.95, entropy_coef=.01, value_coef=.5, lr=.01, b1=.9, b2=.999, eps=1e-5),
           dict(gamma=.9, lambda_=.8, entropy_coef=.05, value_coef=1., lr=.003, b1=.8, b2=.99, eps=1e-4),
           dict(gamma=.95, lambda_=.5, entropy_coef=0., value_coef=.25, lr=.02, b1=.95, b2=.9, eps=1e-6)]
STEP_MAJOR = ['env_ram', 'act', 'reward', 'done', 'value', 'adv', 'rnn_h']  # [step, agent, ...]
# the last epoch's rollout and backward, and the train state
RUN_KEYS = [*STEP_MAJOR, 'patches_store', 'running_return', 'adv_mean', 'adv_std', 'net_dw',
            'net_db', 'norm_count', 'net_w', 'net_b', 'net_w_res', 'net_b_res', 'norm_mean', 'norm_var',
            'adam_m_w', 'adam_v_w', 'adam_m_b', 'adam_v_b', 'adam_betas']
LEARN_RUNS, LEARN_EPOCHS = 4, 100  # seeds as runs in one batch
# name: (base config, metric, threshold); the learn_ prefix keeps its n_runs prebuilds apart
# RTX 5090: random ~21 / .35, each backend's last-half median >= 114 / .99 (upright: episode length)
LEARN = {'learn_cartpole': ('cartpole', 'upright', 80),
         'learn_continuous': ('continuous', 'upright', 80),
         'learn_cookie': ('cookie', 'good_act', .9)}


def cases(configs=HAND + list(FUZZ), backends=BACKENDS, optims=None, optim_configs=None):  # decorator
    params = []
    for config in configs:
        marks = [pytest.mark.fuzz] if config in FUZZ else []
        if FUZZ.get(config) in FUZZ_SLOW:
            marks.append(pytest.mark.slow)
        for backend in CONFIGS[config].backends:
            if backend not in backends:
                continue
            if optims is None:
                params.append(pytest.param(config, backend, marks=marks))
                continue
            all_optims = backend in GEMM and (optim_configs is None or config in optim_configs)
            for optim in optims:  # the other optims' steps are one optim.cuh build for all
                if optim == 'adam' or all_optims:
                    params.append(pytest.param(config, backend, optim, marks=marks))
    return pytest.mark.parametrize('config, backend' if optims is None else 'config, backend, optim', params)


def build(config, backend):
    if config in LEARN:
        build_config(CONFIGS[LEARN[config][0]], backend, LEARN_RUNS)
    else:
        build_config(CONFIGS[config], backend)


@cases()
def test_stages(config, backend):
    env, net, ref_net, bufs = flash_rollout(config, backend)
    obs = check_env(config, backend, env, net, bufs)
    check_rollout(config, backend, env, ref_net, bufs, obs)  # before backward moves ref_net's norm
    ref_bufs = dict(bufs, adv=bufs['adv'].clone())  # flash's adv stays the backward's input
    frl.gae(ref_bufs)  # from flash's reward, value and done
    torch.testing.assert_close(bufs['adv'], ref_bufs['adv'], atol=1e-4, rtol=1e-4)
    check_backward(config, backend, env, net, ref_net, bufs, obs)


def check_env(config, backend, env, net, bufs):
    rams, obs, reward, done, metrics = replay(env, bufs, net.embed)
    if bufs['patches_store'].numel():  # no ram snapshots: check flash's fp16 patch embedding
        err = rel_err(bufs['patches_store'].view(obs.shape), obs)
        METRICS[f'rollout/{backend}/{config}/obs'] = err
        assert err <= 1e-3
    else:
        assert_equal(bufs['env_ram'], rams, 'ram')
    assert_equal(bufs['reward'], reward, 'reward')
    assert_equal(bufs['done'], done, 'done')
    # the backends fill the reward/done metric columns themselves
    assert_equal(bufs['metrics'][frl.CORE_METRICS.index('reward')], reward, 'reward metric')
    assert_equal(bufs['metrics'][frl.CORE_METRICS.index('done')], done.float(), 'done metric')
    torch.testing.assert_close(bufs['metrics'][len(frl.CORE_METRICS):], metrics, rtol=0, atol=0,
                               equal_nan=True, msg='env metrics differ')
    running = bufs['running0'].clone()  # env.calc_return's: the episode's return at done, else nan
    for i in range(len(reward)):
        running += reward[i]
        episodic = torch.where(done[i] != 0, running, torch.nan)
        running = torch.where(done[i] != 0, 0., running)
        torch.testing.assert_close(bufs['metrics'][frl.CORE_METRICS.index('return'), i], episodic,
                                   rtol=0, atol=0, equal_nan=True, msg=f'return metric differs at step {i}')
    return obs


def check_rollout(config, backend, env, ref_net, bufs, obs):
    key = f'rollout/{backend}/{config}'
    n_cont = env.n_cont_acts
    output = ref_output(ref_net, obs, bufs)
    err = rel_err(bufs['value'], output[..., -1])
    METRICS[f'{key}/value'] = err
    assert err <= 5e-3 * depth_scale(config)
    act_rand = step_rands(bufs, 'act_rand')
    if n_cont:
        mean = output[..., :n_cont]
        std = output[..., n_cont:2 * n_cont].clip(-20, 2).exp()
        act = mean + std * (2 * act_rand[..., :n_cont] - 1).erfinv() * 2 ** .5
        err = rel_err(bufs['act'][..., :n_cont], act)
        METRICS[f'{key}/act_cont'] = err
        assert err <= 5e-3
    for h, logits_h in enumerate(output[..., 2 * n_cont:-1].split(env.disc_acts, dim=-1)):
        cdf = logits_h.softmax(-1).cumsum(-1)[..., :-1]
        rand = act_rand[..., n_cont + h, None]
        act = bufs['act'][..., n_cont + h]
        flips = (cdf < rand).sum(-1) != act
        near_step = (cdf - rand).abs().min(-1).values < 1e-3  # fp16 logits flip a sample only here
        assert torch.all(~flips | near_step)
        err = flips.float().mean().item()
        one_flip = 1 / flips.numel()
        METRICS[f'{key}/flips{h}'] = err
        FLOORS[f'{key}/flips{h}'] = one_flip
        assert err <= max(1e-3 * cdf.shape[-1], one_flip)  # per cdf step, at least one flip


def check_backward(config, backend, env, net, ref_net, bufs, obs):
    ref_bufs = dict(bufs, obs=obs, metrics=bufs['metrics'].clone())
    frl.backward(env, ref_net, ref_bufs)
    frl.flash.backward(env, net, bufs)
    key = f'backward/{backend}/{config}'
    errs = []
    for k in ['policy_loss', 'entropy', 'value_loss']:
        col = frl.CORE_METRICS.index(k)
        err = rel_err(bufs['metrics'][col], ref_bufs['metrics'][col])  # per sample
        assert err <= 1e-2, k
        errs.append(err)
    METRICS[f'{key}/losses'] = max(errs)
    errs = []
    params = list(net.parameters())  # run 0's net_dw/net_db, split per param
    dw = bufs['net_dw'].view(bufs['n_runs'], -1)[0].float()
    db = bufs['net_db'].view(bufs['n_runs'], -1)[0].float()
    ws = iter(dw.split([p.numel() for p in params if p.ndim > 1]))
    bs = iter(db.split([p.numel() for p in params if p.ndim == 1]))
    for (name, p_ref), p in zip(ref_net.named_parameters(), params):
        grad = next(ws) if p.ndim > 1 else next(bs)
        err = rel_err(grad.view_as(p), p_ref.grad)
        assert err <= 2e-2 * depth_scale(config), name
        errs.append(err)
    METRICS[f'{key}/grads'] = max(errs)
    if not net.use_norm:
        return
    out_net = flash_net(bufs, net)  # sparse: f32 sumsq/n - mean^2 cancels on constant patch feats
    check_norm(out_net, ref_net, f'norm/{backend}/{config}',
               var_tol=1e-3 if config.startswith('sparse') else 1e-5)
    assert out_net.norm.num_batches_tracked == ref_net.norm.num_batches_tracked


@cases(['cartpole', 'no_norm', 'layers3', 'hidden200', *FUZZ], backends=GEMM, optims=['adam', 'muon', 'anvil2'])
def test_optim_step(config, backend, optim):
    env, net, ref_net, bufs = flash_rollout(config, backend, optim)
    ref_bufs = dict(bufs, obs=flash_obs(env, bufs, net.embed), metrics=bufs['metrics'].clone())
    frl.backward(env, ref_net, ref_bufs, value_norm=False)  # no PopArt rescale
    # real grads are near low rank, too fine for torch.optim.Muon's bf16: muon's reference is fp32
    lr, weight_decay = .01, .1
    mats = [p for p in ref_net.parameters() if p.ndim > 1]
    vecs = [p for p in ref_net.parameters() if p.ndim == 1]
    moms = [torch.zeros_like(p) for p in mats]
    if optim == 'anvil2':
        ref_opt = frl.Anvil2Adam(ref_net, lr=lr, weight_decay=weight_decay)
        ref_opt.t = 512
        bufs['anvil2_t'] = 512
    else:
        adam_params = [p for p in ref_net.parameters() if p.ndim == 1 or optim == 'adam']
        ref_opt = torch.optim.Adam(adam_params, lr=lr, eps=1e-5)
    init_net = copy.deepcopy(ref_net)
    for _ in range(3):
        for key, ps in [('net_dw', mats), ('net_db', vecs)]:
            bufs[key].view(bufs['n_runs'], -1)[:] = torch.cat([p.grad.flatten() for p in ps])
        frl.flash.adam_step(net, bufs, lr=lr, only_1d=optim != 'adam')
        if optim == 'muon':
            frl.flash.muon_step(net, bufs, lr=lr)
            for p, m in zip(mats, moms):
                p.data, m[:] = muon_ref(p.data, m, p.grad, lr, .9, 0.)
        if optim == 'anvil2':
            frl.flash.anvil2_step(net, bufs, lr=lr, weight_decay=weight_decay)
        ref_opt.step()
    errs = update_errs(flash_net(bufs, net), ref_net, init_net, 1e-3)
    # muon's and anvil2's matrices, else adam's params: 1-D ones all went through the same adam_step
    METRICS[f'{optim}/{backend}/{config}/max'] = max(err for p, err in errs if optim == 'adam' or p.ndim > 1)


@cases(['cartpole', 'patches'])
def test_train_reference(config, backend):
    env, net, ref_net, bufs = flash_rollout(config, backend)
    bufs['ram0'] = env.ram.clone()
    train(env, net, bufs, epochs=1, lr=.01)  # its rollout stays in bufs
    init_net = copy.deepcopy(ref_net)
    frl.backward(env, ref_net, dict(bufs, obs=flash_obs(env, bufs, net.embed)))
    torch.optim.Adam(ref_net.parameters(), lr=.01, eps=1e-5).step()
    out_net = flash_net(bufs, net)
    errs = update_errs(out_net, ref_net, init_net, 2e-2)  # adam step 1 ~ sign(grad) passes fp16 noise
    METRICS[f'train/{backend}/{config}/params'] = max(err for _, err in errs)
    check_norm(out_net, ref_net, f'train/{backend}/{config}')


@cases(['cartpole', 'continuous', 'selfplay_pong', 'multi_head', 'patches'])
def test_greedy_eval(config, backend):
    env, net, _, bufs = flash_rollout(config, backend)
    train(env, net, bufs, epochs=1, lr=.01)
    cfg = CONFIGS[config]
    eval_env = make_env(cfg, n_agents=256)
    eval_bufs = frl.get_buffers(eval_env, net, cfg.n_steps, greedy=True)
    frl.flash.setup_flash(eval_env, net, eval_bufs, share_weights=bufs,
                          use_tiny=backend.endswith('tiny'))
    eval_env.reset(eval_bufs['env_rand'][0])
    eval_bufs['ram0'] = eval_env.ram.clone()
    frl.flash.rollout(eval_env, net, eval_bufs)
    obs = replay(eval_env, eval_bufs, net.embed)[1]
    output = ref_output(flash_net(bufs, net).half().float(), obs, eval_bufs)
    n_cont = eval_env.n_cont_acts
    assert rel_err(eval_bufs['value'], output[..., -1]) <= 5e-3 * depth_scale(config)
    if n_cont:
        assert rel_err(eval_bufs['act'][..., :n_cont], output[..., :n_cont]) <= 5e-3
    for h, logits_h in enumerate(output[..., 2 * n_cont:-1].split(eval_env.disc_acts, dim=-1)):
        top2 = logits_h.topk(2, -1).values
        flips = logits_h.argmax(-1) != eval_bufs['act'][..., n_cont + h]
        assert torch.all(~flips | (top2[..., 0] - top2[..., 1] < 1e-2))  # only near-ties may flip


# muon's run offsets depend on param shapes only: cartpole's, patches' and the fuzz samples'
@cases(optims=['adam', 'muon'], optim_configs=['cartpole', 'patches', *FUZZ])
def test_runs_train(config, backend, optim):
    n_runs = CONFIGS[config].n_runs
    env, net, batch, hparams = flash_runs(config, backend, range(n_runs), optim)
    train(env, net, batch, epochs=2, **hparams)
    keys = RUN_KEYS + ['muon_m_w'] if optim == 'muon' else RUN_KEYS
    for r in range(n_runs):
        env, net, alone, hparams = flash_runs(config, backend, [r], optim)
        train(env, net, alone, epochs=2, **hparams)
        for k in keys:
            run_r = batch[k].chunk(n_runs, dim=int(k in STEP_MAJOR))[r]
            assert_equal(run_r, alone[k], f'run {r}: {k}')
        alone_state = flash_net(alone, net).state_dict()
        for k, v in flash_net(batch, net, run_id=r).state_dict().items():
            assert_equal(v, alone_state[k], f'run {r}: {k}')


def flash_runs(config, backend, run_ids, optim='adam'):  # run_ids: the runs in one batch, [r] alone
    cfg = CONFIGS[config]
    env = make_env(cfg, len(run_ids) * cfg.n_agents_per_run)
    nets = []
    for r in run_ids:
        torch.manual_seed(r)
        net = make_net(cfg, backend, env).to(env.device)
        if net.use_norm:  # the forward reads run r's norm stats too
            net.norm.running_mean.normal_()
            net.norm.running_var.uniform_(.5, 2)
        nets.append(net)
    bufs = setup_runs(env, nets, cfg, backend, optim)
    gen = torch.Generator(env.device).manual_seed(0)  # every run's rands, whichever batch it is in
    rand_sizes = [('act_rand', cfg.n_agents_per_run),
                  ('env_rand', cfg.n_agents_per_run // env.n_agents_per_env)]
    for key, n in rand_sizes:
        n_steps, _, n_rand = bufs[key].shape
        rand = torch.rand(n_steps, len(HPARAMS) * n, n_rand, generator=gen, device=env.device)
        rand.clip_(1e-7, 1 - 1e-7)
        bufs[key] = torch.cat([rand[:, r * n:(r + 1) * n] for r in run_ids], dim=1)
    env.reset(bufs['env_rand'][0])
    hparams = {k: [HPARAMS[r][k] for r in run_ids] for k in HPARAMS[0]}
    for _ in range(cfg.warmup + 1):
        frl.flash.rollout(env, nets[0], bufs, gamma=hparams['gamma'], lambda_=hparams['lambda_'])
    return env, nets[0], bufs, hparams


@pytest.mark.parametrize('config, backend', [(c, b) for c in LEARN for b in BACKENDS])
def test_learn(config, backend):
    base, metric, threshold = LEARN[config]
    cfg = CONFIGS[base]
    env = make_env(cfg, LEARN_RUNS * cfg.n_agents)
    nets = []
    for r in range(LEARN_RUNS):
        torch.manual_seed(r)
        nets.append(make_net(cfg, backend, env).to(env.device))
    bufs = setup_runs(env, nets, cfg, backend, 'muon')
    env.reset(bufs['env_rand'][0])
    scores = train(env, nets[0], bufs, epochs=LEARN_EPOCHS)[metric]
    score = scores[LEARN_EPOCHS // 2:].nanmedian(1).values.nanmean().item()  # nan: no episode ended
    assert score >= threshold, f'{metric} {score:.3f} < {threshold}'


def flash_rollout(config, backend, optim='adam'):
    cfg = CONFIGS[config]
    env = make_env(cfg)
    torch.manual_seed(0)
    net = make_net(cfg, backend, env).to(env.device).half().float()  # flash runs f16 weights
    bufs = frl.get_buffers(env, net, cfg.n_steps)
    frl.flash.setup_flash(env, net, bufs, optim=optim, use_tiny=backend.endswith('tiny'))
    env.reset(bufs['env_rand'][0])
    for _ in range(cfg.warmup):
        frl.flash.rollout(env, net, bufs)
    ref_net = copy.deepcopy(net)
    bufs['ram0'] = env.ram.clone()
    bufs['running0'] = bufs['running_return'].clone()
    bufs['metrics'].fill_(float('nan'))  # an unwritten metric column stands out
    frl.flash.rollout(env, net, bufs)  # step i, run agent a: rands [i - rand_roll, a + rand_roll]
    return env, net, ref_net, bufs


def flash_obs(env, bufs, embed):
    if bufs['patches_store'].numel():  # fp16 obs instead of ram snapshots: replay the env
        return replay(env, bufs, embed)[1]
    return torch.stack([env.get_obs(ram, embed=embed) for ram in bufs['env_ram']])


def replay(env, bufs, embed):
    env.ram.copy_(bufs['ram0'])
    env_rand = step_rands(bufs, 'env_rand')
    reward = torch.empty_like(bufs['reward'])
    done = torch.empty_like(bufs['done'])
    metrics = torch.empty_like(bufs['metrics'][len(frl.CORE_METRICS):])
    rams, obs = [], []
    for i in range(len(reward)):
        rams.append(env.ram[:, :env.n_ram_obs_bytes].clone())
        obs.append(env.get_obs(env.ram, embed=embed))
        env.step(bufs['act'][i], env_rand[i], reward[i], done[i], metrics[:, i])
    return torch.stack(rams), torch.stack(obs), reward, done, metrics


def step_rands(bufs, key):  # the rands each step of flash's last rollout used
    roll = bufs['rand_roll'] - 1
    rands = bufs[key]
    per_run = rands.view(rands.shape[0], bufs['n_runs'], -1, *rands.shape[2:])
    return per_run.roll((roll, -roll), dims=(0, 2)).view_as(rands)


def ref_output(net, obs, bufs):
    with torch.no_grad():
        if net.is_rnn:
            return net.forward_steps(obs, bufs['rnn_h'][0], bufs['done'])[0]
        return net(obs.flatten(end_dim=1)).view(*bufs['done'].shape, -1)


def update_errs(out_net, ref_net, init_net, tol):
    errs = []
    for name, p_ref in ref_net.named_parameters():
        p_flash, p_init = out_net.get_parameter(name), init_net.get_parameter(name)
        err = rel_err(p_flash - p_init, p_ref - p_init)  # relative to the update
        assert err <= tol, name
        errs.append((p_ref, err))
    return errs


def check_norm(out_net, ref_net, key, var_tol=1e-5):
    for name, tol in [('running_mean', 1e-5), ('running_var', var_tol)]:
        err = rel_err(getattr(out_net.norm, name), getattr(ref_net.norm, name))
        METRICS[f'{key}/{name}'] = err
        assert err <= tol, name


def flash_net(bufs, net, run_id=0):
    out = copy.deepcopy(net)
    frl.flash.buffers_to_net(bufs, out, run_id=run_id)
    return out


def depth_scale(config):  # fp16 error grows with depth: +25% per layer past 3 (hand configs: <= 3)
    return 1 + .25 * max(0, CONFIGS[config].n_layers - 3)
