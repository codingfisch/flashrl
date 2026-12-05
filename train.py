import sys
import ast
import torch
import argparse
import flashrl as frl
from tplt import tqdm
from pathlib import Path
from time import perf_counter
from flashrl.play import FRAME_W, step_beside, play_beside, beside_lines
HPARAMS = {'n_epochs': 200, 'n_steps': 128, 'lr': .005, 'gamma': .99, 'lambda_': .95,
           'optim': 'anvil2', 'cooldown': .9, 'sched_end': 1., 'entropy_coef': .01,
           'value_coef': .5, 'b1': .9, 'b2': .999, 'eps': 1e-5}
CPU_RULE = {'n_agents': 1 / 16, 'n_steps': 4, 'n_epochs': 2, 'lr': .5}
SWEEPABLE = ['lr', 'b1', 'b2', 'eps', 'gamma', 'lambda_', 'entropy_coef', 'value_coef']
STATS = {'mean': torch.nanmean, 'min': torch.amin, 'max': torch.amax, 'std': torch.std}


def train(env, net, backend='flash', n_runs=1, eval_env=None, side_env=None, run_labels=None,
          fps=None, play_time=None, log=None, plots=None, disable=None, **hp):
    if unknown := hp.keys() - HPARAMS.keys(): raise ValueError(f'unknown hparams: {unknown}')
    if backend not in ('flash', 'torch'): raise ValueError(f'unknown backend: {backend}')
    hp = HPARAMS | hp
    hp |= {k: v[0] for k, v in hp.items() if isinstance(v, list) and len(v) == 1}
    is_flash = backend == 'flash'
    sweep = {k: hp[k] for k in SWEEPABLE if isinstance(hp[k], list)}
    if sweep:
        labels = [', '.join(f'{k}={v}' for k, v in zip(sweep, vs))
                  for vs in zip(*sweep.values(), strict=True) for _ in range(n_runs)]
        if not labels: raise ValueError('empty sweep')
        for k in sweep: hp[k] = [v for v in hp[k] for _ in range(n_runs)]
        n_runs, run_labels = len(labels), run_labels or labels
    n_epochs, n_steps = hp['n_epochs'], hp['n_steps']
    bufs = frl.get_buffers(env, net, n_steps)
    if is_flash:
        frl.flash.setup_flash(env, net, bufs, n_runs=n_runs, optim=hp['optim'])
        rollout = frl.flash.rollout
    else:
        if n_runs > 1: raise ValueError('n_runs > 1 and sweeps need flash')
        if side_env:   raise ValueError('side_env needs the flash backend')
        opt_kwargs = dict(lr=hp['lr'], betas=(hp['b1'], hp['b2']), eps=hp['eps'])
        if hp['optim'] == 'anvil2': opt = frl.Anvil2Adam(net, **opt_kwargs)
        elif hp['optim'] == 'muon': opt = frl.MuonAdam(net, momentum=hp['b1'], **opt_kwargs)
        elif hp['optim'] == 'adam': opt = frl.Adam(net, **opt_kwargs)
        else: raise ValueError(f"unknown optim: {hp['optim']}")
        rollout = frl.graph_rollout if env.device != 'cpu' else frl.rollout
    env.reset(bufs['env_rand'][0])
    if eval_env:
        eval_bufs = frl.get_buffers(eval_env, net, n_steps, greedy=True)
        if is_flash: frl.flash.setup_flash(eval_env, net, eval_bufs, share_weights=bufs)
        eval_env.reset(eval_bufs['env_rand'][0])
    if side_env:
        side_bufs = frl.get_buffers(side_env, net, 1, greedy=True)
        frl.flash.setup_flash(side_env, net, side_bufs, share_weights=bufs)
        side_env.reset(side_bufs['env_rand'][0])
        fps, frame = fps or side_env.FPS, 0
    play = play_time is not None
    if play or side_env: layout = dict(plot_rows=None, plot_grid_cols=1, ncols=FRAME_W)
    else:                layout = dict(plot_rows=15, plot_grid_cols=None, ncols=None)
    with tqdm(total=n_epochs, disable=disable, log=log, plot_x='time', rate=50, **layout) as pbar:
        pbar.plots = plots
        if play and not side_env: pbar.side = [''] * (1 + len(beside_lines(env)))
        run_labels = run_labels or [pbar.name] * n_runs
        groups = {}
        for r, label in enumerate(run_labels):
            groups.setdefault(label, []).append(r)
        metric_names = list(env.metrics)
        if eval_env:
            eval_rows = [i for i, k in enumerate(eval_env.metrics) if k not in frl.LOSS_METRICS]
            metric_names += [f'eval_{eval_env.metrics[i]}' for i in eval_rows]
        target = ('eval_' if eval_env else '') + env.TARGET.get('metric', 'return')
        i_target = metric_names.index(target)
        metrics = torch.empty(n_epochs, len(metric_names), n_runs, device=env.device)
        pending, last_sync = [], perf_counter()
        events = [torch.cuda.Event(), torch.cuda.Event()] if env.device != 'cpu' else None
        for epoch in range(n_epochs):
            lr, entropy_coef = frl.schedule(epoch / n_epochs, hp['lr'], hp['entropy_coef'],
                                            hp['sched_end'], hp['cooldown'])
            rollout(env, net, bufs, hp['gamma'], hp['lambda_'])
            if is_flash:
                frl.flash.backward(env, net, bufs, entropy_coef, hp['value_coef'])
                frl.flash.opt_step(net, bufs, lr, hp['b1'], hp['b2'], hp['eps'])
                metrics[epoch, :len(env.metrics)] = bufs['metrics_mean']
            else:
                frl.backward(env, net, bufs, entropy_coef, hp['value_coef'])
                opt.lr = lr
                opt.step()
                opt.zero_grad()
                metrics[epoch, :len(env.metrics)] = bufs['metrics'].nanmean((1, 2))[:, None]
            if eval_env:
                rollout(eval_env, net, eval_bufs, hp['gamma'], hp['lambda_'])
                if is_flash: eval_mean = eval_bufs['metrics_mean']
                else:        eval_mean = eval_bufs['metrics'].nanmean((1, 2))[:, None]
                metrics[epoch, len(env.metrics):] = eval_mean[eval_rows]
            if events:  # stay ≤1 epoch ahead of the GPU, else pbar and logged times lag ~1 s
                events[epoch % 2].record()
                events[epoch % 2 - 1].synchronize()
            pending.append((pbar.elapsed, env.n_agents // n_runs * n_steps * (epoch + 1)))
            if side_env and (due := int(pbar.elapsed * fps) + 1) > frame:
                step_beside(side_env, net, side_bufs, pbar, min(due - frame, int(fps) // 2 + 1),
                            fps / side_env.FPS)
                frame = due
            if perf_counter() - last_sync < .02 and epoch < n_epochs - 1: continue
            m = metrics[epoch + 1 - len(pending):epoch + 1].cpu()
            columns = {}
            for label, runs in groups.items():
                x, n = m[..., runs], len(runs)
                if n == 1: columns[label] = x[..., 0]
                else:      columns |= {f'{label}#{s}:{n}': f(x, -1) for s, f in STATS.items()}
            rows = torch.stack(list(columns.values()), 1).tolist()
            for (time_s, steps), row in zip(pending, rows):
                for label, values in zip(columns, row):
                    pbar.log(label=label, time=time_s, steps=steps, **dict(zip(metric_names, values)))
            pbar.update(len(pending))
            pbar.desc = (f'{target}={m[-1, i_target].nanmean():.3g} | '
                         f'{env.n_agents * n_steps * pbar.speed / 1e6:.1f}M steps/s')
            pending, last_sync = [], perf_counter()
        if log:
            if is_flash: frl.flash.save(bufs, net, pbar.log_path)
            else:        torch.save(net.state_dict(), Path(pbar.log_path).with_suffix('.pt'))
    if side_env and play: play_beside(side_env, net, side_bufs, pbar, fps, play_time)
    if is_flash: frl.flash.buffers_to_net(bufs, net)
    return bufs, pbar


def parse_args(argv):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--env', default='Cookie', choices=['demo', *frl.env.ENVS])
    parser.add_argument('-c', '--config', help="env's CONFIGS key, default: first, 'none': off")
    parser.add_argument('-n', '--n_agents', type=int, default=4096)
    parser.add_argument('-ek', '--env_kwargs', type=kwarg, nargs='*', default=[])
    parser.add_argument('--net', choices=['mlp', 'mingru'], default='mlp')
    parser.add_argument('-H', '--n_hidden', type=int, default=64)
    parser.add_argument('-L', '--n_layers', type=int, default=1)
    parser.add_argument('-nk', '--net_kwargs', type=kwarg, nargs='*', default=[])
    parser.add_argument('--embed', type=kwarg, nargs='*', default=[], help='e.g. patch_size=8')
    parser.add_argument('--load', metavar='PT', help='a --log .pt, same --net/-H/-L')
    parser.add_argument('-b', '--backend', choices=['torch', 'flash'], help='default: flash')
    parser.add_argument('-E', '--n_eval_agents', type=int, default=0, help='greedy eval agents')
    parser.add_argument('-r', '--n_runs', type=int, default=1, help='runs splitting the agents')
    parser.add_argument('--seed', type=int, default=1)
    short = {'n_epochs': ['-e'], 'n_steps': ['-s'], 'optim': ['-o']}
    for k, v in HPARAMS.items():
        name, choices = k.rstrip('_'), frl.optim.OPTIMS if k == 'optim' else None
        parser.add_argument(*short.get(k, []), f'--{name}', dest=k, type=type(v), default=v,
                            nargs='+' if k in SWEEPABLE else None, help='%(default)s',
                            choices=choices, metavar=None if choices else name.upper())
    parser.add_argument('--plots', nargs='+', default=['return'], help="metrics, 'all' or 'none'")
    parser.add_argument('--log', metavar='DIR', help='metrics; nets saved beside as .pt')
    parser.add_argument('-w', '--watch', action='store_true', help='games beside the plots')
    parser.add_argument('--fps', type=int, help="default: the env's FPS")
    parser.add_argument('--play_time', help="seconds, 0: one episode, 'none': off")
    parser.add_argument('--interact', action='store_true', help="you play, m: net's action")
    set_config_defaults(parser, argv)
    parser.add_argument('-h', '--help', action='help')
    return parser.parse_args(argv)


def kwarg(s):
    k, v = s.split('=', 1)
    try: return k, ast.literal_eval(v)
    except (ValueError, SyntaxError): return k, v


def set_config_defaults(parser, argv=None):
    args, _ = parser.parse_known_args(argv)
    if args.env == 'demo': return
    Env = frl.env.ENVS[args.env]
    backend, device = frl.flash.pick_backend(args.backend)
    device = dict(args.env_kwargs).get('device', device)
    parser.set_defaults(backend=backend, device=device)
    config = args.config or next(iter(Env.CONFIGS), 'none')
    if config not in ('none', *Env.CONFIGS): 
        parser.error(f'{args.env} configs: {", ".join(Env.CONFIGS)}')
    if 'metric' in Env.TARGET: parser.set_defaults(plots=[Env.TARGET['metric'], 'return'])
    parser.set_defaults(play_time=Env.PLAY_TIME or 0)  # PLAY_TIME None: one episode
    defaults = dict(Env.CONFIGS.get(config, {}))
    for k, f in CPU_RULE.items() if device == 'cpu' else ():  # GPU-tuned config -> CPU
        default = parser.get_default(k)
        defaults[k] = type(default)(f * defaults.get(k, default))
    parser.set_defaults(**defaults)


def main(argv, pbar=None):
    args = argv if isinstance(argv, argparse.Namespace) else parse_args(argv)
    env_kwargs = dict(args.env_kwargs)
    if args.device: env_kwargs['device'] = args.device
    Env = frl.env.ENVS[args.env]
    env = Env(n_agents=args.n_agents, **env_kwargs)
    eval_env = Env(n_agents=args.n_eval_agents, **env_kwargs) if args.n_eval_agents else None
    hp = {k: getattr(args, k) for k in HPARAMS}
    n_runs = args.n_runs * max([1] + [len(hp[k]) for k in SWEEPABLE if isinstance(hp[k], list)])
    side_env = Env(n_agents=16 * n_runs, **env_kwargs) if args.watch else None
    torch.manual_seed(args.seed)
    Net = {'mlp': frl.MLP, 'mingru': frl.MinGRU}[args.net]
    embed = frl.PatchEmbed(env, **dict(args.embed)) if args.embed else None
    net = Net.from_env(env, args.n_hidden, args.n_layers, embed=embed, **dict(args.net_kwargs))
    if args.load: net.load_state_dict(torch.load(args.load, map_location=env.device))
    if pbar and side_env:
        pbar.clear()
        print('\033[F\033[J', end='')  # clear header line
    n_params = sum(p.numel() for p in net.parameters())
    embed_obs = f' → 🧩 {embed.patch_size}²px → {embed.n_obs:,}' if embed else ''
    net_info = f'{type(net).__name__} ({n_params:,} params)'
    total = f'{args.n_epochs * args.n_agents * args.n_steps / 1e6:.0f}M👣'
    steps = total if side_env else f'{args.n_epochs} x 🤖 {args.n_agents} x 👣 {args.n_steps} = {total}'
    cpu = ' (cpu)' * (env.device == 'cpu')
    print(f'🕹️ {args.env}{cpu} | 👀 {env.n_obs:,}{embed_obs} obs | 🧠 {net_info} | {steps}')
    plots = {'none': [], 'all': None}.get(args.plots[0], args.plots)
    play_time = None if args.play_time == 'none' else float(args.play_time)
    fps = args.fps or env.FPS
    bufs, pbar = train(env, net, args.backend, args.n_runs, eval_env, side_env,
                       log=args.log, fps=fps, play_time=play_time, plots=plots, **hp)
    if not side_env and play_time is not None:
        env.reset(bufs['env_rand'][0])
        frl.play(env, net, args.interact, fps=fps, seconds=play_time, pbar=pbar)
    return pbar


if __name__ == '__main__':
    argv = sys.argv[1:]
    if (args := parse_args(argv)).env != 'demo': main(args)
    else:  # later flags win: demo defaults < user flags < --env name
        pbar = None
        for name in ['Cookie', 'SelfplayPong', 'Cartpole', 'Snake', 'AtariPong', 'AtariBreakout']:
            play_time = '0' if name == 'AtariBreakout' else '3'  # 0: one episode
            pbar = main(['--play_time', play_time, *argv, '--env', name], pbar)
