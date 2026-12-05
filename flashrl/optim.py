import torch
OPTIMS = ['adam', 'muon', 'anvil2']
ANVIL2_MAPS = [(3.923798038567, -6.095026865488, 3.905234618423),
               (3.278126713798, -3.328923386476, 0.989127286973),
               (3.505298394150, -5.137358782410, 1.968325560615),
               (2.815058591845, -3.685181239622, 1.417196497642),
               (2.245503932403, -2.443826979899, 0.963091710461),
               (2.256537145403, -2.166840097229, 0.929501253245)]


class Adam(torch.optim.Adam):
    def __init__(self, net, lr, betas=(.9, .999), eps=1e-5):
        super().__init__(net.parameters(), lr, betas=betas, eps=eps)
        self.lr = lr

    def step(self):
        for g in self.param_groups: g['lr'] = self.lr
        return super().step()


class MuonAdam:
    def __init__(self, net, lr, momentum=.9, betas=(.9, .999), eps=1e-5):
        mats = [p for p in net.parameters() if p.ndim == 2]
        vecs = [p for p in net.parameters() if p.ndim < 2]
        self.convs = [p for p in net.parameters() if p.ndim > 2]
        self.views = [p.detach().view(p.shape[0], -1) for p in self.convs]
        self.muon = torch.optim.Muon(mats + self.views, lr=5 * lr, weight_decay=0., nesterov=True,
                                     momentum=momentum, ns_steps=5, adjust_lr_fn='match_rms_adamw')
        self.adam = torch.optim.Adam(vecs, lr, betas=betas, eps=eps)
        self.lr = lr

    def zero_grad(self):
        self.muon.zero_grad()
        self.adam.zero_grad()
        for p in self.convs: p.grad = None  # step() copies them into the views

    @torch.no_grad()
    def step(self):
        for g in self.muon.param_groups: g['lr'] = 5 * self.lr  # undoes match_rms_adamw's 0.2
        for g in self.adam.param_groups: g['lr'] = self.lr
        for p, v in zip(self.convs, self.views):
            if p.grad is not None: v.grad = p.grad.reshape(v.shape)
        self.muon.step()
        self.adam.step()


class Anvil2Adam:
    def __init__(self, net, lr, betas=(.9, .999), eps=1e-5, beta2=.9, weight_decay=0.):
        self.mats = [p for p in net.parameters() if p.ndim > 1]
        vecs = [p for p in net.parameters() if p.ndim < 2]
        self.adam = torch.optim.Adam(vecs, lr, betas=betas, eps=eps)
        shapes = [(len(p), p[0].numel()) for p in self.mats]
        self.state = [(torch.zeros(2, n, m, device=p.device),
                       torch.zeros((n, 1) if n >= m else (1, m), device=p.device))
                      for p, (n, m) in zip(self.mats, shapes)]
        self.lr, self.beta2, self.weight_decay, self.t = lr, beta2, weight_decay, 0

    def zero_grad(self):
        for p in self.mats: p.grad = None
        self.adam.zero_grad()

    @torch.no_grad()
    def step(self):
        for g in self.adam.param_groups: g['lr'] = self.lr
        for p, (vel, lane) in zip(self.mats, self.state):
            if p.grad is None: continue
            w, g = p.view(len(p), -1), p.grad.view(len(p), -1)
            anvil2_update(w, g, vel, lane, self.t, self.lr, self.beta2, self.weight_decay)
        self.adam.step()
        self.t += 1


@torch.no_grad()
def anvil2_update(w, g, vel, lane, t, lr, beta2=.9, weight_decay=.0, slow_beta=.98):
    momentum, fast_beta, fast_weight = anvil2_rails(t)
    vel[0].lerp_(g, 1 - fast_beta)
    vel[1].lerp_(g, 1 - slow_beta)
    x = g.lerp(fast_weight * vel[0] + (1 - fast_weight) * vel[1], momentum)
    rows, cols = x.shape[-2:]
    if rows > cols: x = x.mT
    x = x / (x.norm(dim=(-2, -1), keepdim=True) * 1.05 + 1e-6)
    for a, b, c in ANVIL2_MAPS:
        A = x @ x.mT
        x = a * x + (b * A + c * A @ A) @ x
    if rows > cols: x = x.mT
    red_dim = -1 if rows >= cols else -2
    power = x.square().mean(red_dim, keepdim=True)
    lane.lerp_(power, 1 - beta2)
    gain = lane.clamp_min(1e-10).rsqrt()
    pre = (power * x.size(red_dim)).sum((-2, -1), keepdim=True).sqrt()
    post = (power * x.size(red_dim) * gain.square()).sum().sqrt()
    x = x * gain * (pre / post.clamp_min(1e-10))
    w.sub_(w * ((vel[1] * w) >= 0) * (lr * weight_decay) + x * (lr * max(rows, cols) ** .5))


def anvil2_rails(t, warmup=240, engage=514, beta_min=.85, beta_max=.93,
                 fast_beta=.85, fast_weight=.4385):
    beta = beta_min + min(1, t / warmup) * (beta_max - beta_min)
    return (beta, fast_beta, fast_weight) if t >= engage else (beta, beta, 1.)


def schedule(p, lr, entropy_coef=.01, end=.5, cooldown=.2):  # lr, entropy_coef: numbers or lists (one per run)
    f = 1 + (end - 1) * p
    lr_f = f * (min(1, (1 - p) / cooldown) if cooldown else 1)
    return ([x * lr_f for x in lr] if isinstance(lr, list) else lr * lr_f,
            [x * f for x in entropy_coef] if isinstance(entropy_coef, list) else entropy_coef * f)
