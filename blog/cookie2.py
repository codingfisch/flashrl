import torch
from cookie1 import CEnv, get_buffers, rollout, gae
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

class MyNet:
    def __init__(self, n_input, n_output, n_hidden, device=DEVICE):
        with torch.device(device):
            self.w0 = n_input **-.5 * (torch.rand(n_input, n_hidden) * 2 - 1)
            self.b0 = n_input **-.5 * (torch.rand(n_hidden) * 2 - 1)
            self.w1 = n_hidden**-.5 * (torch.rand(n_hidden, n_output) * 2 - 1)
            self.b1 = n_hidden**-.5 * (torch.rand(n_output) * 2 - 1)

    def parameters(self):
        return [self.w0, self.b0, self.w1, self.b1]

    def __call__(self, x):
        hidden = (x @ self.w0 + self.b0).relu()
        return hidden @ self.w1 + self.b1

class MyAdam:
    def __init__(self, params, lr, betas=(.9, .999), eps=1e-8):
        self.params = params
        self.m = [torch.zeros_like(p) for p in params]
        self.v = [torch.zeros_like(p) for p in params]
        self.lr = lr
        self.betas = betas
        self.eps = eps
        self.t = 0

    def step(self):
        self.t += 1
        bc1 = 1 - self.betas[0] ** self.t
        bc2 = 1 - self.betas[1] ** self.t
        for i, p in enumerate(self.params):
            self.m[i].lerp_(p.grad, 1 - self.betas[0])
            self.v[i].lerp_(p.grad**2, 1 - self.betas[1])
            p.data -= self.lr * self.m[i] / bc1 / ((self.v[i] / bc2).sqrt() + self.eps)

def my_backward(env, net, bufs, entropy_coef=.01, value_coef=.5, device=DEVICE):
    n_steps, n_agents = bufs['act'].shape
    bs = n_steps * n_agents
    obs = env.get_obs(bufs['ram'].view(bs, -1))
    hidden = (obs @ net.w0 + net.b0).relu()
    output = hidden @ net.w1 + net.b1
    logp = output[:, :-1].log_softmax(dim=-1)
    p = logp.exp()
    act = bufs['act'].view(bs).long()
    adv = bufs['adv'].view(bs)
    adv_normed = (adv - adv.mean()) / (adv.std() + 1e-8)
    entropy = -(logp * p).sum(-1)
    dpolicy = -adv_normed[:, None] * (torch.eye(env.n_acts, device=device)[act] - p)
    dentropy = -entropy_coef * p * (logp + entropy[:, None])
    dvalue = -value_coef * adv
    doutput = torch.cat([dpolicy - dentropy, dvalue[:, None]], dim=1) / bs
    db1 = doutput.sum(0)
    dw1 = hidden.T @ doutput
    dh = doutput @ net.w1.T * (hidden > 0)
    db0 = dh.sum(0)
    dw0 = obs.T @ dh
    net.w0.grad, net.b0.grad, net.w1.grad, net.b1.grad = dw0, db0, dw1, db1

if __name__ == '__main__':
    from tplt import tqdm
    torch.manual_seed(42)

    env  = CEnv(n_agents:=4096, use_pixels:=False)
    net  = MyNet(env.n_obs, n_output=env.n_acts+1, n_hidden=32)
    adam = MyAdam(net.parameters(), lr=.1)
    bufs = get_buffers(env, n_steps:=32)
    env.reset(bufs['env_rand'][0].cpu())
    for _ in (pbar:=tqdm(range(n_epochs:=40))):
        rollout(env, net, bufs, n_steps)
        gae(bufs, gamma=.99, lambda_=.95)
        my_backward(env, net, bufs, entropy_coef=.01, value_coef=.5)
        adam.step()
        sps = n_agents * n_steps * pbar.speed
        pbar.desc = f'{sps/1e6:.1f}M steps/s | reward: {bufs["reward"].mean():.3f}'
