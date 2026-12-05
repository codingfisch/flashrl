import math
import torch
import flashrl as frl
from tplt import tqdm
torch.manual_seed(42)

class CNN(torch.nn.Module):
    def __init__(self, n_obs, n_output, n_channels=32, n_layers=2):
        super().__init__()
        self.n_layers, self.n_hidden = n_layers, n_channels
        self.is_rnn, self.use_norm = False, False
        layers = []
        for i in range(n_layers):
            in_channels = 1 if i == 0 else n_channels
            layers.append(torch.nn.Conv2d(in_channels, n_channels, kernel_size=4, stride=4))
            layers.append(torch.nn.ReLU())
        self.encoder = torch.nn.ModuleList(layers)
        self.decoder = frl.PopArtLinear(n_obs * n_channels // 4 ** (2 * n_layers), n_output)

    def forward(self, x):
        for layer in self.encoder:
            x = layer(x)
        return self.decoder(x.flatten(1))


size = 16
env = frl.env.Cookie(n_agents:=4096, use_pixels=1, size_x=size, size_y=size)
net = CNN(env.n_obs, env.n_output, n_channels=32, n_layers=int(math.log(size, 4))).to(env.device)
opt = frl.MuonAdam(net, lr:=.02)
bufs = frl.get_buffers(env, net, n_steps:=32)
env.reset(bufs['env_rand'][0])
metric = env.ENV_METRICS[0]
for i in (pbar:=tqdm(range(200))):
    frl.rollout(env, net, bufs, gamma=.999, lambda_=.99)
    opt.zero_grad()
    frl.backward(env, net, bufs)
    opt.step()
    log = dict(zip(env.metrics, bufs['metrics'].nanmean((1, 2))))
    sps = n_agents * n_steps * pbar.speed / 1e6
    pbar.desc = f'{metric}: {log[metric]:.3f} | {sps:.1f}M steps/s'
    pbar.plots = [metric, 'return']
    pbar.log(**log)
env.reset(bufs['env_rand'][0])
frl.play(env, net)
