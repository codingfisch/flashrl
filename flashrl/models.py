import torch


class Net(torch.nn.Module):
    def __init__(self, n_obs, n_hidden, n_layers, use_norm, embed):
        super().__init__()
        self.n_obs, self.embed = n_obs, embed
        self.use_norm, self.n_hidden, self.n_layers = use_norm, n_hidden, n_layers
        self.norm = EvalBatchNorm(n_obs) if use_norm else torch.nn.Identity()

    @classmethod
    def from_env(cls, env, *args, embed=None, **kwargs):
        n_obs = env.n_obs if embed is None else embed.n_obs
        return cls(n_obs, env.n_output, *args, embed=embed, **kwargs).to(env.device)


class MLP(Net):
    def __init__(self, n_obs, n_output, n_hidden=32, n_layers=1, use_norm=True, embed=None, f16_acc=False):
        super().__init__(n_obs, n_hidden, n_layers, use_norm, embed)
        self.is_rnn, self.f16_acc = False, f16_acc
        layers = [torch.nn.Linear(n_hidden if i else n_obs, n_hidden) for i in range(n_layers)]
        self.encoder = torch.nn.ModuleList(layers)
        self.decoder = PopArtLinear(n_hidden, n_output)

    def forward(self, x):
        x = self.norm(x.view(len(x), -1))
        for layer in self.encoder:
            x = layer(x).relu()
        return self.decoder(x)


class MinGRU(Net):
    def __init__(self, n_obs, n_output, n_hidden=16, n_layers=1, use_norm=True, embed=None):
        super().__init__(n_obs, n_hidden, n_layers, use_norm, embed)
        self.is_rnn, self.f16_acc = True, False
        self.encoder = torch.nn.Linear(n_obs, n_hidden)
        self.rnns = torch.nn.ModuleList([torch.nn.Linear(n_hidden, n_hidden) for _ in range(2 * n_layers)])
        self.decoder = PopArtLinear(n_hidden, n_output)

    def forward(self, x, rnn_h):
        x = self.encoder(self.norm(x.view(len(x), -1))).relu()
        rnn_hs = []
        for i, (linear_z, linear_h) in enumerate(zip(self.rnns[::2], self.rnns[1::2])):
            x = rnn_h[:, i].lerp(linear_h(x).tanh(), linear_z(x).sigmoid())
            rnn_hs.append(x)
        return self.decoder(x), torch.stack(rnn_hs, dim=1)

    def forward_steps(self, x, rnn_h0, done):
        x = self.norm(x.flatten(2).flatten(0, 1)).view(*x.shape[:2], -1)
        x = self.encoder(x).relu()
        rnn_hs = []
        for i, (linear_z, linear_h) in enumerate(zip(self.rnns[::2], self.rnns[1::2])):
            z, h_tilde = linear_z(x).sigmoid(), linear_h(x).tanh()
            x = MinGRUScan.apply(z, h_tilde, rnn_h0[:, i], 1 - done[..., None])
            rnn_hs.append(x)
        return self.decoder(x), torch.stack(rnn_hs, dim=2)


class MinGRUScan(torch.autograd.Function):  # handwritten grads (faster)
    @staticmethod
    def forward(ctx, z, h_tilde, h0, keep):
        hs, h = torch.empty_like(z), h0
        for t in range(len(z)):
            h = hs[t] = h.lerp(h_tilde[t], z[t])
            h = h * keep[t]
        ctx.save_for_backward(z, h_tilde, h0, keep, hs)
        return hs

    @staticmethod
    def backward(ctx, dhs):
        z, h_tilde, h0, keep, hs = ctx.saved_tensors
        keep_prev = torch.cat([torch.ones_like(keep[:1]), keep[:-1]])
        d, carry = torch.empty_like(z), torch.zeros_like(h0)
        for t in reversed(range(len(z))):
            d[t] = dhs[t] + carry
            carry = d[t] * (1 - z[t]) * keep_prev[t]
        h_prev = torch.cat([h0[None], hs[:-1]]) * keep_prev
        return d * (h_tilde - h_prev), d * z, carry, None


class PopArtLinear(torch.nn.Linear):
    def __init__(self, *args, min_var=1., **kwargs):
        super().__init__(*args, **kwargs)
        self.min_var = min_var  # sigma floor: PopArt only acts once the returns outgrows this
        self.register_buffer('running_mean', torch.zeros(1))
        self.register_buffer('running_var', torch.ones(1))

    @property
    def sigma(self):
        return self.running_var.clamp(min=self.min_var).sqrt()

    def forward(self, x):
        out, sigma = super().forward(x), self.sigma
        value = out[..., -1:] / sigma
        value = value + (out[..., -1:] * sigma + self.running_mean - value).detach()
        return torch.cat([out[..., :-1], value], -1)

    @torch.no_grad()
    def update(self, target, momentum=.1):
        sigma, mu = self.sigma, self.running_mean.clone()
        self.running_var.lerp_(target.var(), momentum)
        self.running_mean.lerp_(target.mean(), momentum)
        self.weight[-1:] *= sigma / self.sigma
        self.bias[-1:] = (self.bias[-1:] * sigma + mu - self.running_mean) / self.sigma


class EvalBatchNorm(torch.nn.BatchNorm1d):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.eval()

    def train(self, mode=True):
        return super().train(False)

    @torch.no_grad()
    def update(self, obs):
        obs = obs.flatten(end_dim=1).flatten(1)
        self.num_batches_tracked += 1
        self.running_mean.lerp_(obs.mean(0), 1 / self.num_batches_tracked)
        self.running_var.lerp_(obs.var(0), 1 / self.num_batches_tracked)


class PatchEmbed(torch.nn.Module):
    def __init__(self, env, patch_size=8, embed_dim=8, embed_diff_dim=2):
        super().__init__()
        c, h, w = env.pixel_shape
        self.n_frames, self.patch_size = env.n_frames, min(patch_size, h, w)
        self.embed_diff_dim = embed_diff_dim if env.n_frames > 1 else 0
        assert embed_dim > 0 if env.n_frames == 1 else embed_diff_dim > 0, 'increase embed_dim or embed_diff_dim'
        self.embed_dim = embed_dim + self.embed_diff_dim
        n_patches_h, n_patches_w = h // self.patch_size, w // self.patch_size
        self.n_obs = c // env.n_frames * n_patches_h * n_patches_w * self.embed_dim
        self.macros = {'USE_PATCHES': 1, 'N_PATCHES_H': n_patches_h, 'N_PATCHES_W': n_patches_w,
                       'EMBED_DIM': self.embed_dim, 'PATCH_SIZE': self.patch_size}
        self.w_embed = self.dct_basis(max(embed_dim, self.embed_diff_dim), env.device)
        if self.embed_diff_dim:
            cur, diff = self.w_embed[:, :embed_dim], self.w_embed[:, :self.embed_diff_dim]
            self.w_embed = torch.cat([torch.cat([cur, 0 * cur]), torch.cat([diff, -diff])], 1)
        rows = env.obs_rows(self.macros)  # embedded background and overlay rows once
        self.background = None if rows is None else self(rows).flatten()

    def forward(self, pixels):
        p = self.patch_size
        patches = pixels.unfold(2, p, p).unfold(3, p, p)
        patches = patches.reshape(len(pixels), self.n_frames, -1, p**2).transpose(1, 2).flatten(2)
        return (patches @ self.w_embed).view(len(pixels), -1)

    def dct_basis(self, keep, device=None):  # discrete-cosine-trafo embeds patches(=jpeg-compression)
        p = self.patch_size
        idx = torch.arange(p, device=device)
        D = torch.cos(torch.pi * idx[:, None] * (2 * idx[None, :] + 1) / (2 * p))
        D[0] /= p ** .5
        D[1:] *= (2 / p) ** .5
        ii, jj = idx.repeat_interleave(p), idx.repeat(p)
        order = (ii + jj).argsort(stable=True)[:keep]
        return (D[ii[order], :, None] * D[jj[order], None]).view(keep, p**2).T.contiguous()
