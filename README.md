<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/codingfisch/flashrl/assets/assets/logo_dark.svg">
    <img alt="FlashRL" src="https://raw.githubusercontent.com/codingfisch/flashrl/assets/assets/logo_light.svg">
  </picture>
</p>

Train RL agents in milliseconds at **billions of steps per second ⚡**

**Add your environment** with one C file and a Python class!

Try it **[in your browser](https://codingfisch.github.io/flashrl/web/)** or install it for full GPU speed:

```bash
git clone https://github.com/codingfisch/flashrl.git && cd flashrl
uv run train.py  # no uv? (create a venv) pip install -e . && python train.py
```

<p align="center">
  <img alt="train_all_gif" src="https://raw.githubusercontent.com/codingfisch/flashrl/assets/assets/loop.avif" width="600">
</p>

See how each speedup was earned on the *Road to FlashRL*:

| Post | TL;DR |
|------|-------|
| [RL in 100 Lines of PyTorch](https://codingfisch.github.io/2026/12/05/flashrl1.html) | 400x via a C env |
| [RL in Pure C](https://codingfisch.github.io/2026/12/06/flashrl2.html) | Backprop by hand |
| [RL in Pure CUDA](https://codingfisch.github.io/2026/12/07/flashrl3.html) | Another 65x on GPU |
| [RL on Tensor Cores](https://codingfisch.github.io/2026/12/08/flashrl4.html) | Another 3x via mma |
| [Pong from Pixels in Seconds](https://codingfisch.github.io/2026/12/09/flashrl5.html) | Pong in seconds |

## 💪 Training
FlashRL has two backends (`python train.py -b torch|flash`):

| Backend                                                      | Max. Speed | Use for       |
|:------------------------------------------------------------:|:----------:|:-------------:|
| `torch`<br><sub>`flashrl/*.py` + `env/*.*`, ~1500 LOC</sub>  | ~10M SPS   | Read & tinker |
| `flash`<br><sub>`flashrl/flash/*`, ~5000 LOC</sub>           | ~1B SPS    | Max. speed    |

The RL algorithm lives in [`flashrl/main.py`](https://github.com/codingfisch/flashrl/blob/main/flashrl/main.py) (<100 lines). Go read it!

### `torch`(=PyTorch) backend
```python
import torch
import flashrl as frl
from tplt import tqdm

env = frl.env.Cookie(n_agents:=4*1024)
net = frl.MLP.from_env(env, n_hidden=32)
bufs = frl.get_buffers(env, net, n_steps:=32)
env.reset(bufs['env_rand'][0])
opt = torch.optim.Adam(net.parameters(), lr=.01)
for i in (pbar:=tqdm(range(80))):
    frl.rollout(env, net, bufs)
    opt.zero_grad()
    frl.backward(env, net, bufs)
    opt.step()
    sps = n_agents * n_steps * pbar.speed / 1e6
    pbar.desc = f'{sps:.1f}M steps/s'
frl.play(env, net)
```
Learning the `Cookie` env takes ~10M steps (=`80` epochs × `32` steps × `4096` agents)!

<details>
<summary><b>Change env & net, add metrics, plots & logs in a few lines</b></summary>
<p align="left">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/codingfisch/flashrl/assets/assets/torch_dark.svg">
    <img alt="torch_svg" src="https://raw.githubusercontent.com/codingfisch/flashrl/assets/assets/torch_light.svg" width="580">
  </picture>
</p>
</details>

### `flash`(=C/CUDA) backend
```python
import flashrl as frl
from tplt import tqdm

env = frl.env.Cookie(n_agents:=4*1024)
net = frl.MLP.from_env(env, n_hidden=32)
bufs = frl.get_buffers(env, net, n_steps:=32)
env.reset(bufs['env_rand'][0])
frl.flash.setup_flash(env, net, bufs)
for i in (pbar:=tqdm(range(80))):
    frl.flash.rollout(env, net, bufs)
    frl.flash.backward(env, net, bufs)
    frl.flash.adam_step(net, bufs, lr=.01)
    sps = n_agents * n_steps * pbar.speed / 1e6
    pbar.desc = f'{sps:.1f}M steps/s'
frl.flash.buffers_to_net(bufs, net)
frl.play(env, net)
```
This does the same ~100x faster: ~10 ms instead of ~1 s!

<details>
<summary><b>Change env & net, add metrics, plots & logs in a few lines</b></summary>
<p align="left">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/codingfisch/flashrl/assets/assets/flash_dark.svg">
    <img alt="flash_svg" src="https://raw.githubusercontent.com/codingfisch/flashrl/assets/assets/flash_light.svg" width="580">
  </picture>
</p>
</details>

## 🕹️ Environments

Each env is a single C file defining 4 to 10 `env_*` functions and a thin Python class: train one in seconds, read one in minutes.

| Env<br><sub>👥: multi-agent</sub> | Obs<br><sub>default first</sub> | LOC | Trains in |
|-----|-----|----:|-----------|
| [`Cookie`](https://codingfisch.github.io/flashrl/web/cookie/)<br><sub>Reach the cookie</sub> | RAM, pixels | ~110 | milliseconds |
| [`SelfplayPong`](https://codingfisch.github.io/flashrl/web/selfplay_pong/) 👥<br><sub>1v1 self-play</sub> | RAM, pixels | ~130 | milliseconds |
| [`Cartpole`](https://codingfisch.github.io/flashrl/web/cartpole/)<br><sub>Discrete & continuous control</sub> | RAM, pixels | ~220 | milliseconds |
| [`Snake`](https://codingfisch.github.io/flashrl/web/snake/) 👥<br><sub>Snakes share a board</sub> | pixels | ~400 | seconds |
| [`AtariPong`](https://codingfisch.github.io/flashrl/web/atari_pong/)<br><sub>Outscore the left paddle</sub> | pixels, RAM | ~570 | seconds |
| [`AtariBreakout`](https://codingfisch.github.io/flashrl/web/atari_breakout/)<br><sub>Break out above the bricks</sub> | pixels, RAM | ~660 | seconds |
| [`G2048`](https://codingfisch.github.io/flashrl/web/g2048/)<br><sub>Reach the 2048 tile</sub> | RAM | ~160 | minutes |

Env settings are keyword arguments, e.g. 2 snakes per board (see [`snake.py`](https://github.com/codingfisch/flashrl/blob/main/flashrl/env/snake/snake.py)):
```python
env = frl.env.Snake(n_agents, n_agents_per_env=2)
```
or from the command line:
```bash
python train.py --env Snake --env_kwargs n_agents_per_env=2
```

## ❓ FAQ

<details>
<summary><b>Does it run on my machine?</b></summary>

Linux, macOS or Windows via [WSL](https://learn.microsoft.com/windows/wsl/install). NVIDIA GPUs need driver 580+ (CUDA 13).

| Hardware | `torch` backend | `flash` backend |
|---|:---:|:---:|
| RTX 30+ | GPU | GPU |
| RTX 20  | GPU | CPU |
| No NVIDIA GPU | CPU | CPU |

No NVIDIA GPU? Skip PyTorch's CUDA build: `uv pip install -e . --torch-backend=auto`
</details>

<details>
<summary><b>Does it support continuous actions, multi-agent and recurrent policies?</b></summary>

Yes. Actions can be discrete, continuous or both, e.g. `frl.env.Cartpole(continuous=True)`.
With `n_agents_per_env`, agents share an env and one net, e.g. in `SelfplayPong` and `Snake`.
For a policy with memory, use `frl.MinGRU` instead of `frl.MLP`.
</details>

<details>
<summary><b>Can I use my Gym env?</b></summary>

Not directly: Gym envs step in Python, while FlashRL compiles the env logic into the rollout function (to make it fast).
Port the `reset` and `step` of the env to C (see below); the envs in the table took 110 to 660 lines.
</details>

<details>
<summary><b>How do I add my own environment?</b></summary>

Copy a simple env, e.g. [`flashrl/env/cookie`](https://github.com/codingfisch/flashrl/tree/main/flashrl/env/cookie), and rename it.
`cookie.h` holds the env's state as a RAM struct and four C functions: `env_reset`, `env_step`, `env_ram_obs` and `env_render`.
Since it also can have pixel obs, it adds `env_sparse_pixel_obs`, which returns only the lit pixels (faster than writing every pixel).
`cookie.py` subclasses `EnvBase`, packs the config for C and finds `cookie.h` via its class name (`MyEnv` → `my_env.h`).
Import it in `flashrl/env/__init__.py` and both backends compile it for GPU and CPU.
</details>

<details>
<summary><b>Can I use my own neural network?</b></summary>

With the `torch` backend, yes: any `torch.nn.Module` with `is_rnn`, `use_norm` and a `frl.PopArtLinear` decoder works, e.g. the `CNN` in [`examples/cnn.py`](https://github.com/codingfisch/flashrl/blob/main/examples/cnn.py).
The `flash` backend has hand-written kernels for `frl.MLP` and `frl.MinGRU` only: pick their `n_hidden`, `n_layers` and an optional `embed=frl.PatchEmbed(...)`.
</details>

<details>
<summary><b>Why is there no CNN in FlashRL?</b></summary>

Speed. `frl.PatchEmbed` is a DCT(=JPEG compression) fused into the env's obs (no large pixel obs buffer needed).
In [`examples/ale_pong.py`](https://github.com/codingfisch/flashrl/blob/main/examples/ale_pong.py), its static weights(=the DCT basis) need no backward pass and its 120 DCT coefficients (instead of 8400 pixels) still suffice to learn Pong:

| | Rollout | Training | Obs buffer |
|---|---:|---:|---:|
| Nature-CNN | 7.6M MACs | 21.9M MACs | 4.4 GB |
| PatchEmbed + MLP | 0.06M MACs | 0.08M MACs | 0.25 GB |

Run [`examples/cnn.py`](https://github.com/codingfisch/flashrl/blob/main/examples/cnn.py) if you want the (slower) CNN anyway.
</details>

<details>
<summary><b>Why so many agents and so few steps (e.g. 4096 x 32)?</b></summary>

On a GPU, agents run in parallel but steps run one after another: more agents are nearly free until the GPU is full, while every step adds latency.
So many agents give a large batch (4096 x 32 = 131k steps per update) cheaply, and few steps keep the updates frequent and the data fresh.
The [browser demos](https://codingfisch.github.io/flashrl/web/) train on a single CPU thread, where every agent costs time, so they default to 64 agents x 64 steps (32x smaller batches) and more epochs.
So both hparams depend on your hardware: for fast RL, add agents until it is full, then use as few steps as learning allows.
</details>
