import torch
from pathlib import Path
from subprocess import check_call
from tempfile import TemporaryDirectory
from ctypes import c_int32, c_void_p, CDLL
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
#DEVICE = 'cpu'  # uncomment this line to avoid GPU
C_CODE = """
typedef signed char   i8;
typedef unsigned char u8;
typedef int           i32;
typedef float         f32;
typedef struct { i32 agent_x, agent_y, cookie_x, cookie_y, time; } Ram;

static void env_reset(Ram *ram, i32 size_x, i32 size_y, f32 rand) {
    ram->time = 0;
    ram->agent_x = size_x / 2 - 1;
    ram->agent_y = size_y / 2 - 1;
    i32 cell = (i32)(rand * (size_x * size_y));
    ram->cookie_x = cell % size_x;
    ram->cookie_y = cell / size_x;
    if (ram->agent_x == ram->cookie_x && ram->agent_y == ram->cookie_y)
        ram->cookie_x--;
}

void reset(i32 n_agents, Ram *ram, i32 size_x, i32 size_y, f32 *rands) {
    for (i32 i = 0; i < n_agents; i++)
        env_reset(&ram[i], size_x, size_y, rands[i]);
}

void step(i32 n_agents, Ram *ram, i32 size_x, i32 size_y, f32 *rands,
          u8 *act, f32 *reward, i8 *done) {
    for (i32 i = 0; i < n_agents; i++) {
        i32 x = ram[i].agent_x, y = ram[i].agent_y;
        if      (act[i] == 1) x--;
        else if (act[i] == 2) x++;
        else if (act[i] == 3) y--;
        else if (act[i] == 4) y++;
        i8 won      = (x == ram[i].cookie_x && y == ram[i].cookie_y);
        i8 off_grid = (x >= size_x || y >= size_y || x < 0 || y < 0);
        done[i] = won || off_grid || ram[i].time > size_x;
        if (done[i]) {
            reward[i] = won ? 1 : -1;
            env_reset(&ram[i], size_x, size_y, rands[i]);
        } else {
            reward[i] = 0;
            ram[i].time++;
            ram[i].agent_x = x;
            ram[i].agent_y = y;
        }
    }
}
"""

class Env:
    def __init__(self, n_agents=4096, use_pixels=False, size_x=8, size_y=8):
        self.n_agents = n_agents
        self.use_pixels = use_pixels
        self.size_x = size_x
        self.size_y = size_y
        self.n_ram = 5
        self.n_acts = 5
        self.n_obs = self.size_x * self.size_y if use_pixels else 4
        self.ram =    torch.zeros((n_agents, self.n_ram), dtype=torch.int32)
        self.reward = torch.zeros(n_agents)
        self.done =   torch.zeros(n_agents, dtype=torch.int8)
        self.size_tensor = torch.tensor(2 * [self.size_x, self.size_y])

    def reset(self, rand, idx=None):
        idxs = range(len(rand)) if idx is None else [idx]
        for i in idxs:
            self.ram[i, 4] = 0
            self.ram[i, 0] = self.size_x // 2 - 1
            self.ram[i, 1] = self.size_y // 2 - 1
            r = int(rand[i] * (self.size_x * self.size_y))
            self.ram[i, 2] = r %  self.size_x
            self.ram[i, 3] = r // self.size_x
            if (self.ram[i, :2] == self.ram[i, 2:4]).all():
                self.ram[i, 2] -= 1

    def step(self, act, rand):
        for i in range(self.n_agents):
            x = self.ram[i, 0]
            y = self.ram[i, 1]
            if (act[i] == 1):   x -= 1
            elif (act[i] == 2): x += 1
            elif (act[i] == 3): y -= 1
            elif (act[i] == 4): y += 1
            won      = x == self.ram[i, 2] and y == self.ram[i, 3]
            off_grid = x >= self.size_x or y >= self.size_y or x < 0 or y < 0
            self.done[i] = won or off_grid or self.ram[i, 4] > self.size_x
            if self.done[i]:
                self.reward[i] = 1 if won else -1
                self.reset(rand, i)
            else:
                self.ram[i, 4] += 1
                self.reward[i] = 0
                self.ram[i, 0] = x
                self.ram[i, 1] = y

    def get_obs(self, ram):
        if self.use_pixels:
            pixels = torch.zeros(len(ram), self.size_y, self.size_x, device=ram.device)
            arange = torch.arange(len(ram), device=ram.device)
            pixels[arange, ram[:, 3].long(), ram[:, 2].long()] = 2
            pixels[arange, ram[:, 1].long(), ram[:, 0].long()] = 1
            return pixels.view(len(ram), -1)
        self.size_tensor = self.size_tensor.to(ram.device)
        return 2 * ram[:, :4].float() / self.size_tensor - 1

class CEnv(Env):
    def __init__(self, n_agents=4096, use_pixels=False, size_x=8, size_y=8):
        super().__init__(n_agents, use_pixels, size_x, size_y)
        with TemporaryDirectory() as tmp:
            Path(f'{tmp}/c_lib.c').write_text(C_CODE)
            check_call(f'gcc -shared -fPIC -O3 -o {tmp}/c_lib.so {tmp}/c_lib.c', shell=True)
            self.c_lib = CDLL(f'{tmp}/c_lib.so')
        self.c_lib.reset.argtypes = [c_int32, c_void_p, c_int32, c_int32, c_void_p]
        self.c_lib.step.argtypes = [c_int32, c_void_p, c_int32, c_int32, c_void_p,
                                    c_void_p, c_void_p, c_void_p]

    def reset(self, rand):
        self.c_lib.reset(self.n_agents, self.ram.data_ptr(), self.size_x, self.size_y, rand.data_ptr())

    def step(self, act, rand):
        self.c_lib.step(self.n_agents, self.ram.data_ptr(), self.size_x, self.size_y, rand.data_ptr(),
                        act.data_ptr(), self.reward.data_ptr(), self.done.data_ptr())

class Net(torch.nn.Module):
    def __init__(self, n_input, n_output, n_hidden=32):
        super().__init__()
        self.encoder = torch.nn.Linear(n_input, n_hidden)
        self.decoder = torch.nn.Linear(n_hidden, n_output)

    def forward(self, x):
        hidden = self.encoder(x).relu()
        return self.decoder(hidden)

def get_buffers(env, n_steps=32, device=DEVICE):
    with torch.device(device):
        return {'ram':      torch.zeros(n_steps, env.n_agents, env.n_ram, dtype=torch.int32),
                'act':      torch.zeros(n_steps, env.n_agents, dtype=torch.uint8),
                'reward':   torch.zeros(n_steps, env.n_agents),
                'done':     torch.zeros(n_steps, env.n_agents, dtype=torch.int8),
                'value':    torch.zeros(n_steps, env.n_agents),
                'act_rand': torch.rand( n_steps, env.n_agents),
                'env_rand': torch.rand( n_steps, env.n_agents),
                'adv':      torch.zeros(n_steps, env.n_agents),
                'rand_roll': 0}

def rollout(env, net, bufs, n_steps=32, device=DEVICE):
    act_rand = bufs['act_rand'].roll(bufs['rand_roll'])
    env_rand = bufs['env_rand'].roll(bufs['rand_roll'])
    for i in range(n_steps):
        ram = env.ram.to(device=device)
        obs = env.get_obs(ram)
        with torch.no_grad(): output = net(obs)
        logp = output[:, :-1].log_softmax(dim=-1)
        act = (logp.exp().cumsum(1)[:, :-1] < act_rand[i, :, None]).sum(1).byte()
        bufs['ram'][i] =    ram
        bufs['act'][i] =    act
        bufs['value'][i] =  output[:, -1]
        env.step(act.cpu(), env_rand[i].cpu())
        bufs['reward'][i] = env.reward.to(device)
        bufs['done'][i] =   env.done.to(device)
    bufs['rand_roll'] += 1

def gae(bufs, gamma=.99, lambda_=.95):
    reward, done, value, adv = bufs['reward'], bufs['done'], bufs['value'], bufs['adv']
    adv[-1] = reward[-1] - value[-1]
    not_done = 1. - done
    for t in range(len(adv) - 2, -1, -1):
        delta = reward[t] + gamma * value[t + 1] * not_done[t] - value[t]
        adv[t] = delta + gamma * lambda_ * not_done[t] * adv[t + 1]

def backward(env, net, bufs, entropy_coef=.01, value_coef=.5):
    obs = env.get_obs(bufs['ram'].flatten(end_dim=1))
    output = net(obs)
    logp = output[:, :-1].view(*bufs['act'].shape, -1).log_softmax(dim=-1)
    value = output[:, -1].view(*bufs['value'].shape)
    adv_normed = (bufs['adv'] - bufs['adv'].mean()) / (bufs['adv'].std() + 1e-8)
    policy_loss = -logp.gather(-1, bufs['act'][..., None].long())[..., 0] * adv_normed
    entropy = -(logp * logp.exp()).sum(-1)
    value_loss = .5 * (bufs['value'] + bufs['adv'] - value).pow(2)
    loss = (policy_loss - entropy_coef * entropy + value_coef * value_loss).mean()
    loss.backward()

if __name__ == '__main__':
    from tplt import tqdm
    torch.manual_seed(42)

    use_c_env  = True
    n_agents   = 4096
    use_pixels = False

    env  = CEnv(n_agents, use_pixels) if use_c_env else Env(n_agents, use_pixels)
    net  = Net(env.n_obs, n_output=env.n_acts + 1, n_hidden=32).to(DEVICE)
    adam = torch.optim.Adam(net.parameters(), lr=.1)
    bufs = get_buffers(env, n_steps:=32)
    env.reset(bufs['env_rand'][0].cpu())
    for _ in (pbar:=tqdm(range(n_epochs:=40))):
        rollout(env, net, bufs, n_steps)
        gae(bufs, gamma=.99, lambda_=.95)
        adam.zero_grad()
        backward(env, net, bufs, entropy_coef=.01, value_coef=.5)
        adam.step()
        sps = n_agents * n_steps * pbar.speed
        pbar.desc = f'{sps/1e3:.0f}K steps/s | reward: {bufs["reward"].mean():.3f}'
