# atari_pong and atari_breakout vs live ALE (atari_rom.md), in lockstep: bots play one ALE game per
# seed, ours gets the same raw actions in one batched env, and state, score, rewards, done and
# every obs mode must agree on every frame. lockstep()'s arguments:
# - bots[g](ale, ram): our action in game g (ALE seed seeds[g]); actions: ours -> ALE's
# - mismatch(ram, obs): flags the frames whose state differs
# - inject(t, ale, obs): may edit both engines before frame t + 1; True: ALE's reward for it is
#   the injected jump, its HUD predates the edit
# - stop(t, ram): ends a game early; lag: ours scores and ends this many frames after ALE
# - returns ALE's RAM [frames + 1, games, 128] and each game's end
# Each test asserts its coverage events happened:
# - test_pong_lockstep: bot-paddle hits at the window's edges (dy 14, ball col 15), points scored
#   at a wall row (a parked ball keeps its vertical direction for the serve), two-digit scores
# - test_breakout_lockstep: narrow paddle and its reset, the ball above the wall, a wall cleared
#   and rebuilt, a ball on row 195 where the VDELBL cutoffs (x=46 / x=56) disagree, which about one
#   game in three has
# - test_breakout_second_wall_never_refills: the ROM arms its one refill on a paddle hit at a score
#   of EXACTLY 432 ($F494), so with the wall gone at 864 (injected) paddle hits rebuild nothing.
#   Untestable: the refill frame's collision skip (JMP $F55F), since a paddle hit precedes it
# - test_breakout_fire_reset_protocol: examples/ale_breakout.py's protocol (frameskip 6, sticky
#   actions, fire_reset) vs ALE at frameskip 1 with the same sticky draws and FIRE added after a
#   life loss; five serves, many sticky repeats
# - test_breakout_sticky_first_frame: ALE-v5 starts with NOOP as the previous action, so a sticky
#   first frame delays the serve to another of the four serve columns (frame_count & 3); with
#   fire_reset ours serves on the first applied action
import torch
import ale_py
import numpy as np
import flashrl as frl
import gymnasium as gym
from functools import cache, partial
from ale_py import Action
from common import tick_rand
gym.register_envs(ale_py)
Pong, Breakout = frl.env.AtariPong, frl.env.AtariBreakout
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
PONG_ACTION = (Action.NOOP, Action.RIGHT, Action.LEFT)  # ours 0 NOOP, 1 up, 2 down
PONG_OBS = np.dtype([('ball_row', 'f4'), ('ball_col', 'f4'), ('ball_vel_row', 'f4'),
                     ('ball_vel_col', 'f4'), ('paddle_row_left', 'f4'), ('paddle_rom_y_right', 'i4'),
                     ('score', 'i4', 2), ('ball_phase', 'i4'), ('kernel_pot', 'i4')])  # EnvObsRam
NOOP, FIRE, RIGHT, LEFT = 0, 1, 2, 3
BREAKOUT_ACTION = (Action.NOOP, Action.FIRE, Action.RIGHT, Action.LEFT)
SERVE_ACTION = (Action.FIRE, Action.FIRE, Action.RIGHTFIRE, Action.LEFTFIRE)  # fire_reset's serve
BREAKOUT_BYTES = ['lives', 'hud_lives', 'pre_launch', 'paddle_w', 'refill_pending', 'ball_row_frac',
                  'ball_col_frac', 'paddle_target', 'brick_lock', 'speed_level', 'last_hit_offset']
BREAKOUT_OBS = np.dtype([('ball_row', 'f4'), ('ball_col', 'f4'), ('ball_vel_row', 'f4'),
                         ('ball_vel_col', 'f4'), ('paddle_res', 'i4'), ('frame_count', 'i4'),
                         ('bricks', 'u4', 6), ('score', 'i2'), ('hud_score', 'i2'), ('paddle_raw', 'i2')]
                        + [(name, 'u1') for name in BREAKOUT_BYTES], align=True)  # EnvObsRam
# ALE RAM: brick (row, col) is bit BRICK_BIT[col] of byte BRICK_BASE[col] - row (PF0/PF1/PF2)
BRICK_BASE = np.array([35, 29, 29, 29, 29, 23, 23, 23, 23, 17, 17, 11, 11, 11, 11, 5, 5, 5])
BRICK_BIT = np.array([6, 6, 4, 2, 0, 0, 2, 4, 6, 4, 6, 6, 4, 2, 0, 0, 2, 4])
BRICK_BYTE = BRICK_BASE[None] - np.arange(6)[:, None]


def test_pong_lockstep(seeds=range(16)):  # 130k frames; seeds 8-11 have the rare events
    # gray 4, 8: CONFIGS' and the web's pixel_scale
    modes = renderers(Pong, rgb=(1,), gray=(1, 4, 8), patch_scale=4, patches=(8,), embed_dim=8)
    bots = [PongBot(s) for s in seeds]
    ram, length = lockstep(Pong, 'Pong', PONG_ACTION, bots, seeds, PONG_OBS, pong_mismatch, modes,
                           pixels_from=2, lag=1)  # ALE's frames 0-1: a green field
    prev = ram[:-1]
    new = ram[1:]
    live = np.arange(1, len(ram))[:, None] < length
    bounced = ((prev[..., 54] > 0) & (new[..., 54] > 0) & (new[..., 49] > prev[..., 49])
               & (prev[..., 49] - 49 <= 19))
    edge_hits = bounced & ((prev[..., 54] - prev[..., 50] == 14) | (prev[..., 49] - 49 == 15))
    shown = np.where(ram[..., 54] > 0, np.arange(len(ram))[:, None], 0)  # seen: last drawn ball row
    seen = np.take_along_axis(ram[..., 54] - 14, np.maximum.accumulate(shown), 0)[:-1]
    wall_points = (new[..., 13:15] != prev[..., 13:15]).any(-1) & ((seen <= 31) | (seen >= 192))
    two_digits = new[..., 13:15].max(-1) >= 10
    assert (edge_hits & live).any() and (wall_points & live).any() and (two_digits & live).any()


class PongBot:  # chases the ball with a drifting aim offset, 3% random moves
    def __init__(self, seed):
        self.rng = np.random.RandomState(seed)
        self.aim = 0

    def __call__(self, ale, ram):
        ram = ram.astype(int)
        if self.rng.rand() < .01:
            self.aim = self.rng.randint(-24, 25)
        centre = ram[51] - 6.5
        target = ram[54] - 14 + 2 + self.aim if ram[54] else 110
        if self.rng.rand() < .03:
            return self.rng.randint(3)
        if centre > target + 2:
            return 1
        if centre < target - 2:
            return 2
        return 0


def pong_mismatch(ram, obs):  # ALE's RAM score leads ours and the drawn digit by a frame
    shown = ram[..., 54] != 0
    ball_at = (obs['ball_row'] == ram[..., 54] - 14) & (obs['ball_col'] == ram[..., 49] - 49)
    ball = (shown == (obs['ball_phase'] <= 0)) & (~shown | ball_at)
    left_shown = ram[..., 50] > 27
    left_at = (obs['paddle_row_left'] + 7.5).astype(int) == ram[..., 50]
    left = (left_shown == (obs['paddle_row_left'] > 20)) & (~left_shown | left_at)
    right = obs['paddle_rom_y_right'] == ram[..., 51]
    score = ram[..., [13, 14]]
    prev = np.concatenate([score[:1], score[:-1]])
    same_score = (obs['score'] == score).all(-1) | (obs['score'] == prev).all(-1)
    return ~(ball & left & right & same_score)


def test_breakout_lockstep():
    ram, length = breakout_lockstep((7, 4))  # to game over: 481 and 128 points, 21k frames
    live = np.arange(len(ram))[:, None] < length
    half_w = ram[..., 108]
    row = ram[..., 101]
    col = ram[..., 99] - 49
    n_bricks = ale_bricks(ram).sum((-2, -1))
    assert (live[1:] & (half_w[:-1] == 8) & (half_w[1:] == 6)).any()
    assert (live[1:] & (half_w[:-1] == 6) & (half_w[1:] == 8)).any()
    assert (live & (row > 0) & (row + 8 < 57)).any()
    assert (live[1:] & (n_bricks[:-1] == 0) & (n_bricks[1:] == 108)).any()
    assert (live & ((row == 183) | (row == 185)) & (col >= 45) & (col <= 55)).any()
    assert make_ale('Breakout')[1].getInt('max_num_frames_per_episode') == 108000  # our default too


def test_breakout_second_wall_never_refills():
    speed = []  # ram107's counter steps on every paddle hit
    ram, length = breakout_lockstep((2,), inject=clear_wall_at_864, stop=partial(stop_after_3_hits, speed))
    assert (np.diff(speed[301:]) > 0).sum() >= 3 and not ale_bricks(ram[length[0], 0]).any()


def clear_wall_at_864(t, ale, obs):  # frame 300: the wall gone, the score past 432
    if t != 300:
        return False
    for byte in np.unique(BRICK_BYTE):
        ale.setRAM(int(byte), 0)
    ale.setRAM(76, 0x08)  # BCD score 864
    ale.setRAM(77, 0x64)
    obs['score'] = 864
    obs['bricks'] = 0
    return True


def stop_after_3_hits(speed, t, ram):  # 3 paddle hits after the injection
    speed.append(ram[107] & 0x3F)
    return t > 300 and (np.diff(speed[301:]) > 0).sum() >= 3


def test_breakout_fire_reset_protocol(seeds=(1, 2), sticky_p=.25, frameskip=6):
    n_sticky = n_serves = 0
    for seed in seeds:
        _, ale = make_ale('Breakout')
        env, act, rand, reward, done, metrics = make_ours(Breakout, frameskip=frameskip, fire_reset=True,
                                                          repeat_action_probability=sticky_p)
        rng = np.random.RandomState(seed)
        bot = CoverageBot(np.random.RandomState(seed))
        lives = 5
        need_fire = True
        last = -1  # reset's NOOP until one applies
        over = False
        while not over:
            req = FIRE if rng.rand() < .05 else bot(ale.getRAM())
            tick_seed = float(np.float32(rng.rand()))
            act[0, 0] = req
            rand[0, 0] = tick_seed
            env.step(act, rand, reward, done, metrics)
            ale_reward = 0
            for i in range(frameskip):
                if tick_rand(tick_seed, i + 1) >= sticky_p:
                    last = req
                n_sticky += last != req
                n_serves += need_fire and last >= 0
                actions = SERVE_ACTION if need_fire else BREAKOUT_ACTION
                ale_reward += ale.act(Action.NOOP if last < 0 else actions[last])
                need_fire = (need_fire and last < 0) or ale.lives() < lives
                lives = ale.lives()
                over = ale.game_over()
                if over:
                    break
            assert ale_reward == reward.item() and over == bool(done.item()), f'seed {seed}: reward/done'
            if not over:
                assert not breakout_mismatch(ale.getRAM()[None].astype(int),
                                             obs_view(env.ram, BREAKOUT_OBS)), seed
    assert n_serves == 5 * len(seeds) and n_sticky > 100, (n_serves, n_sticky)


def test_breakout_sticky_first_frame():
    seeds = [float(np.float32(x)) for x in np.random.RandomState(0).rand(400)]
    sticky = next(s for s in seeds if tick_rand(s, 1) < .25)
    fresh = next(s for s in seeds if tick_rand(s, 1) >= .25)
    _, ale = make_ale('Breakout')
    env, act, rand, reward, done, metrics = make_ours(Breakout, frameskip=1, fire_reset=True,
                                                      repeat_action_probability=.25)
    act[0, 0] = FIRE
    for t in range(200):
        rand[0, 0] = sticky if t == 0 else fresh
        env.step(act, rand, reward, done, metrics)
        assert ale.act(Action.NOOP if t == 0 else Action.FIRE) == reward.item()
        assert not breakout_mismatch(ale.getRAM()[None].astype(int),
                                     obs_view(env.ram, BREAKOUT_OBS)), t + 1
    assert ale.getRAM()[101] != 0  # served, a frame late


def breakout_lockstep(seeds, **kw):  # the bots' seeds; ALE's stays 0
    return lockstep(Breakout, 'Breakout', BREAKOUT_ACTION, [BreakoutBot(s) for s in seeds],
                    [0] * len(seeds), BREAKOUT_OBS, breakout_mismatch, breakout_renderers(),
                    fire_reset=False, **kw)


@cache
def breakout_renderers():
    return renderers(Breakout, rgb=(1, 2), gray=(1, 2, 8), patch_scale=2, patches=(16, 8), embed_dim=4)


class BreakoutBot:  # FIRE after a life loss; 100-500 points: tunnels, speed-ups
    def __init__(self, seed, noops=15):
        self.aim_bot = CoverageBot(np.random.RandomState(seed))
        self.noops = noops
        self.t = 0
        self.lives = 5
        self.need_fire = True

    def __call__(self, ale, ram):
        action = self.aim_bot(ram)
        self.need_fire = self.need_fire or ale.lives() < self.lives
        self.lives = ale.lives()
        if self.t < self.noops:
            action = NOOP
        elif self.need_fire:
            action = FIRE
            self.need_fire = False
        self.t += 1
        return action


class CoverageBot:  # to the ball's landing column (folded off the walls) plus a random aim
    def __init__(self, rng):
        self.rng = rng
        self.aim = 0
        self.prev = None

    def __call__(self, ram):
        if self.rng.rand() < 0.02:
            self.aim = self.rng.randint(-7, 8)
        row = int(ram[101]) + 8
        col = int(ram[99]) - 49
        target = col + self.aim
        if self.prev is not None and ram[101]:
            d_row = row - self.prev[0]
            d_col = col - self.prev[1]
            if d_row > 0 and d_col:
                x = abs(col + d_col * (189 - row) / d_row - 8) % 284
                target = int(8 + (x if x < 142 else 284 - x)) + self.aim
        self.prev = (row, col)
        centre = int(ram[72]) - 47 + 8
        if centre < target - 1:
            return RIGHT
        if centre > target + 1:
            return LEFT
        return NOOP


def breakout_mismatch(ram, obs):  # the ball only until it's lost below row 196
    ale_at = np.stack([ram[..., 101] + 8, ram[..., 99] - 49], -1)
    ale_ball = np.where(ram[..., 101:102] == 0, -1, ale_at)
    our_ball = np.stack([obs['ball_row'], obs['ball_col']], -1).astype(int)
    our_ball = np.where(obs['pre_launch'][..., None] > 0, -1, our_ball)
    live = (ale_ball[..., 0] < 196) | (our_ball[..., 0] < 196)
    same = (~live | (ale_ball == our_ball).all(-1)) & (ram[..., 72] == obs['paddle_raw'])
    score = (1000 * (ram[..., 76] >> 4) + 100 * (ram[..., 76] & 15) + 10 * (ram[..., 77] >> 4)
             + (ram[..., 77] & 15))
    same &= (2 * ram[..., 108] == obs['paddle_w']) & (ram[..., 57] == obs['lives']) & (score == obs['score'])
    our_bricks = (obs['bricks'][..., None] >> np.arange(18)) & 1 == 1
    return ~(same & (ale_bricks(ram) == our_bricks).all((-2, -1)))


def ale_bricks(ram):
    return (ram[..., BRICK_BYTE] >> BRICK_BIT) & 1 == 1


def lockstep(Env, game, actions, bots, seeds, dtype, mismatch, modes, pixels_from=0,
             lag=0, inject=None, stop=None, max_frames=30000, batch=1024, **kw):
    n = len(seeds)
    ales = [make_ale(game, seed)[1] for seed in seeds]
    env, act, rand, reward, done, metrics = make_ours(Env, n, frameskip=1, repeat_action_probability=0, **kw)
    assert dtype.itemsize == env.n_ram_obs_bytes
    length = [max_frames] * n
    stopped = [False] * n  # ended by stop(), so ours never sees a done
    injected = [[False] * n]
    rams = [np.stack([ale.getRAM() for ale in ales])]
    ours = [env.ram.clone()]
    rewards = [np.zeros((2, n))]
    dones = [np.zeros(n)]
    frames, where = [], []  # pixel frames awaiting a batched check, and their (frame, game)
    if pixels_from == 0:
        frames = [ale.getScreenRGB() for ale in ales]
        where = [(0, g) for g in range(n)]
    t = 0
    while t < max_frames and t < max(length) + lag:
        acts = [0] * n
        ale_reward = np.zeros(n)
        injected_t = [False] * n
        for g, ale in enumerate(ales):
            if t >= length[g]:
                continue
            if inject is not None:
                injected_t[g] = inject(t, ale, obs_view(env.ram[g], dtype))
            acts[g] = bots[g](ale, rams[t][g])
            ale_reward[g] = ale.act(actions[acts[g]])
            if ale.game_over() or (stop is not None and stop(t, ale.getRAM())):
                length[g] = t + 1
                stopped[g] = not ale.game_over()
        act[:, 0] = torch.tensor(acts)
        env.step(act, rand, reward, done, metrics)
        t += 1
        rams.append(np.stack([ale.getRAM() for ale in ales]))
        ours.append(env.ram.clone())
        rewards.append(np.stack([ale_reward, reward.numpy()]))
        dones.append(done.numpy().copy())
        injected.append(injected_t)
        for g, ale in enumerate(ales):
            if pixels_from <= t < length[g] and not injected_t[g]:
                frames.append(ale.getScreenRGB())
                where.append((t, g))
        if len(where) >= batch or (where and t >= max(length)):
            our_rams = torch.stack([ours[frame][g] for frame, g in where])
            labels = [f'{game} seed {seeds[g]} frame {frame}' for frame, g in where]
            assert_same_pixels(modes, np.stack(frames), our_rams, labels)
            frames, where = [], []
    ram = np.stack(rams).astype(np.int32)
    obs = obs_view(torch.stack(ours), dtype)
    ale_reward, our_reward = np.stack(rewards, 1)
    our_reward = np.concatenate([our_reward[lag:], np.zeros((lag, n))])
    our_done = np.stack(dones)
    length = np.array(length)
    frame_ids = np.arange(t + 1)[:, None]
    after_reset = frame_ids >= 1
    bad_ram = mismatch(ram, obs) & after_reset & (frame_ids < length)
    if bad_ram.any():
        frame, g = np.argwhere(bad_ram)[0]
        raise AssertionError(f'{game} seed {seeds[g]} frame {frame}: '
                             f'ale ram {ram[frame, g].tolist()} ours {obs[frame, g]}')
    bad_reward = (ale_reward != our_reward) & ~np.array(injected) & after_reset & (frame_ids <= length)
    bad_done = our_done != (frame_ids == length + lag)
    bad_done &= after_reset & (frame_ids <= length + lag) & ~np.array(stopped)
    if (bad_reward | bad_done).any():
        frame, g = np.argwhere(bad_reward | bad_done)[0]
        raise AssertionError(f'{game} seed {seeds[g]} frame {frame}: reward or done differs from ALE')
    return ram, length


def renderers(Env, rgb, gray, patch_scale, patches, embed_dim):  # name -> (env, embed or None)
    out = {}
    for s in rgb:
        out[f'rgb{s}'] = (Env(n_agents=1, device=DEVICE, use_pixels=True, use_rgb=True, pixel_scale=s), None)
    for s in gray:
        out[f'gray{s}'] = (Env(n_agents=1, device=DEVICE, use_pixels=True, pixel_scale=s), None)
    base = out[f'gray{patch_scale}'][0]
    for p in patches:
        out[f'patch{p}'] = (base, frl.PatchEmbed(base, patch_size=p, embed_dim=embed_dim))
    return out


def assert_same_pixels(modes, frames, rams, where):  # vs an agent's view: area average, PatchEmbed
    pix = torch.from_numpy(frames).to(DEVICE).permute(0, 3, 1, 2).float()
    luma = (pix * torch.tensor([.299, .587, .114], device=DEVICE)[:, None, None]).sum(1, keepdim=True)
    obs_ram = rams.to(DEVICE)
    for name, (env, embed) in modes.items():
        ours = env.get_obs(obs_ram, embed=embed)
        if name == 'rgb1':
            bad = (((ours + 1) * 127.5).round() != pix).flatten(1).any(1)
        else:
            s = env.pixel_scale
            h, w = env.pixel_shape[1:]
            img = pix if name.startswith('rgb') else luma
            want = torch.nn.functional.avg_pool2d(img[..., :h * s, :w * s], s) / 127.5 - 1
            tol = 1e-4
            if embed is not None:
                want = embed(want)
                tol = 1e-3
            bad = ((ours - want).abs().flatten(1) > tol).any(1)
        if bad.any():
            raise AssertionError(f'{where[int(bad.nonzero()[0])]}: {name} obs differs from ALE')


def make_ale(game, seed=0):  # its raw interface: gym's step wrapper costs more than the emulation
    env = gym.make(f'ALE/{game}-v5', frameskip=1, repeat_action_probability=0.0)
    env.reset(seed=seed)
    return env, env.unwrapped.ale


def make_ours(Env, n_agents=1, **kw):  # the env and its step buffers: act, rand, reward, done, metrics
    env = Env(n_agents=n_agents, device='cpu', **({'use_pixels': False} | kw))  # RAM obs unless asked
    env.reset(torch.zeros(n_agents, 1))
    act = torch.zeros(n_agents, 1)
    rand = torch.zeros(n_agents, 1)
    reward = torch.zeros(n_agents)
    done = torch.zeros(n_agents, dtype=torch.int8)
    metrics = torch.zeros(env.n_env_metrics, n_agents)
    return env, act, rand, reward, done, metrics


def obs_view(rams, dtype):  # EnvObsRam of each [..., ram_stride] uint8 row, a writable view
    return rams[..., :dtype.itemsize].numpy().view(dtype)[..., 0]
