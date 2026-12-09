# Pong from pixels with the tools of 2016: numpy only, on the CPU, like Karpathy's pong_pg.py
# The env is flashrl's AtariPong (atari_pong.h) in numpy, pong_numpy_check.py checks it step by step
import sys
import numpy as np
from time import perf_counter
N_AGENTS, N_STEPS, N_EPOCHS, N_HIDDEN, LR = 128, 256, 1000, 64, .002  # pong.py's CPU variant (run_flashrl.py)
GAMMA, LAMBDA, ENTROPY_COEF, VALUE_COEF, WIN_SCORE, STICKY = .99, .98, .01, .5, 21, .25
SCALE, PATCH, EMBED_DIM = 4, 8, 8  # 210x160 -> 52x40 gray cells -> 6x5 patches of 8 DCT coefficients
F32 = np.float32
ROM_Y = np.array([37] * 14 + [39, 41, 43, 45, 47, 49, 51, 53, 53, 57, 59, 59, 63, 65, 65, 67, 71, 71, 73, 77, 77, 79,
                 81, 83, 85, 87, 89, 91, 93, 95, 97, 99, 101, 103, 105, 105, 109, 111, 111, 113, 117, 117, 119, 123,
                 123, 125, 127, 129, 131, 133, 135, 137, 139, 141, 143, 145, 147, 149, 151, 151, 155, 157, 157, 161,
                 163, 163, 165, 169, 169, 171, 173, 175, 177, 179, 181, 183, 185, 187, 189, 191, 193, 195, 197, 197,
                 201, 203, 203], np.int32)  # the paddle knob's ROM y
GLYPHS = ['### .#. ### ### #.# ### #.. ### ### ###', '#.# .#. ..# ..# #.# #.. #.. ..# #.# #.#',
          '#.# .#. ### .## ### ### ### ..# ### ###', '#.# .#. #.. ..# ..# ..# #.# ..# #.# ..#',
          '### .#. ### ### ..# ### ### ..# ### ..#']
GRAY = {k: F32(.299) * F32(r) + F32(.587) * F32(g) + F32(.114) * F32(b) for k, (r, g, b) in
        {'field': (144, 72, 17), 'white': (236, 236, 236), 'left': (213, 130, 74), 'right': (92, 186, 92)}.items()}
FIELD = GRAY['field']
STATE = ['ball_row', 'ball_col', 'vel_row', 'vel_col', 'paddle_left',  # f32, then i32: atari_pong.h's EnvRam
         'rom_y_right', 'score_left', 'score_right', 'phase', 'kernel_pot', 'parity', 'last_act', 'bot_tick', 'knob']


def rom_y(row, dy):
    return (row + F32(dy + .5)).astype(np.int32)


def paddle_row_right(y):  # one lower on odd ROM y
    return np.clip(y - F32(6.5) + (y & 1), F32(31.5), F32(197.5)).astype(F32)


def tick_rand(seed, i):  # atari_pong.h's hash: one rand per step makes the sticky draws of all its frames
    with np.errstate(over='ignore'):
        h = (seed * F32(16777216)).astype(np.uint32) + np.uint32(0x9E3779B9 * (i + 1) & 0xFFFFFFFF)
        h ^= h >> 16
        h *= np.uint32(0x7feb352d)
        h ^= h >> 15
        h *= np.uint32(0x846ca68b)
        h ^= h >> 16
    return (h >> 8).astype(F32) * F32(1 / 16777216)


class Pong:  # n games at once: every if of atari_pong.h's tick becomes a np.where
    def __init__(self, n):
        self.s = {k: np.zeros(n, F32 if i < 5 else np.int32) for i, k in enumerate(STATE)}
        self.reset(np.ones(n, bool))

    def reset(self, mask):
        init = {'ball_row': 114, 'ball_col': 79, 'vel_row': 1, 'vel_col': -1, 'paddle_left': 14.5,
                'rom_y_right': ROM_Y[50], 'score_left': 0, 'score_right': 0, 'phase': 59, 'kernel_pot': 110,
                'parity': 1, 'last_act': 0, 'bot_tick': 6, 'knob': 50}
        for k, v in init.items(): self.s[k][mask] = v

    def tick(self, act):  # one raw frame
        s = self.s
        rom_y_right, rom_y_left = s['rom_y_right'].copy(), rom_y(s['paddle_left'], 7)
        was_serving = s['phase'] > 0
        s['phase'] -= was_serving
        s['bot_tick'] = (s['bot_tick'] + 1) & 7
        awake = s['bot_tick'] != 0  # the bot moves on 7 of 8 ticks
        serve = was_serving & (s['phase'] == 0)
        lead = np.where(awake, 2 * s['vel_row'], F32(0))
        hide = (s['phase'] > 0) & awake
        s['paddle_left'] = np.where(serve, s['ball_row'] + F32(7) + lead,
                                    np.where(hide, np.maximum(s['paddle_left'] - F32(2), F32(-7)), s['paddle_left']))
        prev_knob = s['knob']
        s['knob'] = np.clip(prev_knob + 3 * ((act == 2).astype(np.int32) - (act == 1)), 0, 100)
        s['rom_y_right'] = np.where(s['parity'] == 0, (rom_y_right + ROM_Y[prev_knob] + 1) >> 1, rom_y_right)
        s['parity'] ^= 1
        s['kernel_pot'] = np.where(s['parity'] == 1, 110, ROM_Y[s['knob']] + 1)
        prev_row, prev_vel_row, prev_col = s['ball_row'], s['vel_row'], s['ball_col']
        moving = s['phase'] == 0
        row = np.where(moving, prev_row + prev_vel_row, prev_row)
        col = np.where(moving, prev_col + s['vel_col'], prev_col)
        top, bottom = moving & (prev_row <= 31), moving & (prev_row >= 192)
        row = np.where(top, prev_row + np.abs(prev_vel_row) + F32(1), row)
        row = np.where(bottom, prev_row - np.abs(prev_vel_row) - F32(1), row)
        vel_row = np.where(bottom & (prev_vel_row > 0), -prev_vel_row, prev_vel_row)
        vel_row = np.where(top, np.abs(prev_vel_row), vel_row)
        ball_y = rom_y(prev_row, 14)
        free = moving & ~top & ~bottom  # the wall wins a corner tick outright
        odd, dy_right, dy_left = rom_y_right & 1, ball_y - rom_y_right, ball_y - rom_y_left
        hit_right = free & (prev_col >= 139) & (prev_col <= 143) & (dy_right >= odd - 2) & (dy_right <= odd + 15)
        hit_left = free & ~hit_right & (prev_col >= 15) & (prev_col <= 19) & (dy_left >= -4) & (dy_left <= 14)
        hit = hit_right | hit_left
        dy = ((6 + np.where(hit_right, rom_y_right, rom_y_left) - ball_y) & 0x3F) >> 1
        dy = np.where(dy >= 0x10, dy | ~0x1F, dy)  # sign-extends the 5 bits
        vel_col = np.where(hit_right, -np.abs(s['vel_col']), np.where(hit_left, np.abs(s['vel_col']), s['vel_col']))
        vel_row = np.where(hit, (-dy >> 1).astype(F32), vel_row)
        col = np.where(hit, prev_col + vel_col, col)
        row = np.where(hit, prev_row + vel_row, row)
        gap = row + F32(7) - s['paddle_left']
        step = F32(2) * ((gap > .5).astype(F32) - (gap < -.5))
        step = np.where(s['phase'] == -2, F32(-2), step)  # hides before the point
        nxt = s['paddle_left'] + step
        step = np.where(((step > 0) & (nxt > 199)) | ((step < 0) & (nxt < 37)), -step, step)
        s['paddle_left'] = np.where(~was_serving & awake, s['paddle_left'] + step, s['paddle_left'])
        parked, point = s['phase'] == -1, s['phase'] == -2
        bot_scored = col >= 156
        s['score_left'] += point & bot_scored
        s['score_right'] += point & ~bot_scored
        reward = np.where(point, np.where(bot_scored, F32(-1), F32(1)), F32(0))
        park = ~parked & ~point & (bot_scored | (col <= 3))
        s['ball_row'] = np.where(point, F32(114), row)
        s['ball_col'] = np.where(point, F32(79), np.where(park, np.where(bot_scored, F32(156), F32(3)), col))
        s['vel_col'] = np.where(point, np.where(bot_scored, F32(1), F32(-1)), np.where(park, F32(0), vel_col))
        s['vel_row'] = np.where(point, np.where(vel_row >= 0, F32(1), F32(-1)), vel_row)
        s['phase'] = np.where(point, 62, np.where(parked, -2, np.where(park, -1, s['phase'])))
        return reward

    def step(self, act, rand):  # frameskip 4, sticky actions; a game won mid-step ticks on until its reset
        s, reward = self.s, np.zeros(len(act), F32)
        for i in range(4):
            s['last_act'] = np.where(tick_rand(rand, i + 1) >= F32(STICKY), act, s['last_act'])
            reward += self.tick(s['last_act'])
        done = np.maximum(s['score_left'], s['score_right']) >= WIN_SCORE
        points = np.where(done, (s['score_right'] - s['score_left']).astype(F32), F32(np.nan))
        self.reset(done)
        return reward, done, points

    def boxes(self):  # (n, 11, 4) [row0, row1, col0, col1) frame boxes with their (11,) gray deltas
        s = self.s
        def kernel_cycles(x0): return np.where(x0 > s['kernel_pot'], 3, 5) + np.where(
            (x0 - s['rom_y_right']).astype(np.uint32) <= 15, 3, 4)

        def enabl_pixel(ball_y, off):  # the TIA's ball start pixel on its first/last line
            x0 = ball_y + (3 if off else -1)
            bot = np.where((x0 + 2 - rom_y(s['paddle_left'], 7)).astype(np.uint32) <= 15, 3, 4)
            return np.where(ball_y & 1, 3 * (56 + kernel_cycles(x0) + bot) - 68,
                            3 * (66 + kernel_cycles(ball_y + (4 if off else 0))) - 67).astype(F32)
        row, col = s['ball_row'], s['ball_col']
        row_max = np.where(s['phase'] > 0, F32(34), F32(194))  # hidden ball: empty boxes
        ball_y = rom_y(row, 14)
        top_col0 = np.clip(enabl_pixel(ball_y, 0), col, col + F32(2))
        bottom_col1 = np.clip(enabl_pixel(ball_y, 1), col, col + F32(2))
        ball = [[row - F32(1), row, top_col0, col + F32(2)], [row, row + F32(3), col, col + F32(2)],
                [row + F32(3), row + F32(4), col, bottom_col1]]
        ball = [[np.clip(r0, F32(34), row_max), np.clip(r1, F32(34), row_max), c0, c1] for r0, r1, c0, c1 in ball]
        paddles = []
        for paddle_row, col0 in [(s['paddle_left'], 16), (paddle_row_right(s['rom_y_right']), 140)]:
            top = (paddle_row + F32(.5)).astype(np.int32) - 8
            paddles.append([np.maximum(top, 34).astype(F32), np.minimum(top + 16, 194).astype(F32),
                            np.full_like(row, col0), np.full_like(row, col0 + 4)])
        overlaps = [[np.maximum(p[0], b[0]), np.minimum(p[1], b[1]), np.maximum(p[2], b[2]), np.minimum(p[3], b[3])]
                    for p in paddles for b in ball]  # the ball in front
        deltas = [GRAY['white'] - FIELD] * 3 + [GRAY['left'] - FIELD, GRAY['right'] - FIELD] + \
                 [FIELD - GRAY['left']] * 3 + [FIELD - GRAY['right']] * 3
        return np.stack([np.stack(b, -1) for b in ball + paddles + overlaps], 1), np.array(deltas, F32)


def dct_basis():  # (keep, patch): PatchEmbed's 2D DCT basis is separable, rows u_k x cols v_k
    idx = np.arange(PATCH)
    D = np.cos(np.pi * idx[:, None] * (2 * idx[None, :] + 1) / (2 * PATCH))
    D[0] /= PATCH ** .5
    D[1:] *= (2 / PATCH) ** .5
    ii, jj = idx.repeat(PATCH), np.tile(idx, PATCH)
    order = (ii + jj).argsort(kind='stable')[:EMBED_DIM]
    return D[ii[order]].astype(F32), D[jj[order]].astype(F32)


DCT_ROWS, DCT_COLS = dct_basis()
N_PH, N_PW = 210 // SCALE // PATCH, 160 // SCALE // PATCH  # cells past the last whole patch are cut


def cover(lo, hi, n):  # (..., n * PATCH): frame pixels of [lo, hi) in each cell, 1D
    edges = np.arange(n * PATCH + 1, dtype=F32) * SCALE
    return np.clip(np.minimum(hi[..., None], edges[1:]) - np.maximum(lo[..., None], edges[:-1]), 0, None)


def embed_boxes(boxes, deltas):  # sum of delta * box in DCT space: a box's cell coverage is rows x cols
    rows = cover(boxes[..., 0], boxes[..., 1], N_PH).reshape(*boxes.shape[:-1], N_PH, PATCH) @ DCT_ROWS.T
    cols = cover(boxes[..., 2], boxes[..., 3], N_PW).reshape(*boxes.shape[:-1], N_PW, PATCH) @ DCT_COLS.T
    rows = rows * (deltas / F32(SCALE * SCALE * 127.5))[:, None, None]
    out = rows.swapaxes(-3, -1) @ np.moveaxis(cols, -1, -3)  # (..., k, i, b) @ (..., k, b, j): 2.6x einsum's speed
    return np.moveaxis(out, -3, -1).reshape(*boxes.shape[:-2], -1)


def static_embeds():  # the screen without ball and paddles, and one table of score digits per side
    boxes = np.array([[0, 210, 0, 160], [24, 34, 0, 160], [194, 210, 0, 160], [0, 1, 0, 8]], F32)
    deltas = np.array([FIELD - F32(127.5), GRAY['white'] - FIELD, GRAY['white'] - FIELD, -FIELD], F32)
    background = embed_boxes(boxes, deltas)
    scores = np.zeros((2, WIN_SCORE + 1, len(background)), F32)
    for side, (col0, gray) in enumerate([(20, GRAY['left']), (100, GRAY['right'])]):
        for score in range(WIN_SCORE + 1):
            digits = [(score % 10, col0 + 16)] + ([(score // 10, col0)] if score >= 10 else [])
            boxes = np.array([[1 + 4 * i, 5 + 4 * i, c0 + 4 * j, c0 + 4 + 4 * j] for d, c0 in digits
                              for i in range(5) for j in range(3) if GLYPHS[i][4 * d + j] == '#'], F32)
            scores[side, score] = embed_boxes(boxes, np.full(len(boxes), gray - FIELD, F32))
    return background, scores


BACKGROUND, SCORES = static_embeds()


def get_obs(env):
    return BACKGROUND + SCORES[0, env.s['score_left']] + SCORES[1, env.s['score_right']] + embed_boxes(*env.boxes())


class Net:  # obs norm -> linear -> relu -> linear: 3 logits + value, pong.py's MLP with torch's layout and init
    def __init__(self, n_obs, rng):
        self.w0, self.b0 = (F32(n_obs ** -.5) * (2 * rng.random(s, F32) - 1) for s in [(N_HIDDEN, n_obs), N_HIDDEN])
        self.w1, self.b1 = (F32(N_HIDDEN ** -.5) * (2 * rng.random(s, F32) - 1) for s in [(4, N_HIDDEN), 4])
        self.norm_w, self.norm_b = np.ones(n_obs, F32), np.zeros(n_obs, F32)
        self.mean, self.var, self.n_norm = np.zeros(n_obs, F32), np.ones(n_obs, F32), 0
        self.mats, self.vecs = [self.w0, self.w1], [self.b0, self.b1, self.norm_w, self.norm_b]

    def __call__(self, obs):  # also returns what backward needs
        x_hat = (obs - self.mean) / np.sqrt(self.var + F32(1e-5))
        h = np.maximum((x_hat * self.norm_w + self.norm_b) @ self.w0.T + self.b0, 0)
        return h @ self.w1.T + self.b1, (x_hat, h)

    def backward(self, obs, act, adv, ret, entropy_coef):  # A2C loss grads by hand, like Karpathy's
        out, (x_hat, h) = self(obs)
        logits = out[:, :3] - out[:, :3].max(1, keepdims=True)
        logp = logits - np.log(np.exp(logits).sum(1, keepdims=True))
        p = np.exp(logp)
        entropy = -(p * logp).sum(1, keepdims=True)
        adv_norm = (adv - adv.mean()) / (adv.std(ddof=1) + F32(1e-8))
        dlogits = adv_norm[:, None] * (p - np.eye(3, dtype=F32)[act]) + entropy_coef * p * (logp + entropy)
        dout = np.concatenate([dlogits, VALUE_COEF * (out[:, 3:] - ret[:, None])], 1) / F32(len(obs))
        dh = (dout @ self.w1) * (h > 0)
        dx = dh @ self.w0
        x = x_hat * self.norm_w + self.norm_b
        return [dh.T @ x, dout.T @ h], [dh.sum(0), dout.sum(0), (dx * x_hat).sum(0), dx.sum(0)]

    def update_norm(self, obs):  # after backward, a running mean of the batches' stats
        self.n_norm += 1
        self.mean += (obs.mean(0) - self.mean) / F32(self.n_norm)
        self.var += (obs.var(0, ddof=1) - self.var) / F32(self.n_norm)


ANVIL2_MAPS = [(3.923798038567, -6.095026865488, 3.905234618423), (3.278126713798, -3.328923386476, 0.989127286973),
               (3.505298394150, -5.137358782410, 1.968325560615), (2.815058591845, -3.685181239622, 1.417196497642),
               (2.245503932403, -2.443826979899, 0.963091710461), (2.256537145403, -2.166840097229, 0.929501253245)]


class Anvil2Adam:  # ANVIL2 (modded-nanogpt's record optimizer) on matrices, Adam on vectors
    def __init__(self, net, b1=.9, b2=.999, eps=1e-5):
        self.net, self.b1, self.b2, self.eps, self.t = net, b1, b2, eps, 0
        self.vel = [np.zeros((2, *w.shape), F32) for w in net.mats]
        self.lane = [np.zeros((len(w), 1) if w.shape[0] >= w.shape[1] else (1, w.shape[1]), F32) for w in net.mats]
        self.m, self.v = [np.zeros_like(p) for p in net.vecs], [np.zeros_like(p) for p in net.vecs]

    def step(self, mat_grads, vec_grads, lr):
        beta = .85 + min(1, self.t / 240) * (.93 - .85)
        fast_beta, fast_weight = (.85, .4385) if self.t >= 514 else (beta, 1.)
        for w, g, vel, lane in zip(self.net.mats, mat_grads, self.vel, self.lane):
            vel[0] += (g - vel[0]) * F32(1 - fast_beta)
            vel[1] += (g - vel[1]) * F32(1 - .98)
            x = g + (fast_weight * vel[0] + (1 - fast_weight) * vel[1] - g) * F32(beta)
            rows, cols = x.shape
            if rows > cols: x = x.T
            x = x / (np.linalg.norm(x) * F32(1.05) + F32(1e-6))
            for a, b, c in ANVIL2_MAPS:  # polynomial maps toward the nearest orthogonal matrix
                A = x @ x.T
                x = F32(a) * x + (F32(b) * A + F32(c) * A @ A) @ x
            if rows > cols: x = x.T
            axis = 1 if rows >= cols else 0
            power = np.square(x).mean(axis, keepdims=True)
            lane += (power - lane) * F32(1 - .9)
            gain = 1 / np.sqrt(np.maximum(lane, F32(1e-10)))
            pre = np.sqrt((power * x.shape[axis]).sum())
            post = np.sqrt((power * x.shape[axis] * gain ** 2).sum())
            w -= x * gain * (pre / max(post, F32(1e-10))) * F32(lr * max(rows, cols) ** .5)
        self.t += 1
        for p, g, m, v in zip(self.net.vecs, vec_grads, self.m, self.v):
            m += (g - m) * F32(1 - self.b1)
            v += (g * g - v) * F32(1 - self.b2)
            m_hat, v_hat = m / F32(1 - self.b1 ** self.t), v / F32(1 - self.b2 ** self.t)
            p -= F32(lr) * m_hat / (np.sqrt(v_hat) + F32(self.eps))


def gae(reward, value, done):
    coef = F32(GAMMA * LAMBDA) * (1 - done)
    adv = reward - value
    adv[:-1] += coef[:-1] * value[1:] / F32(LAMBDA)
    for t in range(len(adv) - 2, -1, -1):
        adv[t] += coef[t] * adv[t + 1]
    return adv


def schedule(p, lr, entropy_coef, end=.5, cooldown=.2):  # lr and entropy anneal to half, lr then cools to 0
    f = 1 + (end - 1) * p
    return lr * f * min(1, (1 - p) / cooldown), entropy_coef * f


def train(seed=1, log=True):
    rng = np.random.default_rng(seed)
    env = Pong(N_AGENTS)
    net = Net(len(BACKGROUND), rng)
    opt = Anvil2Adam(net)
    obs = np.zeros((N_STEPS, N_AGENTS, len(BACKGROUND)), F32)
    act, value, reward, done = (np.zeros((N_STEPS, N_AGENTS), t) for t in (np.int64, F32, F32, F32))
    history, t0 = [], perf_counter()
    for epoch in range(N_EPOCHS):
        lr, entropy_coef = schedule(epoch / N_EPOCHS, LR, ENTROPY_COEF)
        points = []
        for t in range(N_STEPS):
            obs[t] = get_obs(env)
            out, _ = net(obs[t])
            p = np.exp(out[:, :3] - out[:, :3].max(1, keepdims=True))
            cdf = p.cumsum(1) / p.sum(1, keepdims=True)
            act[t] = (cdf[:, :2] < rng.random((N_AGENTS, 1), F32)).sum(1)
            value[t] = out[:, 3]
            reward[t], d, pts = env.step(act[t], rng.random(N_AGENTS, F32))
            done[t] = d
            points.extend(pts[d])
        adv = gae(reward, value, done)
        flat_obs = obs.reshape(-1, obs.shape[-1])
        grads = net.backward(flat_obs, act.ravel(), adv.ravel(), (value + adv).ravel(), F32(entropy_coef))
        net.update_norm(flat_obs)
        opt.step(*grads, lr)
        history.append((perf_counter() - t0, np.mean(points) if points else np.nan))
        if log and epoch % 10 == 9:
            sps = N_AGENTS * N_STEPS * (epoch + 1) / history[-1][0]
            print(f'epoch {epoch + 1:4d}  {history[-1][0]:6.1f} s  {sps / 1e3:5.1f}k steps/s  '
                  f'points {np.nanmean([h[1] for h in history[-10:]]):+5.1f}', flush=True)
    return history


if __name__ == '__main__':
    history = train(int(sys.argv[1]) if len(sys.argv) > 1 else 1)
    final = np.nanmean([h[1] for h in history[-len(history) // 10:]])
    to_13 = next((s for s, points in history if points >= 13), np.inf)  # Karpathy's video score
    print(f'+13 points after {to_13:.0f} s, final points {final:+.1f} (mean of the last 10% of epochs) '
          f'after {history[-1][0]:.0f} s')
