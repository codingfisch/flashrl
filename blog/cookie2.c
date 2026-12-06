#include <math.h>
#include <time.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>

typedef int8_t  i8;
typedef uint8_t u8;
typedef int32_t i32;
typedef float   f32;

#ifndef N_HIDDEN
#define N_HIDDEN 32
#endif
#ifndef N_STEPS
#define N_STEPS 32
#endif
#ifndef USE_PIXELS
#define USE_PIXELS 0
#endif
#define N_ACTS 5
#define SIZE_X 8
#define SIZE_Y 8
#define N_OBS  (USE_PIXELS ? SIZE_X * SIZE_Y : 4)

#define W0_SIZE  (N_OBS * N_HIDDEN)
#define B0_SIZE  N_HIDDEN
#define W_SIZE   (W0_SIZE + N_HIDDEN * (N_ACTS + 1))
#define B_SIZE   (B0_SIZE + N_ACTS + 1)
#define NET_SIZE (W_SIZE + B_SIZE)

static f32 uniform(void) { return (f32)rand() / (f32)RAND_MAX; }

void set_rand_uniform(i32 n, f32 *values) {
    for (i32 i = 0; i < n; i++) values[i] = uniform();
}

typedef struct { i32 agent_x, agent_y, cookie_x, cookie_y, time; } Ram;

typedef struct { i32 n_agents; Ram *ram; } Env;

static void env_reset(Ram *ram, f32 *rands) {
    ram->time = 0;
    ram->agent_x = SIZE_X / 2 - 1;
    ram->agent_y = SIZE_Y / 2 - 1;
    i32 cell = (i32)(rands[0] * (SIZE_X * SIZE_Y));
    if (cell == SIZE_X * SIZE_Y) cell--;
    ram->cookie_x = cell % SIZE_X;
    ram->cookie_y = cell / SIZE_X;
    if (ram->agent_x == ram->cookie_x && ram->agent_y == ram->cookie_y)
        ram->cookie_x--;
}

static void env_step(Ram *ram, f32 *rands, u8 act, f32 *reward, i8 *done) {
    i32 x = ram->agent_x, y = ram->agent_y;
    if      (act == 1) x--;
    else if (act == 2) x++;
    else if (act == 3) y--;
    else if (act == 4) y++;
    i8 won      = (x == ram->cookie_x && y == ram->cookie_y);
    i8 off_grid = (x >= SIZE_X || y >= SIZE_Y || x < 0 || y < 0);
    done[0] = won || off_grid || ram->time > SIZE_X;
    if (done[0]) {
        reward[0] = won ? 1 : -1;
        env_reset(ram, rands);
    } else {
        reward[0] = 0;
        ram->time++;
        ram->agent_x = x;
        ram->agent_y = y;
    }
}

void reset(Env env, f32 *rands) {
    for (i32 i = 0; i < env.n_agents; i++) env_reset(&env.ram[i], &rands[i]);
}

typedef struct { f32 *w, *b, *dw, *db; } Net;

void init_net(Net net) {
    for (i32 i = 0; i < W0_SIZE; i++)      net.w[i] = (2.f * uniform() - 1) / sqrtf((f32)N_OBS);
    for (i32 i = W0_SIZE; i < W_SIZE; i++) net.w[i] = (2.f * uniform() - 1) / sqrtf((f32)N_HIDDEN);
    for (i32 i = 0; i < B_SIZE; i++)       net.b[i] = 0.f;
}

static void get_obs(Ram *ram, f32 *input) {
    if (USE_PIXELS) {
        for (i32 i = 0; i < N_OBS; i++) input[i] = 0.f;
        input[ram->cookie_y * SIZE_X + ram->cookie_x] = 2.f;
        input[ram->agent_y * SIZE_X + ram->agent_x] = 1.f;
    } else {
        input[0] = 2.f * (f32)ram->agent_x  / (f32)SIZE_X - 1.f;
        input[1] = 2.f * (f32)ram->agent_y  / (f32)SIZE_Y - 1.f;
        input[2] = 2.f * (f32)ram->cookie_x / (f32)SIZE_X - 1.f;
        input[3] = 2.f * (f32)ram->cookie_y / (f32)SIZE_Y - 1.f;
    }
}

static void layer_forward(f32 *w, f32 *b, f32 *input, f32 *output, i32 n_input, i32 n_output) {
    for (i32 i = 0; i < n_output; i++) {
        output[i] = b[i];
        for (i32 j = 0; j < n_input; j++) output[i] += input[j] * w[i * n_input + j];
    }
}

static void log_softmax(f32 *out, f32 *logp) {
    f32 logsumexp = 0.f;
    for (i32 i = 0; i < N_ACTS; i++) logsumexp += expf(out[i]);
    logsumexp = logf(logsumexp);
    for (i32 i = 0; i < N_ACTS; i++) logp[i] = out[i] - logsumexp;
}

static u8 sample(f32 *logp, f32 r) {
    f32 cumsum = 0.f;
    for (i32 i = 0; i < N_ACTS; i++) {
        if (r <= (cumsum += expf(logp[i]))) return i;
    }
    return N_ACTS - 1;
}

typedef struct {
    i32  rand_roll;
    i32  bs;
    Ram *ram;
    u8  *act;
    f32 *reward;
    i8  *done;
    f32 *value;
    f32 *act_rand;
    f32 *env_rand;
    f32 *adv;
} Buffers;

void rollout(Env env, Net net, Buffers *bufs) {
    f32 input[N_OBS], hidden[N_HIDDEN], output[N_ACTS + 1], logp[N_ACTS];
    i32 rand_size = env.n_agents * N_STEPS;
    i32 roll = bufs->rand_roll % rand_size;
    for (i32 s = 0; s < N_STEPS; s++) {
        for (i32 i = 0; i < env.n_agents; i++) {
            i32 idx = s * env.n_agents + i;
            i32 rand_idx = (idx + rand_size - roll) % rand_size;
            Ram *ram = &env.ram[i];
            bufs->ram[idx] = *ram;
            get_obs(ram, input);
            layer_forward(net.w, net.b, input, hidden, N_OBS, N_HIDDEN);
            for (i32 j = 0; j < N_HIDDEN; j++) hidden[j] = hidden[j] < 0.f ? 0.f : hidden[j];
            layer_forward(&net.w[W0_SIZE], &net.b[B0_SIZE], hidden, output, N_HIDDEN, N_ACTS + 1);
            bufs->value[idx] = output[N_ACTS];
            log_softmax(output, logp);
            u8 act = sample(logp, bufs->act_rand[rand_idx]);
            bufs->act[idx] = act;
            env_step(ram, &bufs->env_rand[rand_idx], act, &bufs->reward[idx], &bufs->done[idx]);
        }
    }
    bufs->rand_roll++;
}

void gae(i32 n_agents, f32 *reward, i8 *done, f32 *value, f32 *adv, f32 gamma, f32 lambda) {
    for (i32 i = 0; i < n_agents; i++) {
        i32 idx = (N_STEPS - 1) * n_agents + i;
        adv[idx] = reward[idx] - value[idx];
    }
    for (i32 s = N_STEPS - 2; s >= 0; s--) {
        for (i32 i = 0; i < n_agents; i++) {
            i32 idx = s * n_agents + i;
            i32 not_done = 1 - done[idx];
            f32 delta = reward[idx] + gamma * value[idx + n_agents] * not_done - value[idx];
            adv[idx] = delta + gamma * lambda * not_done * adv[idx + n_agents];
        }
    }
}

void backward(Net net, Buffers bufs, f32 entropy_coef, f32 value_coef) {
    f32 adv_mean = 0.f;
    for (i32 i = 0; i < bufs.bs; i++) adv_mean += bufs.adv[i] / (f32)bufs.bs;
    f32 adv_var = 0.f;
    for (i32 i = 0; i < bufs.bs; i++) {
        f32 diff = bufs.adv[i] - adv_mean;
        adv_var += diff * diff;
    }
    f32 adv_std = sqrtf(adv_var / (f32)(bufs.bs - 1));
    f32 input[N_OBS], hidden[N_HIDDEN], output[N_ACTS], logp[N_ACTS];
    for (i32 i = 0; i < bufs.bs; i++) {
        get_obs(bufs.ram, input);
        layer_forward(net.w, net.b, input, hidden, N_OBS, N_HIDDEN);
        for (i32 j = 0; j < N_HIDDEN; j++) hidden[j] = hidden[j] < 0.f ? 0.f : hidden[j];
        layer_forward(&net.w[W0_SIZE], &net.b[B0_SIZE], hidden, output, N_HIDDEN, N_ACTS);
        log_softmax(output, logp);
        f32 entropy = 0.f;
        for (i32 j = 0; j < N_ACTS; j++) entropy -= expf(logp[j]) * logp[j];
        f32 adv = bufs.adv[0];
        f32 adv_normed = (adv - adv_mean) / (adv_std + 1e-8f);
        f32 dhidden[N_HIDDEN] = {0};
        for (i32 j = 0; j <= N_ACTS; j++) {
            f32 dloss;
            if (j < N_ACTS) {
                f32 p = expf(logp[j]);
                f32 dentropy = -entropy_coef * p * (logp[j] + entropy);
                dloss = -adv_normed * ((j == bufs.act[0] ? 1.f : 0.f) - p) - dentropy;
            } else {
                dloss = -value_coef * adv;
            }
            for (i32 k = 0; k < N_HIDDEN; k++) {
                net.dw[W0_SIZE + j * N_HIDDEN + k] += dloss * hidden[k] / bufs.bs;
                dhidden[k] += dloss * net.w[W0_SIZE + j * N_HIDDEN + k];
            }
            net.db[B0_SIZE + j] += dloss / bufs.bs;
        }
        for (i32 j = 0; j < N_HIDDEN; j++) {
            f32 dh = (hidden[j] > 0.f) ? dhidden[j] : 0.f;
            for (i32 k = 0; k < N_OBS; k++) net.dw[j * N_OBS + k] += dh * input[k] / bufs.bs;
            net.db[j] += dh / bufs.bs;
        }
        bufs.ram++;
        bufs.act++;
        bufs.adv++;
    }
}

typedef struct {
    f32 lr, beta1, beta2, eps;
    i32 t;
    f32 *m, *v;
} Adam;

void adam_step(Adam adam, Net net) {
    f32 bc1 = 1 - pow(adam.beta1, adam.t);
    f32 bc2 = 1 - pow(adam.beta2, adam.t);
    for (i32 i = 0; i < NET_SIZE; i++) {
        f32 grad = net.dw[i];
        adam.m[i] = adam.beta1 * adam.m[i] + (1 - adam.beta1) * grad;
        adam.v[i] = adam.beta2 * adam.v[i] + (1 - adam.beta2) * grad * grad;
        f32 m_hat = adam.m[i] / bc1;
        f32 v_hat = adam.v[i] / bc2;
        f32 update = adam.lr * m_hat / (sqrtf(v_hat) + adam.eps);
        net.w[i] -= update;
        net.dw[i] = 0.f;
    }
}

int main() {
    srand(42);
    i32 n_agents = 4096, n_epochs = 40;
    f32 lr = .1, gamma = .99, lambda = .95, entropy_coef = .01, value_coef = .5;
    f32 beta1 = .9, beta2 = .999, eps = 1e-8;
    i32 bs = n_agents * N_STEPS;

    Env env = {.n_agents=n_agents,
               .ram =(Ram *)calloc(n_agents, sizeof(Ram))};
    Net net = {.w =(f32 *)calloc(NET_SIZE, sizeof(f32)),
               .dw=(f32 *)calloc(NET_SIZE, sizeof(f32))};
    net.b = &net.w[W_SIZE]; net.db = &net.dw[W_SIZE];
    init_net(net);
    Adam adam = {.lr=lr, .beta1=beta1, .beta2=beta2, .eps=eps, .t=0,
                 .m=(f32 *)calloc(NET_SIZE, sizeof(f32)),
                 .v=(f32 *)calloc(NET_SIZE, sizeof(f32))};
    Buffers bufs = {.rand_roll=0, .bs=bs,
                    .ram     =(Ram *)calloc(bs, sizeof(Ram)),
                    .act     =(u8  *)calloc(bs, sizeof(u8)),
                    .reward  =(f32 *)calloc(bs, sizeof(f32)),
                    .done    =(i8  *)calloc(bs, sizeof(i8)),
                    .value   =(f32 *)calloc(bs, sizeof(f32)),
                    .act_rand=(f32 *)calloc(bs, sizeof(f32)),
                    .env_rand=(f32 *)calloc(bs, sizeof(f32)),
                    .adv     =(f32 *)calloc(bs, sizeof(f32))};
    set_rand_uniform(bs, bufs.act_rand);
    set_rand_uniform(bs, bufs.env_rand);

    reset(env, bufs.env_rand);
    for (i32 epoch = 0; epoch < n_epochs; epoch++) {
        clock_t t0 = clock();
        rollout(env, net, &bufs);
        gae(n_agents, bufs.reward, bufs.done, bufs.value, bufs.adv, gamma, lambda);
        backward(net, bufs, entropy_coef, value_coef);
        adam.t++;
        adam_step(adam, net);
        f32 reward = 0.f;
        for (i32 i = 0; i < bs; i++) reward += bufs.reward[i] / (f32)bs;
        f32 sps = (f32)bs / ((f32)(clock() - t0) / CLOCKS_PER_SEC);
        i32 progress = 100 * (epoch + 1) / n_epochs;
        printf("\r%.1fM steps/s | reward: %.3f: %3d%%|%-10.*s| %d/%d ", sps / 1e6f, reward,
               progress, progress / 10, "##########", epoch + 1, n_epochs);
        fflush(stdout);
    }
    printf("\n");
    return 0;
}
