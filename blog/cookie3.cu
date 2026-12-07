#include <stdio.h>
#include <stdint.h>
#include <curand_kernel.h>

typedef int8_t  i8;
typedef uint8_t u8;
typedef int32_t i32;
typedef float   f32;

#define WARP_SIZE 32
#ifndef N_HIDDEN
#define N_HIDDEN 32
#endif
#ifndef N_STEPS
#define N_STEPS 32
#endif
#define N_ACCUMS 2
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

__global__ void set_rand(i32 n, f32 *values, unsigned long seed) {
    i32 i = blockIdx.x * blockDim.x + threadIdx.x;
    curandState state;
    curand_init(seed, i, 0, &state);
    if (i < n) values[i] = curand_uniform(&state);
}

typedef struct { i32 agent_x, agent_y, cookie_x, cookie_y, time; } Ram;

typedef struct { i32 n_agents; Ram *ram; } Env;

__device__ void env_reset(Ram *ram, f32 *rands) {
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

__device__ void env_step(Ram *ram, f32 *rands, u8 act, f32 *reward, i8 *done) {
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

__global__ void reset(Env env, f32 *rands) {
    i32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < env.n_agents) env_reset(&env.ram[i], &rands[i]);
}

typedef struct { f32 *w, *b, *dw, *db; } Net;

__global__ void init_net(Net net, unsigned long seed) {
    i32 i = blockIdx.x * blockDim.x + threadIdx.x;
    curandState state;
    curand_init(seed, i, 0, &state);
    f32 uniform = curand_uniform(&state);
    if      (i < W0_SIZE)  net.w[i] = (2.f * uniform - 1) / sqrtf((f32)N_OBS);
    else if (i < W_SIZE)   net.w[i] = (2.f * uniform - 1) / sqrtf((f32)N_HIDDEN);
    else if (i < NET_SIZE) net.b[i - W_SIZE] = 0.f;
}

__device__ void get_obs(Ram *ram, f32 *input) {
    if (USE_PIXELS) {
        for (i32 j = 0; j < N_OBS; j++) input[j] = 0.f;
        input[ram->cookie_y * SIZE_X + ram->cookie_x] = 2.f;
        input[ram->agent_y * SIZE_X + ram->agent_x] = 1.f;
    } else {
        input[0] = 2.f * (f32)ram->agent_x  / (f32)SIZE_X - 1.f;
        input[1] = 2.f * (f32)ram->agent_y  / (f32)SIZE_Y - 1.f;
        input[2] = 2.f * (f32)ram->cookie_x / (f32)SIZE_X - 1.f;
        input[3] = 2.f * (f32)ram->cookie_y / (f32)SIZE_Y - 1.f;
    }
}

__device__ void layer_forward(f32 *w, f32 *b, f32 *input, f32 *output, i32 n_input, i32 n_output) {
    for (i32 j = 0; j < n_output; j++) {
        output[j] = b[j];
        for (i32 k = 0; k < n_input; k++) output[j] += input[k] * w[j * n_input + k];
    }
}

__device__ void log_softmax(f32 *out, f32 *logp) {
    f32 logsumexp = 0.f;
    for (i32 j = 0; j < N_ACTS; j++) logsumexp += expf(out[j]);
    logsumexp = logf(logsumexp);
    for (i32 j = 0; j < N_ACTS; j++) logp[j] = out[j] - logsumexp;
}

__device__ u8 sample(f32 *logp, f32 r) {
    f32 cumsum = 0.f;
    for (i32 j = 0; j < N_ACTS; j++) {
        if (r <= (cumsum += expf(logp[j]))) return j;
    }
    return N_ACTS - 1;
}

__device__ void gae(f32 *reward, i8 *done, f32 *value, f32 *adv, f32 gamma, f32 lambda) {
    f32 current_adv = reward[N_STEPS - 1] - value[N_STEPS - 1];
    adv[N_STEPS - 1] = current_adv;
    for (i32 j = N_STEPS - 2; j >= 0; j--) {
        i32 not_done = 1 - done[j];
        f32 delta = reward[j] + gamma * value[j + 1] * not_done - value[j];
        current_adv = delta + gamma * lambda * not_done * current_adv;
        adv[j] = current_adv;
    }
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
    f32 *adv_mean;
    f32 *adv_var;
} Buffers;

__global__ void rollout(Env env, Net net, Buffers bufs, f32 gamma, f32 lambda) {
    __shared__ f32 w_s[W_SIZE], b_s[B_SIZE];
    i32 tid = threadIdx.x, bid = blockIdx.x;
    for (i32 j = tid; j < W_SIZE; j += WARP_SIZE) w_s[j] = net.w[j];
    for (i32 j = tid; j < B_SIZE; j += WARP_SIZE) b_s[j] = net.b[j];
    __syncthreads();
    i32 i = bid * WARP_SIZE + tid;
    f32 input[N_OBS], hidden[N_HIDDEN], output[N_ACTS + 1], logp[N_ACTS];
    u8 act[N_STEPS];
    i8 done[N_STEPS];
    f32 reward[N_STEPS], value[N_STEPS], adv[N_STEPS];
    Ram env_ram = env.ram[i];
    i32 n_agents = gridDim.x * WARP_SIZE;
    i32 rand_size = n_agents * N_STEPS;
    i32 rand_idx = (i + rand_size - (bufs.rand_roll % rand_size)) % rand_size;
    for (i32 s = 0; s < N_STEPS; s++) {
        bufs.ram[s * n_agents + i] = env_ram;
        get_obs(&env_ram, input);
        layer_forward(w_s, b_s, input, hidden, N_OBS, N_HIDDEN);
        for (i32 j = 0; j < N_HIDDEN; j++) hidden[j] = hidden[j] < 0.f ? 0.f : hidden[j];
        layer_forward(&w_s[W0_SIZE], &b_s[B0_SIZE], hidden, output, N_HIDDEN, N_ACTS + 1);
        value[s] = output[N_ACTS];
        bufs.value[s * n_agents + i] = value[s];
        log_softmax(output, logp);
        act[s] = sample(logp, bufs.act_rand[rand_idx]);
        bufs.act[s * n_agents + i] = act[s];
        env_step(&env_ram, &bufs.env_rand[rand_idx], act[s], &reward[s], &done[s]);
        bufs.reward[s * n_agents + i] = reward[s];
        bufs.done[s * n_agents + i] = done[s];
        rand_idx = (rand_idx + n_agents) % rand_size;
    }
    env.ram[i] = env_ram;
    gae(reward, done, value, adv, gamma, lambda);
    for (i32 j = 0; j < N_STEPS; j++) bufs.adv[j * n_agents + i] = adv[j];
}

__device__ f32 warp_sum(f32 val) {
    for (i32 offset = WARP_SIZE / 2; offset > 0; offset /= 2)
        val += __shfl_down_sync(0xffffffff, val, offset);
    return val;
}

__global__ void mean(i32 n, f32 *values, f32 *out) {
    i32 i = blockIdx.x * blockDim.x + threadIdx.x;
    f32 val = warp_sum(i < n ? values[i] : 0.f);
    if (threadIdx.x == 0) atomicAdd(out, val / (f32)n);
}

__global__ void variance(i32 n, f32 *values, f32 *avg, f32 *var) {
    i32 i = blockIdx.x * blockDim.x + threadIdx.x;
    f32 val = i < n ? values[i] - avg[0] : 0.f;
    val = warp_sum(val * val);
    if (threadIdx.x == 0) atomicAdd(var, val / (f32)(n - 1));
}

__global__ void backward(Net net, Buffers bufs, f32 entropy_coef, f32 value_coef) {
    __shared__ f32 w_s[W_SIZE], b_s[B_SIZE];
    __shared__ f32 dw_s[NET_SIZE];
    f32 *db_s = &dw_s[W_SIZE];
    i32 tid = threadIdx.x, bid = blockIdx.x;
    for (i32 j = tid; j < W_SIZE; j += WARP_SIZE) w_s[j] = net.w[j];
    for (i32 j = tid; j < B_SIZE; j += WARP_SIZE) b_s[j] = net.b[j];
    for (i32 j = tid; j < NET_SIZE; j += WARP_SIZE) dw_s[j] = 0.f;
    __syncthreads();
    i32 i = bid * N_ACCUMS * WARP_SIZE + tid;
    f32 input[N_OBS], hidden[N_HIDDEN], output[N_ACTS], logp[N_ACTS];
    f32 adv_mean = bufs.adv_mean[0];
    f32 adv_std = sqrtf(bufs.adv_var[0]);
    for (i32 s = 0; s < N_ACCUMS; s++) {
        i32 idx = s * WARP_SIZE + i;
        f32 dhidden[N_HIDDEN] = {0};
        f32 adv = bufs.adv[idx];
        f32 adv_normed = (adv - adv_mean) / (adv_std + 1e-8f);
        get_obs(&bufs.ram[idx], input);
        layer_forward(w_s, b_s, input, hidden, N_OBS, N_HIDDEN);
        for (i32 j = 0; j < N_HIDDEN; j++) hidden[j] = hidden[j] < 0.f ? 0.f : hidden[j];
        layer_forward(&w_s[W0_SIZE], &b_s[B0_SIZE], hidden, output, N_HIDDEN, N_ACTS);
        log_softmax(output, logp);
        f32 entropy = 0.f;
        for (i32 j = 0; j < N_ACTS; j++) entropy -= expf(logp[j]) * logp[j];
        for (i32 j = 0; j <= N_ACTS; j++) {
            f32 dloss;
            if (j < N_ACTS) {
                f32 p = expf(logp[j]);
                f32 dentropy = -entropy_coef * p * (logp[j] + entropy);
                dloss = -adv_normed * ((j == bufs.act[idx] ? 1.f : 0.f) - p) - dentropy;
            } else {
                dloss = -value_coef * adv;
            }
            for (i32 k = 0; k < N_HIDDEN; k++) {
                f32 sum = warp_sum(dloss * hidden[k]);
                if (tid == 0) dw_s[W0_SIZE + j * N_HIDDEN + k] += sum;
                dhidden[k] += dloss * w_s[W0_SIZE + j * N_HIDDEN + k];
            }
            f32 sum = warp_sum(dloss);
            if (tid == 0) db_s[B0_SIZE + j] += sum;
        }
        for (i32 j = 0; j < N_HIDDEN; j++) {
            f32 dh = (hidden[j] > 0.f) ? dhidden[j] : 0.f;
            for (i32 k = 0; k < N_OBS; k++) {
                f32 sum = warp_sum(dh * input[k]);
                if (tid == 0) dw_s[j * N_OBS + k] += sum;
            }
            f32 sum = warp_sum(dh);
            if (tid == 0) db_s[j] += sum;
        }
    }
    for (i32 j = tid; j < NET_SIZE; j += WARP_SIZE) atomicAdd(&net.dw[j], dw_s[j] / bufs.bs);
}

typedef struct {
    f32 lr, beta1, beta2, eps;
    i32 t;
    f32 *m, *v;
} Adam;

__global__ void adam_step(Adam adam, Net net) {
    i32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= NET_SIZE) return;
    f32 bc1 = 1 - pow(adam.beta1, adam.t);
    f32 bc2 = 1 - pow(adam.beta2, adam.t);
    f32 grad = net.dw[i];
    adam.m[i] = adam.beta1 * adam.m[i] + (1 - adam.beta1) * grad;
    adam.v[i] = adam.beta2 * adam.v[i] + (1 - adam.beta2) * grad * grad;
    f32 m_hat = adam.m[i] / bc1;
    f32 v_hat = adam.v[i] / bc2;
    f32 update = adam.lr * m_hat / (sqrtf(v_hat) + adam.eps);
    net.w[i] -= update;
    net.dw[i] = 0.f;
}

int main() {
    i32 seed = 42;
    i32 n_agents = 4096, n_epochs = 40;
    f32 lr = .1, gamma = .99, lambda = .95, entropy_coef = .01, value_coef = .5;
    f32 beta1 = .9, beta2 = .999, eps = 1e-8;
    i32 bs = n_agents * N_STEPS;
    i32 n_blocks = (bs + WARP_SIZE - 1) / WARP_SIZE;

    Env env = {.n_agents=n_agents};
    cudaMalloc(&env.ram, n_agents * sizeof(Ram));

    Net net = {};
    cudaMalloc(&net.w,  NET_SIZE * sizeof(f32));
    cudaMalloc(&net.dw, NET_SIZE * sizeof(f32));
    cudaMemset(net.dw, 0, NET_SIZE * sizeof(f32));
    net.b = &net.w[W_SIZE]; net.db = &net.dw[W_SIZE];
    i32 net_blocks = (NET_SIZE + WARP_SIZE - 1) / WARP_SIZE;
    init_net<<<net_blocks, WARP_SIZE>>>(net, seed);

    Adam adam = {.lr=lr, .beta1=beta1, .beta2=beta2, .eps=eps, .t=0};
    cudaMalloc(&adam.m, NET_SIZE * sizeof(f32));
    cudaMalloc(&adam.v, NET_SIZE * sizeof(f32));
    cudaMemset(adam.m, 0, NET_SIZE * sizeof(f32));
    cudaMemset(adam.v, 0, NET_SIZE * sizeof(f32));

    Buffers bufs = {.rand_roll=0, .bs=bs};
    cudaMalloc(&bufs.ram,      bs * sizeof(Ram));
    cudaMalloc(&bufs.act,      bs * sizeof(u8));
    cudaMalloc(&bufs.reward,   bs * sizeof(f32));
    cudaMalloc(&bufs.done,     bs * sizeof(i8));
    cudaMalloc(&bufs.value,    bs * sizeof(f32));
    cudaMalloc(&bufs.act_rand, bs * sizeof(f32));
    cudaMalloc(&bufs.env_rand, bs * sizeof(f32));
    cudaMalloc(&bufs.adv,      bs * sizeof(f32));
    cudaMalloc(&bufs.adv_mean, sizeof(f32));
    cudaMalloc(&bufs.adv_var,  sizeof(f32));
    set_rand<<<n_blocks, WARP_SIZE>>>(bs, bufs.act_rand, seed + 1);
    set_rand<<<n_blocks, WARP_SIZE>>>(bs, bufs.env_rand, seed + 2);

    f32 *reward_mean;
    cudaMalloc(&reward_mean, n_epochs * sizeof(f32));
    cudaMemset(reward_mean, 0, n_epochs * sizeof(f32));
    cudaEvent_t start, stop;
    cudaEventCreate(&start); cudaEventCreate(&stop);

    reset<<<n_agents / WARP_SIZE, WARP_SIZE>>>(env, bufs.env_rand);
    for (i32 epoch = 0; epoch < n_epochs; epoch++) {
        cudaEventRecord(start);
        rollout<<<n_agents / WARP_SIZE, WARP_SIZE>>>(env, net, bufs, gamma, lambda);
        bufs.rand_roll++;
        cudaMemset(bufs.adv_mean, 0, sizeof(f32));
        cudaMemset(bufs.adv_var, 0, sizeof(f32));
        mean<<<n_blocks, WARP_SIZE>>>(bs, bufs.adv, bufs.adv_mean);
        variance<<<n_blocks, WARP_SIZE>>>(bs, bufs.adv, bufs.adv_mean, bufs.adv_var);
        backward<<<bs / WARP_SIZE / N_ACCUMS, WARP_SIZE>>>(net, bufs, entropy_coef, value_coef);
        adam.t++;
        adam_step<<<net_blocks, WARP_SIZE>>>(adam, net);
        mean<<<n_blocks, WARP_SIZE>>>(bs, bufs.reward, &reward_mean[epoch]);
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        f32 ms, reward;
        cudaEventElapsedTime(&ms, start, stop);
        cudaMemcpy(&reward, &reward_mean[epoch], sizeof(f32), cudaMemcpyDeviceToHost);
        f32 sps = (f32)bs / ms * 1000.f;
        i32 progress = 100 * (epoch + 1) / n_epochs;
        printf("\r%.1fM steps/s | reward: %.3f: %3d%%|%-10.*s| %d/%d ", sps / 1e6f, reward,
               progress, progress / 10, "##########", epoch + 1, n_epochs);
        fflush(stdout);
    }
    printf("\n");
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) printf("CUDA error: %s\n", cudaGetErrorString(err));
    return 0;
}
