#include <stdio.h>
#include <stdint.h>
#include <cuda_fp16.h>
#include <curand_kernel.h>

typedef int8_t   i8;
typedef uint8_t  u8;
typedef int32_t  i32;
typedef uint32_t u32;
typedef __half   f16;
typedef float    f32;

#define M         16
#define N         8
#define K         16
#define WARP_SIZE 32

#ifndef N_HIDDEN
#define N_HIDDEN 32
#endif
#define N_TILES ((N_HIDDEN + M - 1) / M)
#ifndef N_STEPS
#define N_STEPS 32
#endif
#define N_ACCUMS 4
#ifndef USE_PIXELS
#define USE_PIXELS 0
#endif
#define N_ACTS   5
#define SIZE_X   8
#define SIZE_Y   8
#define N_OBS    (USE_PIXELS ? SIZE_X * SIZE_Y : 4)
#define N_CHUNKS ((N_OBS + K - 1) / K)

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

typedef struct { f16 *w, *b; f32 *dw, *db; } Net;

__global__ void init_net(Net net, unsigned long seed) {
    i32 i = blockIdx.x * blockDim.x + threadIdx.x;
    curandState state;
    curand_init(seed, i, 0, &state);
    f32 uniform = curand_uniform(&state);
    if      (i < W0_SIZE)  net.w[i] = __float2half((2.f * uniform - 1) / sqrtf((f32)N_OBS));
    else if (i < W_SIZE)   net.w[i] = __float2half((2.f * uniform - 1) / sqrtf((f32)N_HIDDEN));
    else if (i < NET_SIZE) net.b[i - W_SIZE] = __float2half(0.f);
}

__device__ void get_obs(i32 c, i32 tid, Ram *ram, u32 *x_reg, i8 transposed, i8 f_half) {
    for (i32 j = 0; j < 2; j++) {
        f32 v[2] = {0.f, 0.f};
        for (i32 i = 0; i < 2; i++) {
            i32 e = transposed ? j * 8 + (tid % 4) * 2 + i : tid / 4;
            i32 p = transposed ? c * K + f_half * N + tid / 4 : c * K + j * 8 + (tid % 4) * 2 + i;
            Ram *o = &ram[e];
            if (USE_PIXELS) v[i] = (p == o->agent_y * SIZE_X + o->agent_x) ? 1.f :
                                   (p == o->cookie_y * SIZE_X + o->cookie_x) ? 2.f : 0.f;
            else if (c == 0 && p < N_OBS)
                v[i] = 2.f * ((i32 *)o)[p] / ((p % 2) == 0 ? SIZE_X : SIZE_Y) - 1.f;
        }
        half2 h2 = __floats2half2_rn(v[0], v[1]);
        x_reg[j] = *(u32 *)&h2;
    }
}

__device__ void ldmatrix_m8n8_x2(u32 *x_reg, f16 *x_ptr, u32 offset) {
    u32 x_sreg = __cvta_generic_to_shared(x_ptr) + offset;
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(x_reg[0]), "=r"(x_reg[1]) : "r"(x_sreg));
}

__device__ void ldmatrix_m8n8_x4(u32 *x_reg, f16 *x_ptr, u32 offset) {
    u32 x_sreg = __cvta_generic_to_shared(x_ptr) + offset;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(x_reg[0]), "=r"(x_reg[1]), "=r"(x_reg[2]), "=r"(x_reg[3]) : "r"(x_sreg));
}

__device__ void mma_m16n8k16_f16(u32 *w_reg, u32 *x_reg, u32 *b_reg, u32 *h_reg) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                 "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%8, %9};\n"
                 : "=r"(h_reg[0]), "=r"(h_reg[1])
                 : "r"(w_reg[0]), "r"(w_reg[1]), "r"(w_reg[2]), "r"(w_reg[3]),
                   "r"(x_reg[0]), "r"(x_reg[1]),
                   "r"(b_reg[0]), "r"(b_reg[1]));
}

__device__ void movmatrix_m8n8_trans_x2(u32 *x_reg) {
    asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %0;\n\t"
                 "movmatrix.sync.aligned.m8n8.trans.b16 %1, %1;\n"
                 : "+r"(x_reg[0]), "+r"(x_reg[1]));
}

__device__ void relu(u32 *x_reg) {
    asm volatile("max.f16x2 %0, %0, %2;\n\tmax.f16x2 %1, %1, %2;\n"
                 : "+r"(x_reg[0]), "+r"(x_reg[1]) : "r"(0));
}

__device__ void load_net(i32 tid, Net net, f16 *w0_s, f16 *b0_s, f16 *w1_s, f16 *b1_s,
                         u32 *w0_reg, u32 *b0_reg, u32 *w1_reg, u32 *b1_reg) {
    f16 zero = __float2half(0.f);
    for (i32 j = tid; j < N_HIDDEN; j += WARP_SIZE) b0_s[j * N] = net.b[j];
    for (i32 j = tid; j < N_TILES * M * N; j += WARP_SIZE) {
        i32 row = j / N;
        b0_s[j] = (row < N_HIDDEN) ? b0_s[row * N] : zero;
        if (j < M * N) b1_s[j] = row <= N_ACTS ? net.b[B0_SIZE + row] : zero;
    }
    for (i32 t = 0; t < N_TILES; t++) {
        for (i32 c = 0; c < N_CHUNKS; c++) {
            for (i32 j = tid; j < M * K; j += WARP_SIZE) {
                i32 row = t * M + j / K;
                i32 col = c * K + j % K;
                i32 dst = (t * N_CHUNKS + c) * M * K + j;
                w0_s[dst] = (row < N_HIDDEN && col < N_OBS) ? net.w[row * N_OBS + col] : zero;
            }
        }
    }
    for (i32 t = 0; t < N_TILES; t++) {
        for (i32 j = tid; j < M * K; j += WARP_SIZE) {
            i32 row = j / K, col = j % K;
            i32 src = W0_SIZE + row * N_HIDDEN + t * K + col;
            w1_s[t * M * K + j] = (col < N_HIDDEN && row <= N_ACTS) ? net.w[src] : zero;
        }
    }
    u32 offset_w = ((tid % 16) * K + (tid / 16) * 8) * sizeof(f16);
    u32 offset_b = ((tid % 16) * N + (tid / 16) * 8) * sizeof(f16);
    for (i32 t = 0; t < N_TILES; t++) {
        for (i32 c = 0; c < N_CHUNKS; c++) {
            i32 tc = t * N_CHUNKS + c;
            ldmatrix_m8n8_x4(&w0_reg[tc * 4], &w0_s[tc * M * K], offset_w);
        }
        ldmatrix_m8n8_x2(&b0_reg[t * 2], &b0_s[t * M * N], offset_b);
        ldmatrix_m8n8_x4(&w1_reg[t * 4], &w1_s[t * M * K], offset_w);
    }
    ldmatrix_m8n8_x2(b1_reg, b1_s, offset_b);
}

__device__ void log_softmax(f16 *out, f32 *logp, i32 stride) {
    f32 logsumexp = 0.f;
    for (i32 j = 0; j < N_ACTS; j++) {
        logp[j] = __half2float(out[j * stride]);
        logsumexp += __expf(logp[j]);
    }
    logsumexp = __logf(logsumexp);
    for (i32 j = 0; j < N_ACTS; j++) logp[j] -= logsumexp;
}

__device__ u8 sample(f32 *logp, f32 r) {
    f32 cumsum = 0.f;
    for (i32 j = 0; j < N_ACTS; j++) {
        if (r <= (cumsum += __expf(logp[j]))) return j;
    }
    return N_ACTS - 1;
}

__device__ void gae(f32 *reward, i8 *done, f16 *value, f32 *adv, f32 gamma, f32 lambda, i32 stride) {
    f32 current_adv = reward[stride * (N_STEPS - 1)] - __half2float(value[N_STEPS - 1]);
    adv[stride * (N_STEPS - 1)] = current_adv;
    for (i32 j = N_STEPS - 2; j >= 0; j--) {
        i32 not_done = 1 - done[j * stride];
        f32 next_value = not_done * __half2float(value[j + 1]);
        f32 delta = reward[j * stride] + gamma * next_value - __half2float(value[j]);
        current_adv = delta + gamma * lambda * not_done * current_adv;
        adv[j * stride] = current_adv;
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
    __shared__ f16 w0_s[N_TILES * N_CHUNKS * M * K], b0_s[N_TILES * M * N];
    __shared__ f16 w1_s[N_TILES * M * K], b1_s[M * N];
    __shared__ f16 output_s[M * N];
    __shared__ Ram ram_s[N];
    __shared__ f32 reward_s[N * N_STEPS];
    __shared__ i8 done_s[N * N_STEPS];
    __shared__ u8 act_s[N * N_STEPS];
    f16 value_reg[N_STEPS];
    i32 tid = threadIdx.x, bid = blockIdx.x;
    i32 gid = tid / 4, tid_in_group = tid % 4;
    u32 w0_reg[N_TILES * N_CHUNKS * 4], b0_reg[N_TILES * 2], w1_reg[N_TILES * 4], b1_reg[2];
    load_net(tid, net, w0_s, b0_s, w1_s, b1_s, w0_reg, b0_reg, w1_reg, b1_reg);
    if (tid < N) ram_s[tid] = env.ram[bid * N + tid];
    i32 n_agents = gridDim.x * N;
    i32 rand_size = n_agents * N_STEPS;
    i32 rand_idx = (bid * N + tid % N + rand_size - (bufs.rand_roll % rand_size)) % rand_size;
    i32 i = bid * N * N_STEPS;
    for (i32 s = 0; s < N_STEPS; s++) {
        i32 idx = s * N + i;
        if (tid < N) bufs.ram[idx + tid] = ram_s[tid];
        u32 output_reg[2] = {b1_reg[0], b1_reg[1]};
        f16 *output_ptr = (f16 *)output_reg;
        for (i32 t = 0; t < N_TILES; t++) {
            u32 h_reg[2] = {b0_reg[t * 2], b0_reg[t * 2 + 1]};
            for (i32 c = 0; c < N_CHUNKS; c++) {
                u32 input_reg[2];
                get_obs(c, tid, ram_s, input_reg, 0, 0);
                mma_m16n8k16_f16(&w0_reg[(t * N_CHUNKS + c) * 4], input_reg, h_reg, h_reg);
            }
            relu(h_reg);
            movmatrix_m8n8_trans_x2(h_reg);
            mma_m16n8k16_f16(&w1_reg[t * 4], h_reg, output_reg, output_reg);
        }
        for (i32 k = 0; k < 4; k++) {
            i32 row = (k < 2) ? gid : gid + 8;
            if (row <= N_ACTS) {
                i32 col = (tid_in_group * 2) + (k % 2);
                output_s[row * N + col] = output_ptr[k];
            }
        }
        if (tid < N) {
            value_reg[s] = output_s[N * N_ACTS + tid];
            bufs.value[idx + tid] = __half2float(value_reg[s]);
            f32 logp_reg[N_ACTS];
            log_softmax(&output_s[tid], logp_reg, N);
            u8 act = sample(logp_reg, bufs.act_rand[rand_idx]);
            i32 step_idx = s * N + tid;
            act_s[step_idx] = act;
            env_step(&ram_s[tid], &bufs.env_rand[rand_idx], act, &reward_s[step_idx], &done_s[step_idx]);
            rand_idx = (rand_idx + n_agents) % rand_size;
        }
    }
    for (i32 j = tid; j < N * N_STEPS; j += WARP_SIZE) {
        bufs.act   [i + j] = act_s[j];
        bufs.reward[i + j] = reward_s[j];
        bufs.done  [i + j] = done_s[j];
    }
    if (tid < N) {
        env.ram[bid * N + tid] = ram_s[tid];
        gae(&reward_s[tid], &done_s[tid], value_reg, &bufs.adv[i + tid], gamma, lambda, N);
    }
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
    __shared__ f16 w0_s[N_TILES * N_CHUNKS * M * K], b0_s[N_TILES * M * N];
    __shared__ f16 w1_s[N_TILES * M * K], b1_s[M * N];
    __shared__ f16 logits_s[M * K], dloss_s[M * K];
    __shared__ f32 db_s[B_SIZE], dw_s[W_SIZE];
    i32 tid = threadIdx.x, bid = blockIdx.x;
    i32 gid = tid / 4, tid_in_group = tid % 4;
    for (i32 j = tid; j < W_SIZE; j += WARP_SIZE) dw_s[j] = 0.f;
    for (i32 j = tid; j < B_SIZE; j += WARP_SIZE) db_s[j] = 0.f;
    u32 w0_reg[N_TILES * N_CHUNKS * 4], b0_reg[N_TILES * 2];
    u32 w1_reg[N_TILES * 4], w1t_reg[N_TILES * 4], b1_reg[2];
    load_net(tid, net, w0_s, b0_s, w1_s, b1_s, w0_reg, b0_reg, w1_reg, b1_reg);
    for (i32 t = 0; t < N_TILES; t++) {
        u32 *w1 = &w1_reg[t * 4], *w1t = &w1t_reg[t * 4];
        w1t[0] = w1[0]; w1t[1] = w1[2]; w1t[2] = w1[1]; w1t[3] = w1[3];
        movmatrix_m8n8_trans_x2(&w1t[0]);
        movmatrix_m8n8_trans_x2(&w1t[2]);
    }
    u32 offset_w = ((tid % 16) * K + (tid / 16) * 8) * sizeof(f16);
    f16 zero = __float2half(0.f);
    for (i32 j = tid; j < M * K; j += WARP_SIZE) dloss_s[j] = zero;
    i32 i = bid * N_ACCUMS * WARP_SIZE;
    f32 adv_mean = bufs.adv_mean[0];
    f32 adv_std = sqrtf(bufs.adv_var[0]);
    for (i32 s = 0; s < N_ACCUMS; s++) {
        i32 idx = s * WARP_SIZE + i;
        f32 adv = bufs.adv[idx + tid];
        f32 adv_normed = (adv - adv_mean) / (adv_std + 1e-8f);
        for (i32 b = 0; b < WARP_SIZE / (2 * N); b++) {
            Ram *ram = &bufs.ram[idx + b * 2 * N];
            u32 h_reg[N_TILES * 4];
            u32 logits_reg[2][2] = {{b1_reg[0], b1_reg[1]}, {b1_reg[0], b1_reg[1]}};
            for (i32 t = 0; t < N_TILES; t++) {
                for (i32 tt = 0; tt < 2; tt++) {
                    u32 *h = &h_reg[t * 4 + tt * 2];
                    h[0] = b0_reg[t * 2];
                    h[1] = b0_reg[t * 2 + 1];
                    for (i32 c = 0; c < N_CHUNKS; c++) {
                        u32 input_reg[2];
                        get_obs(c, tid, &ram[tt * N], input_reg, 0, 0);
                        mma_m16n8k16_f16(&w0_reg[(t * N_CHUNKS + c) * 4], input_reg, h, h);
                    }
                    relu(h);
                    u32 ht_reg[2] = {h[0], h[1]};
                    movmatrix_m8n8_trans_x2(ht_reg);
                    mma_m16n8k16_f16(&w1_reg[t * 4], ht_reg, logits_reg[tt], logits_reg[tt]);
                }
            }
            for (i32 tt = 0; tt < 2; tt++) {
                f16 *logits_ptr = (f16 *)logits_reg[tt];
                for (i32 k = 0; k < 4; k++) {
                    i32 row = (k < 2) ? gid : gid + 8;
                    if (row <= N_ACTS)
                        logits_s[row * K + tt * N + (tid_in_group * 2) + (k % 2)] = logits_ptr[k];
                }
            }
            f32 logp[N_ACTS];
            log_softmax(&logits_s[tid % K], logp, K);
            f32 entropy = 0.f;
            for (i32 j = 0; j < N_ACTS; j++) entropy -= __expf(logp[j]) * logp[j];
            for (i32 j = 0; j <= N_ACTS; j++) {
                f32 dloss = 0.f;
                if (tid / (2 * N) == b) {
                    if (j < N_ACTS) {
                        f32 p = __expf(logp[j]);
                        f32 dentropy = -entropy_coef * p * (logp[j] + entropy);
                        dloss = -adv_normed * ((j == bufs.act[idx + tid] ? 1.f : 0.f) - p) - dentropy;
                    } else {
                        dloss = -value_coef * adv;
                    }
                    dloss_s[j * K + tid % K] = __float2half(dloss);
                }
                f32 sum = warp_sum(dloss);
                if (tid == 0) db_s[B0_SIZE + j] += sum;
            }
            u32 dloss_reg[4];
            ldmatrix_m8n8_x4(dloss_reg, dloss_s, offset_w);
            for (i32 t = 0; t < N_TILES; t++) {
                u32 dh_reg[4], out_reg[2];
                f16 *h_ptr = (f16 *)&h_reg[t * 4], *dh_ptr = (f16 *)dh_reg, *out_ptr = (f16 *)out_reg;
                u32 zero_reg[2] = {0, 0}, one_reg[2] = {0x3C003C00, 0x3C003C00};  // 0x3C00 is 1.0 in f16
                for (i32 tt = 0; tt < 2; tt++) {
                    u32 dw1_reg[2] = {h_reg[t * 4 + tt], h_reg[t * 4 + tt + 2]};
                    f16 *dw1_ptr = (f16 *)dw1_reg;
                    mma_m16n8k16_f16(dloss_reg, dw1_reg, zero_reg, dw1_reg);
                    for (i32 k = 0; k < 4; k++) {
                        i32 row = (k < 2) ? gid : gid + 8;
                        i32 col = (tid_in_group * 2) + (k % 2);
                        i32 hidden_idx = t * M + N * tt + col;
                        if (row <= N_ACTS && hidden_idx < N_HIDDEN)
                            dw_s[W0_SIZE + row * N_HIDDEN + hidden_idx] += __half2float(dw1_ptr[k]);
                    }
                    movmatrix_m8n8_trans_x2(&dloss_reg[tt * 2]);
                    mma_m16n8k16_f16(&w1t_reg[t * 4], &dloss_reg[tt * 2], zero_reg, &dh_reg[tt * 2]);
                    movmatrix_m8n8_trans_x2(&dloss_reg[tt * 2]);
                    for (i32 k = 0; k < 4; k++) {
                        i32 row = (k < 2) ? gid : gid + 8;
                        if (t * M + row < N_HIDDEN)
                            dh_ptr[tt * 4 + k] = zero < h_ptr[tt * 4 + k] ? dh_ptr[tt * 4 + k] : zero;
                    }
                }
                mma_m16n8k16_f16(dh_reg, one_reg, zero_reg, out_reg);
                for (i32 k = 0; k < 4; k++) {
                    i32 row = (k < 2) ? gid : gid + 8;
                    i32 col = (tid_in_group * 2) + (k % 2);
                    i32 hidden_idx = t * M + row;
                    if (col == 0 && hidden_idx < N_HIDDEN) db_s[hidden_idx] += __half2float(out_ptr[k]);
                }
                for (i32 c = 0; c < N_CHUNKS; c++) {
                    for (i32 tt = 0; tt < 2; tt++) {
                        u32 input_reg[2];
                        get_obs(c, tid, ram, input_reg, 1, tt);
                        mma_m16n8k16_f16(dh_reg, input_reg, zero_reg, out_reg);
                        for (i32 k = 0; k < 4; k++) {
                            i32 row = (k < 2) ? gid : gid + 8;
                            i32 col = (tid_in_group * 2) + (k % 2);
                            i32 hidden_idx = t * M + row, obs_idx = c * K + tt * N + col;
                            if (obs_idx < N_OBS && hidden_idx < N_HIDDEN)
                                dw_s[hidden_idx * N_OBS + obs_idx] += __half2float(out_ptr[k]);
                        }
                    }
                }
            }
        }
    }
    for (i32 j = tid; j < W_SIZE; j += WARP_SIZE) atomicAdd(&net.dw[j], dw_s[j] / bufs.bs);
    for (i32 j = tid; j < B_SIZE; j += WARP_SIZE) atomicAdd(&net.db[j], db_s[j] / bufs.bs);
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
    net.w[i] = __float2half(__half2float(net.w[i]) - update);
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
    cudaMalloc(&net.w,  NET_SIZE * sizeof(f16));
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
        rollout<<<n_agents / N, WARP_SIZE>>>(env, net, bufs, gamma, lambda);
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
