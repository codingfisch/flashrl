// Checks cookie4.cu against the PyTorch reference data in data/ (written by test_cookie2.py)
#define main cookie_main  // renames the main of cookie4.cu so that this file can define its own
#include "../cookie4.cu"
#undef main
#include "utils.h"

void test(i32 n_agents, f32 lr, f32 gamma, f32 lambda, f32 entropy_coef, f32 value_coef) {
    f32 beta1 = .9, beta2 = .999, eps = 1e-8;
    i32 bs = n_agents * N_STEPS;
    i32 n_blocks = (bs + WARP_SIZE - 1) / WARP_SIZE;
    i32 net_blocks = (NET_SIZE + WARP_SIZE - 1) / WARP_SIZE;

    Env env = {.n_agents=n_agents};
    cudaMalloc(&env.ram, n_agents * sizeof(Ram));

    Net net = {};
    cudaMalloc(&net.w,  NET_SIZE * sizeof(f16));
    cudaMalloc(&net.dw, NET_SIZE * sizeof(f32));
    net.b = &net.w[W_SIZE]; net.db = &net.dw[W_SIZE];
    f32 *init_w = (f32 *)malloc(W_SIZE * sizeof(f32)), *init_b = (f32 *)malloc(B_SIZE * sizeof(f32));
    f16 *w_f16  = (f16 *)malloc(W_SIZE * sizeof(f16)), *b_f16  = (f16 *)malloc(B_SIZE * sizeof(f16));
    load_params("initial_", init_w, init_b);
    for (i32 i = 0; i < W_SIZE; i++) w_f16[i] = __float2half(init_w[i]);
    for (i32 i = 0; i < B_SIZE; i++) b_f16[i] = __float2half(init_b[i]);
    CHECK_CUDA(cudaMemcpy(net.w, w_f16, W_SIZE * sizeof(f16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(net.b, b_f16, B_SIZE * sizeof(f16), cudaMemcpyHostToDevice));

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
    load_to("act_rand.bin", bufs.act_rand, bs * sizeof(f32));
    load_to("env_rand.bin", bufs.env_rand, bs * sizeof(f32));

    printf("TEST 1: Rollout + GAE\n");
    reset<<<n_agents / WARP_SIZE, WARP_SIZE>>>(env, bufs.env_rand);
    rollout<<<n_agents / N, WARP_SIZE>>>(env, net, bufs, gamma, lambda);
    CHECK_CUDA(cudaDeviceSynchronize());
    check_rollout(bufs.ram, bufs.act, bufs.reward, bufs.done, bufs.value, bufs.adv, bs, "_n8");

    printf("TEST 2: Backward\n");
    load_to("ram_n8.bin", bufs.ram, bs * sizeof(Ram));
    load_to("act_n8.bin", bufs.act, bs * sizeof(u8));
    load_to("adv_n8.bin", bufs.adv, bs * sizeof(f32));
    CHECK_CUDA(cudaMemset(bufs.adv_mean, 0, sizeof(f32)));
    CHECK_CUDA(cudaMemset(bufs.adv_var,  0, sizeof(f32)));
    CHECK_CUDA(cudaMemset(net.dw, 0, W_SIZE * sizeof(f32)));
    CHECK_CUDA(cudaMemset(net.db, 0, B_SIZE * sizeof(f32)));
    mean<<<n_blocks, WARP_SIZE>>>(bs, bufs.adv, bufs.adv_mean);
    variance<<<n_blocks, WARP_SIZE>>>(bs, bufs.adv, bufs.adv_mean, bufs.adv_var);
    backward<<<bs / WARP_SIZE / N_ACCUMS, WARP_SIZE>>>(net, bufs, entropy_coef, value_coef);
    CHECK_CUDA(cudaDeviceSynchronize());
    check_params("d%s", net.dw, net.db, "d", NULL, NULL);

    printf("TEST 3: Adam (2 steps)\n");
    load_params("d", net.dw, net.db);
    Adam adam = {.lr=lr, .beta1=beta1, .beta2=beta2, .eps=eps, .t=0};
    cudaMalloc(&adam.m, NET_SIZE * sizeof(f32));
    cudaMalloc(&adam.v, NET_SIZE * sizeof(f32));
    cudaMemset(adam.m, 0, NET_SIZE * sizeof(f32));
    cudaMemset(adam.v, 0, NET_SIZE * sizeof(f32));
    adam.t++;
    adam_step<<<net_blocks, WARP_SIZE>>>(adam, net);
    load_params("d2", net.dw, net.db);
    adam.t++;
    adam_step<<<net_blocks, WARP_SIZE>>>(adam, net);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(w_f16, net.w, W_SIZE * sizeof(f16), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(b_f16, net.b, B_SIZE * sizeof(f16), cudaMemcpyDeviceToHost));
    f32 *w = (f32 *)malloc(W_SIZE * sizeof(f32)), *b = (f32 *)malloc(B_SIZE * sizeof(f32));
    for (i32 i = 0; i < W_SIZE; i++) w[i] = __half2float(w_f16[i]);
    for (i32 i = 0; i < B_SIZE; i++) b[i] = __half2float(b_f16[i]);
    check_params("%s step", w, b, "trained_f16_", init_w, init_b);
}

int main() {
    // n_agents, lr, gamma, lambda, entropy_coef, value_coef
    test( 4096,  .1, .99,   .95,    .01,          .5);
    return 0;
}
