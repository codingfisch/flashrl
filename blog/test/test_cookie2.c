// Checks cookie2.c against the PyTorch reference data in data/ (written by test_cookie2.py)
#define main cookie_main  // renames the main of cookie2.c so that this file can define its own
#include "../cookie2.c"
#undef main
#include "utils.h"

void test(i32 n_agents, f32 lr, f32 gamma, f32 lambda, f32 entropy_coef, f32 value_coef) {
    f32 beta1 = .9, beta2 = .999, eps = 1e-8;
    i32 bs = n_agents * N_STEPS;
    Env env = {.n_agents=n_agents,
               .ram =(Ram *)calloc(n_agents, sizeof(Ram))};
    Net net = {.w =(f32 *)calloc(NET_SIZE, sizeof(f32)),
               .dw=(f32 *)calloc(NET_SIZE, sizeof(f32))};
    net.b = &net.w[W_SIZE]; net.db = &net.dw[W_SIZE];
    f32 *init_w = (f32 *)malloc(W_SIZE * sizeof(f32)), *init_b = (f32 *)malloc(B_SIZE * sizeof(f32));
    load_params("initial_", init_w, init_b);
    memcpy(net.w, init_w, W_SIZE * sizeof(f32));
    memcpy(net.b, init_b, B_SIZE * sizeof(f32));
    Buffers bufs = {.rand_roll=0, .bs=bs,
                    .ram     =(Ram *)calloc(bs, sizeof(Ram)),
                    .act     =(u8  *)calloc(bs, sizeof(u8)),
                    .reward  =(f32 *)calloc(bs, sizeof(f32)),
                    .done    =(i8  *)calloc(bs, sizeof(i8)),
                    .value   =(f32 *)calloc(bs, sizeof(f32)),
                    .act_rand=(f32 *)load_bin("act_rand.bin", bs * sizeof(f32)),
                    .env_rand=(f32 *)load_bin("env_rand.bin", bs * sizeof(f32)),
                    .adv     =(f32 *)calloc(bs, sizeof(f32))};

    printf("TEST 1: Rollout + GAE\n");
    reset(env, bufs.env_rand);
    rollout(env, net, &bufs);
    f32 *py_reward = (f32 *)load_bin("reward.bin", bs * sizeof(f32));
    i8  *py_done   = (i8  *)load_bin("done.bin",   bs * sizeof(i8));
    f32 *py_value  = (f32 *)load_bin("value.bin",  bs * sizeof(f32));
    gae(n_agents, py_reward, py_done, py_value, bufs.adv, gamma, lambda);
    check_rollout(bufs.ram, bufs.act, bufs.reward, bufs.done, bufs.value, bufs.adv, bs, "");
    free(py_reward); free(py_done); free(py_value);

    printf("TEST 2: Backward\n");
    load_to("ram.bin", bufs.ram, bs * sizeof(Ram));
    load_to("act.bin", bufs.act, bs * sizeof(u8));
    load_to("adv.bin", bufs.adv, bs * sizeof(f32));
    backward(net, bufs, entropy_coef, value_coef);
    check_params("d%s", net.dw, net.db, "d", NULL, NULL);

    printf("TEST 3: Adam (2 steps)\n");
    load_params("d", net.dw, net.db);
    Adam adam = {.lr=lr, .beta1=beta1, .beta2=beta2, .eps=eps, .t=0,
                 .m=(f32 *)calloc(NET_SIZE, sizeof(f32)),
                 .v=(f32 *)calloc(NET_SIZE, sizeof(f32))};
    adam.t++;
    adam_step(adam, net);
    load_params("d2", net.dw, net.db);
    adam.t++;
    adam_step(adam, net);
    check_params("%s step", net.w, net.b, "trained_", init_w, init_b);
}

int main() {
    // n_agents, lr, gamma, lambda, entropy_coef, value_coef
    test( 4096,  .1, .99,   .95,    .01,          .5);
    return 0;
}
