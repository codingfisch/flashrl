// MinGRU on the GEMM backend: the encoder h0 = relu(x0 . W0 + b0), then per layer
// gate = in . [Wz; Wh] + [bz; bh] (one GEMM: the gates don't depend on the state) and the
// elementwise recurrence h = (1 - sigmoid(z)) * h + sigmoid(z) * tanh(h~), then the head.
// - run_rollout: per step, obs -> encoder -> per layer a GEMM with the recurrence (EPI 6) ->
//   head_sample (+ env step, + state resets).
// - run_backward: chunks of whole agent sequences (no gradient carry between chunks), rows
//   step-major within a chunk (see Chunk), so with every agent in one chunk its obs are the
//   patches store as is.
// - The rollout's state is f16 [run][layer][agent][N_HIDDEN] scratch in layer_h after the
//   encoder's output, seeded from and written back to rnn_h's last slice (the carry; gemm has 2).
//   Layer l's state doubles as layer l + 1's (or the head's) input. rnn_h's first slice keeps
//   step 0's for the backward scans, which rebuild every later step's from the layer outputs.
// - Backward, per run: bwd_h holds the encoder's output, then every layer's output y, then every
//   layer's gate; grad_h holds dy (dLoss/d(the current layer's output), last the encoder's),
//   grad_out dlogits, then dg. dy runs in place: each layer's scan reads it before that layer's dX
//   GEMM overwrites it.
#include "gemm_common.cuh"

__global__ void copy_state(Buffers bufs, f16 *state, i32 agents_per_run, i32 load) {
    i32 run_id = blockIdx.y;
    i32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= agents_per_run * N_LAYERS * N_HIDDEN) return;
    i32 a = i / (N_LAYERS * N_HIDDEN), l = i / N_HIDDEN % N_LAYERS, j = i % N_HIDDEN;
    i32 agent_idx = run_id * agents_per_run + a;
    i64 slice = (i64)bufs.n_runs * agents_per_run * N_LAYERS * N_HIDDEN;
    i64 off = ((i64)agent_idx * N_LAYERS + l) * N_HIDDEN + j;
    f32 *carry = &bufs.rnn_h[slice + off];
    f16 *st = &state[((i64)(run_id * N_LAYERS + l) * agents_per_run + a) * N_HIDDEN + j];
    if (load) {
        *st = __float2half(*carry);
        bufs.rnn_h[off] = __half2float(*st);
    } else *carry = __half2float(*st);
}

__global__ void
gru_scan_fwd(Envs envs, Buffers bufs, f16 *gate, f16 *y, i32 l,
             Chunk c, i32 agents_per_run, i64 s_gate, i64 s_y) {
    i32 run_id = blockIdx.y;
    i32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= c.n_ag * N_HIDDEN) return;
    i32 a = i / N_HIDDEN, j = i % N_HIDDEN;
    i32 agent_idx = run_id * agents_per_run + c.a0 + a;
    f16 *g_run = &gate[run_id * s_gate], *y_run = &y[run_id * s_y];
    f32 h = bufs.rnn_h[((i64)agent_idx * N_LAYERS + l) * N_HIDDEN + j];
    for (i32 t = 0; t < bufs.n_steps; t++) {
        i64 row = (i64)t * c.n_ag + a;
        f16 *g = &g_run[row * 2 * N_HIDDEN];
        f32 z = 1.f / (1.f + __expf(-__half2float(g[j])));
        h = (1.f - z) * h + z * tanhf(__half2float(g[N_HIDDEN + j]));
        g[j] = __float2half(z);
        y_run[row * N_HIDDEN + j] = __float2half(h);
        if (bufs.done[t * envs.n_agents + agent_idx]) h = 0.f;
    }
}

__global__ void
gru_scan_bwd(Envs envs, Buffers bufs, const f16 *gate, const f16 *y, const f16 *dy, f16 *dg,
             i32 l, Chunk c, i32 agents_per_run, i64 s_gate, i64 s_y, i64 s_dy, i64 s_dg) {
    i32 run_id = blockIdx.y;
    i32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= c.n_ag * N_HIDDEN) return;
    i32 a = i / N_HIDDEN, j = i % N_HIDDEN;
    i32 agent_idx = run_id * agents_per_run + c.a0 + a;
    const f16 *g_run = &gate[run_id * s_gate], *y_run = &y[run_id * s_y];
    const f16 *dy_run = &dy[run_id * s_dy];
    f16 *dg_run = &dg[run_id * s_dg];
    f32 carry = 0.f;
    for (i32 t = bufs.n_steps - 1; t >= 0; t--) {
        i64 row = (i64)t * c.n_ag + a;
        const f16 *g = &g_run[row * 2 * N_HIDDEN];
        f32 z = __half2float(g[j]);  // post-sigmoid, from gru_scan_fwd
        f32 ht = tanhf(__half2float(g[N_HIDDEN + j]));  // from the f16 pre-activation, as gru_scan_fwd's
        i32 reset = t > 0 && bufs.done[(t - 1) * envs.n_agents + agent_idx];  // h_prev was zeroed
        f32 h_prev = t == 0 ? bufs.rnn_h[((i64)agent_idx * N_LAYERS + l) * N_HIDDEN + j]
                            : reset ? 0.f : __half2float(y_run[(row - c.n_ag) * N_HIDDEN + j]);
        f32 d = __half2float(dy_run[row * N_HIDDEN + j]) + carry;
        f16 *dg_row = &dg_run[row * 2 * N_HIDDEN];
        dg_row[j] = __float2half(d * (ht - h_prev) * z * (1.f - z));
        dg_row[N_HIDDEN + j] = __float2half(d * z * (1.f - ht * ht));
        carry = reset ? 0.f : d * (1.f - z);
    }
}

extern "C" {

static i32 mingru_chunk_agents(i32 agents_per_run, i32 n_steps) {
    return max(1, min(agents_per_run, GEMM_BWD_CHUNK / n_steps));
}

i32 bwd_chunk_rows(i32 agents_per_run, i32 n_steps) {
    return mingru_chunk_agents(agents_per_run, n_steps) * n_steps;
}

void run_rollout(Envs *envs, Buffers *bufs, Net *net, RunConfig *config) {
    i32 n_runs = bufs->n_runs, agents_per_run = envs->n_agents / n_runs;
    const f16 *net_w = (const f16 *)net->w, *net_b = (const f16 *)net->b;
    i64 stride_x = (i64)agents_per_run * N_OBS, s_enc = (i64)agents_per_run * N_HIDDEN;
    i64 s_state = (i64)N_LAYERS * agents_per_run * N_HIDDEN;
    f16 *enc = net->layer_h, *state = &enc[n_runs * s_enc];
    const f16 *h_last = &state[(i64)(N_LAYERS - 1) * agents_per_run * N_HIDDEN];
    dim3 g_state(CDIV(agents_per_run * N_LAYERS * N_HIDDEN, THREADS), n_runs);
    copy_state<<<g_state, THREADS>>>(*bufs, state, agents_per_run, 1);
    for (i32 step = 0; step < bufs->n_steps; step++) {
        i64 stride_in;
        const f16 *in = rollout_obs(envs, bufs, net, config, step, net->layer_in, stride_x,
                                    &stride_in);
        layer0_forward(net, agents_per_run, n_runs, in, stride_in, enc, s_enc);
        for (i32 l = 0; l < N_LAYERS; l++) {
            const f16 *in_l = l == 0 ? enc : &state[(i64)(l - 1) * agents_per_run * N_HIDDEN];
            GemmBatch bat = {n_runs, l == 0 ? s_enc : s_state, net->w_size, s_state, net->b_size, 0};
            f16 *state_l = &state[(i64)l * agents_per_run * N_HIDDEN];
            gemm_launch<0, 0, 6>(in_l, &net_w[gru_w_off(l)], nullptr, state_l, &net_b[gru_b_off(l)],
                                 nullptr, agents_per_run, 2 * N_HIDDEN, N_HIDDEN, 1.f, 1, bat);
        }
        launch_head_sample(envs, bufs, net, step, h_last, s_state, state);
    }
    copy_state<<<g_state, THREADS>>>(*bufs, state, agents_per_run, 0);
    gae_and_stats<<<dim3(CDIV(agents_per_run, WARP_SIZE), n_runs), WARP_SIZE>>>(*envs, *bufs, config, agents_per_run);
    launch_mean_metrics(envs, bufs, 0);
}

void run_backward(Envs *envs, Buffers *bufs, Net *net, RunConfig *config, i32 obs_norm, i32 value_norm) {
    i32 n_runs = bufs->n_runs, agents_per_run = envs->n_agents / n_runs, n_steps = bufs->n_steps;
    i32 chunk_agents = mingru_chunk_agents(agents_per_run, n_steps);
    i32 chunk_rows = chunk_agents * n_steps;
    f32 inv_bs = 1.f / (agents_per_run * n_steps);
    const f16 *net_w = (const f16 *)net->w, *net_b = (const f16 *)net->b;
    i32 slot_stride = bwd_norm_slot_stride(agents_per_run, n_steps);
    i64 s_x0 = (i64)chunk_rows * N_OBS, s_enc = (i64)chunk_rows * N_HIDDEN;
    i64 s_y = (i64)chunk_rows * N_HIDDEN;
    i64 s_gate = (i64)chunk_rows * 2 * N_HIDDEN, s_dy = (i64)chunk_rows * N_HIDDEN;
    i64 s_dg = (i64)chunk_rows * max(2 * N_HIDDEN, N_OUT);
    f16 *enc = net->bwd_h, *y[N_LAYERS], *gate[N_LAYERS];
    for (i32 l = 0; l < N_LAYERS; l++) {
        y[l] = &enc[n_runs * s_enc + l * n_runs * s_y];
        gate[l] = &enc[n_runs * (s_enc + N_LAYERS * s_y) + l * n_runs * s_gate];
    }
    f16 *dy = net->grad_h, *dg = net->grad_out;
    for (i32 a0 = 0; a0 < agents_per_run; a0 += chunk_agents) {
        i32 n_ag = min(chunk_agents, agents_per_run - a0);
        Chunk c = {n_ag * n_steps, 0, a0, n_ag};
        i32 acc = a0 > 0;  // the first chunk overwrites dw/db, later ones add
        dim3 g_scan(CDIV(n_ag * N_HIDDEN, THREADS), n_runs);
        i64 s_in0;
        i32 slot_base = (a0 / chunk_agents) * bwd_slots_per_chunk(chunk_rows);
        const f16 *x0 = backward_obs(envs, bufs, net, config, c, net->bwd_x0, s_x0, slot_base,
                                     slot_stride, &s_in0);
        layer0_forward(net, c.n, n_runs, x0, s_in0, enc, s_enc);
        for (i32 l = 0; l < N_LAYERS; l++) {
            const f16 *in = l == 0 ? enc : y[l - 1];
            GemmBatch bat = {n_runs, l == 0 ? s_enc : s_y, net->w_size, s_gate, net->b_size, 0};
            gemm_launch<0, 0, 3>(in, &net_w[gru_w_off(l)], nullptr, gate[l], &net_b[gru_b_off(l)],
                                 nullptr, c.n, 2 * N_HIDDEN, N_HIDDEN, 1.f, 1, bat);
            gru_scan_fwd<<<g_scan, THREADS>>>(*envs, *bufs, gate[l], y[l],
                                              l, c, agents_per_run, s_gate, s_y);
        }
        head_backward<<<dim3(CDIV(c.n, BLOCK_WARPS), n_runs), THREADS>>>(
            *envs, *bufs, *net, config, c, agents_per_run, y[N_LAYERS - 1], dg, dy,
            s_y, s_dy, s_dg);
        layer_grads(net, c.n, n_runs, dg, s_dg, y[N_LAYERS - 1], s_y, N_OUT, N_HIDDEN,
                    head_w_off(net->w_size), head_b_off(net->b_size), inv_bs, acc);
        for (i32 l = N_LAYERS - 1; l >= 0; l--) {
            gru_scan_bwd<<<g_scan, THREADS>>>(*envs, *bufs, gate[l], y[l], dy, dg,
                                              l, c, agents_per_run, s_gate, s_y, s_dy, s_dg);
            const f16 *in = l == 0 ? enc : y[l - 1];
            layer_grads(net, c.n, n_runs, dg, s_dg, in, l == 0 ? s_enc : s_y,
                        2 * N_HIDDEN, N_HIDDEN, gru_w_off(l), gru_b_off(l), inv_bs, acc);
            GemmBatch bat = {n_runs, s_dg, net->w_size, s_dy, 0, l == 0 ? s_enc : 0};
            if (l == 0)  // into the encoder: relu-masked by its output
                gemm_launch<0, 1, 4>(dg, &net_w[gru_w_off(l)], nullptr, dy, nullptr, enc,
                                     c.n, N_HIDDEN, 2 * N_HIDDEN, 1.f, 1, bat);
            else
                gemm_launch<0, 1, 5>(dg, &net_w[gru_w_off(l)], nullptr, dy, nullptr, nullptr,
                                     c.n, N_HIDDEN, 2 * N_HIDDEN, 1.f, 1, bat);
        }
        layer_grads(net, c.n, n_runs, dy, s_dy, x0, s_in0,
                    N_HIDDEN, N_OBS, get_w_off(0), get_b_off(0), inv_bs, acc);
    }
    backward_epilogue(envs, bufs, net, slot_stride, obs_norm, value_norm);
}

}  // extern "C"
