// MLP on the GEMM backend. run_rollout: per step, the previous step's head_sample (+ env step) and
// the obs, then forward_layers. run_backward: chunks of rows, each re-run forward, then the head's
// and every layer's grads as big GEMMs.
// - forward_layers: layer 0 (l0_forward or a GEMM), then layers 1..N_LAYERS-1 (chain_kernel or
//   GEMMs). out[l] receives layer l's output: the chain runs in place on out[0] and skips the
//   store where out[l] is nullptr (CHAIN_K0: out[0] too).
// - Per-layer GEMMs ping-pong: run in place, a CTA could overwrite activations another column tile
//   has yet to read (N_HIDDEN > 128). chain_kernel is safe in place: each thread rewrites what it
//   read.
// - CHAIN_K0: chain_kernel runs layer 0 too (K0 = N_OBS) where l0_forward would (N_OBS <= 64 bounds
//   its x0 hi + lo fragments), or where the GEMM would and W0 fits the chain's smem (no x0_lo).
// - Backward: h[l >= 1] is layer l's input (layer l - 1's output), dout[l] dLoss/d(layer l's
//   output), produced top-down. The chain needs every dout at once for the dW/db (grad_h has the
//   extra slots, see setup_flash); h[N_LAYERS] is free once the head is done.
#include "gemm_common.cuh"
#define CHAIN_K0 (N_LAYERS > 1 && MLP_CHAIN && N_OBS % 2 == 0 && (FUSE_L0 ? N_OBS <= 64 : \
                  ChainCfg<N_HIDDEN, false, N_OBS>::BYTES <= CHAIN_MAX_SMEM) ? N_OBS : 0)

extern "C" i32 bwd_chunk_rows(i32 agents_per_run, i32 n_steps) {
    return min(agents_per_run * n_steps, GEMM_BWD_CHUNK);
}

static const f16 *  // the last layer's output
forward_layers(const Net *net, i32 n, i32 n_runs, const f16 *x0, i64 stride_x,
               f16 *const *out, i64 stride_h) {
    const f16 *net_w = (const f16 *)net->w, *net_b = (const f16 *)net->b;
    if (!CHAIN_K0) layer0_forward(net, n, n_runs, x0, stride_x, out[0], stride_h);
#if N_LAYERS > 1 && MLP_CHAIN
    ChainPtrs<N_LAYERS - 1> fwd;
    for (i32 l = 1; l < N_LAYERS; l++) {
        fwd.w[l - 1] = &net_w[get_w_off(l)];
        fwd.aux[l - 1] = &net_b[get_b_off(l)];
        fwd.out[l - 1] = out[l];
    }
    fwd.x0_lo = X0_LO ? &x0[n_runs * stride_x] : nullptr;
    fwd.w0 = &net_w[get_w_off(0)];
    fwd.b0 = &net_b[get_b_off(0)];
    fwd.out0 = out[0];
    fwd.s_x = stride_x;
    const f16 *in = CHAIN_K0 ? x0 : out[0];
    chain_launch<N_HIDDEN, N_LAYERS - 1, false, CHAIN_K0>(n, n_runs, in, fwd, stride_h, net->w_size,
                                                          net->b_size);
#else
    for (i32 l = 1; l < N_LAYERS; l++) {
        GemmBatch bat = {n_runs, stride_h, net->w_size, stride_h, net->b_size, 0};
        gemm_launch<0, 0, 1>(out[l - 1], &net_w[get_w_off(l)], nullptr, out[l],
                             &net_b[get_b_off(l)], nullptr, n, N_HIDDEN, N_HIDDEN, 1.f, 1, bat);
    }
#endif
    return out[N_LAYERS - 1];
}

extern "C" {

void run_rollout(Envs *envs, Buffers *bufs, Net *net, RunConfig *config) {
    i32 n_runs = bufs->n_runs, agents_per_run = envs->n_agents / n_runs;
    i64 stride_x = (i64)agents_per_run * N_OBS, stride_h = (i64)agents_per_run * N_HIDDEN;
    f16 *h_pp[2] = {net->layer_h, &net->layer_h[(i64)n_runs * stride_h]};  // GEMMs' ping-pong
    f16 *out[N_LAYERS];
    for (i32 l = 0; l < N_LAYERS; l++)
        out[l] = !MLP_CHAIN ? h_pp[l & 1]
                : (l == 0 && !CHAIN_K0) || l == N_LAYERS - 1 ? h_pp[0] : nullptr;
    const f16 *h_last = nullptr;
    for (i32 step = 0; step < bufs->n_steps; step++) {
        i64 stride_in;
        const f16 *in = rollout_obs(envs, bufs, net, config, step, net->layer_in, stride_x,
                                    &stride_in, h_last, stride_h);
        h_last = forward_layers(net, agents_per_run, n_runs, in, stride_in, out, stride_h);
    }
    launch_head_sample(envs, bufs, net, bufs->n_steps - 1, h_last, stride_h);
    gae_and_stats<<<dim3(CDIV(agents_per_run, WARP_SIZE), n_runs), WARP_SIZE>>>(*envs, *bufs, config, agents_per_run);
    launch_mean_metrics(envs, bufs, 0);
}

void run_backward(Envs *envs, Buffers *bufs, Net *net, RunConfig *config, i32 obs_norm, i32 value_norm) {
    i32 n_runs = bufs->n_runs, agents_per_run = envs->n_agents / n_runs;
    i32 bs_per_run = agents_per_run * bufs->n_steps;
    i32 chunk_rows = bwd_chunk_rows(agents_per_run, bufs->n_steps);
    f32 inv_bs = 1.f / bs_per_run;
    const f16 *net_w = (const f16 *)net->w;
    i32 slot_stride = bwd_norm_slot_stride(agents_per_run, bufs->n_steps);
    f16 *h[N_LAYERS + 1];
    i64 stride_x = (i64)chunk_rows * N_OBS, stride_h = (i64)chunk_rows * N_HIDDEN;
    for (i32 l = 1; l <= N_LAYERS; l++) h[l] = &net->bwd_h[(l - 1) * n_runs * stride_h];
    i64 stride_out = (i64)chunk_rows * N_OUT;
    f16 *dout[N_LAYERS];
    for (i32 k = 0; k < N_LAYERS; k++)  // the k-th produced is dout[N_LAYERS - 1 - k]
#if MLP_CHAIN
        dout[N_LAYERS - 1 - k] = k == 1 ? h[N_LAYERS]
                                : &net->grad_h[max(k - 1, 0) * (i64)n_runs * stride_h];
#else
        dout[N_LAYERS - 1 - k] = (k & 1) ? h[N_LAYERS] : net->grad_h;
#endif
#if N_LAYERS > 1 && MLP_CHAIN
    ChainPtrs<N_LAYERS - 1> bwd;  // layers N_LAYERS-1..1, top-down
    for (i32 i = 0; i < N_LAYERS - 1; i++) {
        i32 l = N_LAYERS - 1 - i;
        bwd.w[i] = &net_w[get_w_off(l)];
        bwd.aux[i] = h[l];
        bwd.out[i] = dout[l - 1];
    }
#endif
    for (i32 row0 = 0; row0 < bs_per_run; row0 += chunk_rows) {
        Chunk c = {min(chunk_rows, bs_per_run - row0), row0, 0, agents_per_run};
        i32 acc = row0 > 0;  // the first chunk overwrites dw/db, later ones add
        i64 stride_in;
        i32 slot_base = (row0 / chunk_rows) * bwd_slots_per_chunk(chunk_rows);
        const f16 *x0 = backward_obs(envs, bufs, net, config, c, net->bwd_x0, stride_x, slot_base,
                                     slot_stride, &stride_in);
        forward_layers(net, c.n, n_runs, x0, stride_in, &h[1], stride_h);
        head_backward<<<dim3(CDIV(c.n, BLOCK_WARPS), n_runs), THREADS>>>(
            *envs, *bufs, *net, config, c, agents_per_run, h[N_LAYERS], net->grad_out, net->grad_h,
            stride_h, stride_h, stride_out);
        layer_grads(net, c.n, n_runs, net->grad_out, stride_out, h[N_LAYERS], stride_h, N_OUT,
                    N_HIDDEN, head_w_off(net->w_size), head_b_off(net->b_size), inv_bs, acc);
#if N_LAYERS > 1 && MLP_CHAIN
        chain_launch<N_HIDDEN, N_LAYERS - 1, true>(c.n, n_runs, dout[N_LAYERS - 1], bwd, stride_h,
                                                   net->w_size, 0);
#endif
        for (i32 l = N_LAYERS - 1; l >= 0; l--) {
            layer_grads(net, c.n, n_runs, dout[l], stride_h, l ? h[l] : x0, l ? stride_h : stride_in,
                        N_HIDDEN, l ? N_HIDDEN : N_OBS, get_w_off(l), get_b_off(l), inv_bs, acc);
            if (MLP_CHAIN || l == 0) continue;
            GemmBatch bat = {n_runs, stride_h, net->w_size, stride_h, 0, stride_h};
            gemm_launch<0, 1, 4>(dout[l], &net_w[get_w_off(l)], nullptr, dout[l - 1], nullptr,
                                 h[l], c.n, N_HIDDEN, N_HIDDEN, 1.f, 1, bat);
        }
    }
    backward_epilogue(envs, bufs, net, slot_stride, obs_norm, value_norm);
}

}  // extern "C"
