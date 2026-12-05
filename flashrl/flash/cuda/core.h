// Types and PTX helpers shared by every kernel file. __init__.py's C_* classes mirror the
// structs field by field; main.py's get_buffers and __init__.py's setup_flash allocate their
// tensors (shapes there, [run] first when per run).
// - rand_roll shifts reads of act_rand and env_rand, as main.rollout's roll.
// - rnn_h's last slice carries h over epochs.
// - Master weights are the f16 w/b plus the f32 residuals w_res/b_res.
// - Net's layer_in and on: GEMM-backend-only scratch (0 for tiny), laid out by gemm_*.cuh's
//   run_rollout/run_backward.
#pragma once
#include "../../env/core.h"
#include <cuda_fp16.h>
typedef half f16;

typedef struct {
    i32 rand_roll, n_runs, n_steps;
    u8 *env_ram;
    f32 *act, *metrics, *reward;
    i8 *done;
    f32 *value, *adv, *rnn_h, *act_rand, *env_rand, *running_return;
    f32 *adv_mean, *adv_std, *value_var, *value_mean, *block_sums;
    i32 *adv_block_counter;
    f32 *value_target_sums, *metrics_mean, *metric_slots;
    i32 *metric_counter;
} Buffers;

typedef struct {
    i32 is_rnn, n_obs, n_hidden, n_layers, n_output, w_size, b_size;
    void *w, *b;
    f32 *dw, *db, *w_res, *b_res;
    f32 *norm_mean, *norm_var, *norm_sum, *norm_sumsq;
    i32 *norm_count;
    f32 *block_dw, *block_db, *block_norm_sum, *block_norm_sumsq;
    f16 *layer_in, *layer_h, *patches_store, *grad_h, *grad_out, *bwd_x0, *bwd_h;
} Net;

typedef struct {
    f32 gamma, lambda_, entropy_coef, value_coef, lr, b1, b2, eps;
    f32 muon_momentum, weight_decay, norm_eps, muon_eps;
} RunConfig;

typedef struct { f32 *m_w, *v_w, *m_b, *v_b, *betas; } Adam;
typedef struct { f32 *m_w, *scratch; } Muon;
typedef struct {
    f32 momentum, fast_beta, fast_weight, slow_beta, beta2;
    f32 *vel, *lane, *scratch;  // vel: the fast and slow rails, lane: the equalizer's EMA
} Anvil2;

__device__ __host__ inline i32 n_matrices(Net net) {
    return net.is_rnn ? 2 * net.n_layers + 2 : net.n_layers + 1;
}

__device__ __host__ inline void matrix_shape(Net net, i32 i, i32 *n_rows, i32 *n_cols) {
    *n_rows = i == n_matrices(net) - 1 ? net.n_output : net.n_hidden;
    *n_cols = i ? net.n_hidden : net.n_obs;
}

__device__ __forceinline__ void ldmatrix_m8n8_x4(u32 *x_reg, f16 *x_ptr, u32 offset = 0) {
    u32 mem_x = __cvta_generic_to_shared(x_ptr) + offset;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(x_reg[0]), "=r"(x_reg[1]), "=r"(x_reg[2]), "=r"(x_reg[3])
                 : "r"(mem_x));
}

__device__ __forceinline__ void ldmatrix_m8n8_x2(u32 *x_reg, f16 *x_ptr, u32 offset = 0) {
    u32 mem_x = __cvta_generic_to_shared(x_ptr) + offset;
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(x_reg[0]), "=r"(x_reg[1])
                 : "r"(mem_x));
}

__device__ __forceinline__ void ldmatrix_m8n8_x2_trans(u32 *x_reg, f16 *x_ptr, u32 offset = 0) {
    u32 mem_x = __cvta_generic_to_shared(x_ptr) + offset;
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(x_reg[0]), "=r"(x_reg[1])
                 : "r"(mem_x));
}

__device__ __forceinline__ void ldmatrix_m8n8_x4_trans(u32 *x_reg, f16 *x_ptr, u32 offset = 0) {
    u32 mem_x = __cvta_generic_to_shared(x_ptr) + offset;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(x_reg[0]), "=r"(x_reg[2]), "=r"(x_reg[1]), "=r"(x_reg[3])  // the A fragment order
                 : "r"(mem_x));
}

__device__ __forceinline__ void mma_m16n8k16_f16(u32 *w_reg, u32 *x_reg, u32 *b_reg, u32 *h_reg) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                 "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%8, %9};\n"
                 : "=r"(h_reg[0]), "=r"(h_reg[1])
                 : "r"(w_reg[0]), "r"(w_reg[1]), "r"(w_reg[2]), "r"(w_reg[3]),
                   "r"(x_reg[0]), "r"(x_reg[1]),
                   "r"(b_reg[0]), "r"(b_reg[1]));
}

__device__ __forceinline__ void mma_m16n8k16_f32(u32 *w_reg, u32 *x_reg, f32 *h_reg) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                 : "+f"(h_reg[0]), "+f"(h_reg[1]), "+f"(h_reg[2]), "+f"(h_reg[3])
                 : "r"(w_reg[0]), "r"(w_reg[1]), "r"(w_reg[2]), "r"(w_reg[3]),
                   "r"(x_reg[0]), "r"(x_reg[1]));
}

__device__ __forceinline__ void mma_m16n8k16_f16(u32 *w_reg, u32 *x_reg, u32 *h_reg) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                 "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
                 : "+r"(h_reg[0]), "+r"(h_reg[1])
                 : "r"(w_reg[0]), "r"(w_reg[1]), "r"(w_reg[2]), "r"(w_reg[3]),
                   "r"(x_reg[0]), "r"(x_reg[1]));
}

__device__ __forceinline__ void movmatrix_m8n8_trans(u32 *src_reg, u32 *dest_reg) {
    asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(dest_reg[0]) : "r"(src_reg[0]));
}

template <i32 BYTES>  // .cg only exists for 16 B
__device__ __forceinline__ void cp_async(u32 dst, const void *src, i32 src_bytes) {
    if (BYTES == 16)
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                     :: "r"(dst), "l"(src), "r"(src_bytes));
    else
        asm volatile("cp.async.ca.shared.global [%0], [%1], %2, %3;\n"
                     :: "r"(dst), "l"(src), "n"(BYTES), "r"(src_bytes));
}

__device__ __forceinline__ void cp_async_commit_wait() {
    asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;\n" ::);
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <i32 GROUPS_LEFT>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(GROUPS_LEFT));
}

__device__ __forceinline__ void relu(u32 *x_reg) {
    u32 zero = 0;
    asm volatile("max.f16x2 %0, %1, %2;\n" : "=r"(x_reg[0]) : "r"(x_reg[0]), "r"(zero));
    asm volatile("max.f16x2 %0, %1, %2;\n" : "=r"(x_reg[1]) : "r"(x_reg[1]), "r"(zero));
}

__device__ __forceinline__ void sigmoid(u32 *x_reg) {
    for (i32 i = 0; i < 2; i++) {
        float2 f = __half22float2(*reinterpret_cast<half2 *>(&x_reg[i]));
        f.x = 1.f / (1.f + __expf(-f.x));
        f.y = 1.f / (1.f + __expf(-f.y));
        half2 h = __float22half2_rn(f);
        x_reg[i] = *reinterpret_cast<u32 *>(&h);
    }
}

__device__ __forceinline__ void tanh_frag(u32 *x_reg) {
    for (i32 i = 0; i < 2; i++) {
        float2 f = __half22float2(*reinterpret_cast<half2 *>(&x_reg[i]));
        half2 h = __floats2half2_rn(tanhf(f.x), tanhf(f.y));
        x_reg[i] = *reinterpret_cast<u32 *>(&h);
    }
}

__device__ __forceinline__ i32 tc_row(i32 gid, i32 k) { return k < 2 ? gid : gid + 8; }
__device__ __forceinline__ i32 tc_col(i32 tid_in_group, i32 k) { return tid_in_group * 2 + (k & 1); }
