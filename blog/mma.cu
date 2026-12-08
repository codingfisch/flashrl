#include <stdio.h>
#include <stdint.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

typedef int32_t  i32;
typedef uint32_t u32;
typedef __half   f16;
typedef float    f32;
typedef double   f64;

#define M         16
#define N         8
#define K         16
#define WARP_SIZE 32

void print_matrix(f16 *matrix, i32 rows, i32 cols, const char *name, i32 col_major) {
    printf("%s:\n", name);
    for (i32 i = 0; i < rows; i++) {
        for (i32 j = 0; j < cols; j++) {
            i32 idx = col_major ? (j * rows + i) : (i * cols + j);
            printf("%8.2f", __half2float(matrix[idx]));
        }
        printf("\n");
    }
}

__global__ void mma(f16 *a, f16 *b, f16 *c, u32 n_mmas) {
    __shared__ f16 a_s[M * K], b_s[K * N], c_s[M * N];
    i32 tid = threadIdx.x, bid = blockIdx.x;
    for (i32 i = tid; i < M * K; i += WARP_SIZE) a_s[i] = a[i];
    for (i32 i = tid; i < K * N; i += WARP_SIZE) b_s[i] = b[i];
    for (i32 i = tid; i < M * N; i += WARP_SIZE) c_s[i] = c[bid * M * N + i];
    __syncwarp();
    u32 a_reg[4], b_reg[2], c_reg[2];
    i32 gid = tid / 4, tid_in_group = tid % 4;
    for (i32 i = 0; i < 4; i++) {
        i32 row = (i < 2) ? gid : gid + 8;
        i32 col = (tid_in_group * 2) + (i % 2);
        ((f16 *)c_reg)[i] = c_s[row * N + col];
    }
    u32 a_s_ptr = (u32)__cvta_generic_to_shared(&a_s[(tid % 16) * K + (tid / 16)    * 8]);
    u32 b_s_ptr = (u32)__cvta_generic_to_shared(&b_s[(tid % 8)  * K + (tid / 8 % 2) * 8]);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(a_reg[0]), "=r"(a_reg[1]), "=r"(a_reg[2]), "=r"(a_reg[3]) : "r"(a_s_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(b_reg[0]), "=r"(b_reg[1]) : "r"(b_s_ptr));
    for (i32 i = 0; i < n_mmas; i++)
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                     "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%8, %9};\n"
                     : "=r"(c_reg[0]), "=r"(c_reg[1])
                     : "r"(a_reg[0]), "r"(a_reg[1]), "r"(a_reg[2]), "r"(a_reg[3]),
                       "r"(b_reg[0]), "r"(b_reg[1]),
                       "r"(c_reg[0]), "r"(c_reg[1]));
    for (i32 i = 0; i < 4; i++) {
        i32 row = (i < 2) ? gid : gid + 8;
        i32 col = (tid_in_group * 2) + (i % 2);
        c_s[row * N + col] = ((f16 *)c_reg)[i];
    }
    __syncwarp();
    for (i32 i = tid; i < M * N; i += WARP_SIZE) c[bid * M * N + i] = c_s[i];
}

int main() {
    char test = 0;
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    i32 n_blocks = 16 * prop.multiProcessorCount;  // 4 warps per tensor core (4 per SM) to get ~90% MFU
    i32 n_mmas   = test ? 1 : 2000;
    f16 *host_matrix_a = (f16 *)malloc(M * K            * sizeof(f16));
    f16 *host_matrix_b = (f16 *)malloc(K * N            * sizeof(f16));
    f16 *host_matrix_c = (f16 *)malloc(M * N * n_blocks * sizeof(f16));
    for (i32 m = 0; m < M; m++) {
        for (i32 k = 0; k < K; k++)
            host_matrix_a[m * K + k] = __float2half((f32)m + (f32)k / 10.f);
    }
    for (i32 k = 0; k < K; k++) {
        for (i32 n = 0; n < N; n++)
            host_matrix_b[n * K + k] = __float2half((f32)(k + 1) * (n + 1) / 10.f);
    }
    for (i32 i = 0; i < n_blocks; i++) {
        for (i32 m = 0; m < M; m++) {
            for (i32 n = 0; n < N; n++)
                host_matrix_c[i * M * N + m * N + n] = __float2half((f32)(m + 1) * (n + 1) / 10.f);
        }
    }
    f16 *matrix_a, *matrix_b, *matrix_c;
    cudaMalloc(&matrix_a, M * K            * sizeof(f16));
    cudaMalloc(&matrix_b, K * N            * sizeof(f16));
    cudaMalloc(&matrix_c, M * N * n_blocks * sizeof(f16));
    cudaMemcpy(matrix_a, host_matrix_a, M * K            * sizeof(f16), cudaMemcpyHostToDevice);
    cudaMemcpy(matrix_b, host_matrix_b, K * N            * sizeof(f16), cudaMemcpyHostToDevice);
    cudaMemcpy(matrix_c, host_matrix_c, M * N * n_blocks * sizeof(f16), cudaMemcpyHostToDevice);
    // Warmup MMA
    if (!test) mma<<<n_blocks, WARP_SIZE>>>(matrix_a, matrix_b, matrix_c, n_mmas);
    cudaDeviceSynchronize();
    f32 ms;
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);
    // Measured MMA
    mma<<<n_blocks, WARP_SIZE>>>(matrix_a, matrix_b, matrix_c, n_mmas);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&ms, start, stop);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) { printf("CUDA error: %s\n", cudaGetErrorString(err)); return 1; }
    f64 flops = (f64)(n_blocks * n_mmas) * (f64)(2 * M * N * K);
    printf("TFLOPs: %.1f\n", 1e-9 * flops / ms);
    if (test) {
        print_matrix(host_matrix_a, M, K, "Matrix A", 0);
        print_matrix(host_matrix_b, K, N, "Matrix B", 1);
        print_matrix(host_matrix_c, M, N, "Matrix C", 0);
        f16 error_matrix[M * N];
        for (i32 m = 0; m < M; m++) {
            for (i32 n = 0; n < N; n++) {
                f32 acc = __half2float(host_matrix_c[m * N + n]);
                for (i32 k = 0; k < K; k++) {
                    f32 a_val = __half2float(host_matrix_a[m * K + k]);
                    f32 b_val = __half2float(host_matrix_b[n * K + k]);
                    acc += a_val * b_val;
                }
                error_matrix[m * N + n] = __float2half(acc);
            }
        }
        cudaMemcpy(host_matrix_c, matrix_c, M * N * sizeof(f16), cudaMemcpyDeviceToHost);
        for (i32 i = 0; i < M * N; i++) {
            f32 diff = __half2float(host_matrix_c[i]) - __half2float(error_matrix[i]);
            error_matrix[i] = __float2half(diff);
        }
        print_matrix(host_matrix_c, M, N, "Result Matrix", 0);
        print_matrix(error_matrix,  M, N, "Error Matrix",  0);
    }
    return 0;
}
