#pragma once
#include <stddef.h>
#include <stdint.h>
typedef uint8_t u8;
typedef uint16_t u16;
typedef uint32_t u32;
typedef uint64_t u64;
typedef int8_t i8;
typedef int16_t i16;
typedef int32_t i32;
typedef int64_t i64;
typedef float f32;
typedef double f64;

#include <math.h>  // web builds resolve these to web/libc/
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef __CUDACC__
#define inline __device__ __host__ inline
#endif
enum { METRIC_REWARD_COL,
       METRIC_DONE_COL,
       METRIC_RETURN_COL,
       METRIC_POLICY_LOSS_COL,
       METRIC_ENTROPY_COL,
       METRIC_VALUE_LOSS_COL,
       METRIC_ENV_COL };
#define CDIV(a, b) (((a) + (b) - 1) / (b))
static inline i32 mini(i32 a, i32 b) { return a < b ? a : b; }
static inline i32 maxi(i32 a, i32 b) { return a > b ? a : b; }
static inline i32 clampi(i32 v, i32 lo, i32 hi) { return v < lo ? lo : v > hi ? hi : v; }
static inline f32 clampf(f32 v, f32 lo, f32 hi) { return fminf(fmaxf(v, lo), hi); }
static inline void print_sextant(i32 bits) {  // dot (row, col): bit 2 * row + col
    if (bits == 21) printf("▌");
    else if (bits == 42) printf("▐");
    else if (bits == 63) printf("█");
    else printf("\xf0\x9f\xac%c", 0x7F + bits - (bits > 21) - (bits > 42));
}
#ifdef __CUDACC__
#undef inline  // optim.cuh/gemm.cuh include core.h: their host helpers stay host-only
#endif

#ifdef __CUDACC__
#define WARP_SIZE 32
#define THREADS 256

__device__ __inline__ f32 warp_sum(f32 v) {
    for (i32 offset = WARP_SIZE / 2; offset > 0; offset /= 2)
        v += __shfl_down_sync(0xffffffff, v, offset);
    return v;
}
#endif
