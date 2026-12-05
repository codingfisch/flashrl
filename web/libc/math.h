#pragma once
#include <stdint.h>

static inline float expf(float x) {  // 2^n e^r with |r| <= ln2/2, degree-6 Taylor: <= 3 ulp, no call into JS
    x = x < -87.33f ? -87.33f : x > 88.72f ? 88.72f : x;
    float n = __builtin_rintf(x * 1.44269504f), r = x - n * .693145752f - n * 1.42860677e-6f;
    float p = 1.f + r * (1.f + r * (.5f + r * (.166666667f + r * (.0416666667f + r * (.00833333333f + r * .00138888889f)))));
    union { float f; int32_t i; } u = {p};
    u.i += (int32_t)n << 23;
    return u.f;
}
extern float logf(float x);  // these four come from env.js's LIBM
extern float cosf(float x);
extern float sinf(float x);
extern float tanhf(float x);
#define sqrtf     __builtin_sqrtf
#define copysignf __builtin_copysignf
#define ceilf     __builtin_ceilf
#define floorf    __builtin_floorf
#define fabsf     __builtin_fabsf
static inline float fmaxf(float a, float b) { return a >= b ? a : b; }  // the builtin calls an import
static inline float fminf(float a, float b) { return a <= b ? a : b; }
static inline long lrintf(float x) { return (long)__builtin_rintf(x); }
#define NAN   __builtin_nanf("")
#define isnan __builtin_isnan
