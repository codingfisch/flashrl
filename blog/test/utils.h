#include <string.h>

#ifdef __CUDACC__
static void check_cuda(cudaError_t e, const char *file, i32 line) {
    if (e != cudaSuccess) {
        printf("CUDA error %s:%d: %s\n", file, line, cudaGetErrorString(e));
        exit(1);
    }
}
#define CHECK_CUDA(x) check_cuda((x), __FILE__, __LINE__)
#endif

#define CONFIG (USE_PIXELS ? "pixels" : N_STEPS == 16 ? "steps16" : \
                N_HIDDEN == 64 ? "hidden64" : "default")
#define GREEN  "\033[32m"
#define YELLOW "\033[33m"
#define RED    "\033[31m"
#define RESET  "\033[0m"
static const char *err_color(f32 err) { return err < 1e-4f ? GREEN : err < 1e-3f ? YELLOW : RED; }
static const char *pct_color(f32 pct) { return pct < .01f ? GREEN : pct < 1.f ? YELLOW : RED; }

static void *to_host(const void *src, i32 n_bytes) {
    void *x = malloc(n_bytes);
#ifdef __CUDACC__
    cudaMemcpy(x, src, n_bytes, cudaMemcpyDefault);
#else
    memcpy(x, src, n_bytes);
#endif
    return x;
}

static void *load_bin(const char *file, i32 n_bytes) {
    char path[256];
    snprintf(path, sizeof(path), "data/%s/%s", CONFIG, file);
    void *x = malloc(n_bytes);
    FILE *f = fopen(path, "rb");
    if (!f || fread(x, 1, n_bytes, f) != (size_t)n_bytes) {
        printf("Failed to read %s (run python test_cookie2.py all)\n", path);
        exit(1);
    }
    fclose(f);
    return x;
}

static void *load_bin2(const char *a, const char *b, i32 n_bytes) {
    char file[64];
    snprintf(file, sizeof(file), "%s%s.bin", a, b);
    return load_bin(file, n_bytes);
}

static void load_to(const char *file, void *dst, i32 n_bytes) {
    void *x = load_bin(file, n_bytes);
#ifdef __CUDACC__
    cudaMemcpy(dst, x, n_bytes, cudaMemcpyDefault);
#else
    memcpy(dst, x, n_bytes);
#endif
    free(x);
}

static void load_param(const char *prefix, const char *name, f32 *dst, i32 n) {
    char file[64];
    snprintf(file, sizeof(file), "%s%s.bin", prefix, name);
    load_to(file, dst, n * sizeof(f32));
}

static void load_params(const char *prefix, f32 *w, f32 *b) {
    load_param(prefix, "w0", w, W0_SIZE);
    load_param(prefix, "b0", b, B0_SIZE);
    load_param(prefix, "w1", &w[W0_SIZE], W_SIZE - W0_SIZE);
    load_param(prefix, "b1", &b[B0_SIZE], B_SIZE - B0_SIZE);
}

static void check_mismatches(const char *name, const char *suffix, void *buf, i32 n, i32 size) {
    u8 *x = (u8 *)to_host(buf, n * size);
    u8 *py = (u8 *)load_bin2(name, suffix, n * size);
    i32 n_diff = 0;
    for (i32 i = 0; i < n; i++) n_diff += memcmp(&x[i * size], &py[i * size], size) != 0;
    f32 pct = 100.f * n_diff / n;
    printf("  %s mismatches: %s%.2f%%%s\n", name, pct_color(pct), pct, RESET);
    free(x); free(py);
}

static int cmp_f32(const void *a, const void *b) {
    f32 fa = *(const f32 *)a, fb = *(const f32 *)b;
    return (fa > fb) - (fa < fb);
}

static void check_median_error(const char *name, const char *suffix, f32 *buf, i32 n) {
    f32 *x = (f32 *)to_host(buf, n * sizeof(f32));
    f32 *py = (f32 *)load_bin2(name, suffix, n * sizeof(f32));
    for (i32 i = 0; i < n; i++) x[i] = fabsf(x[i] - py[i]);
    qsort(x, n, sizeof(f32), cmp_f32);
    f32 err = n % 2 ? x[n / 2] : (x[n / 2 - 1] + x[n / 2]) / 2.f;
    printf("  %s median error: %s%.0e%s\n", name, err_color(err), err, RESET);
    free(x); free(py);
}

static void check_rollout(Ram *ram, u8 *act, f32 *reward, i8 *done, f32 *value, f32 *adv,
                          i32 bs, const char *suffix) {
    check_mismatches("ram", suffix, ram, bs * sizeof(Ram) / sizeof(i32), sizeof(i32));
    check_mismatches("act", suffix, act, bs, 1);
    check_mismatches("reward", suffix, reward, bs, sizeof(f32));
    check_mismatches("done", suffix, done, bs, 1);
    check_median_error("value", suffix, value, bs);
    check_median_error("adv", suffix, adv, bs);
}

static void check_param(const char *label, const char *name,
                        f32 *mine, f32 *py, f32 *base, i32 start, i32 n) {
    f32 diff = 0.f, norm = 0.f;
    for (i32 i = start; i < start + n; i++) {
        f32 y = base ? py[i] - base[i] : py[i];
        diff += (mine[i] - py[i]) * (mine[i] - py[i]);
        norm += y * y;
    }
    f32 err = sqrtf(norm > 0.f ? diff / norm : diff);
    char full_name[32];
    snprintf(full_name, sizeof(full_name), label, name);
    printf("  %s rel error: %s%.0e%s\n", full_name, err_color(err), err, RESET);
}

static void check_params(const char *label, f32 *w, f32 *b,
                         const char *py_prefix, f32 *base_w, f32 *base_b) {
    f32 *my_w = (f32 *)to_host(w, W_SIZE * sizeof(f32));
    f32 *py_w = (f32 *)malloc(W_SIZE * sizeof(f32));
    f32 *my_b = (f32 *)to_host(b, B_SIZE * sizeof(f32));
    f32 *py_b = (f32 *)malloc(B_SIZE * sizeof(f32));
    load_params(py_prefix, py_w, py_b);
    check_param(label, "w0", my_w, py_w, base_w, 0, W0_SIZE);
    check_param(label, "b0", my_b, py_b, base_b, 0, B0_SIZE);
    check_param(label, "w1", my_w, py_w, base_w, W0_SIZE, W_SIZE - W0_SIZE);
    check_param(label, "b1", my_b, py_b, base_b, B0_SIZE, B_SIZE - B0_SIZE);
    free(my_w); free(my_b); free(py_w); free(py_b);
}
