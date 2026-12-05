// The OpenMP runtime clang -fopenmp calls for net.h's and optim.h's `parallel for`s (not nested): fork/join on a
// thread pool, plus the static and dynamic loop schedules. Thread 0 is the caller: the page (1 thread) or the train
// worker, which may block. Threads 1.. are env.js's worker threads on its shared memory: each sets __stack_pointer to
// thread_stack_top(tid), then calls thread_main(tid), which never returns.
#pragma once
#include <stdlib.h>

#define MAX_THREADS 8  // as env.js's cap
#define THREAD_STACK (64 << 10)  // as the -z stack-size default that thread 0 runs on
#define MAX_TASK_ARGS 16
#define SPIN_WAITS 20000  // a parallel for takes ~0.1-1 ms: spinning a few us first skips atomic.wait's wakeup latency

typedef void (*Microtask)(int *gtid, int *btid, ...);

static unsigned char thread_stacks[MAX_THREADS - 1][THREAD_STACK] __attribute__((aligned(16)));
static struct {
    int n_threads;
    int team;        // the running region's thread count: n_threads, or 1 in a serialized region
    int gen;         // bumped per fork, the waiting threads watch it
    int n_running;   // threads 1.. still in the current fork
    int next;        // the dynamic schedule's shared counter
    Microtask task;
    int argc;
    void *argv[MAX_TASK_ARGS];
} pool = {.n_threads = 1, .team = 1};
static struct { int lb, ub, chunk; } dispatch[MAX_THREADS];

int omp_get_max_threads(void) { return pool.n_threads; }

static inline void wait_while(int *p, int value) {
    for (int i = 0; i < SPIN_WAITS; i++)
        if (__atomic_load_n(p, __ATOMIC_ACQUIRE) != value) return;
    while (__atomic_load_n(p, __ATOMIC_ACQUIRE) == value) __builtin_wasm_memory_atomic_wait32(p, value, -1);
}

// call_indirect traps unless the call's type matches the outlined function's exactly, so a variadic call won't do:
// one case per argument count
#define ARGS0(X)
#define ARGS1(X) X(0)
#define ARGS2(X) ARGS1(X) X(1)
#define ARGS3(X) ARGS2(X) X(2)
#define ARGS4(X) ARGS3(X) X(3)
#define ARGS5(X) ARGS4(X) X(4)
#define ARGS6(X) ARGS5(X) X(5)
#define ARGS7(X) ARGS6(X) X(6)
#define ARGS8(X) ARGS7(X) X(7)
#define ARGS9(X) ARGS8(X) X(8)
#define ARGS10(X) ARGS9(X) X(9)
#define ARGS11(X) ARGS10(X) X(10)
#define ARGS12(X) ARGS11(X) X(11)
#define ARGS13(X) ARGS12(X) X(12)
#define ARGS14(X) ARGS13(X) X(13)
#define ARGS15(X) ARGS14(X) X(14)
#define ARGS16(X) ARGS15(X) X(15)
#define TASK_TYPE(i) , void *
#define TASK_ARG(i) , a[i]
#define TASK_CASE(k) \
    case k: ((void (*)(int *, int * ARGS##k(TASK_TYPE)))pool.task)(&tid, &tid ARGS##k(TASK_ARG)); break;

static void run_task(int tid) {
    void **a = pool.argv;
    switch (pool.argc) {
    TASK_CASE(0) TASK_CASE(1) TASK_CASE(2) TASK_CASE(3) TASK_CASE(4) TASK_CASE(5) TASK_CASE(6) TASK_CASE(7)
    TASK_CASE(8) TASK_CASE(9) TASK_CASE(10) TASK_CASE(11) TASK_CASE(12) TASK_CASE(13) TASK_CASE(14) TASK_CASE(15)
    TASK_CASE(16)
    default: __builtin_trap();
    }
}

void thread_main(int tid) {
    for (int gen = 0;; gen++) {  // a thread that starts late still sees the first fork, which waits for it
        wait_while(&pool.gen, gen);
        run_task(tid);
        if (__atomic_sub_fetch(&pool.n_running, 1, __ATOMIC_ACQ_REL) == 0)
            __builtin_wasm_memory_atomic_notify(&pool.n_running, 1);
    }
}

size_t thread_stack_top(int tid) { return (size_t)thread_stacks[tid - 1] + THREAD_STACK; }

void set_n_threads(int n) {  // after threads 1..n-1 started
    pool.n_threads = n;
    pool.team = n;
}

void __kmpc_fork_call(void *loc, int argc, Microtask task, ...) {
    if (argc > MAX_TASK_ARGS) __builtin_trap();
    __builtin_va_list va;
    __builtin_va_start(va, task);
    for (int i = 0; i < argc; i++) pool.argv[i] = __builtin_va_arg(va, void *);
    __builtin_va_end(va);
    pool.task = task;
    pool.argc = argc;
    pool.next = 0;
    n_live++;  // stdlib.h's arena can't reset while the threads allocate
    pool.n_running = pool.n_threads - 1;
    if (pool.n_running > 0) {
        __atomic_add_fetch(&pool.gen, 1, __ATOMIC_ACQ_REL);
        __builtin_wasm_memory_atomic_notify(&pool.gen, -1);
    }
    run_task(0);
    while (1) {
        int n = __atomic_load_n(&pool.n_running, __ATOMIC_ACQUIRE);
        if (n == 0) break;
        wait_while(&pool.n_running, n);
    }
    n_live--;
}

int __kmpc_global_thread_num(void *loc) { return 0; }  // only called outside regions, as nothing nests

void __kmpc_serialized_parallel(void *loc, int gtid) {
    pool.team = 1;
    pool.next = 0;
}

void __kmpc_end_serialized_parallel(void *loc, int gtid) { pool.team = pool.n_threads; }

// dynamic schedule: chunks off the shared counter, ub inclusive
void __kmpc_dispatch_init_4(void *loc, int gtid, int sched, int lb, int ub, int st, int chunk) {
    dispatch[gtid].lb = lb;
    dispatch[gtid].ub = ub;
    dispatch[gtid].chunk = chunk < 1 ? 1 : chunk;
}

int __kmpc_dispatch_next_4(void *loc, int gtid, int *p_last, int *p_lb, int *p_ub, int *p_st) {
    int chunk = dispatch[gtid].chunk, ub = dispatch[gtid].ub;
    int lb = dispatch[gtid].lb + __atomic_fetch_add(&pool.next, chunk, __ATOMIC_RELAXED);
    if (lb > ub) return 0;
    int chunk_ub = lb + chunk - 1;
    *p_lb = lb;
    *p_ub = chunk_ub < ub ? chunk_ub : ub;
    *p_st = 1;
    *p_last = *p_ub == ub;
    return 1;
}

void __kmpc_dispatch_deinit(void *loc, int gtid) {}  // emitted after dynamic loops since clang 21

// static schedule (unchunked): one contiguous block per thread
#define STATIC_INIT(name, I)                                                                               \
void name(void *loc, int gtid, int sched, int *p_last, I *p_lb, I *p_ub, I *p_st, I incr, I chunk) {      \
    I n = *p_ub - *p_lb + 1, team = pool.team;                                                            \
    I per = n / team, extra = n % team;                                                                   \
    I lb = *p_lb + gtid * per + (gtid < extra ? gtid : extra);                                            \
    I len = per + (gtid < extra);                                                                         \
    *p_last = gtid == team - 1;                                                                           \
    *p_lb = lb;                                                                                           \
    *p_ub = lb + len - 1;                                                                                 \
}
STATIC_INIT(__kmpc_for_static_init_4, int)
STATIC_INIT(__kmpc_for_static_init_8, long long)

void __kmpc_for_static_fini(void *loc, int gtid) {}
