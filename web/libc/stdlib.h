#pragma once
#include <stddef.h>
#include <stdint.h>
#include <string.h>

extern uint8_t __heap_base;  // linker symbol: first free byte after data and stack
// bump arena, restarts at heap_floor once all blocks are freed: flash/cpu/net.h frees all
static size_t heap_top, heap_floor = (size_t)&__heap_base, n_live;
static inline void *malloc(size_t n) {  // threads allocate inside a fork, which holds a block live: no restart there
    if (__atomic_fetch_add(&n_live, 1, __ATOMIC_RELAXED) == 0) heap_top = heap_floor;
    n = (n + 15) / 16 * 16;  // 16 B aligned for simd128
    size_t p = __atomic_fetch_add(&heap_top, n, __ATOMIC_RELAXED);
    for (size_t end; (end = __builtin_wasm_memory_size(0) << 16) < p + n; )  // 64 KiB pages, maybe grown meanwhile
        __builtin_wasm_memory_grow(0, (p + n - end + 65535) >> 16);
    return (void *)p;
}
static inline void free(void *p) { __atomic_fetch_sub(&n_live, 1, __ATOMIC_RELAXED); }
static inline void *calloc(size_t n, size_t size) { return memset(malloc(n * size), 0, n * size); }
static inline void *heap_keep(size_t n) {  // not libc: lives forever, the floor moves above it. Only call with no blocks live
    void *p = malloc(n);
    n_live = 0;
    heap_floor = heap_top;
    return p;
}
