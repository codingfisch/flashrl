#pragma once
// freestanding libc for --no-standard-libraries (web/Makefile's -isystem libc): flashrl's own #include <stdio.h> etc.
// resolve to these instead of the system's, so flashrl/ needs no wasm branch.
static inline int printf(const char *fmt, ...) { return 0; }  // not a macro: its args count as used
#define stdout 0
static inline int fflush(void *f) { return 0; }
