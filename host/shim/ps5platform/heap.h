// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

// Linux host stand-in for PS5 Payload SDK <ps5platform/heap.h>
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct ps5_heap_stats {
    uintptr_t range_base;
    size_t range_bytes;
    size_t mapped_bytes;
    size_t peak_bytes;
    unsigned segments;
    unsigned long long libc_fallbacks;
    unsigned arenas;
    size_t in_use_bytes;
};

#define PS5_HEAP_TRIM 1
void ps5_heap_trim(void);
void ps5_heap_stats(struct ps5_heap_stats* stats);
void* ps5_heap_malloc(size_t bytes);
void* ps5_heap_calloc(size_t count, size_t bytes);
void* ps5_heap_memalign(size_t alignment, size_t bytes);
void* ps5_heap_realloc(void* pointer, size_t bytes);
void ps5_heap_free(void* pointer);
size_t ps5_heap_usable_size(const void* pointer);
bool ps5_heap_owns(const void* pointer);

#ifdef __cplusplus
}
#endif
