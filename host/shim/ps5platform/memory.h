// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

// Linux host stand-in for PS5 Payload SDK <ps5platform/memory.h>
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct ps5_memory_stats {
    uint64_t total_bytes;
    uint64_t free_bytes;
    uint64_t largest_bytes;
    uint64_t flexible_bytes;
    unsigned free_ranges;
};

bool ps5_memory_query(struct ps5_memory_stats* stats);

#ifdef __cplusplus
}
#endif
