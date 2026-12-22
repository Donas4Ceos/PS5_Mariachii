// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include <ps5platform/kernel.h>
#include <ps5platform/memory.h>

#include <cstdio>

int main() {
    constexpr int64_t mib = 1LL << 20;
    constexpr int64_t capacity = 13120 * mib;
    constexpr int64_t chunk = 2 * mib;
    constexpr int holes = 63;
    mariachii_host_set_dm_pool_bytes(capacity);
    auto allocate = [](int64_t size, int64_t& offset) {
        return sceKernelAllocateDirectMemory(0, capacity, size, chunk, 0, &offset) == 0;
    };
    // Model the observed free space and largest run without touching 13 GiB of RAM.
    int64_t base = -1;
    if (!allocate(capacity, base) || base != 0) return 1;
    for (int i = 0; i < holes; ++i) {
        if (sceKernelReleaseDirectMemory(2 * i * chunk, chunk) != 0) return 2;
    }
    ps5_memory_stats stats{};
    if (!ps5_memory_query(&stats) || stats.total_bytes != capacity ||
        stats.free_bytes != holes * chunk || stats.largest_bytes != chunk ||
        stats.free_ranges != holes) {
        std::fprintf(stderr, "free=%llu largest=%llu ranges=%u\n",
                     static_cast<unsigned long long>(stats.free_bytes),
                     static_cast<unsigned long long>(stats.largest_bytes), stats.free_ranges);
        return 3;
    }
    if (allocate(2 * chunk, base)) return 4;
    for (int i = 0; i < holes; ++i) {
        if (!allocate(chunk, base) || base != 2 * i * chunk) return 5;
    }
    if (sceKernelReleaseDirectMemory(0, capacity) != 0 ||
        !ps5_memory_query(&stats) || stats.largest_bytes != capacity ||
        stats.free_bytes != capacity || stats.free_ranges != 1) return 6;
    return 0;
}
