// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "platform/memory_account.h"
#include <ps5platform/kernel.h>
#include <ps5platform/memory.h>

#include <cstdio>
#include <thread>

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); return 1; } } while (0)

int main() {
    using namespace mariachii::platform::MemoryAccount;
    constexpr size_t mib = 1ull << 20;
    constexpr size_t capacity = 256 * mib;
    constexpr size_t page = PS5_KERNEL_PAGE_SIZE;
    mariachii_host_set_dm_pool_bytes(capacity);
    uint64_t free_bytes = 0, largest_hint = 0;
    CHECK(QueryImageHeadroom(free_bytes, &largest_hint));
    CHECK(free_bytes == capacity && largest_hint == capacity);
    {
        GpuRequest one_byte(1);
        CHECK(one_byte.Leaves(capacity - page) && !one_byte.Leaves(capacity - page + 1));
        CHECK(QueryImageHeadroom(free_bytes, &largest_hint) && free_bytes == capacity - page);
        CHECK(largest_hint == free_bytes && !DirectUsage().live_bytes);
        CHECK(!GpuRequest(UINT64_MAX).Leaves(0));
    }
    // All four lanes see the same physical pool. Exactly two extra chunks fit.
    std::atomic<unsigned> ready{0}, admitted{0};
    std::thread workers[4];
    for (auto& worker : workers) {
        worker = std::thread([&] {
            GpuRequest req(16 * mib);
            if (req.Leaves(224 * mib)) admitted.fetch_add(1);
            ready.fetch_add(1);
            while (ready.load() != 4) std::this_thread::yield();
        });
    }
    for (auto& worker : workers) worker.join();
    CHECK(admitted == 2 && !DirectUsage().live_bytes);
    CHECK(QueryImageHeadroom(free_bytes) && free_bytes == capacity);
    using mariachii::platform::MemPool;
    SetPoolBytes(MemPool::GuestWarm, 2 * mib);
    SetPoolBytes(MemPool::JitReserved, 512 * mib);
    SetPoolBytes(MemPool::JitDirect, 4 * mib);
    SetPoolBytes(MemPool::JitFlex, 64 * mib);
    SetPoolBytes(MemPool::SparseReserved, 128 * mib);
    SetPoolBytes(MemPool::TexRetired, 32 * mib);
    CHECK(Snapshot().tracked_dm_bytes == 6 * mib);
    // Exercise cache hits, fresh reads on contention and same-frame invalidation
    // while another thread refreshes hardware usage. Also run under TSan.
    OnDmStatsRefreshed(capacity, 224 * mib, 64 * mib);
    CHECK(QueryDmBudget(1).usage_bytes == 32 * mib);
    std::thread refresh([&] {
        for (int i = 0; i < 4096; ++i) {
            OnDmStatsRefreshed(capacity, (224 - (i & 1)) * mib, 64 * mib);
            (void)QueryDmBudget(2);
        }
    });
    bool coherent = true;
    for (int i = 0; i < 4096; ++i) {
        const auto f = QueryDmBudget(1);
        coherent &= f.valid && f.usage_bytes + f.free_bytes == capacity &&
                    (f.usage_bytes == 32 * mib || f.usage_bytes == 33 * mib);
    }
    refresh.join();
    CHECK(coherent && QueryDmBudget(1).usage_bytes == 33 * mib);
    HostDmExtent small, big;
    CHECK(ReserveHostGpuDm(page + 1, small));
    CHECK(small.bytes == 2 * page && small.offset == 0);
    CHECK(ReserveHostGpuDm(2 * mib, big));
    CHECK(big.offset == 2 * mib && big.pieces.empty());
    CHECK(DirectUsage().live_bytes == small.bytes + big.bytes);
    CHECK(QueryImageHeadroom(free_bytes, &largest_hint));
    CHECK(free_bytes == capacity - small.bytes - big.bytes && largest_hint <= free_bytes);
    ps5_memory_stats ms{};
    CHECK(ps5_memory_query(&ms) && ms.free_bytes == capacity - small.bytes - big.bytes);
    CHECK(ms.free_ranges == 2 && ms.largest_bytes == capacity - 4 * mib);
    int64_t start = -1;
    size_t available = 0;
    CHECK(!sceKernelAvailableDirectMemorySize(0, 2 * mib, page, &start, &available));
    CHECK(start == 2 * static_cast<int64_t>(page) && available == 2 * mib - small.bytes);
    CHECK(!sceKernelAvailableDirectMemorySize(0, 2 * mib, 4 * page, &start, &available));
    CHECK(start == 4 * static_cast<int64_t>(page) && available == 2 * mib - 4 * page);
    ReleaseHostGpuDm(big);
    ReleaseHostGpuDm(small);
    CHECK(!ReserveHostGpuDm(SIZE_MAX, small));

    int64_t base = -1;
    CHECK(!sceKernelAllocateDirectMemory(0, capacity, capacity, 2 * mib, 0, &base) && base == 0);
    CHECK(DirectUsage().peak_bytes == capacity);
    CHECK(QueryImageHeadroom(free_bytes, &largest_hint) && !free_bytes && !largest_hint);
    // Three distinct holes in one allocation. Only two are whole 2 MiB pieces.
    for (int i = 0; i < 2; ++i) CHECK(!sceKernelReleaseDirectMemory(4 * i * mib, 2 * mib));
    CHECK(!sceKernelReleaseDirectMemory(8 * mib, mib));
    CHECK(!ReserveHostGpuDm(4 * mib + page, big));
    CHECK(!big.bytes && big.pieces.empty());
    CHECK(DirectUsage().live_bytes == capacity - 5 * mib);
    CHECK(QueryImageHeadroom(free_bytes) && free_bytes == 5 * mib);
    CHECK(ReserveHostGpuDm(2 * mib + page, big));
    CHECK(big.bytes == 4 * mib && big.pieces.size() == 2);
    CHECK(DirectUsage().live_bytes == capacity - mib);
    CHECK(QueryImageHeadroom(free_bytes) && free_bytes == mib);
    CHECK(ps5_memory_query(&ms) && ms.free_bytes == mib && ms.largest_bytes == mib);
    ReleaseHostGpuDm(big);
    CHECK(!sceKernelReleaseDirectMemory(0, capacity));
    const auto final = DirectUsage();
    CHECK(!final.live_bytes && !final.faults && final.peak_bytes == capacity);
    CHECK(ps5_memory_query(&ms) && ms.free_bytes == capacity && ms.free_ranges == 1);
    return 0;
}
