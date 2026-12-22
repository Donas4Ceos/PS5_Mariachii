// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "gpu/texture_cache.h"
#include "memory/guest_memory.h"
#include "memory/scene_residency.h"
#include "platform/hot_config.h"
#include "platform/memory_account.h"

#include <ps5platform/kernel.h>
#include <ps5platform/memory.h>
#include <zstd.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <unistd.h>
#include <vector>

#define CHECK(expr)                                                               \
    do {                                                                          \
        if (!(expr)) {                                                            \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr);  \
            return false;                                                         \
        }                                                                         \
    } while (0)

namespace mariachii::memory {

struct ResidencyUnitTest {
    static constexpr uint64_t kBase = 0x100000000ull;
    static constexpr size_t kFirst = 64u;
    static constexpr size_t kPages = 64u;

    static void FillPattern(uint8_t* dst, size_t page_id) {
        // Compressible yet uniquely keyed 64 KiB payload so Flex-Zstd packing succeeds reliably.
        for (size_t i = 0; i < kUnitSize; ++i) {
            dst[i] = static_cast<uint8_t>(((page_id * 37u) + (i >> 6)) & 0xFFu);
        }
        std::memcpy(dst, &page_id, sizeof(page_id));
        const uint64_t tail_tag = 0xA55A000000000000ull | page_id;
        std::memcpy(dst + kUnitSize - sizeof(tail_tag), &tail_tag, sizeof(tail_tag));
    }

    static bool InjectPackedFlex(GuestMemory& mem, size_t page, size_t slot_idx, const uint8_t* raw64k) {
        const size_t u = kFirst + page;
        std::vector<uint8_t> comp(ZSTD_compressBound(kUnitSize));
        const size_t csz = ZSTD_compress(comp.data(), comp.size(), raw64k, kUnitSize, 1);
        CHECK(!ZSTD_isError(csz) && csz > 0u && csz <= PackedSlab::kMaxPayload);
        uint8_t* copy = static_cast<uint8_t*>(std::malloc(csz));
        CHECK(copy != nullptr);
        std::memcpy(copy, comp.data(), csz);

        auto& slot = mem.packed_slots_[slot_idx];
        slot.data = copy;
        slot.size = static_cast<uint32_t>(csz);
        slot.slab_idx = GuestMemory::kFlexSlabMalloc;
        slot.state.store(1u, std::memory_order_release);

        mem.packed_bytes_.fetch_add(csz, std::memory_order_relaxed);
        mem.packed_units_.fetch_add(1u, std::memory_order_relaxed);
        const uint64_t pw = (static_cast<uint64_t>(slot_idx) << GuestMemory::kPhysShift) |
                            static_cast<uint64_t>(UnitState::Packed);
        mem.unit_table_[u].store(pw, std::memory_order_release);
        return true;
    }

    static bool TestPrefetchResidency() {
        constexpr uint64_t mib = 1ull << 20;
        mariachii_host_set_dm_pool_bytes(1024ull * mib);
        platform::UpdateCachedDmStats(1024ull * mib, 1024ull * mib, 1024ull * mib);

        GuestMemory mem;
        CHECK(mem.Init());
        // Stop packer thread for deterministic state control while keeping stock + prefetch threads active.
        mem.SetPackerMode(2u);
        mem.SetLazyFastmemRange(kBase, kPages * kUnitSize, kFirst);

        // Wait briefly for stock thread to stock well above kPrefetchMinStockUnits so warming 6+ units never trips the reserve floor.
        for (int i = 0; i < 500 && mem.StockCount() < GuestMemory::kPrefetchMinStockUnits + 64u; ++i) {
            usleep(1000);
        }
        CHECK(mem.StockCount() >= GuestMemory::kPrefetchMinStockUnits + 64u);

        std::vector<uint8_t> expected(kUnitSize);
        std::vector<uint8_t> scratch(kUnitSize);

        // 1. Coalescing, deduplication & stale-epoch cancellation while worker is paused by demand fault.
        for (size_t p = 0; p < 12u; ++p) {
            FillPattern(expected.data(), p);
            CHECK(InjectPackedFlex(mem, p, p, expected.data()));
        }
        // Hold fault_active_ so queued items stay in prefetch_q_ for coalescing & cancellation assertions.
        mem.fault_active_.store(1u, std::memory_order_release);
        const uint64_t ep0 = mem.CurrentPrefetchEpoch();
        CHECK(mem.EnqueuePrefetchUnits(kFirst + 0u, 3u, 2u, ep0));
        CHECK(mem.EnqueuePrefetchUnits(kFirst + 2u, 4u, 1u, ep0)); // overlaps/adjacent -> coalesced to [0..6) prio 1
        CHECK(mem.residency_.prefetch_enqueued.load(std::memory_order_relaxed) == 1u);
        CHECK(mem.residency_.prefetch_coalesced.load(std::memory_order_relaxed) >= 1u);

        // Stale epoch rejected immediately.
        const uint64_t canc_before = mem.residency_.prefetch_cancelled.load(std::memory_order_relaxed);
        CHECK(!mem.EnqueuePrefetchUnits(kFirst + 6u, 2u, 1u, ep0 + 99u));
        CHECK(mem.residency_.prefetch_cancelled.load(std::memory_order_relaxed) == canc_before + 1u);

        // CancelPendingPrefetch bumps epoch and drops queued requests.
        mem.CancelPendingPrefetch();
        CHECK(mem.CurrentPrefetchEpoch() == ep0 + 1u);
        CHECK(mem.residency_.prefetch_cancelled.load(std::memory_order_relaxed) >= canc_before + 2u);

        // 2. Demand preemption under low DM (< 512 MiB) & recovery when headroom returns.
        mem.fault_active_.store(0u, std::memory_order_release);
        mariachii_host_set_dm_pool_bytes(384ull * mib);
        platform::UpdateCachedDmStats(384ull * mib, 256ull * mib, 128ull * mib);
        CHECK(mem.EnqueuePrefetchUnits(kFirst + 0u, 2u, 1u));
        for (int i = 0; i < 300 && mem.residency_.prefetch_preempted.load(std::memory_order_relaxed) == 0u; ++i) {
            usleep(1000);
        }
        CHECK(mem.residency_.prefetch_preempted.load(std::memory_order_relaxed) >= 1u);
        CHECK(mem.GetUnitState(kFirst + 0u) == UnitState::Packed);

        // Restore healthy DM headroom and asynchronously decompress Packed Flex units [0..6).
        mariachii_host_set_dm_pool_bytes(1024ull * mib);
        platform::UpdateCachedDmStats(1024ull * mib, 960ull * mib, 960ull * mib);
        CHECK(mem.PrefetchFastmemRange(mem.FastmemBase() + kBase, 6u * kUnitSize, 0u));
        for (int i = 0; i < 1000; ++i) {
            bool all_warm = true;
            for (size_t p = 0; p < 6u; ++p) {
                if (mem.GetUnitState(kFirst + p) != UnitState::Warm) {
                    all_warm = false;
                    break;
                }
            }
            if (all_warm) break;
            usleep(1000);
        }
        for (size_t p = 0; p < 6u; ++p) {
            CHECK(mem.GetUnitState(kFirst + p) == UnitState::Warm);
            FillPattern(expected.data(), p);
            const uint8_t* ptr = mem.ReadFastmemNoUnpack(
                mem.FastmemBase() + kBase + p * kUnitSize, kUnitSize,
                scratch.data(), scratch.size(), nullptr, nullptr);
            CHECK(ptr == mem.FastmemBase() + kBase + p * kUnitSize); // zero-copy Warm hit!
            CHECK(std::memcmp(ptr, expected.data(), kUnitSize) == 0);
        }
        const auto st_after_pack = mem.GetFaultStats();
        CHECK(st_after_pack.prefetch_warmed >= 6u);
        CHECK(st_after_pack.prefetch_useful >= 6u);

        // 3. Parked rewarm via predictive prefetch.
        CHECK(mem.CoolRange(kFirst + 0u, 4u) == 4u);
        for (size_t p = 0; p < 4u; ++p) CHECK(mem.GetUnitState(kFirst + p) == UnitState::Parked);
        CHECK(mem.EnqueuePrefetchUnits(kFirst + 0u, 4u, 1u));
        for (int i = 0; i < 1000; ++i) {
            bool all_warm = true;
            for (size_t p = 0; p < 4u; ++p) {
                if (mem.GetUnitState(kFirst + p) != UnitState::Warm) {
                    all_warm = false;
                    break;
                }
            }
            if (all_warm) break;
            usleep(1000);
        }
        for (size_t p = 0; p < 4u; ++p) {
            CHECK(mem.GetUnitState(kFirst + p) == UnitState::Warm);
            FillPattern(expected.data(), p);
            CHECK(std::memcmp(mem.FastmemBase() + kBase + p * kUnitSize, expected.data(), kUnitSize) == 0);
        }

        // 4. Sequential stride detector: 2 consecutive faults (p=6, p=7) trigger prefetch of p=8..11.
        CHECK(mem.EnsureWarm(kFirst + 6u, kBase + 6u * kUnitSize));
        CHECK(mem.EnsureWarm(kFirst + 7u, kBase + 7u * kUnitSize));
        for (int i = 0; i < 1000; ++i) {
            bool stride_warm = true;
            for (size_t p = 8u; p < 12u; ++p) {
                if (mem.GetUnitState(kFirst + p) != UnitState::Warm) {
                    stride_warm = false;
                    break;
                }
            }
            if (stride_warm) break;
            usleep(1000);
        }
        for (size_t p = 8u; p < 12u; ++p) {
            CHECK(mem.GetUnitState(kFirst + p) == UnitState::Warm);
            FillPattern(expected.data(), p);
            CHECK(std::memcmp(mem.FastmemBase() + kBase + p * kUnitSize, expected.data(), kUnitSize) == 0);
        }

        // 5. Concurrent demand faults + async prefetch stress on Packed Flex units [16..39].
        for (size_t p = 16u; p < 40u; ++p) {
            FillPattern(expected.data(), p);
            CHECK(InjectPackedFlex(mem, p, p, expected.data()));
        }
        CHECK(mem.EnqueuePrefetchUnits(kFirst + 16u, 16u, 0u));
        CHECK(mem.EnqueuePrefetchUnits(kFirst + 32u, 8u, 0u));
        std::atomic<bool> stress_ok{true};
        std::thread workers[4];
        for (int t = 0; t < 4; ++t) {
            workers[t] = std::thread([&, t] {
                std::vector<uint8_t> exp(kUnitSize);
                for (size_t p = 16u + static_cast<size_t>(t); p < 40u; p += 4u) {
                    if (!mem.EnsureWarm(kFirst + p, kBase + p * kUnitSize)) {
                        stress_ok.store(false, std::memory_order_relaxed);
                        return;
                    }
                    FillPattern(exp.data(), p);
                    if (std::memcmp(mem.FastmemBase() + kBase + p * kUnitSize, exp.data(), kUnitSize) != 0) {
                        stress_ok.store(false, std::memory_order_relaxed);
                        return;
                    }
                }
            });
        }
        for (auto& w : workers) w.join();
        CHECK(stress_ok.load());

        // 6. Useful vs wasted automatic rate throttling (< 50% usefulness throttles priority 1/2, allows prio 0).
        mem.residency_.prefetch_useful.store(10u, std::memory_order_relaxed);
        mem.residency_.prefetch_wasted.store(26u, std::memory_order_relaxed);
        FillPattern(expected.data(), 45u);
        CHECK(InjectPackedFlex(mem, 45u, 45u, expected.data()));
        CHECK(!mem.EnqueuePrefetchUnits(kFirst + 45u, 1u, 2u));
        CHECK(!mem.EnqueuePrefetchUnits(kFirst + 45u, 1u, 1u));
        CHECK(mem.residency_.prefetch_throttled.load(std::memory_order_relaxed) >= 2u);
        CHECK(mem.EnqueuePrefetchUnits(kFirst + 45u, 1u, 0u)); // priority 0 demand-ahead always allowed!

        // 7. Lock-free MarkGpuActiveUnits protects active GPU-referenced units.
        mem.MarkGpuActiveUnits(kBase, 4u * kUnitSize, 100u);
        for (size_t p = 0; p < 4u; ++p) {
            CHECK(mem.history_[kFirst + p].no_swap_until.load(std::memory_order_relaxed) >= 160u);
            CHECK(mem.park_sec_[kFirst + p].load(std::memory_order_relaxed) >= 130u);
            CHECK(!mem.IsUnitTexCold(kFirst + p));
        }

        mem.Shutdown();
        return true;
    }

    static bool TestResidencyHysteresis() {
        constexpr uint64_t mib = 1ull << 20;
        mariachii_host_set_dm_pool_bytes(256ull * mib);

        // 1. GuestMemory 512 MiB hysteresis around kGameplayColdWater (3328 MiB: enter < 3072, exit > 3584)
        //    so PS5 Pro stays idle above 3.5 GiB while both Pro & Fat/Slim keep >= 3 GiB shock absorber
        //    for heavy map loads well before TextureCache reaches its 2304/2560 MiB pressure band.
        GuestMemory mem;
        CHECK(mem.Init());
        mem.SetPackerMode(2u);
        CHECK(mem.UpdateGameplayColdBand(5800ull * mib, /*gameplay=*/false));
        CHECK(!mem.UpdateGameplayColdBand(4500ull * mib, /*gameplay=*/true)); // PS5 Pro steady gameplay
        CHECK(!mem.UpdateGameplayColdBand(3072ull * mib, /*gameplay=*/true)); // at lower enter threshold
        CHECK(mem.UpdateGameplayColdBand(3071ull * mib, /*gameplay=*/true));  // enters cold band
        CHECK(mem.UpdateGameplayColdBand(3328ull * mib, /*gameplay=*/true));  // stays active inside band
        CHECK(mem.UpdateGameplayColdBand(3584ull * mib, /*gameplay=*/true));  // stays active at upper edge
        CHECK(!mem.UpdateGameplayColdBand(3585ull * mib, /*gameplay=*/true)); // exits above 3584 MiB
        CHECK(GuestMemory::KeepActiveMappings(true, false, 3328*mib, 64*mib, 3328));
        CHECK(!GuestMemory::KeepActiveMappings(true, false, 3327*mib, 64*mib, 3328));
        CHECK(!GuestMemory::KeepActiveMappings(true, false, 4500*mib, 63*mib, 3328));
        CHECK(!GuestMemory::KeepActiveMappings(true, true, 4500*mib, 64*mib, 3328));
        CHECK(!GuestMemory::KeepActiveMappings(false, false, 4500*mib, 64*mib, 3328));

        // 2. Gameplay SSD swap spills stay quiet >= kGameplaySwapCapWater (3072 MiB) on both Pro & Fat/Slim.
        const uint64_t now = platform::NowNs();
        mem.swap_preallocated_.store(true, std::memory_order_release);
        CHECK(!mem.BackgroundWriteAllowed(now, 4500ull * mib, /*transition=*/false, /*gameplay=*/true));
        CHECK(!mem.BackgroundWriteAllowed(now, 3072ull * mib, /*transition=*/false, /*gameplay=*/true));
        CHECK(mem.BackgroundWriteAllowed(now, 3071ull * mib, /*transition=*/false, /*gameplay=*/true));
        // Boot/load (!gameplay) retains full 6144 MiB preallocated headroom behavior.
        CHECK(mem.BackgroundWriteAllowed(now, 6143ull * mib, /*transition=*/false, /*gameplay=*/false));
        CHECK(!mem.BackgroundWriteAllowed(now, 6144ull * mib, /*transition=*/false, /*gameplay=*/false));
        mem.Shutdown();

        // The idle reserve never moves the pressure thresholds for storage or mappings.
        memory::ColdReserve reserve;
        constexpr auto quiet = memory::ColdReserve::kQuietNs;
        CHECK(!reserve.Update(true, 4864*mib, quiet, 0));
        CHECK(reserve.Update(true, 4863*mib, quiet, 0));
        CHECK(reserve.Update(true, 5376*mib, quiet, 0));
        CHECK(!reserve.Update(true, 5377*mib, quiet, 0));
        CHECK(!reserve.Update(true, 5120*mib, quiet, 0));
        CHECK(!reserve.Update(true, 1535*mib, quiet, 0));
        CHECK(!reserve.Update(true, 1536*mib, quiet, 1));
        CHECK(!reserve.Update(true, 1536*mib, 2*quiet-1, 1));
        CHECK(reserve.Update(true, 1536*mib, 2*quiet, 1));
        CHECK(!reserve.Update(false, 3072*mib, 2*quiet, 1));
        CHECK(!reserve.Update(true, UINT64_MAX, 2*quiet, 1));
        CHECK(!reserve.Eligible(51, 0, 0));
        CHECK(!reserve.Eligible(51, UINT32_MAX, 0));
        CHECK(!reserve.Eligible(51, 2, 0));
        CHECK(!reserve.Eligible(51, 1, 52));
        CHECK(reserve.Eligible(51, 1, 51));
        CHECK(reserve.SlabBudget(1535*mib) == 0);
        CHECK(reserve.SlabBudget(1536*mib) == 768*mib);
        CHECK(reserve.SlabBudget(2559*mib) == 1278*mib);
        CHECK(reserve.SlabBudget(5120*mib) == 1536*mib);
        CHECK(reserve.SlabBudget(UINT64_MAX) == 0);
        CHECK(reserve.kMaxPayload == memory::kUnitSize / 2);
        CHECK(reserve.Update(true, 2048*mib, 10*quiet, 2, 0) == false);
        CHECK(reserve.Update(true, 2048*mib, 11*quiet, 2, 0));
        CHECK(!reserve.Update(true, 2048*mib, 12*quiet, 18, 16));
        CHECK(!reserve.Update(true, 2048*mib, 12*quiet + 29'999'999'999ull, 18, 16));
        CHECK(reserve.Update(true, 2048*mib, 12*quiet + 30'000'000'000ull, 18, 16));

        // 3. TextureCache GameplayWatermarkState hysteresis & universal SceneResidency streaming guards.
        using Wm = gpu::TextureCache::GameplayWatermarkState;
        Wm wm{};
        const uint64_t soft_vram = 2750ull * mib;
        CHECK(!SceneResidency::Steady(19, 0, false));
        CHECK(SceneResidency::Steady(20, 0, false));
        CHECK(!SceneResidency::Steady(100, 1, false));
        CHECK(!SceneResidency::Steady(100, 0, true));
        CHECK(SceneResidency::Early(true, 3584 * mib, 192 * mib, 3));
        CHECK(!SceneResidency::Early(false, 3584 * mib, 192 * mib, 3));
        CHECK(!SceneResidency::Early(true, 3583 * mib, 192 * mib, 3));
        CHECK(!SceneResidency::Early(true, 4096 * mib, 191 * mib, 3));
        CHECK(!SceneResidency::Early(true, 4096 * mib, 192 * mib, 2));
        CHECK(!SceneResidency::Early(true, UINT64_MAX, UINT64_MAX, 3));
        CHECK(SceneResidency::Early(true, 3328 * mib, 192 * mib, 7));   // policy&4 exits early at 3.25 GiB + 192 MiB contig
        CHECK(!SceneResidency::Early(true, 3327 * mib, 192 * mib, 7));  // heavy map load stays protected by boot reclaim
        CHECK(!SceneResidency::Early(true, 3328 * mib, 191 * mib, 7));
        CHECK(!SceneResidency::Early(true, 3328 * mib, UINT64_MAX, 7));
        CHECK(SceneResidency::ParkReserve(true, 192 * mib, 7, 3328) == 3200);
        CHECK(SceneResidency::ParkReserve(true, 191 * mib, 7, 3328) == 3328);
        CHECK(SceneResidency::ParkReserve(false, 192 * mib, 7, 3328) == 3328);
        CHECK(SceneResidency::ParkReserve(true, 192 * mib, 3, 3328) == 3328);
        CHECK(SceneResidency::ParkReserve(true, 192 * mib, 7, 2048) == 1920);
        CHECK(SceneResidency::ParkReserve(true, 192 * mib, 7, 2560) == 2560);
        const auto default_stable = SceneResidency::TextureLimits(true, true, 128 * mib, 1600 * mib,
                                                                  soft_vram, 2560, 2816, 3);
        CHECK(default_stable.low == 2304 * mib && default_stable.high == 2560 * mib);
        CHECK(!wm.Update(2560 * mib, true, default_stable.low, default_stable.high));
        CHECK(!wm.Update(4500 * mib, true, default_stable.low, default_stable.high));
        const auto stable = SceneResidency::TextureLimits(true, true, 128 * mib, 1600 * mib,
                                                          soft_vram, 1024, 1280, 3);
        CHECK(stable.low == 800 * mib && stable.high == 928 * mib);
        CHECK(wm.Update(799 * mib, true, stable.low, stable.high));
        CHECK(wm.Update(900 * mib, true, stable.low, stable.high));
        CHECK(!wm.Update(929 * mib, true, stable.low, stable.high));
        CHECK(SceneResidency::TextureLimits(true, true, 128 * mib, soft_vram, soft_vram,
                                            1024, 1280, 3).low == 1024 * mib);
        CHECK(SceneResidency::TextureLimits(true, true, 127 * mib, 0, soft_vram,
                                            1024, 1280, 3).low == 1024 * mib);
        CHECK(SceneResidency::TextureLimits(true, true, 128 * mib, 0, soft_vram,
                                            1152, 896, 3).high == 1152 * mib);
        // Steady 3.0 GiB-free gameplay with 1.5 GiB VRAM: zero soft pressure, >= 1800f stale age, no cold slab drain.
        CHECK(!wm.Update(3072ull * mib, /*gameplay_active=*/true));
        CHECK(wm.EffectiveStaleAge(3072ull * mib, 1500ull * mib, soft_vram, 300u, true) >= 1800u);
        CHECK(!wm.AllowColdSlabDrain(3072ull * mib, 1500ull * mib, soft_vram, 160ull * mib, true));
        CHECK(wm.AllowColdSlabDrain(3072ull * mib, 1500ull * mib, soft_vram, 200ull * mib, true));
        // Hysteresis transitions: enter < 2560 MiB, stay active through 2816 MiB, exit > 2816 MiB.
        CHECK(!wm.Update(2560ull * mib, true));
        CHECK(wm.Update(2559ull * mib, true));
        CHECK(wm.Update(2700ull * mib, true));
        CHECK(wm.Update(2816ull * mib, true));
        CHECK(!wm.Update(2817ull * mib, true));
        // Boot (!gameplay_active) still tracks 6144 MiB target.
        CHECK(wm.Update(4096ull * mib, false));
        CHECK(!wm.Update(6144ull * mib, false));
        CHECK(gpu::TextureCache::kTexCreditFreeFloorBytes == 1024ull * mib);

        // 4. Exact platform::MemoryAccount scoreboard reconciliation (0 residual error).
        using namespace platform::MemoryAccount;
        using platform::MemPool;
        CHECK(platform::IsDirectMemoryPool(MemPool::JitDirect));
        CHECK(platform::IsDirectMemoryPool(MemPool::ShaderReserve));
        CHECK(platform::IsDirectMemoryPool(MemPool::VolPool));
        CHECK(platform::IsDirectMemoryPool(MemPool::DepthDedicated));
        CHECK(!platform::IsDirectMemoryPool(MemPool::FlexPack));
        CHECK(!platform::IsDirectMemoryPool(MemPool::JitReserved));
        CHECK(!platform::IsDirectMemoryPool(MemPool::JitFlex));
        CHECK(!platform::IsDirectMemoryPool(MemPool::SparseReserved));
        CHECK(!platform::IsDirectMemoryPool(MemPool::TexRetired));

        for (uint32_t i = 0; i < static_cast<uint32_t>(MemPool::Count); ++i) {
            SetPoolBytes(static_cast<MemPool>(i), 0ull);
        }
        const uint64_t dm_total = 13120ull * mib;
        SetPoolBytes(MemPool::GuestWarm, 6135ull * mib);
        SetPoolBytes(MemPool::GuestPoolFree, 32ull * mib);
        SetPoolBytes(MemPool::TexSlabsUsed, 811ull * mib);
        SetPoolBytes(MemPool::TexSlabsFree, 46ull * mib);
        SetPoolBytes(MemPool::TexDedicated, 710ull * mib);
        SetPoolBytes(MemPool::RtArenasUsed, 526ull * mib);
        SetPoolBytes(MemPool::RtArenasFree, 114ull * mib);
        SetPoolBytes(MemPool::GpuFixedRings, 43ull * mib);
        SetPoolBytes(MemPool::GpuSparseChunks, 520ull * mib);
        SetPoolBytes(MemPool::HeapPw, 169ull * mib);
        SetPoolBytes(MemPool::PackedDm, 0ull);
        SetPoolBytes(MemPool::JitDirect, 290ull * mib);
        SetPoolBytes(MemPool::ShaderReserve, 32ull * mib);
        SetPoolBytes(MemPool::VolPool, 128ull * mib);
        SetPoolBytes(MemPool::DepthDedicated, 96ull * mib);
        // Non-DM informational pools must NOT be charged to tracked_dm_bytes.
        SetPoolBytes(MemPool::FlexPack, 250ull * mib);
        SetPoolBytes(MemPool::JitReserved, 1030ull * mib);
        SetPoolBytes(MemPool::JitFlex, 64ull * mib);
        SetPoolBytes(MemPool::SparseReserved, 2064ull * mib);
        SetPoolBytes(MemPool::TexRetired, 12ull * mib);

        const uint64_t expected_dm =
            (6135ull + 32ull + 811ull + 46ull + 710ull + 526ull + 114ull + 43ull +
             520ull + 169ull + 0ull + 290ull + 32ull + 128ull + 96ull) * mib;
        OnDmStatsRefreshed(dm_total, dm_total - expected_dm, 1138ull * mib);
        const auto snap = Snapshot(1);
        CHECK(snap.tracked_dm_bytes == expected_dm);
        CHECK(snap.untracked_dm_bytes == 0ull);
        CHECK(snap.budget.free_bytes == dm_total - expected_dm);
        CHECK(snap.budget.largest_free_bytes == 1138ull * mib);
        LogScoreboard("residency_test", 1);

        for (uint32_t i = 0; i < static_cast<uint32_t>(MemPool::Count); ++i) {
            SetPoolBytes(static_cast<MemPool>(i), 0ull);
        }
        return true;
    }

    static bool TestFatSlimSimulator() {
        constexpr uint64_t mib = 1ull << 20;
        // 1. HotConfig parsing, range validation & JSON serialization for sim_dm_ballast_mib / sim_gpu_scale_pct.
        auto& hc = hot::GlobalHotConfig();
        std::string err;
        CHECK(hot::HotConfigManager::IsKnownKey("sim_dm_ballast_mib"));
        CHECK(hot::HotConfigManager::IsKnownKey("sim_gpu_scale_pct"));
        CHECK(!hc.StageTransaction({{"sim_dm_ballast_mib", "8192"}}, &err));
        CHECK(!hc.StageTransaction({{"sim_gpu_scale_pct", "99"}}, &err));
        CHECK(!hc.StageTransaction({{"sim_gpu_scale_pct", "251"}}, &err));
        CHECK(hc.StageTransaction({{"sim_dm_ballast_mib", "2048"}, {"sim_gpu_scale_pct", "145"}}, &err));
        CHECK(hc.CommitAtFrameBoundary(10ull));
        CHECK(HOT_PARAM(sim_dm_ballast_mib) == 2048u);
        CHECK(HOT_PARAM(sim_gpu_scale_pct) == 145u);
        const std::string j = hc.FormatJson();
        CHECK(j.find("\"sim_dm_ballast_mib\":2048") != std::string::npos);
        CHECK(j.find("\"sim_gpu_scale_pct\":145") != std::string::npos);
        CHECK(hc.StageReset() && hc.CommitAtFrameBoundary(11ull));
        CHECK(HOT_PARAM(sim_dm_ballast_mib) == 0u && HOT_PARAM(sim_gpu_scale_pct) == 100u);

        // 2. Real kernel Direct Memory ballast reservation & full release on shrink/0.
        mariachii_host_set_dm_pool_bytes(512ull * mib);
        GuestMemory mem;
        CHECK(mem.Init());
        mem.SetPackerMode(2u);
        struct ps5_memory_stats before{}, mid{}, after{};
        CHECK(ps5_memory_query(&before));
        const uint32_t held = mem.SyncSimDmBallast(128u);
        CHECK(held == 128u && mem.SimDmBallastMiB() == 128u);
        CHECK(hc.TelemetrySnapshot().sim_dm_ballast_actual_mib == 128u);
        CHECK(ps5_memory_query(&mid));
        CHECK(before.free_bytes >= mid.free_bytes + (128ull * mib));
        // Partial shrink to 64 MiB
        CHECK(mem.SyncSimDmBallast(64u) == 64u);
        // Full release to 0 MiB
        CHECK(mem.SyncSimDmBallast(0u) == 0u && mem.SimDmBallastMiB() == 0u);
        CHECK(hc.TelemetrySnapshot().sim_dm_ballast_actual_mib == 0u);
        CHECK(ps5_memory_query(&after));
        CHECK(after.free_bytes + (4ull * mib) >= before.free_bytes);
        mem.Shutdown();
        return true;
    }
};

} // namespace mariachii::memory

int main(int argc, char** argv) {
    const char* filter = (argc > 1) ? argv[1] : nullptr;
    if (!filter || std::strcmp(filter, "prefetch") == 0) {
        if (!mariachii::memory::ResidencyUnitTest::TestPrefetchResidency()) return 1;
    }
    if (!filter || std::strcmp(filter, "hysteresis") == 0) {
        if (!mariachii::memory::ResidencyUnitTest::TestResidencyHysteresis()) return 1;
    }
    if (!filter || std::strcmp(filter, "fatslim") == 0) {
        if (!mariachii::memory::ResidencyUnitTest::TestFatSlimSimulator()) return 1;
    }
    std::printf("residency_tests: PASS (%s)\n", filter ? filter : "all");
    return 0;
}
