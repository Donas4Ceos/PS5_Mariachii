// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "memory/guest_memory.h"
#include "memory/idle_page.h"
#include "memory/scene_residency.h"

#include <ps5platform/kernel.h>
#include <ps5platform/memory.h>
#include <zstd.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace mariachii::memory {

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); return false; } } while (0)

// Inject deterministic disk layouts with the real block allocator, backing store,
// loader, fault handler, lazy texture reader and prefetcher. No console assets.
struct GuestResidencyTest {
    static constexpr uint64_t kBase = 0x100000000ull;
    static constexpr size_t kFirst = 64;
    static constexpr uint64_t Address(size_t page) { return kBase + page * kUnitSize; }

    static bool IdleEncoding() {
        std::vector<uint8_t> raw(kUnitSize), packed(IdlePage::kLimit + 2, 0xcd), out(kUnitSize + 2, 0xba);
        std::vector<uint8_t> masks(IdlePage::kMaskBytes + 2, 0x7b);
        auto* scratch = masks.data() + 1;
        auto* stream = packed.data() + 1;
        auto* decoded = out.data() + 1;
        uint32_t seed = 1222;
        auto byte = [&] {
            seed = seed * 1664525u + 1013904223u;
            return static_cast<uint8_t>(seed >> 24);
        };
        for (unsigned period : {16u, 17u, 2032u, 4096u, 16384u, 23464u, 32752u, 32766u}) {
            for (size_t i = 0; i < raw.size(); ++i) raw[i] = i < period ? byte() : raw[i - period];
            const auto n = IdlePage::Store(raw.data(), stream, scratch);
            CHECK(n == period + 2 && IdlePage::Load(stream, n, decoded, scratch));
            CHECK(!std::memcmp(raw.data(), decoded, kUnitSize));
            CHECK(!IdlePage::Load(stream, n - 1, decoded, scratch));
        }
        for (auto& b : raw) b = byte();
        CHECK(!IdlePage::Store(raw.data(), stream, scratch));
        unsigned compact = 0, dense = 0;
        for (unsigned pass = 0; pass < 64; ++pass) {
            for (unsigned t = 0; t < IdlePage::kTiles; ++t) {
                const unsigned distance = IdlePage::kDistance[byte() & 15u];
                auto* p = raw.data() + t * 16;
                if (distance && distance <= t) std::memcpy(p, p - distance * 16, 16);
                else std::memset(p, 0, 16);
                for (unsigned i = 0; i <= pass % 6; ++i) p[byte() & 15u] = byte();
            }
            const auto n = IdlePage::Store(raw.data(), stream, scratch);
            CHECK(n >= IdlePage::kMasks + IdlePage::kMapBytes + 2 + IdlePage::kPad && n <= IdlePage::kLimit);
            uint16_t layout;
            std::memcpy(&layout, stream, 2);
            if (layout == IdlePage::kCompact) ++compact;
            else {
                CHECK(!layout && n >= IdlePage::kLiterals + IdlePage::kPad);
                ++dense;
            }
            std::memset(scratch, 0xb6, IdlePage::kMaskBytes);
            CHECK(IdlePage::Load(stream, n, decoded, scratch) && !std::memcmp(raw.data(), decoded, kUnitSize));
            CHECK(!IdlePage::Load(stream, n - 1, decoded, scratch));
            stream[IdlePage::kHeader] |= 1; // tile zero has no predecessor
            CHECK(!IdlePage::Load(stream, n, decoded, scratch));
            stream[IdlePage::kHeader] = 0;
            if (layout == IdlePage::kCompact) {
                std::memset(stream + IdlePage::kMasks + 2, 0xff, IdlePage::kMapBytes);
                CHECK(!IdlePage::Load(stream, n, decoded, scratch));
                std::memset(stream + IdlePage::kMasks, 0xff, 2);
            } else {
                std::memset(stream + IdlePage::kMasks, 0xff, IdlePage::kMaskBytes);
            }
            CHECK(!IdlePage::Load(stream, n, decoded, scratch));
        }
        CHECK(compact > 0 && dense > 0);
        CHECK(masks.front() == 0x7b && masks.back() == 0x7b);
        CHECK(!IdlePage::Load(stream, 1, decoded, scratch));
        CHECK(!IdlePage::Load(stream, IdlePage::kLimit + 1, decoded, scratch));
        CHECK(out.front() == 0xba && out.back() == 0xba && packed.front() == 0xcd && packed.back() == 0xcd);
        return true;
    }

    static bool StockQueue(GuestMemory& mem) {
        // Simulate offset publication across ring wrap with scalar and range consumers.
        constexpr size_t cap = GuestMemory::kStockCapacity;
        constexpr size_t total = 8 * cap;
        constexpr uint64_t start = cap - 3;
        mem.stock_head_.store(start);
        for (size_t i = 0; i < cap; ++i) mem.stock_ring_[(start + i) % cap].seq.store(start + i);
        auto publish = [&](size_t i) {
            auto& slot = mem.stock_ring_[(start + i) % cap];
            while (slot.seq.load(std::memory_order_acquire) != start + i) std::this_thread::yield();
            slot.phys.store(static_cast<int64_t>((i ^ 8u) * kUnitSize), std::memory_order_relaxed);
            slot.seq.store(start + i + 1, std::memory_order_release);
        };
        for (size_t i = 0; i < 16; ++i) publish(i);
        int64_t first = -1;
        CHECK(mem.PopStockRun(16, first) == 8 && first == 8 * kUnitSize);
        CHECK(mem.PopStockRun(16, first) == 8 && first == 0);
        std::vector<std::atomic<unsigned>> seen(total);
        for (auto& n : seen) n.store(0);
        std::vector<std::thread> readers;
        for (unsigned lane = 0; lane < 4; ++lane) {
            readers.emplace_back([&, lane] {
                while (mem.stock_head_.load() < start + total) {
                    int64_t phys = -1;
                    size_t n = lane ? mem.PopStockRun(16, phys) : 0;
                    if (!n && mem.PopStockUnit(&phys)) n = 1;
                    if (!n) { std::this_thread::yield(); continue; }
                    const size_t off = static_cast<size_t>(phys) / kUnitSize;
                    if (off >= total || off + n > total) { seen[0].fetch_add(1); continue; }
                    for (size_t j = 0; j < n; ++j) seen[off + j].fetch_add(1);
                }
            });
        }
        for (size_t i = 16; i < total; ++i) publish(i);
        for (auto& t : readers) t.join();
        for (size_t i = 0; i < total; ++i) CHECK(seen[i].load() == (i >= 16 ? 1u : 0u));
        return true;
    }

    static bool StockMappings(GuestMemory& mem) {
        CHECK(mem.Init());
        for (int i = 0; i < 1000 && mem.StockCount() < 64; ++i) usleep(1000);
        CHECK(mem.StockCount() >= 64);
        mem.SetLazyFastmemRange(kBase, 32 * kUnitSize, kFirst);
        auto word = [&](size_t p) { return mem.unit_table_[kFirst + p].load(); };
        auto* backing = mem.BackingBase() + kFirst * kUnitSize;
        auto* fast = mem.FastmemBase() + kBase;
        uint64_t empty = 0;
        CHECK(mem.TryLockUnit(kFirst + 4, empty) && !empty);
        CHECK(mem.TryWarmStockRun(kFirst, kBase, 8, nullptr));
        CHECK(word(4) == GuestMemory::kBusyBit && !word(5));
        mem.UnlockUnit(kFirst + 4, 0);
        for (size_t i = 0; i < 4; ++i) {
            CHECK((word(i) & GuestMemory::kStateMask) == static_cast<uint64_t>(UnitState::Warm));
            CHECK(mem.dm_owner_unit_[word(i) >> GuestMemory::kPhysShift].load() == kFirst + i);
            CHECK(fast[i * kUnitSize] == 0);
            fast[i * kUnitSize] = static_cast<uint8_t>(42 + i);
        }
        mariachii_host_fail_next_map_at(backing + 4 * kUnitSize);
        CHECK(!mem.TryWarmStockRun(kFirst + 4, Address(4), 4, nullptr));
        for (size_t i = 4; i < 8; ++i) CHECK(!word(i));
        mariachii_host_fail_next_map_at(fast + 4 * kUnitSize);
        CHECK(!mem.TryWarmStockRun(kFirst + 4, Address(4), 4, nullptr));
        for (size_t i = 4; i < 8; ++i) {
            CHECK(word(i) & GuestMemory::kMissingFastmemBit);
            backing[i * kUnitSize] = static_cast<uint8_t>(42 + i);
        }
        GuestMemory::HostIoPin pin{};
        CHECK(mem.BeginHostIoRange(kBase + 21, 16 * kUnitSize - 22, &pin));
        CHECK(pin.count == 16 && !word(16));
        for (size_t i = 0; i < 16; ++i) {
            CHECK(!(word(i) & (GuestMemory::kBusyBit | GuestMemory::kMissingFastmemBit)));
            CHECK(mem.pin_count_[kFirst + i].load() == 1);
            CHECK(fast[i * kUnitSize] == (i < 8 ? 42u + i : 0u));
            CHECK(backing[i * kUnitSize] == fast[i * kUnitSize]);
        }
        mem.EndHostIoRange(pin);
        for (size_t i = 0; i < 16; ++i) CHECK(!mem.pin_count_[kFirst + i].load());
        CHECK(mem.EnsureFastmemRangeResident(Address(16), 12 * kUnitSize));
        CHECK(!word(28));
        for (size_t i = 16; i < 28; ++i) {
            fast[i * kUnitSize + 33] = static_cast<uint8_t>(i);
            CHECK(backing[i * kUnitSize + 33] == i);
        }
        // Restore a fast-only page next to a still parked page, then fault
        // the canonical alias and verify writes through both mappings.
        mem.SetPrefetchEnabled(false);
        mem.CancelPendingPrefetch();
        CHECK(mem.CoolRange(kFirst + 17, 3) == 3);
        mariachii_host_fail_next_map_at(fast + 17 * kUnitSize);
        CHECK(!mem.EnsureWarm(kFirst + 17, Address(17)));
        CHECK(mem.GetUnitState(kFirst + 17) == UnitState::Parked);
        CHECK(mem.EnsureWarm(kFirst + 17, Address(17)));
        CHECK(word(17) & GuestMemory::kMissingBackingBit);
        fast[17 * kUnitSize + 33] = 0xb1;
        std::vector<uint8_t> mixed(2 * kUnitSize);
        const auto* got = mem.ReadFastmemNoUnpack(fast + 17 * kUnitSize, mixed.size(),
                                                  mixed.data(), mixed.size(), nullptr, nullptr);
        CHECK(got == mixed.data() && got[33] == 0xb1 && got[kUnitSize + 33] == 18);
        CHECK(word(17) & GuestMemory::kMissingBackingBit);
        mariachii_host_fail_next_map_at(backing + 17 * kUnitSize);
        CHECK(!mem.HandleFault(backing + 17 * kUnitSize + 33));
        CHECK(word(17) & GuestMemory::kMissingBackingBit);
        CHECK(mem.HandleFault(backing + 17 * kUnitSize + 33));
        CHECK(!(word(17) & GuestMemory::kMissingBackingBit));
        CHECK(backing[17 * kUnitSize + 33] == 0xb1);
        backing[17 * kUnitSize + 33] = 0x43;
        CHECK(fast[17 * kUnitSize + 33] == 0x43);
        CHECK(mem.EnsureWarm(kFirst + 18, Address(18)));
        CHECK(word(18) & GuestMemory::kMissingBackingBit);
        CHECK(mem.CoolRange(kFirst + 17, 2) == 2);
        mem.PinUnit(kFirst + 17);
        CHECK(mem.EnsureWarm(kFirst + 17, Address(17)));
        CHECK(!(word(17) & GuestMemory::kMissingBackingBit));
        CHECK(backing[17 * kUnitSize + 33] == 0x43);
        mem.UnpinUnit(kFirst + 17);
        CHECK(mem.EnsureWarm(kFirst + 18, Address(18)));
        CHECK(fast[18 * kUnitSize + 33] == 18);
        // A CPU first-touch can publish just fastmem. Inspection must not
        // fault a second view, deadlock on a busy page, or lose a write.
        auto* page = fast + 28 * kUnitSize;
        mariachii_host_fail_next_map_at(page);
        CHECK(!mem.HandleFault(page + 33) && !word(28));
        CHECK(mem.HandleFault(page + 33) && (word(28) & GuestMemory::kMissingBackingBit));
        CHECK(!page[33]);
        const float value = 4023.125f;
        const uint64_t addr = Address(28) + 64;
        CHECK(mem.DebugPoke(addr, reinterpret_cast<const uint8_t*>(&value), sizeof value) == sizeof value);
        float copy = 0;
        CHECK(mem.DebugPeek(addr, reinterpret_cast<uint8_t*>(&copy), sizeof copy) == sizeof copy && copy == value);
        uint64_t hit = 0;
        CHECK(mem.DebugScanF32(value, value, 0, 0, &hit, 1) == 1 && hit == addr);
        CHECK(word(28) & GuestMemory::kMissingBackingBit);
        uint64_t busy = 0;
        CHECK(mem.TryLockUnit(kFirst + 28, busy));
        CHECK(!mem.DebugPeek(addr, reinterpret_cast<uint8_t*>(&copy), sizeof copy));
        mem.UnlockUnit(kFirst + 28, busy);
        CHECK(mem.HandleFault(backing + 28 * kUnitSize + 64));
        CHECK(!std::memcmp(backing + 28 * kUnitSize + 64, &value, sizeof value));
        mem.PinUnit(kFirst + 29);
        CHECK(mem.HandleFault(fast + 29 * kUnitSize) && !(word(29) & GuestMemory::kMissingBackingBit));
        mem.UnpinUnit(kFirst + 29);
        return true;
    }

    static bool Boundaries(GuestMemory& mem) {
        constexpr size_t view = GuestMemory::kDmViewBytes;
        static_assert(view == 16ull << 30 && kGuestDramSize == 24ull << 30);
        CHECK(mem.dm_phys_view_base_);
        CHECK(!mem.PhysViewPtr(-1) && !mem.PhysViewPtr(view));
        CHECK(!mem.WriteStagedHostIo(kBase, mem.dm_phys_view_base_, kUnitSize));
        constexpr uint64_t wrap = UINT64_MAX - kUnitSize + 1;
        CHECK(!mem.ReserveFastmemRange(wrap, kUnitSize));
        CHECK(!mem.MapFastmemUnit(wrap, kFirst));
        CHECK(!mem.PinAndAliasUnit(kFirst, kBase, wrap));
        CHECK(!mem.EnsureFastmemRangeResident(wrap, kUnitSize));
        GuestMemory::HostIoPin pin{};
        CHECK(!mem.BeginHostIoRange(wrap, kUnitSize, &pin));
        CHECK(!mem.MapFastmemUnit(kFastmemSize, kFirst));
        CHECK(!mem.MapFastmemUnit(kFastmemSize - kUnitSize, kTotalUnits));
        CHECK(mem.MapFastmemUnit(kFastmemSize - kUnitSize, kTotalUnits - 1));
        auto* tail = mem.FastmemBase() + kFastmemSize - 1;
        *tail = 0x62;
        CHECK(mem.BackingBase()[kGuestDramSize - 1] == 0x62);
        // Exercise the last physical view page independently of the last guest page.
        mariachii_host_set_dm_pool_bytes(view);
        int64_t phys = -1;
        CHECK(!sceKernelAllocateDirectMemory(view - kUnitSize, view, kUnitSize, kUnitSize, 0, &phys));
        CHECK(phys == static_cast<int64_t>(view - kUnitSize));
        void* p = mem.dm_phys_view_base_ + phys;
        CHECK(!sceKernelMapDirectMemory(&p, kUnitSize, PS5_KERNEL_PROT_CPU_READ | PS5_KERNEL_PROT_CPU_WRITE,
                                       PS5_KERNEL_MAP_FIXED, phys, kUnitSize));
        mem.dm_phys_view_base_[view - 1] = 0x51;
        CHECK(*tail == 0x62 && mem.BackingBase()[kGuestDramSize - 1] == 0x62);
        CHECK(!sceKernelReserveVirtualRange(&p, kUnitSize, PS5_KERNEL_MAP_FIXED, kUnitSize));
        CHECK(!sceKernelReleaseDirectMemory(phys, kUnitSize));
        mariachii_host_set_dm_pool_bytes(256ull << 20);
        return true;
    }

    static bool Saturation(GuestMemory& mem) {
        // Simulate concurrent GPU commitments leaving only 16 MiB for 16.25 MiB
        // of incompressible guest data. Every unit has a fresh streaming cooldown.
        constexpr size_t capacity = 256ull << 20;
        constexpr size_t external = 240ull << 20;
        constexpr size_t pages = (capacity - external) / kUnitSize;
        constexpr size_t extra = 4;
        int64_t gpu = -1;
        CHECK(!sceKernelAllocateDirectMemory(0, capacity, external, kUnitSize, 0, &gpu));
        platform::UpdateCachedDmStats(capacity, capacity - external, capacity - external);
        CHECK(mem.Init());
        mem.SetLazyFastmemRange(kBase, (pages + extra) * kUnitSize, kFirst);
        std::vector<uint8_t> src(kUnitSize), dst(kUnitSize);
        uint32_t seed = 7;
        for (auto& byte : src) {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            byte = static_cast<uint8_t>(seed);
        }
        for (size_t i = 0; i < pages; ++i) {
            std::memcpy(src.data(), &i, sizeof(i));
            CHECK(mem.WriteStagedHostIo(Address(i), src.data(), kUnitSize) == kUnitSize);
        }
        mem.PinUnit(kFirst);
        // Real shortages must still progress with both the ordinary write
        // budget exhausted and a long tail-latency backoff active.
        mem.residency_.writes.store(GuestMemory::kSpeculativeWriteLimit);
        mem.write_after_ns_.store(UINT64_MAX);
        std::atomic<unsigned> completed{};
        std::thread writers[extra];
        for (size_t i = 0; i < extra; ++i) {
            writers[i] = std::thread([&, page = pages + i] {
                auto local = src;
                std::memcpy(local.data(), &page, sizeof(page));
                if (mem.WriteStagedHostIo(Address(page), local.data(), kUnitSize) == kUnitSize)
                    ++completed;
            });
        }
        for (auto& w : writers) w.join();
        CHECK(completed.load() == extra);
        CHECK(mem.residency_.shortages.load() > 0);
        CHECK(mem.residency_.emergency_spills.load() >= extra);
        CHECK(mem.residency_.writes.load() == GuestMemory::kSpeculativeWriteLimit +
              mem.residency_.emergency_spills.load());
        CHECK(mem.GetUnitState(kFirst) == UnitState::Warm);
        for (size_t i = 0; i < pages + extra; ++i) {
            std::memcpy(src.data(), &i, sizeof(i));
            const auto* ptr = mem.ReadFastmemNoUnpack(mem.FastmemBase() + Address(i), kUnitSize,
                                                      dst.data(), dst.size(), nullptr, nullptr);
            CHECK(std::equal(src.begin(), src.end(), ptr));
        }
        mem.UnpinUnit(kFirst);
        CHECK(!sceKernelReleaseDirectMemory(gpu, external));
        return true;
    }

    static bool CompactReleased(GuestMemory& mem) {
        // Find five full guest blocks. Give the OS every unit in the first
        // block except its final page, then claim one of those holes elsewhere.
        constexpr size_t per = GuestMemory::kDmBlockUnits;
        size_t blocks[5]{}, found = 0;
        for (size_t b = 0; b < GuestMemory::kMaxDmBlocks && found < 5; ++b) {
            const auto& block = mem.dm_blocks_[b];
            if (!block.active || block.free_mask || block.released_mask) continue;
            size_t i = 0;
            for (; i < per; ++i)
                if (mem.dm_owner_unit_[b * per + i].load() == GuestMemory::kDmOwnerNone) break;
            if (i == per) blocks[found++] = b;
        }
        CHECK(found == 5);
        auto owner = [&](size_t n, size_t offset) {
            return mem.dm_owner_unit_[blocks[n] * per + offset].load();
        };
        const size_t last = owner(0, per - 1);
        const uint64_t va = Address(last - kFirst);
        std::vector<uint8_t> saved(mem.FastmemBase() + va, mem.FastmemBase() + va + kUnitSize);
        CHECK(mem.CoolRange(last, 1) == 1);
        mem.history_[last].no_swap_until.store(0);
        for (size_t i = 0; i < per - 1; ++i) mem.ReleaseLazyUnits(owner(0, i), 1);
        mem.stop_stock_.store(false);
        CHECK(mem.ReleaseTrappedDmSubunits(4096, 0) >= per - 1);
        CHECK(mem.dm_blocks_[blocks[0]].free_mask == 0);
        CHECK(mem.dm_blocks_[blocks[0]].released_mask == 0x7fffffffu);
        const int64_t at = static_cast<int64_t>(blocks[0] * GuestMemory::kDmBlockSize);
        int64_t other = -1;
        CHECK(sceKernelAllocateDirectMemory(at, at + kUnitSize, kUnitSize, kUnitSize, 0, &other) == 0);
        CHECK(other == at);
        for (size_t b = 1; b < 5; ++b) {
            for (size_t i = 0; i < 8; ++i) mem.ReleaseLazyUnits(owner(b, i), 1);
        }
        mem.PinUnit(last);
        CHECK(mem.CompactNearlyEmptyDmBlocks(1, false) == 0);
        mem.UnpinUnit(last);
        const uint64_t locked = mem.LockUnit(last);
        CHECK(mem.CompactNearlyEmptyDmBlocks(1, false) == 0);
        mem.UnlockUnit(last, locked);
        CHECK(mem.CompactNearlyEmptyDmBlocks(1, false) == 1);
        CHECK(!mem.dm_blocks_[blocks[0]].active);
        CHECK(mem.EnsureWarm(last, va));
        CHECK(!std::memcmp(saved.data(), mem.FastmemBase() + va, kUnitSize));
        int64_t overlap = -1;
        CHECK(sceKernelAllocateDirectMemory(at, at + kUnitSize, kUnitSize, kUnitSize, 0, &overlap) != 0);
        CHECK(sceKernelReleaseDirectMemory(other, kUnitSize) == 0);
        mem.stop_stock_.store(true);
        return true;
    }

    // Leave real 64 KiB units parked behind a simulated allocation peak. No
    // spare Flex and no swap writes are available. Check the kernel pool itself.
    static bool ReserveStride(GuestMemory& mem, size_t pages) {
        mem.CancelPendingPrefetch();
        mem.gameplay_cold_active_.store(true);
        constexpr uint64_t t = 8'000'000'000ull;
        const auto group = kFirst + 64;
        auto hints = [&](uint64_t now) {
            for (auto page : {0, 2, 8, 2, 4, 10}) mem.NoteReserveReturn(group + page, now);
            mem.DrainStrideRingLocked();
            return !mem.prefetch_q_count_;
        };
        CHECK(hints(t));
        mem.NoteReserveReturn(group + 14, t + 2'000'000'000ull);
        mem.DrainStrideRingLocked();
        CHECK(!mem.prefetch_q_count_);
        mem.CancelPendingPrefetch();
        CHECK(hints(t + 2'000'000'000ull));
        mem.NoteReserveReturn(group + 11, t + 2'005'000'000ull);
        mem.DrainStrideRingLocked();
        CHECK(mem.prefetch_q_count_ == 1 && mem.prefetch_q_[0].unit_begin == group &&
              mem.prefetch_q_[0].unit_count == 16 &&
              mem.prefetch_q_[0].flags == GuestMemory::PrefetchRequest::kReserveOnly);
        mem.PushSignalSafeStrideHint(group + 8, 8, true);
        mem.PushSignalSafeStrideHint(group + 16, 16, true);
        mem.DrainStrideRingLocked();
        CHECK(mem.prefetch_q_count_ == 2 && mem.prefetch_q_[0].unit_count == 16 &&
              mem.prefetch_q_[1].unit_begin == group + 16 && mem.prefetch_q_[1].unit_count == 16);
        mem.CancelPendingPrefetch();
        mem.residency_.prefetch_warmed.store(1024);
        CHECK(mem.ReserveReadAheadFull());
        CHECK(hints(t + 2'006'000'000ull));
        mem.NoteReserveReturn(group + 11, t + 2'007'000'000ull);
        mem.DrainStrideRingLocked();
        CHECK(!mem.prefetch_q_count_);
        mem.residency_.prefetch_warmed.store(0);
        CHECK(!mem.ReserveReadAheadFull());
        mem.stop_stock_.store(false);
        CHECK(!pthread_create(&mem.stock_thread_, nullptr, GuestMemory::StockWorkerEntry, &mem));
        mem.stock_thread_running_ = true;
        for (unsigned i = 0; i < 1000 && mem.StockCount() < 192; ++i) usleep(1000);
        CHECK(mem.StockCount() >= 192);
        const auto epoch = mem.CurrentPrefetchEpoch();
        CHECK(mem.EnsureWarm(kFirst, Address(0)));
        CHECK(mem.EnsureWarm(kFirst + 1, Address(1)));
        CHECK(mem.unit_table_[kFirst].load() & GuestMemory::kMissingBackingBit);
        mem.PushSignalSafeStrideHint(kFirst + 2, 4, false);
        mem.DrainStrideRingLocked();
        CHECK(mem.prefetch_q_count_ == 1);
        const auto req = mem.prefetch_q_[0];
        CHECK(req.unit_begin == kFirst + 2 && req.unit_count == 12);
        CHECK(req.flags == GuestMemory::PrefetchRequest::kReserveOnly);
        CHECK(!mem.PrefetchSingleUnit(kFirst + pages, epoch, true));
        mem.PinUnit(kFirst + 2);
        CHECK(!mem.PrefetchSingleUnit(kFirst + 2, epoch, true));
        mem.UnpinUnit(kFirst + 2);
        mem.scene_transition_reclaim_.store(1);
        CHECK(!mem.PrefetchSingleUnit(kFirst + 2, epoch, true));
        mem.scene_transition_reclaim_.store(0);
        mem.CancelPendingPrefetch();
        CHECK(!mem.PrefetchSingleUnit(kFirst + 2, epoch, true));
        mariachii_host_fail_next_map_at(mem.FastmemBase() + Address(2));
        CHECK(!mem.PrefetchSingleUnit(kFirst + 2, mem.CurrentPrefetchEpoch(), true));
        CHECK(mem.GetUnitState(kFirst + 2) == UnitState::Packed);
        CHECK(mem.unit_table_[kFirst + 2].load() & GuestMemory::kReserveRamBit);
        CHECK(mem.PrefetchSingleUnit(kFirst + 2, mem.CurrentPrefetchEpoch(), true));
        CHECK(mem.GetUnitState(kFirst + 2) == UnitState::Warm);
        CHECK(mem.unit_table_[kFirst + 2].load() & GuestMemory::kMissingBackingBit);
        CHECK(!(mem.unit_table_[kFirst + 2].load() & GuestMemory::kReserveRamBit));
        // Resource plans know the exact source span even if the CPU has
        // not touched the adjacent pages. Run the actual worker at both caps.
        ps5_memory_stats ms{};
        CHECK(ps5_memory_query(&ms));
        platform::UpdateCachedDmStats(ms.total_bytes, ms.free_bytes, ms.largest_bytes);
        CHECK(mem.PrefetchFastmemRange(mem.FastmemBase() + Address(3), kUnitSize, 0));
        CHECK(!pthread_create(&mem.prefetch_thread_, nullptr, GuestMemory::PrefetchEntry, &mem));
        mem.prefetch_thread_running_ = true;
        for (unsigned i = 0; i < 1000 && mem.GetUnitState(kFirst + 3) != UnitState::Warm; ++i)
            usleep(1000);
        mem.stop_stock_.store(true);
        pthread_join(mem.prefetch_thread_, nullptr);
        mem.prefetch_thread_running_ = false;
        pthread_join(mem.stock_thread_, nullptr);
        mem.stock_thread_running_ = false;
        CHECK(mem.GetUnitState(kFirst + 3) == UnitState::Warm);
        CHECK(mem.GetUnitState(kFirst + 4) == UnitState::Packed);
        CHECK(mem.EnsureFastmemRangeResident(Address(3), kUnitSize));
        CHECK(mem.EnsureFastmemRangeResident(Address(3), kUnitSize));
        CHECK(mem.residency_.prefetch_useful.load() == 1);
        mem.CancelPendingPrefetch();
        mem.ContinueReserveStride(kFirst + 6);
        mem.CancelPendingPrefetch();
        mem.ContinueReserveStride(kFirst + 7);
        mem.DrainStrideRingLocked();
        CHECK(!mem.prefetch_q_count_);
        mem.ContinueReserveStride(kFirst + 14);
        mem.ContinueReserveStride(kFirst + 15);
        mem.DrainStrideRingLocked();
        CHECK(mem.prefetch_q_count_ == 1 && mem.prefetch_q_[0].unit_begin == kFirst + 16 &&
              mem.prefetch_q_[0].unit_count == 16 &&
              mem.prefetch_q_[0].flags == GuestMemory::PrefetchRequest::kReserveOnly);
        mem.CancelPendingPrefetch();
        CHECK(bool(mem.unit_table_[kFirst + 3].load() & GuestMemory::kMissingBackingBit) ==
              (ms.free_bytes < GuestMemory::kGameplayColdEnterWater));
        return true;
    }

    static bool IdleReserve(GuestMemory& mem, uint64_t capacity_mib, uint64_t window_mib,
                            bool check_stop = false) {
        constexpr uint64_t mib = 1ull << 20;
        const size_t pages = (check_stop ? 896 : 128) * mib / kUnitSize;
        mariachii_host_set_dm_pool_bytes(capacity_mib * mib);
        int64_t ballast = -1;
        const size_t ballast_size = (capacity_mib - window_mib) * mib;
        CHECK(sceKernelAllocateDirectMemory(0, 0, ballast_size, 2 * mib, 0, &ballast) == 0);
        CHECK(mem.Init());
        mem.stop_stock_.store(true);
        CHECK(mem.pack_thread_running_ && mem.stock_thread_running_ && mem.prefetch_thread_running_);
        pthread_join(mem.pack_thread_, nullptr);
        pthread_join(mem.stock_thread_, nullptr);
        pthread_join(mem.prefetch_thread_, nullptr);
        mem.pack_thread_running_ = mem.stock_thread_running_ = mem.prefetch_thread_running_ = false;
        mem.SetLazyFastmemRange(kBase, (pages + 5) * kUnitSize, kFirst);
        std::vector<uint8_t> raw(kUnitSize);
        auto pattern = [&](size_t page) {
            const size_t prefix = (page == pages) ? kUnitSize : (page == pages + 1 ? 32768 : 8192);
            uint64_t state = 7 + page;
            for (size_t i = 0; i < prefix; i += 8) {
                state ^= state >> 12;
                state ^= state << 25;
                state ^= state >> 27;
                const uint64_t v = state * 0x2545F4914F6CDD1Dull;
                std::memcpy(raw.data() + i, &v, 8);
            }
            for (size_t i = prefix; i < raw.size(); i += prefix)
                std::memcpy(raw.data() + i, raw.data(), prefix);
        };
        for (size_t page = 0; page < pages + 5; ++page) {
            CHECK(mem.EnsureWarm(kFirst + page, Address(page)));
            pattern(page);
            std::memcpy(mem.FastmemBase() + Address(page), raw.data(), kUnitSize);
        }
        CHECK(mem.CoolRange(kFirst, pages + 4) == pages + 4);
        for (size_t page = 0; page < pages + 4; ++page) {
            mem.park_sec_[kFirst + page].store(1);
            mem.history_[kFirst + page].no_swap_until.store(0);
        }
        mem.PinUnit(kFirst + pages + 2);
        mem.history_[kFirst + pages + 3].no_swap_until.store(UINT32_MAX);
        const auto census = mem.CountColdUnits(180);
        CHECK(census.mapped >= 1 && census.parked == pages + 4 && census.protected_units == 2);
        CHECK(census.candidates == pages + 2 && !census.poor_fit);
        mariachii_host_set_flex_available(32 * mib);
        const uint64_t initial_writes = check_stop ? 0 : ColdReserve::kFastWrites;
        mem.residency_.writes.store(initial_writes);
        mem.launch_ns_ -= 180'000'000'000ull;
        ps5_memory_stats before{}, after{};
        CHECK(ps5_memory_query(&before));
        CHECK(before.free_bytes > 1536 * mib && before.free_bytes < ColdReserve::kEnter);
        if (check_stop) mem.host_io_active_.store(1);
        mem.stop_stock_.store(false);
        CHECK(pthread_create(&mem.pack_thread_, nullptr, GuestMemory::PackWorkerEntry, &mem) == 0);
        mem.pack_thread_running_ = true;
        if (check_stop) {
            usleep(200000);
            CHECK(!mem.packed_units_.load());
            mem.host_io_active_.store(0);
        }
        for (unsigned i = 0; i < (check_stop ? 1150u : 500u) && mem.packed_units_.load() < pages; ++i) {
            if (check_stop && ps5_memory_query(&after) && after.free_bytes > ColdReserve::kExit) {
                // Enough cold pages remain for further packing. Stop at the
                // upper watermark, including after a fresh pressure reading.
                usleep(100000);
                const auto packed = mem.packed_units_.load();
                usleep(200000);
                CHECK(mem.packed_units_.load() == packed);
                break;
            }
            usleep(10000);
        }
        mem.stop_stock_.store(true);
        pthread_join(mem.pack_thread_, nullptr);
        mem.pack_thread_running_ = false;
        CHECK(ps5_memory_query(&after));
        const uint64_t slabs = mem.PackedDmBytes();
        std::fprintf(stderr, "RAM reserve pool=%llu MiB parked=%zu MiB packed=%llu slabs=%llu MiB net=%lld MiB\n",
                     static_cast<unsigned long long>(capacity_mib), pages * kUnitSize / mib,
                     static_cast<unsigned long long>(mem.packed_units_.load()),
                     static_cast<unsigned long long>(slabs / mib),
                     static_cast<long long>(after.free_bytes / mib) - static_cast<long long>(before.free_bytes / mib));
        if (check_stop) {
            std::fprintf(stderr, "synthetic kernel free %llu -> %llu MiB\n",
                         static_cast<unsigned long long>(before.free_bytes / mib),
                         static_cast<unsigned long long>(after.free_bytes / mib));
            CHECK(after.free_bytes >= ColdReserve::kTarget && after.free_bytes > ColdReserve::kExit);
            CHECK(after.free_bytes < ColdReserve::kExit + 32 * mib);
            CHECK(slabs > 0 && slabs < ColdReserve::kSlabLimit);
            CHECK(mem.packed_units_.load() < pages);
        } else {
            CHECK(slabs >= 16 * mib && slabs < 24 * mib);
            CHECK(after.free_bytes >= before.free_bytes + 96 * mib);
            CHECK(mem.packed_units_.load() == pages);
        }
        CHECK(mem.residency_.writes.load() == initial_writes);
        const auto packed_by_reserve = mem.residency_.reserve_units.load();
        CHECK(packed_by_reserve == mem.packed_units_.load());
        CHECK(mem.GetUnitState(kFirst + pages + 4) == UnitState::Warm);
        if (!check_stop) CHECK(ReserveStride(mem, pages));
        for (size_t page = pages; page < pages + 4; ++page)
            CHECK(mem.GetUnitState(kFirst + page) == UnitState::Parked);
        mem.UnpinUnit(kFirst + pages + 2);
        for (size_t page = 0; page < pages + 5; ++page) {
            if (page < pages && (check_stop || page >= 4)) {
                const auto state = mem.GetUnitState(kFirst + page);
                CHECK(state == UnitState::Packed || (check_stop && state == UnitState::Parked));
            }
            CHECK(mem.EnsureWarm(kFirst + page, Address(page)));
            pattern(page);
            CHECK(std::memcmp(mem.FastmemBase() + Address(page), raw.data(), kUnitSize) == 0);
        }
        CHECK(mem.residency_.reads.load() == 0);
        CHECK(mem.residency_.reserve_faults.load() + (check_stop ? 0u : 2u) == packed_by_reserve);
        if (!check_stop) CHECK(mem.residency_.prefetch_useful.load() == 2);
        mem.ReapPackedSlots();
        CHECK(mem.PackedDmBytes() == 0);
        for (const auto& bits : mem.retired_packed_bits_) CHECK(bits.load() == 0);
        if (!check_stop) CHECK(CompactReleased(mem));
        mariachii_host_set_flex_available(512 * mib);
        mem.Shutdown();
        CHECK(sceKernelReleaseDirectMemory(ballast, ballast_size) == 0);
        CHECK(ps5_memory_query(&after) && after.free_bytes == after.total_bytes);
        return true;
    }

    static bool Run(GuestMemory& mem) {
        CHECK(mem.Init());
        mem.stop_stock_.store(true);
        CHECK(mem.pack_thread_running_ && mem.stock_thread_running_ && mem.prefetch_thread_running_);
        pthread_join(mem.pack_thread_, nullptr);
        pthread_join(mem.stock_thread_, nullptr);
        pthread_join(mem.prefetch_thread_, nullptr);
        mem.pack_thread_running_ = mem.stock_thread_running_ = mem.prefetch_thread_running_ = false;
        mem.SetLazyFastmemRange(kBase, 64 * kUnitSize, kFirst);
        CHECK(Boundaries(mem));
        constexpr uint64_t mib = 1ull << 20;
        const auto now = platform::NowNs();
        mem.swap_preallocated_.store(false);
        CHECK(mem.BackgroundWriteAllowed(now, 128 * mib, false));
        CHECK(!mem.BackgroundWriteAllowed(now, 240 * mib, false));
        CHECK(!mem.BackgroundWriteAllowed(now, 224 * mib, false));
        CHECK(mem.BackgroundWriteAllowed(now, 223 * mib, false));
        CHECK(!mem.BackgroundWriteAllowed(now, 1536 * mib, true));
        mem.swap_preallocated_.store(true);
        CHECK(mem.BackgroundWriteAllowed(now, 6143 * mib, false));
        CHECK(!mem.BackgroundWriteAllowed(now, 6144 * mib, false));
        mem.last_swap_read_ns_.store(now);
        CHECK(!mem.BackgroundWriteAllowed(now + 10'000'000ull, 6143 * mib, false));
        CHECK(mem.BackgroundWriteAllowed(now + 25'000'000ull, 6143 * mib, false));
        mem.last_swap_read_ns_.store(0);
        // PS5 UFS fast-write soft ceiling stays at 30,500 when DM Free >= 1.5 GiB to avoid 448 ms UFS flushes.
        mem.residency_.writes.store(30499u);
        CHECK(mem.BackgroundWriteAllowed(now, 3072 * mib, false));
        mem.residency_.writes.store(30500u);
        CHECK(!mem.BackgroundWriteAllowed(now, 3072 * mib, false));
        CHECK(mem.BackgroundWriteAllowed(now, 1024 * mib, false));
        mem.residency_.writes.store(0);
        mem.swap_preallocated_.store(false);
        mem.NoteStorageLatency(now, 100'000'000ull);
        mem.NoteStorageLatency(now + 1, 5'000'000ull);
        CHECK(!mem.BackgroundWriteAllowed(now + 999'999'999ull, 32 * mib, true));
        CHECK(mem.BackgroundWriteAllowed(now + 1'000'000'000ull, 32 * mib, true));
        mem.write_after_ns_.store(0);
        mem.residency_.writes.store(GuestMemory::kSpeculativeWriteLimit);
        CHECK(!mem.BackgroundWriteAllowed(now, 32 * mib, true));
        platform::MemoryAccount::RecordImageReclaim(0, true);
        const auto denied = platform::MemoryAccount::LastImageDenialNs();
        CHECK(mem.BackgroundWriteAllowed(denied, 32 * mib, false));
        CHECK(!mem.BackgroundWriteAllowed(denied, 112 * mib, false));
        CHECK(!mem.BackgroundWriteAllowed(denied + 250'000'000, 32 * mib, false));
        mem.residency_.writes.store(0);
        mem.stop_stock_.store(false);
        CHECK(!pthread_create(&mem.prefetch_thread_, nullptr, GuestMemory::PrefetchEntry, &mem));
        mem.prefetch_thread_running_ = true;

        std::vector<uint8_t> data(2 * kUnitSize, 0);
        auto* ram = mem.FastmemBase() + kBase;
        auto inject = [&](size_t page, uint8_t value) {
            const size_t u = kFirst + page;
            const uint16_t block = mem.AllocSwapBlock();
            CHECK(block != GuestMemory::kFlexSlabMalloc);
            std::fill(data.begin(), data.end(), value);
            CHECK(mem.WriteSwap(block, u, data.data()));
            auto& slot = mem.packed_slots_[page];
            slot.slab_idx = block;
            slot.size = GuestMemory::kSwapSizeMarker;
            slot.state.store(1);
            mem.packed_swap_units_.fetch_add(1);
            mem.packed_units_.fetch_add(1);
            mem.UnlockUnit(u, (page << GuestMemory::kPhysShift) | static_cast<uint64_t>(UnitState::Packed));
            return true;
        };
        auto lazy = [&](size_t page, uint8_t expected) {
            constexpr size_t bytes = kUnitSize - 40;
            auto* p = mem.ReadFastmemNoUnpack(ram + page * kUnitSize + 13, bytes,
                                               data.data(), data.size(), nullptr, nullptr);
            CHECK(p == data.data());
            CHECK(std::all_of(p, p + bytes, [expected](uint8_t v) { return v == expected; }));
            return true;
        };

        for (size_t i = 0; i < 16; ++i) CHECK(inject(i, static_cast<uint8_t>(i + 1)));
        CHECK(lazy(0, 1));
        for (int i = 0; i < 1000 && mem.residency_.prefetched.load() < 8; ++i) usleep(1000);
        CHECK(mem.residency_.prefetched.load() == 8);
        for (size_t i = 0; i < 16; ++i) CHECK(lazy(i, static_cast<uint8_t>(i + 1)));
        CHECK(mem.GetFaultStats().swap_reads == 1);
        CHECK(mem.GetFaultStats().lazy_reads == 1);
        CHECK(mem.residency_.prefetch_hits.load() == 8);

        // Actual SIGSEGV restoration. Retire a cached block, reuse its physical
        // disk offset and ensure the old generation cannot satisfy the next read.
        CHECK(*static_cast<volatile uint8_t*>(ram) == 1);
        CHECK(mem.GetFaultStats().signal_ns != 0);
        CHECK(mem.packed_slots_[0].state.load() == 2);
        mem.FreeSwapBlock(mem.packed_slots_[0].slab_idx);
        mem.packed_slots_[0].state.store(0);
        const auto before_reuse = mem.residency_.writes.load();
        CHECK(mem.TryReuseSwap(kFirst, ram) == 0);
        CHECK(mem.residency_.writes.load() == before_reuse);
        CHECK(mem.TryReuseSwap(kFirst, ram) == GuestMemory::kFlexSlabMalloc);
        mem.FreeSwapBlock(0);
        ram[kUnitSize - 1] ^= 1;
        CHECK(mem.TryReuseSwap(kFirst, ram) == GuestMemory::kFlexSlabMalloc);
        ram[kUnitSize - 1] ^= 1;
        CHECK(inject(16, 97));
        CHECK(mem.packed_slots_[16].slab_idx == 0);
        CHECK(lazy(16, 97));
        CHECK(mem.TryReuseSwap(kFirst, ram) == GuestMemory::kFlexSlabMalloc);
        CHECK(mem.GetFaultStats().swap_reads == 2);

        // A staged short read must preserve both boundary fragments. Only the
        // middle, entirely replaced page may bypass restoration.
        // Pause background predictive unit prefetch so parallel CTest scheduling
        // cannot speculatively warm pages 2..3 between unit 1 and unit 3.
        mem.SetPrefetchEnabled(false);
        mem.CancelPendingPrefetch();
        std::fill(data.begin(), data.end(), 0x8f);
        GuestMemory::WarmTimings t{};
        CHECK(!mem.HasPackedOverwrite(Address(1) + 3, kUnitSize));
        CHECK(mem.HasPackedOverwrite(Address(1) + 3, data.size()));
        CHECK(!mem.WriteStagedHostIo(Address(1), data.data(), 0));
        CHECK(!mem.WriteStagedHostIo(Address(1), ram, kUnitSize));
        CHECK(mem.WriteStagedHostIo(Address(1) + 3, data.data(), data.size(), &t) == data.size());
        CHECK(t.overwritten == 1 && t.swap_units == 2);
        CHECK(ram[kUnitSize + 2] == 2 && ram[kUnitSize + 3] == 0x8f);
        CHECK(ram[3 * kUnitSize + 2] == 0x8f && ram[3 * kUnitSize + 3] == 4);
        CHECK(!mem.IsUnitPinned(kFirst + 1) && !mem.IsUnitPinned(kFirst + 3));
        mem.SetPrefetchEnabled(true);

        // Alias views must share the original physical page for subsequent writes.
        constexpr auto alias = Address(80);
        CHECK(mem.PinAndAliasUnit(kFirst + 2, Address(2), alias));
        std::fill(data.begin(), data.end(), 0x12);
        CHECK(mem.WriteStagedHostIo(Address(2), data.data(), kUnitSize) == kUnitSize);
        CHECK(mem.FastmemBase()[alias + 31] == 0x12);
        CHECK(!mem.CoolRange(kFirst + 2, 1));
        CHECK(mem.ReserveFastmemRange(alias, kUnitSize));
        mem.UnpinUnit(kFirst + 2);
        CHECK(mem.CoolRange(kFirst + 2, 1) == 1);
        CHECK(mem.GetUnitState(kFirst + 2) == UnitState::Parked);
        const uint64_t old_rewarms = mem.GetFaultStats().rewarm_faults;
        CHECK(*static_cast<volatile uint8_t*>(ram + 2 * kUnitSize) == 0x12);
        CHECK(mem.GetFaultStats().rewarm_faults == old_rewarms + 1);

        // Corrupt compressed payloads must stay packed. A valid retry restores
        // the complete original unit before exposing either mapping.
        auto& compressed = mem.packed_slots_[21];
        compressed.data = static_cast<uint8_t*>(std::malloc(ZSTD_compressBound(kUnitSize)));
        CHECK(compressed.data);
        const size_t csz = ZSTD_compress(compressed.data, ZSTD_compressBound(kUnitSize),
                                         data.data(), kUnitSize, 1);
        CHECK(!ZSTD_isError(csz) && csz < kUnitSize);
        compressed.size = 1;
        compressed.state.store(1);
        mem.packed_units_.fetch_add(1);
        mem.packed_bytes_.fetch_add(csz);
        mem.UnlockUnit(kFirst + 21, (21u << GuestMemory::kPhysShift) | static_cast<uint64_t>(UnitState::Packed));
        CHECK(!mem.EnsureWarm(kFirst + 21, Address(21)));
        CHECK(mem.GetUnitState(kFirst + 21) == UnitState::Packed);
        CHECK(compressed.state.load() == 1);
        compressed.size = static_cast<uint32_t>(csz);
        CHECK(mem.EnsureWarm(kFirst + 21, Address(21)));
        CHECK(std::equal(data.begin(), data.begin() + kUnitSize, ram + 21 * kUnitSize));

        // A partial disk read cannot retire a packed slot or expose synthetic
        // bytes. A subsequent complete replacement must not need that file.
        CHECK(inject(17, 0xbd) && inject(18, 0xee));
        CHECK(!ftruncate(mem.swap_fd_, mem.packed_slots_[17].slab_idx * kUnitSize + 123));
        const auto reads = mem.GetFaultStats().swap_reads;
        CHECK(!mem.EnsureWarm(kFirst + 17, Address(17)));
        CHECK(mem.GetUnitState(kFirst + 17) == UnitState::Packed);
        CHECK(mem.packed_slots_[17].state.load() == 1);
        CHECK(mem.ReadFastmemNoUnpack(ram + 17 * kUnitSize, kUnitSize,
                                       data.data(), data.size(), nullptr, nullptr) == ram + 17 * kUnitSize);
        std::fill(data.begin(), data.end(), 0xab);
        CHECK(mem.WriteStagedHostIo(Address(17), data.data(), kUnitSize + 9) == kUnitSize);
        CHECK(mem.GetUnitState(kFirst + 18) == UnitState::Packed);
        CHECK(!mem.IsUnitPinned(kFirst + 18));
        CHECK(ram[17 * kUnitSize] == 0xab);
        CHECK(mem.GetFaultStats().swap_reads == reads + 3);
        CHECK(mem.WriteStagedHostIo(Address(18), data.data(), kUnitSize) == kUnitSize);
        CHECK(mem.GetFaultStats().swap_reads == reads + 3);

        // An intervening reader cancels the packer's optimistic publication,
        // even if it leaves the same unit state and physical address behind.
        const auto uid = kFirst + 19;
        const auto word = mem.LockUnit(uid);
        mem.unit_table_[uid].store(word | GuestMemory::kSnapshotBit);
        std::thread reader([&] { mem.PinUnit(uid); mem.UnpinUnit(uid); });
        reader.join();
        uint64_t expected = word | GuestMemory::kSnapshotBit;
        CHECK(!mem.unit_table_[uid].compare_exchange_strong(expected, word | GuestMemory::kBusyBit));

        // Transition reclamation must skip busy units and preserve the recently
        // reused host receive range without blocking the owner of the unit.
        GuestMemory::HostIoPin pin{};
        CHECK(mem.BeginHostIoRange(Address(17), kUnitSize, &pin));
        mem.EndHostIoRange(pin);
        const uint64_t held = mem.LockUnit(kFirst + 20);
        mem.BeginSceneTransitionReclaim();
        mem.UnlockUnit(kFirst + 20, held);
        CHECK(mem.GetUnitState(kFirst + 17) == UnitState::Warm);
        CHECK(ram[17 * kUnitSize] == 0xab);
        mem.EndSceneTransitionReclaim();

        // Reclaim every free hole in anchored blocks. Race allocations against
        // one another and verify no storage or mapping is shared inadvertently.
        const size_t released = mem.ReleaseTrappedDmSubunits(512, 0);
        CHECK(released >= 4);
        int64_t phys[4]{-1, -1, -1, -1};
        std::thread allocators[4];
        for (size_t i = 0; i < 4; ++i) {
            allocators[i] = std::thread([&, i] {
                if (mem.AllocateDirectUnitFallback(&phys[i])) {
                    if (auto* view = mem.PhysViewPtr(phys[i])) std::memset(view, static_cast<int>(i + 1), kUnitSize);
                }
            });
        }
        for (auto& thread : allocators) thread.join();
        for (size_t i = 0; i < 4; ++i) {
            CHECK(phys[i] >= 0);
            auto* view = mem.PhysViewPtr(phys[i]);
            CHECK(view && view[0] == i + 1 && view[kUnitSize - 1] == i + 1);
            mem.FreePhys64K(phys[i]);
        }
        CHECK(!mem.residency_.partial_remap_failures.load());

        // Phase 3: Contiguous swap run allocation & batched WriteSwapRun round-trip,
        // plus partial-unit (>= 32 KiB) CoolUploadedTextureFastmem & cooldown release.
        {
            const uint16_t run_blk = mem.AllocSwapRun(8u);
            CHECK(run_blk != GuestMemory::kFlexSlabMalloc);
            std::vector<uint8_t> batch(8u * kUnitSize, 0u);
            size_t run_units[8]{};
            for (size_t k = 0; k < 8u; ++k) {
                run_units[k] = kFirst + 32u + k;
                std::fill(batch.begin() + k * kUnitSize, batch.begin() + (k + 1u) * kUnitSize,
                          static_cast<uint8_t>(0x30u + k));
            }
            CHECK(mem.WriteSwapRun(run_blk, run_units, 8u, batch.data()));
            std::vector<uint8_t> rd(kUnitSize, 0u);
            for (size_t k = 0; k < 8u; ++k) {
                CHECK(mem.ReadSwap(static_cast<uint16_t>(run_blk + k), 0u, rd.data(), kUnitSize, false));
                CHECK(rd[0] == static_cast<uint8_t>(0x30u + k) && rd[kUnitSize - 1] == static_cast<uint8_t>(0x30u + k));
                mem.FreeSwapBlock(static_cast<uint16_t>(run_blk + k));
            }
            // Unaligned 80 KiB texture straddling units 40..41 (+8 KiB..+88 KiB):
            // unit 40 has 56 KiB (>= 48 KiB -> TexCold!), unit 41 has 24 KiB (< 48 KiB -> untouched).
            const size_t u40 = kFirst + 40u;
            const size_t u41 = kFirst + 41u;
            mem.SetUnitTexCold(u40, false);
            mem.SetUnitTexCold(u41, false);
            // Half-unit (32 KiB < 48 KiB) must NOT mark TexCold (avoids spilling mixed CPU/tex units).
            mem.CoolUploadedTextureFastmem(ram + 40u * kUnitSize, 32u * 1024u);
            CHECK(!mem.IsUnitTexCold(u40));
            mem.park_sec_[u40].store(999999u, std::memory_order_relaxed);
            mem.history_[u40].last_io_sec = 1u; // one-shot, not reused
            mem.history_[u40].last_swap_sec = 0u;
            mem.history_[u40].no_swap_until.store(999999u, std::memory_order_relaxed);
            mem.CoolUploadedTextureFastmem(ram + 40u * kUnitSize + 8192u, 80u * 1024u);
            CHECK(mem.IsUnitTexCold(u40));
            CHECK(!mem.IsUnitTexCold(u41));
            CHECK(mem.park_sec_[u40].load(std::memory_order_relaxed) < 999999u);
            CHECK(mem.history_[u40].no_swap_until.load(std::memory_order_relaxed) < 999999u);
            // Reused I/O buffer (bit 31 set) must preserve its park/swap cooldowns.
            mem.SetUnitTexCold(u41, false);
            mem.park_sec_[u41].store(888888u, std::memory_order_relaxed);
            mem.history_[u41].last_io_sec = 0x80000001u;
            mem.history_[u41].no_swap_until.store(888888u, std::memory_order_relaxed);
            mem.CoolUploadedTextureFastmem(ram + 41u * kUnitSize, kUnitSize);
            CHECK(mem.IsUnitTexCold(u41));
            CHECK(mem.park_sec_[u41].load(std::memory_order_relaxed) == 888888u);
            CHECK(mem.history_[u41].no_swap_until.load(std::memory_order_relaxed) == 888888u);
        }

        // Phase 4 (Tier-1): DrainPackedDmToSwapStep migrates DM-backed packed slabs into cold_swap.bin,
        // freeing 100% of Direct Memory slab bytes while preserving exact decompressed payloads and
        // respecting no_swap_until protection.
        {
            mem.SetPackerMode(2u); // pause background packer for deterministic direct test
            usleep(5000);
            int64_t dm_phys = -1;
            CHECK(sceKernelAllocateDirectMemory(0, 256ull << 20, GuestMemory::kFlexPackSlabBytes,
                                                GuestMemory::kFlexPackSlabBytes, 0, &dm_phys) == 0);
            void* dm_va = nullptr;
            CHECK(sceKernelMapDirectMemory(&dm_va, GuestMemory::kFlexPackSlabBytes,
                                           PS5_KERNEL_PROT_CPU_READ | PS5_KERNEL_PROT_CPU_WRITE,
                                           0, dm_phys, GuestMemory::kFlexPackSlabBytes) == 0 && dm_va != nullptr);
            size_t dm_slab_idx = GuestMemory::kMaxFlexPackSlabs;
            for (size_t i = 0; i < GuestMemory::kMaxFlexPackSlabs; ++i) {
                if (!mem.flex_slabs_[i].pool.Base()) {
                    dm_slab_idx = i;
                    break;
                }
            }
            CHECK(dm_slab_idx < GuestMemory::kMaxFlexPackSlabs);
            mem.flex_slabs_[dm_slab_idx].pool.Init(static_cast<uint8_t*>(dm_va));
            mem.flex_slabs_[dm_slab_idx].dm_phys = dm_phys;
            mem.flex_slabs_[dm_slab_idx].dm_sub_count = 0u;
            ++mem.flex_slab_count_;
            mem.packed_dm_bytes_.fetch_add(GuestMemory::kFlexPackSlabBytes, std::memory_order_relaxed);
            platform::MemoryAccount::AddPoolBytes(platform::MemPool::PackedDm, GuestMemory::kFlexPackSlabBytes);
            CHECK(mem.PackedDmBytes() >= GuestMemory::kFlexPackSlabBytes);

            ZSTD_CCtx* cctx = ZSTD_createCCtx();
            ZSTD_DCtx* dctx = ZSTD_createDCtx();
            CHECK(cctx && dctx);
            std::vector<uint8_t> raw(kUnitSize), ctmp(ZSTD_compressBound(kUnitSize));
            std::vector<uint8_t> gtmp(kUnitSize), batch_buf(8u * kUnitSize);
            uint32_t used_slots[4]{};
            for (size_t k = 0; k < 4u; ++k) {
                const size_t u = kFirst + 48u + k;
                for (size_t b = 0; b < kUnitSize; ++b) {
                    raw[b] = static_cast<uint8_t>((0xA0u + k * 13u) ^ ((b >> 6) & 0x3Fu));
                }
                // Drain both representations into the same physical block.
                const bool idle = k % 2 == 0;
                const size_t zsz = idle ? IdlePage::Store(raw.data(), ctmp.data(), gtmp.data()) :
                    ZSTD_compressCCtx(cctx, ctmp.data(), ctmp.size(), raw.data(), kUnitSize, 1);
                CHECK(!ZSTD_isError(zsz) && zsz > 0 && zsz <= PackedSlab::kMaxPayload);
                uint8_t* stored = mem.flex_slabs_[dm_slab_idx].pool.Store(ctmp.data(), static_cast<uint32_t>(zsz));
                CHECK(stored != nullptr);
                uint32_t sidx = UINT32_MAX;
                for (uint32_t s = 0; s < GuestMemory::kMaxPackedSlots; ++s) {
                    if (mem.packed_slots_[s].state.load(std::memory_order_acquire) == 0u) {
                        sidx = s;
                        break;
                    }
                }
                CHECK(sidx != UINT32_MAX);
                used_slots[k] = sidx;
                mem.packed_slots_[sidx].idle_reserve = idle;
                mem.packed_slots_[sidx].data = stored;
                mem.packed_slots_[sidx].slab_idx = static_cast<uint16_t>(dm_slab_idx);
                mem.packed_slots_[sidx].size = static_cast<uint32_t>(zsz);
                mem.packed_slots_[sidx].state.store(1u, std::memory_order_release);
                const uint64_t pw = (static_cast<uint64_t>(sidx) << GuestMemory::kPhysShift) |
                                    static_cast<uint64_t>(UnitState::Packed);
                mem.unit_table_[u].store(pw, std::memory_order_release);
                mem.packed_units_.fetch_add(1u, std::memory_order_relaxed);
                mem.packed_bytes_.fetch_add(zsz, std::memory_order_relaxed);
                mem.history_[u].no_swap_until.store((k == 3u) ? 5000u : 0u, std::memory_order_relaxed);
            }
            mem.swap_preallocated_.store(true, std::memory_order_release);
            mem.last_swap_read_ns_.store(0u, std::memory_order_relaxed);
            GuestMemory::LazyRangeSnap rsnap{kBase, 64u * kUnitSize, kFirst, 64u, 0u};
            const size_t drained1 = mem.DrainPackedDmToSwapStep(
                dctx, gtmp.data(), ctmp.data(), batch_buf.data(), 8u,
                &rsnap, 1u, /*cur_now_sec=*/100u, /*dm_free_bytes=*/128ull << 20,
                /*max_slabs=*/4u, /*max_units=*/32u, /*pace_sleep=*/false);
            CHECK(drained1 == 3u); // unit k=3 protected by no_swap_until=5000!
            CHECK(mem.PackedDmBytes() >= GuestMemory::kFlexPackSlabBytes);
            CHECK(!GuestMemory::IsAnySwapSize(mem.packed_slots_[used_slots[3]].size));
            // Verify all 3 compact pages packed into ONE shared 64 KiB compressed swap container with refcnt=3!
            const uint16_t shared_blk = mem.packed_slots_[used_slots[0]].slab_idx;
            CHECK(shared_blk != GuestMemory::kFlexSlabMalloc);
            for (size_t k = 0; k < 3u; ++k) {
                CHECK(GuestMemory::IsSwapCompSize(mem.packed_slots_[used_slots[k]].size));
                CHECK(mem.packed_slots_[used_slots[k]].slab_idx == shared_blk);
            }
            CHECK(mem.swap_block_refcnt_[shared_blk] == 3u);

            // Now expire protection on unit k=3 and drain again -> entire 2 MiB DM slab frees to 0!
            mem.history_[kFirst + 51u].no_swap_until.store(0u, std::memory_order_relaxed);
            const size_t drained2 = mem.DrainPackedDmToSwapStep(
                dctx, gtmp.data(), ctmp.data(), batch_buf.data(), 8u,
                &rsnap, 1u, /*cur_now_sec=*/100u, /*dm_free_bytes=*/128ull << 20,
                /*max_slabs=*/4u, /*max_units=*/32u, /*pace_sleep=*/false);
            CHECK(drained2 == 1u);
            CHECK(mem.PackedDmBytes() == 0u);
            CHECK(!mem.flex_slabs_[dm_slab_idx].pool.Base());
            const uint16_t blk3 = mem.packed_slots_[used_slots[3]].slab_idx;
            CHECK(GuestMemory::IsSwapCompSize(mem.packed_slots_[used_slots[3]].size));
            CHECK(mem.swap_block_refcnt_[blk3] == 1u);

            // Verify byte-for-byte full & partial lazy readback from compressed cold_swap.bin on all 4 units!
            std::vector<uint8_t> rd(kUnitSize);
            for (size_t k = 0; k < 4u; ++k) {
                CHECK(GuestMemory::IsSwapCompSize(mem.packed_slots_[used_slots[k]].size));
                const uint8_t* ptr = mem.ReadFastmemNoUnpack(ram + (48u + k) * kUnitSize, kUnitSize,
                                                             rd.data(), rd.size(), nullptr, nullptr);
                CHECK(ptr != nullptr);
                for (size_t b = 0; b < kUnitSize; ++b) {
                    const uint8_t exp = static_cast<uint8_t>((0xA0u + k * 13u) ^ ((b >> 6) & 0x3Fu));
                    CHECK(ptr[b] == exp);
                }
                // Partial unaligned sub-page readback
                std::vector<uint8_t> sub(4096u);
                const uint8_t* sptr = mem.ReadFastmemNoUnpack(ram + (48u + k) * kUnitSize + 137u, 4096u,
                                                              sub.data(), sub.size(), nullptr, nullptr);
                CHECK(sptr != nullptr);
                for (size_t b = 0; b < 4096u; ++b) {
                    const uint8_t exp = static_cast<uint8_t>((0xA0u + k * 13u) ^ (((b + 137u) >> 6) & 0x3Fu));
                    CHECK(sptr[b] == exp);
                }
            }
            // Warm unit 0 (retiring slot 0) and free its ref: refcnt 3 -> 2, sibling units 1 & 2 stay intact!
            CHECK(mem.EnsureWarm(kFirst + 48u, kBase + 48u * kUnitSize));
            for (size_t b = 0; b < kUnitSize; ++b) {
                const uint8_t exp = static_cast<uint8_t>(0xA0u ^ ((b >> 6) & 0x3Fu));
                CHECK(ram[48u * kUnitSize + b] == exp);
            }
            CHECK(mem.packed_slots_[used_slots[0]].state.load(std::memory_order_acquire) == 2u);
            mem.ReapPackedSlots();
            CHECK(!mem.packed_slots_[used_slots[0]].state.load(std::memory_order_acquire));
            CHECK(!mem.packed_slots_[used_slots[0]].idle_reserve);
            CHECK(mem.swap_block_refcnt_[shared_blk] == 2u);
            CHECK((mem.swap_block_used_[shared_blk >> 6] & (1ull << (shared_blk & 63u))) != 0ull);
            // Sibling unit 2 must still warm cleanly from the shared compressed container!
            CHECK(mem.EnsureWarm(kFirst + 50u, kBase + 50u * kUnitSize));
            for (size_t b = 0; b < kUnitSize; ++b) {
                const uint8_t exp = static_cast<uint8_t>((0xA0u + 2u * 13u) ^ ((b >> 6) & 0x3Fu));
                CHECK(ram[50u * kUnitSize + b] == exp);
            }
            ZSTD_freeDCtx(dctx);
            ZSTD_freeCCtx(cctx);
            mem.ReleaseLazyUnits(kFirst + 48u, 4u);
            // Reap remaining retired slots from shared_blk & blk3 and confirm bitmap clears to 0.
            mem.ReapPackedSlots();
            for (uint32_t slot : used_slots) {
                CHECK(!mem.packed_slots_[slot].state.load(std::memory_order_acquire));
                CHECK(!mem.packed_slots_[slot].idle_reserve);
            }
            CHECK(mem.swap_block_refcnt_[shared_blk] == 0u);
            CHECK((mem.swap_block_used_[shared_blk >> 6] & (1ull << (shared_blk & 63u))) == 0ull);
            CHECK(mem.swap_block_refcnt_[blk3] == 0u);
            CHECK((mem.swap_block_used_[blk3 >> 6] & (1ull << (blk3 & 63u))) == 0ull);

            // Phase 4b: Stream-packed spanning compressed swap container test (3 x ~36-44 KiB pages
            // pack across ONLY 2 contiguous 64 KiB blocks, with page 1 spanning blk0 -> blk1!).
            {
                int64_t s_phys = -1;
                CHECK(sceKernelAllocateDirectMemory(0, 256ull << 20, GuestMemory::kFlexPackSlabBytes,
                                                    GuestMemory::kFlexPackSlabBytes, 0, &s_phys) == 0);
                void* s_va = nullptr;
                CHECK(sceKernelMapDirectMemory(&s_va, GuestMemory::kFlexPackSlabBytes,
                                               PS5_KERNEL_PROT_CPU_READ | PS5_KERNEL_PROT_CPU_WRITE,
                                               0, s_phys, GuestMemory::kFlexPackSlabBytes) == 0 && s_va != nullptr);
                size_t s_slab = GuestMemory::kMaxFlexPackSlabs;
                for (size_t i = 0; i < GuestMemory::kMaxFlexPackSlabs; ++i) {
                    if (!mem.flex_slabs_[i].pool.Base()) { s_slab = i; break; }
                }
                CHECK(s_slab < GuestMemory::kMaxFlexPackSlabs);
                mem.flex_slabs_[s_slab].pool.Init(static_cast<uint8_t*>(s_va));
                mem.flex_slabs_[s_slab].dm_phys = s_phys;
                mem.flex_slabs_[s_slab].dm_sub_count = 0u;
                ++mem.flex_slab_count_;
                mem.packed_dm_bytes_.fetch_add(GuestMemory::kFlexPackSlabBytes, std::memory_order_relaxed);
                platform::MemoryAccount::AddPoolBytes(platform::MemPool::PackedDm, GuestMemory::kFlexPackSlabBytes);

                ZSTD_CCtx* sc = ZSTD_createCCtx();
                ZSTD_DCtx* sd = ZSTD_createDCtx();
                CHECK(sc && sd);
                std::vector<uint8_t> sp_raw[3];
                uint32_t sp_slots[3]{};
                for (size_t k = 0; k < 3u; ++k) {
                    sp_raw[k].resize(kUnitSize);
                    // Half pseudo-random (incompressible) + half patterned -> ~35-40 KiB compressed!
                    uint32_t rng = 0x12345678u + static_cast<uint32_t>(k * 0x9E3779B9u);
                    for (size_t b = 0; b < kUnitSize; ++b) {
                        if (b < 36000u) {
                            rng = rng * 1664525u + 1013904223u;
                            sp_raw[k][b] = static_cast<uint8_t>(rng >> 24);
                        } else {
                            sp_raw[k][b] = static_cast<uint8_t>((b >> 4) ^ (k * 37u));
                        }
                    }
                    const size_t zsz = ZSTD_compressCCtx(sc, ctmp.data(), ctmp.size(), sp_raw[k].data(), kUnitSize, 1);
                    CHECK(!ZSTD_isError(zsz) && zsz > 32768u && zsz <= PackedSlab::kMaxPayload);
                    uint8_t* stored = mem.flex_slabs_[s_slab].pool.Store(ctmp.data(), static_cast<uint32_t>(zsz));
                    CHECK(stored != nullptr);
                    uint32_t sidx = UINT32_MAX;
                    for (uint32_t s = 0; s < GuestMemory::kMaxPackedSlots; ++s) {
                        if (mem.packed_slots_[s].state.load(std::memory_order_acquire) == 0u) { sidx = s; break; }
                    }
                    CHECK(sidx != UINT32_MAX);
                    sp_slots[k] = sidx;
                    const size_t u = kFirst + 52u + k;
                    mem.packed_slots_[sidx].data = stored;
                    mem.packed_slots_[sidx].slab_idx = static_cast<uint16_t>(s_slab);
                    mem.packed_slots_[sidx].size = static_cast<uint32_t>(zsz);
                    mem.packed_slots_[sidx].state.store(1u, std::memory_order_release);
                    mem.unit_table_[u].store((static_cast<uint64_t>(sidx) << GuestMemory::kPhysShift) |
                                                 static_cast<uint64_t>(UnitState::Packed),
                                             std::memory_order_release);
                    mem.packed_units_.fetch_add(1u, std::memory_order_relaxed);
                    mem.packed_bytes_.fetch_add(zsz, std::memory_order_relaxed);
                    mem.history_[u].no_swap_until.store(0u, std::memory_order_relaxed);
                }
                mem.last_swap_read_ns_.store(0u, std::memory_order_relaxed);
                const size_t dr = mem.DrainPackedDmToSwapStep(
                    sd, gtmp.data(), ctmp.data(), batch_buf.data(), 8u,
                    &rsnap, 1u, 100u, 128ull << 20, 4u, 32u, false);
                CHECK(dr == 3u);
                CHECK(mem.PackedDmBytes() == 0u);
                // Page 1 must span across blk0 -> blk0+1 so 3 x ~36 KiB pages fit into ONLY 2 blocks!
                const uint16_t b0 = mem.packed_slots_[sp_slots[0]].slab_idx;
                const uint16_t b1 = mem.packed_slots_[sp_slots[1]].slab_idx;
                const uint16_t b2 = mem.packed_slots_[sp_slots[2]].slab_idx;
                CHECK(b1 == b0);
                CHECK(b2 == static_cast<uint16_t>(b0 + 1u));
                CHECK(GuestMemory::SwapCompOffset(mem.packed_slots_[sp_slots[1]].size) +
                          GuestMemory::SwapCompLen(mem.packed_slots_[sp_slots[1]].size) > kUnitSize);
                CHECK(mem.swap_block_refcnt_[b0] == 2u);
                CHECK(mem.swap_block_refcnt_[b0 + 1u] == 2u);
                for (size_t k = 0; k < 3u; ++k) {
                    const uint8_t* p = mem.ReadFastmemNoUnpack(ram + (52u + k) * kUnitSize, kUnitSize,
                                                               rd.data(), rd.size(), nullptr, nullptr);
                    CHECK(p != nullptr && std::memcmp(p, sp_raw[k].data(), kUnitSize) == 0);
                    CHECK(mem.EnsureWarm(kFirst + 52u + k, kBase + (52u + k) * kUnitSize));
                    CHECK(std::memcmp(ram + (52u + k) * kUnitSize, sp_raw[k].data(), kUnitSize) == 0);
                }
                for (size_t k = 0; k < 3u; ++k) {
                    const uint32_t sidx = sp_slots[k];
                    CHECK(mem.packed_slots_[sidx].state.load(std::memory_order_acquire) == 2u);
                    mem.FreeSwapSlot(mem.packed_slots_[sidx].slab_idx, mem.packed_slots_[sidx].size);
                    mem.packed_slots_[sidx].slab_idx = GuestMemory::kFlexSlabMalloc;
                    mem.packed_slots_[sidx].size = 0u;
                    mem.packed_slots_[sidx].state.store(0u, std::memory_order_release);
                }
                CHECK(mem.swap_block_refcnt_[b0] == 0u);
                CHECK(mem.swap_block_refcnt_[b0 + 1u] == 0u);
                CHECK((mem.swap_block_used_[b0 >> 6] & (1ull << (b0 & 63u))) == 0ull);
                CHECK((mem.swap_block_used_[(b0 + 1u) >> 6] & (1ull << ((b0 + 1u) & 63u))) == 0ull);
                mem.ReleaseLazyUnits(kFirst + 52u, 3u);
                ZSTD_freeDCtx(sd);
                ZSTD_freeCCtx(sc);
            }
            // Phase 4c: Verify DrainPackedDmToSwapStep prioritizes unblockable DM slabs (blocked == 0)
            // ahead of smaller partially-blocked slabs so no_swap_until pins never starve DM reclaim.
            {
                auto make_dm_slab = [&](size_t& out_idx) -> bool {
                    int64_t p = -1;
                    if (sceKernelAllocateDirectMemory(0, 256ull << 20, GuestMemory::kFlexPackSlabBytes,
                                                      GuestMemory::kFlexPackSlabBytes, 0, &p) != 0) return false;
                    void* va = nullptr;
                    if (sceKernelMapDirectMemory(&va, GuestMemory::kFlexPackSlabBytes,
                                                 PS5_KERNEL_PROT_CPU_READ | PS5_KERNEL_PROT_CPU_WRITE,
                                                 0, p, GuestMemory::kFlexPackSlabBytes) != 0 || !va) return false;
                    out_idx = GuestMemory::kMaxFlexPackSlabs;
                    for (size_t i = 0; i < GuestMemory::kMaxFlexPackSlabs; ++i) {
                        if (!mem.flex_slabs_[i].pool.Base()) { out_idx = i; break; }
                    }
                    if (out_idx >= GuestMemory::kMaxFlexPackSlabs) return false;
                    mem.flex_slabs_[out_idx].pool.Init(static_cast<uint8_t*>(va));
                    mem.flex_slabs_[out_idx].dm_phys = p;
                    mem.flex_slabs_[out_idx].dm_sub_count = 0u;
                    ++mem.flex_slab_count_;
                    mem.packed_dm_bytes_.fetch_add(GuestMemory::kFlexPackSlabBytes, std::memory_order_relaxed);
                    platform::MemoryAccount::AddPoolBytes(platform::MemPool::PackedDm, GuestMemory::kFlexPackSlabBytes);
                    return true;
                };
                size_t slab_a = 0, slab_b = 0;
                CHECK(make_dm_slab(slab_a) && make_dm_slab(slab_b));
                ZSTD_CCtx* pc = ZSTD_createCCtx();
                ZSTD_DCtx* pd = ZSTD_createDCtx();
                CHECK(pc && pd);
                auto put_unit = [&](size_t rel_u, size_t slab_i, uint8_t pat, uint32_t noswap) -> uint32_t {
                    std::fill(raw.begin(), raw.end(), pat);
                    for (size_t b = 0; b < 4096u; ++b) raw[b] = static_cast<uint8_t>(pat ^ (b & 0xFFu));
                    const size_t zsz = ZSTD_compressCCtx(pc, ctmp.data(), ctmp.size(), raw.data(), kUnitSize, 1);
                    uint8_t* stored = mem.flex_slabs_[slab_i].pool.Store(ctmp.data(), static_cast<uint32_t>(zsz));
                    uint32_t sidx = UINT32_MAX;
                    for (uint32_t s = 0; s < GuestMemory::kMaxPackedSlots; ++s) {
                        if (mem.packed_slots_[s].state.load(std::memory_order_acquire) == 0u) { sidx = s; break; }
                    }
                    mem.packed_slots_[sidx].data = stored;
                    mem.packed_slots_[sidx].slab_idx = static_cast<uint16_t>(slab_i);
                    mem.packed_slots_[sidx].size = static_cast<uint32_t>(zsz);
                    mem.packed_slots_[sidx].state.store(1u, std::memory_order_release);
                    mem.unit_table_[kFirst + rel_u].store(
                        (static_cast<uint64_t>(sidx) << GuestMemory::kPhysShift) | static_cast<uint64_t>(UnitState::Packed),
                        std::memory_order_release);
                    mem.packed_units_.fetch_add(1u, std::memory_order_relaxed);
                    mem.packed_bytes_.fetch_add(zsz, std::memory_order_relaxed);
                    mem.history_[kFirst + rel_u].no_swap_until.store(noswap, std::memory_order_relaxed);
                    return sidx;
                };
                // Slab A has 1 blocked unit (smaller payload); Slab B has 2 unblockable units.
                const uint32_t sa0 = put_unit(56u, slab_a, 0x41u, 9999u);
                const uint32_t sb0 = put_unit(57u, slab_b, 0x42u, 0u);
                const uint32_t sb1 = put_unit(58u, slab_b, 0x43u, 0u);
                mem.last_swap_read_ns_.store(0u, std::memory_order_relaxed);
                const size_t dr_c = mem.DrainPackedDmToSwapStep(
                    pd, gtmp.data(), ctmp.data(), batch_buf.data(), 8u,
                    &rsnap, 1u, 100u, 128ull << 20, /*max_slabs=*/1u, /*max_units=*/32u, false);
                CHECK(dr_c == 2u);
                CHECK(!mem.flex_slabs_[slab_b].pool.Base()); // Slab B emptied & freed 2 MiB DM!
                CHECK(mem.flex_slabs_[slab_a].pool.Base() != nullptr);
                CHECK(mem.PackedDmBytes() == GuestMemory::kFlexPackSlabBytes);
                // Clean up Slab A & Slab B slots.
                mem.history_[kFirst + 56u].no_swap_until.store(0u, std::memory_order_relaxed);
                CHECK(mem.DrainPackedDmToSwapStep(pd, gtmp.data(), ctmp.data(), batch_buf.data(), 8u,
                                                  &rsnap, 1u, 100u, 128ull << 20, 4u, 32u, false) == 1u);
                CHECK(mem.PackedDmBytes() == 0u);
                for (uint32_t sidx : {sa0, sb0, sb1}) {
                    mem.FreeSwapSlot(mem.packed_slots_[sidx].slab_idx, mem.packed_slots_[sidx].size);
                    mem.packed_slots_[sidx].slab_idx = GuestMemory::kFlexSlabMalloc;
                    mem.packed_slots_[sidx].size = 0u;
                    mem.packed_slots_[sidx].state.store(0u, std::memory_order_release);
                }
                mem.ReleaseLazyUnits(kFirst + 56u, 3u);
                // Phase 4d: Verify allow_flex_rotate rotates old Flex slabs (>= 25s) to compressed swap
                // while leaving fresh Flex slabs (< 25s) untouched in RAM.
                auto make_flex_slab = [&](size_t& out_idx, uint32_t csec) -> bool {
                    void* va = mmap(nullptr, GuestMemory::kFlexPackSlabBytes, PROT_READ | PROT_WRITE,
                                    MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
                    if (va == MAP_FAILED || !va) return false;
                    out_idx = GuestMemory::kMaxFlexPackSlabs;
                    for (size_t i = 0; i < GuestMemory::kMaxFlexPackSlabs; ++i) {
                        if (!mem.flex_slabs_[i].pool.Base()) { out_idx = i; break; }
                    }
                    if (out_idx >= GuestMemory::kMaxFlexPackSlabs) {
                        munmap(va, GuestMemory::kFlexPackSlabBytes);
                        return false;
                    }
                    mem.flex_slabs_[out_idx].pool.Init(static_cast<uint8_t*>(va));
                    mem.flex_slabs_[out_idx].dm_phys = -1;
                    mem.flex_slabs_[out_idx].dm_sub_count = 0u;
                    mem.flex_slabs_[out_idx].created_sec = csec;
                    ++mem.flex_slab_count_;
                    mem.flex_slab_bytes_.fetch_add(GuestMemory::kFlexPackSlabBytes, std::memory_order_relaxed);
                    return true;
                };
                size_t flex_old = 0, flex_new = 0;
                CHECK(make_flex_slab(flex_old, 10u) && make_flex_slab(flex_new, 90u));
                const uint32_t fo0 = put_unit(59u, flex_old, 0x51u, 0u);
                const uint32_t fn0 = put_unit(60u, flex_new, 0x52u, 0u);
                mem.last_swap_read_ns_.store(0u, std::memory_order_relaxed);
                // allow_flex_rotate=false must not touch Flex slabs.
                CHECK(mem.DrainPackedDmToSwapStep(pd, gtmp.data(), ctmp.data(), batch_buf.data(), 8u,
                                                  &rsnap, 1u, 100u, 128ull << 20, 4u, 32u, false, false) == 0u);
                // allow_flex_rotate=true drains flex_old (10+25 <= 100) and skips flex_new (90+25 > 100).
                CHECK(mem.DrainPackedDmToSwapStep(pd, gtmp.data(), ctmp.data(), batch_buf.data(), 8u,
                                                  &rsnap, 1u, 100u, 128ull << 20, 4u, 32u, false, true) == 1u);
                CHECK(!mem.flex_slabs_[flex_old].pool.Base());
                CHECK(mem.flex_slabs_[flex_new].pool.Base() != nullptr);
                CHECK(GuestMemory::IsSwapCompSize(mem.packed_slots_[fo0].size));
                CHECK(!GuestMemory::IsAnySwapSize(mem.packed_slots_[fn0].size));
                mem.FreeSwapSlot(mem.packed_slots_[fo0].slab_idx, mem.packed_slots_[fo0].size);
                mem.packed_slots_[fo0].slab_idx = GuestMemory::kFlexSlabMalloc;
                mem.packed_slots_[fo0].size = 0u;
                mem.packed_slots_[fo0].state.store(0u, std::memory_order_release);
                mem.FlexPackFree(mem.packed_slots_[fn0].data, mem.packed_slots_[fn0].slab_idx,
                                 mem.packed_slots_[fn0].size);
                mem.packed_slots_[fn0].data = nullptr;
                mem.packed_slots_[fn0].slab_idx = GuestMemory::kFlexSlabMalloc;
                mem.packed_slots_[fn0].size = 0u;
                mem.packed_slots_[fn0].state.store(0u, std::memory_order_release);
                mem.ReleaseLazyUnits(kFirst + 59u, 2u);
                // An inactive pair of slabs can be consolidated without
                // decompression or disk I/O even when swap is prohibited.
                CHECK(make_dm_slab(slab_a) && make_dm_slab(slab_b));
                const auto writes_before = mem.residency_.writes.load();
                const auto reads_before = mem.residency_.reads.load();
                uint32_t ids[5]{};
                for (unsigned k = 0; k < 5; ++k)
                    ids[k] = put_unit(56 + k, k < 2 ? slab_a : slab_b, 0x51u + k, UINT32_MAX);
                const auto resident = mem.PackedDmBytes();
                const auto logical = mem.packed_bytes_.load();
                auto fold = [&] { return mem.CompactPackedDm(gtmp.data(), &rsnap, 1, 1); };
                mem.host_io_active_.store(1);
                CHECK(fold() == 0);
                mem.host_io_active_.store(0);
                mem.PinUnit(kFirst + 56);
                const auto busy = mem.LockUnit(kFirst + 57);
                CHECK(fold() == 0);
                mem.UnlockUnit(kFirst + 57, busy);
                CHECK(fold() == 1);
                CHECK(mem.PackedDmBytes() == resident && mem.packed_slots_[ids[0]].slab_idx == slab_a);
                CHECK(mem.packed_slots_[ids[1]].slab_idx != slab_a);
                mem.UnpinUnit(kFirst + 56);
                CHECK(fold() == 1);
                CHECK(mem.PackedDmBytes() + GuestMemory::kFlexPackSlabBytes == resident);
                CHECK(!mem.flex_slabs_[slab_a].pool.Base() && mem.packed_bytes_.load() == logical);
                for (unsigned k = 0; k < 5; ++k) {
                    CHECK(mem.EnsureWarm(kFirst + 56 + k, Address(56 + k)));
                    const auto* data = mem.FastmemBase() + Address(56 + k);
                    for (size_t n = 0; n < kUnitSize; ++n)
                        CHECK(data[n] == static_cast<uint8_t>((0x51u + k) ^ (n < 4096 ? n & 255u : 0)));
                    auto& ps = mem.packed_slots_[ids[k]];
                    CHECK(ps.state.load() == 2);
                    mem.FlexPackFree(ps.data, ps.slab_idx, ps.size);
                    ps.data = nullptr;
                    ps.slab_idx = GuestMemory::kFlexSlabMalloc;
                    ps.size = 0;
                    ps.state.store(0);
                    mem.history_[kFirst + 56 + k].no_swap_until.store(0);
                }
                CHECK(mem.residency_.writes.load() == writes_before && mem.residency_.reads.load() == reads_before);
                mem.ReleaseLazyUnits(kFirst + 56, 5);
                ZSTD_freeDCtx(pd);
                ZSTD_freeCCtx(pc);
            }
            // Phase 4e: Clean Read-Only Discard-and-Reload (zero SSD writes, zero Flex RAM,
            // 128-bit digest verification detects any 1-bit in-place modification!).
            {
                const int ro_fd = memfd_create("mariachii_clean_ro_test", 0);
                CHECK(ro_fd >= 0);
                std::vector<uint8_t> ro_file(4u * kUnitSize);
                uint64_t rng = 0xA5A5F00DCAFE1234ull;
                for (size_t i = 0; i < ro_file.size(); i += 8u) {
                    rng ^= rng >> 12;
                    rng ^= rng << 25;
                    rng ^= rng >> 27;
                    const uint64_t val = rng * 0x2545F4914F6CDD1Dull;
                    std::memcpy(ro_file.data() + i, &val, 8u);
                }
                CHECK(pwrite(ro_fd, ro_file.data(), ro_file.size(), 0) == static_cast<ssize_t>(ro_file.size()));

                const size_t ro_base_off = 56u;
                constexpr uint64_t version = 12u;
                // An fd number can be reused between mounts. The old slot must still read the old bytes.
                int other = memfd_create("mariachii_previous_source", 0);
                CHECK(other >= 0);
                const uint8_t original = 0x5a;
                CHECK(pwrite(other, &original, 1, 0) == 1);
                const int first_slot = mem.RegisterCleanRoFd(other, version - 1u);
                CHECK(first_slot >= 0);
                CHECK(dup2(ro_fd, other) == other);
                const int new_slot = mem.RegisterCleanRoFd(other, version);
                CHECK(new_slot >= 0 && first_slot != new_slot);
                uint8_t probe = 0;
                CHECK(pread(mem.clean_ro_fds_[first_slot].dup_fd, &probe, 1, 0) == 1 && probe == original);
                CHECK(pread(mem.clean_ro_fds_[new_slot].dup_fd, &probe, 1, 0) == 1 && probe == ro_file[0]);
                close(other);

                const auto part = [&](size_t k, size_t from, size_t n, uint64_t gen, size_t src_off) {
                    const uint64_t gva = kBase + (ro_base_off + k) * kUnitSize + from;
                    GuestMemory::HostIoPin pin;
                    CHECK(mem.BeginHostIoRange(gva, n, &pin));
                    auto* dst = mem.FastmemBase() + gva;
                    std::memcpy(dst, ro_file.data() + k * kUnitSize + from, n);
                    mem.NoteCleanRoRead(gva, n, ro_fd, gen, src_off,
                                        ro_file.data() + k * kUnitSize + from);
                    mem.EndHostIoRange(pin);
                    return true;
                };
                // Neither missing bytes, overlapping writes nor a different file identity can complete a page.
                const size_t u0 = kFirst + ro_base_off;
                // Guest-visible bytes are never evidence of original file contents.
                const uint64_t first_va = Address(ro_base_off);
                mem.NoteCleanRoRead(first_va, kUnitSize, ro_fd, version, 0, mem.FastmemBase() + first_va);
                mem.NoteCleanRoRead(first_va, kUnitSize, ro_fd, version, 0, mem.BackingBase() + u0 * kUnitSize);
                CHECK(!mem.IsUnitCleanRo(u0));
                for (int bad = 0; bad != 5; ++bad) {
                    CHECK(part(0, 0, 1234u, version, 0));
                    CHECK(!mem.IsUnitCleanRo(u0));
                    if (bad == 4) {
                        GuestMemory::HostIoPin pin;
                        CHECK(mem.BeginHostIoRange(Address(ro_base_off), 1, &pin));
                        mem.EndHostIoRange(pin);
                    }
                    const size_t pos = bad == 0 ? 1235u : bad == 1 ? 1233u : 1234u;
                    CHECK(part(0, pos, kUnitSize - pos, bad == 2 ? version + 1 : version,
                               bad == 3 ? kUnitSize : 0u));
                    CHECK(!mem.IsUnitCleanRo(u0));
                }
                CHECK(part(0, 0, kUnitSize, version, 0));
                for (size_t k = 1; k < 4u; ++k) {
                    size_t pos = 0;
                    for (size_t n : {1u, 13u, 17u, 2u, 4086u, 16384u}) {
                        CHECK(part(k, pos, n, version, k * kUnitSize));
                        CHECK(!mem.IsUnitCleanRo(u0 + k));
                        pos += n;
                    }
                    CHECK(part(k, pos, kUnitSize - pos, version, k * kUnitSize));
                    CHECK(mem.IsUnitCleanRo(u0 + k));
                }
                CHECK(mem.residency_.ro_split.load() == 3u && mem.residency_.ro_gaps.load() >= 5u);
                for (size_t k = 0; k < 4u; ++k) {
                    mem.history_[u0 + k].no_swap_until.store(0u, std::memory_order_relaxed);
                }
                // A one-bit overwrite after a complete split read must survive eviction.
                const uint64_t dirty_gva = kBase + (ro_base_off + 3u) * kUnitSize;
                mem.FastmemBase()[dirty_gva + 12345u] ^= 0x01u;
                std::vector<uint8_t> expected_p3(ro_file.begin() + 3 * kUnitSize, ro_file.begin() + 4 * kUnitSize);
                expected_p3[12345u] ^= 0x01u;

                // Park all 4 units with old park_sec so PackWorkerLoop processes them immediately.
                CHECK(mem.CoolRange(kFirst + ro_base_off, 4u) == 4u);
                for (size_t k = 0; k < 4u; ++k) {
                    mem.park_sec_[kFirst + ro_base_off + k].store(1u, std::memory_order_release);
                    mem.SetUnitTexCold(kFirst + ro_base_off + k, true);
                }
                // Advance elapsed clock past 8s boot window and launch PackWorkerLoop directly.
                if (mem.launch_ns_ > 60'000'000'000ull) mem.launch_ns_ -= 60'000'000'000ull;
                const uint64_t writes_before = mem.residency_.writes.load(std::memory_order_relaxed);
                const uint64_t ro_before = mem.residency_.clean_ro_discards.load(std::memory_order_relaxed);
                mem.SetPackerMode(1u);
                mem.stop_stock_.store(false, std::memory_order_release);
                CHECK(pthread_create(&mem.pack_thread_, nullptr, GuestMemory::PackWorkerEntry, &mem) == 0);
                mem.pack_thread_running_ = true;
                for (int tries = 0; tries < 100; ++tries) {
                    if (mem.GetUnitState(kFirst + ro_base_off + 0u) == UnitState::Packed &&
                        mem.GetUnitState(kFirst + ro_base_off + 1u) == UnitState::Packed &&
                        mem.GetUnitState(kFirst + ro_base_off + 2u) == UnitState::Packed) {
                        break;
                    }
                    usleep(20000);
                }
                mem.stop_stock_.store(true, std::memory_order_release);
                pthread_join(mem.pack_thread_, nullptr);
                mem.pack_thread_running_ = false;
                if (mem.prefetch_thread_running_) {
                    pthread_join(mem.prefetch_thread_, nullptr);
                    mem.prefetch_thread_running_ = false;
                }

                // Pages 0, 1, 2 MUST be Packed with kCleanRoMarker and ZERO swap writes!
                for (size_t k = 0; k < 3u; ++k) {
                    const uint64_t w = mem.unit_table_[kFirst + ro_base_off + k].load(std::memory_order_acquire);
                    CHECK(static_cast<UnitState>(w & GuestMemory::kStateMask) == UnitState::Packed);
                    const uint32_t slot = static_cast<uint32_t>(w >> GuestMemory::kPhysShift);
                    CHECK(slot < GuestMemory::kMaxPackedSlots);
                    CHECK(mem.packed_slots_[slot].size == GuestMemory::kCleanRoMarker);
                }
                CHECK(mem.residency_.clean_ro_discards.load(std::memory_order_relaxed) >= ro_before + 3u);
                // Page 3 (modified by 1 bit) must NOT have kCleanRoMarker!
                {
                    const uint64_t w3 = mem.unit_table_[kFirst + ro_base_off + 3u].load(std::memory_order_acquire);
                    if (static_cast<UnitState>(w3 & GuestMemory::kStateMask) == UnitState::Packed) {
                        const uint32_t slot3 = static_cast<uint32_t>(w3 >> GuestMemory::kPhysShift);
                        CHECK(mem.packed_slots_[slot3].size != GuestMemory::kCleanRoMarker);
                    }
                }
                // Clean-RO pages 0..2 wrote 0 blocks to cold_swap.bin! (At most page 3 could write <=1 if spilled.)
                CHECK(mem.residency_.writes.load(std::memory_order_relaxed) <= writes_before + 1u);

                // Zero-unpack ReadFastmemNoUnpack on clean-RO page 1 preserves Packed state & exact bytes!
                std::vector<uint8_t> no_unpack_buf(kUnitSize, 0u);
                const uint8_t* got_ptr = mem.ReadFastmemNoUnpack(
                    mem.FastmemBase() + kBase + (ro_base_off + 1u) * kUnitSize, kUnitSize,
                    no_unpack_buf.data(), no_unpack_buf.size(), nullptr, nullptr);
                CHECK(got_ptr == no_unpack_buf.data());
                CHECK(std::memcmp(no_unpack_buf.data(), ro_file.data() + 1u * kUnitSize, kUnitSize) == 0);
                CHECK(mem.GetUnitState(kFirst + ro_base_off + 1u) == UnitState::Packed);

                // Demand EnsureWarm on pages 0, 2, 3 restores exact bytes (including page 3's 1-bit flip!).
                for (size_t k : {size_t(0), size_t(2), size_t(3)}) {
                    const uint64_t gva = kBase + (ro_base_off + k) * kUnitSize;
                    CHECK(mem.EnsureWarm(kFirst + ro_base_off + k, gva));
                    const uint8_t* exp = (k == 3u) ? expected_p3.data() : (ro_file.data() + k * kUnitSize);
                    CHECK(std::memcmp(mem.FastmemBase() + gva, exp, kUnitSize) == 0);
                }
                mem.ReleaseLazyUnits(kFirst + ro_base_off, 4u);
                close(ro_fd);
            }
            mem.SetPackerMode(0u);
        }
        return true;
    }
};

} // namespace mariachii::memory

int main(int argc, char** argv) {
    if (!mariachii::memory::GuestResidencyTest::IdleEncoding()) return 8;
    if (argc == 2 && std::strcmp(argv[1], "--reserve-limits") == 0) {
        for (uint64_t capacity : {11072ull, 13120ull}) {
            auto mem = std::make_unique<mariachii::memory::GuestMemory>();
            if (!mariachii::memory::GuestResidencyTest::IdleReserve(*mem, capacity, 5696, true)) return 7;
        }
        return 0;
    }
    mariachii_host_set_dm_pool_bytes(256ull << 20);
    auto memory = std::make_unique<mariachii::memory::GuestMemory>();
    if (!mariachii::memory::GuestResidencyTest::StockQueue(*memory)) return 4;
    memory = std::make_unique<mariachii::memory::GuestMemory>();
    if (!mariachii::memory::GuestResidencyTest::StockMappings(*memory)) return 5;
    memory = std::make_unique<mariachii::memory::GuestMemory>();
    if (!mariachii::memory::GuestResidencyTest::Run(*memory)) return 1;
    memory.reset();
    memory = std::make_unique<mariachii::memory::GuestMemory>();
    if (!mariachii::memory::GuestResidencyTest::Saturation(*memory)) return 3;
    memory.reset();
    for (uint64_t capacity : {11072ull, 13120ull}) {
        memory = std::make_unique<mariachii::memory::GuestMemory>();
        if (!mariachii::memory::GuestResidencyTest::IdleReserve(*memory, capacity,
                                                               capacity == 11072 ? 2112 : 4400)) return 6;
        memory.reset();
    }
    ps5_memory_stats stats{};
    return ps5_memory_query(&stats) && stats.total_bytes == stats.free_bytes ? 0 : 2;
}
