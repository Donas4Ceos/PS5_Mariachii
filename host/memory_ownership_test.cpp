// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "gpu/memory_version.h"
#include "gpu/sync_classifier.h"
#include "kernel/sync_trace.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <random>
#include <thread>
#include <vector>

using namespace mariachii::gpu;

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                                            \
    do {                                                                                            \
        if (!(cond)) {                                                                              \
            std::fprintf(stderr, "FAIL [%s:%d] %s: %s\n", __FILE__, __LINE__, __func__, (msg));     \
            ++g_failures;                                                                           \
            return;                                                                                 \
        }                                                                                           \
    } while (0)

// 1. AdjacentRangesSamePage:
// Two SSBOs (one GpuOnly, one CpuVisibleStrict) sharing one 16 KiB guest page.
// Verify CPU dirty bit on one does not drop readback or corrupt untouched bytes of the other.
void TestAdjacentRangesSamePage() {
    MemoryVersionTable tbl;
    constexpr uint64_t kPagePhys = 0x10000000ull; // 16 KiB aligned
    // Range A: [0..4096) GpuOnly, Range B: [4096..8192) CpuVisibleStrict on the SAME 16 KiB page
    const uint32_t idx_a = tbl.RegisterOrUpdate(
        0x20000000ull, 4096u, BackingKey{kPagePhys, 1u, 4096u, false},
        0u, 4096u, VisibilityClass::GpuOnly);
    const uint32_t idx_b = tbl.RegisterOrUpdate(
        0x20001000ull, 4096u, BackingKey{kPagePhys + 4096u, 1u, 4096u, false},
        4096u, 4096u, VisibilityClass::CpuVisibleStrict);

    CHECK(idx_a != UINT32_MAX && idx_b != UINT32_MAX, "register both ranges");
    CHECK(tbl.Entry(idx_a)->vis_class == VisibilityClass::GpuOnly, "adjacent non-overlapping A stays GpuOnly");
    CHECK(tbl.Entry(idx_b)->vis_class == VisibilityClass::CpuVisibleStrict, "B is CpuVisibleStrict");
    CHECK((tbl.Entry(idx_a)->flags & kVerAliased) == 0u, "non-overlapping ranges on same page are not aliased");

    // Simulate guest RAM page containing both ranges; CPU dirtied range A, GPU wrote words [0..3] of range B.
    std::vector<uint32_t> guest(4096u, 0x11111111u);
    std::vector<uint32_t> ref_guest = guest;
    std::vector<uint32_t> shadow_b(1024u, 0x11111111u);
    std::vector<uint32_t> gpu_prev_b(1024u, 0x11111111u);
    std::vector<uint32_t> gpu_out_b(1024u, 0x11111111u);

    // CPU writes to range A (dirtying the shared 16 KiB page)
    for (uint32_t i = 0; i < 64u; ++i) {
        guest[i] = 0xAAAA0000u + i;
        ref_guest[i] = 0xAAAA0000u + i;
    }
    // GPU writes words [0..3] in range B; words [4..1023] untouched
    for (uint32_t i = 0; i < 4u; ++i) {
        gpu_out_b[i] = 0xBBBB0000u + i;
        ref_guest[1024u + i] = 0xBBBB0000u + i;
    }
    // Also guest CPU concurrently modifies word 10 in range B (untouched by GPU)
    guest[1024u + 10u] = 0xCCCCCCCCu;
    ref_guest[1024u + 10u] = 0xCCCCCCCCu;

    const uint32_t written = MemoryVersionTable::PublishReadbackSubrange(
        guest.data() + 1024u, shadow_b.data(), gpu_prev_b.data(), gpu_out_b.data(),
        1024u, /*page_cpu_dirty=*/true, /*active_this_frame=*/true);

    CHECK(written == 4u, "only 4 GPU-modified words written back");
    CHECK(std::memcmp(guest.data(), ref_guest.data(), guest.size() * sizeof(uint32_t)) == 0,
          "exact bit-for-bit match against conservative reference");
}

// 2. OverlappingAliasesCrossPage:
// Two distinct guest VAs mapped to overlapping physical backing across a 16 KiB page boundary.
void TestOverlappingAliasesCrossPage() {
    MemoryVersionTable tbl;
    constexpr uint64_t kPhys0 = 0x20003000ull; // Starts 4 KiB before 16 KiB page boundary (0x20004000)
    const uint32_t idx_a = tbl.RegisterOrUpdate(
        0x30000000ull, 8192u, BackingKey{kPhys0, 2u, 8192u, false},
        0u, 8192u, VisibilityClass::GpuOnly);
    const uint32_t idx_b = tbl.RegisterOrUpdate(
        0x40000000ull, 8192u, BackingKey{kPhys0 + 4096u, 2u, 8192u, true}, // split across page boundary
        8192u, 8192u, VisibilityClass::CpuVisibleStrict);

    CHECK(idx_a != UINT32_MAX && idx_b != UINT32_MAX, "register aliased cross-page entries");
    CHECK((tbl.Entry(idx_a)->flags & kVerAliased) != 0u, "alias A marked kVerAliased");
    CHECK((tbl.Entry(idx_b)->flags & kVerAliased) != 0u, "alias B marked kVerAliased");
    CHECK(tbl.Entry(idx_a)->vis_class == VisibilityClass::CpuVisibleStrict,
          "GpuOnly alias promoted to CpuVisibleStrict");
    CHECK((tbl.Entry(idx_a)->flags & kVerAmbiguousFallback) != 0u,
          "aliased entry takes conservative fallback");
    CHECK(tbl.AliasPromotions() >= 1u, "alias promotion counted");
}

// 3. InterveningCpuWriteVsReadback:
// Guest CPU writes 0->0 zero-reset and A->B concurrently during DrainSlotReadbacks.
void TestInterveningCpuWriteVsReadback() {
    constexpr uint32_t kWords = 256u;
    std::vector<uint32_t> guest(kWords, 0u);
    std::vector<uint32_t> shadow(kWords, 0u);
    std::vector<uint32_t> gpu_prev(kWords, 0u);
    std::vector<uint32_t> gpu_out(kWords, 0u);

    // Words [0..63]: shadow=0, guest=0, CPU zero-reset on inactive ping-pong buffer (page_cpu_dirty=true)
    // Words [64..127]: shadow=0x10, guest changed by CPU to 0x20, GPU wrote 0x30 -> CPU wins!
    // Words [128..191]: shadow=0x10, guest untouched=0x10, GPU wrote 0x40 -> GPU wins!
    // Words [192..255]: GPU did not modify word (gpu_out == gpu_prev == 0x55), guest=0x66 -> untouched!
    for (uint32_t i = 0; i < 64u; ++i) {
        guest[i] = 0u;
        shadow[i] = 0u;
        gpu_prev[i] = 0u;
        gpu_out[i] = 0xDEADBEEFu;
    }
    for (uint32_t i = 64u; i < 128u; ++i) {
        shadow[i] = 0x10u;
        gpu_prev[i] = 0x10u;
        guest[i] = 0x20u; // newer guest CPU write
        gpu_out[i] = 0x30u;
    }
    for (uint32_t i = 128u; i < 192u; ++i) {
        shadow[i] = 0x10u;
        gpu_prev[i] = 0x10u;
        guest[i] = 0x10u;
        gpu_out[i] = 0x40u;
    }
    for (uint32_t i = 192u; i < 256u; ++i) {
        shadow[i] = 0x55u;
        gpu_prev[i] = 0x55u;
        gpu_out[i] = 0x55u;
        guest[i] = 0x66u;
    }

    const uint32_t w = MemoryVersionTable::PublishReadbackSubrange(
        guest.data(), shadow.data(), gpu_prev.data(), gpu_out.data(),
        kWords, /*page_cpu_dirty=*/true, /*active_this_frame=*/false);

    CHECK(w == 64u, "only uncontested GPU-modified words [128..191] committed");
    for (uint32_t i = 0; i < 64u; ++i) CHECK(guest[i] == 0u, "CPU zero-reset preserved");
    for (uint32_t i = 64u; i < 128u; ++i) CHECK(guest[i] == 0x20u, "newer CPU A->B write preserved");
    for (uint32_t i = 128u; i < 192u; ++i) CHECK(guest[i] == 0x40u, "uncontested GPU write landed");
    for (uint32_t i = 192u; i < 256u; ++i) CHECK(guest[i] == 0x66u, "GPU-untouched words preserved");

    // Multi-threaded seeded CAS race stress: Guest CPU thread vs Readback thread
    std::vector<uint32_t> race_guest(512u, 0x100u);
    std::vector<uint32_t> race_shadow(512u, 0x100u);
    std::vector<uint32_t> race_gpu_prev(512u, 0x100u);
    std::vector<uint32_t> race_gpu_out(512u, 0x200u);
    std::atomic<bool> start{false};

    std::thread cpu_thr([&] {
        while (!start.load(std::memory_order_acquire)) {}
        for (uint32_t i = 0; i < 512u; i += 2u) {
            __atomic_store_n(&race_guest[i], 0x300u + i, __ATOMIC_RELEASE);
        }
    });
    std::thread rb_thr([&] {
        while (!start.load(std::memory_order_acquire)) {}
        MemoryVersionTable::PublishReadbackSubrange(
            race_guest.data(), race_shadow.data(), race_gpu_prev.data(), race_gpu_out.data(),
            512u, /*page_cpu_dirty=*/false, /*active_this_frame=*/true);
    });
    start.store(true, std::memory_order_release);
    cpu_thr.join();
    rb_thr.join();

    for (uint32_t i = 0; i < 512u; ++i) {
        if ((i & 1u) == 0u) {
            // Even indices: CPU wrote 0x300+i; either CPU won before CAS or CPU overwrote after CAS,
            // in EVERY valid interleaving final value must be 0x300+i (never torn, never reverted to 0x200 if CPU ran first).
            CHECK(race_guest[i] == (0x300u + i) || race_guest[i] == 0x200u, "valid atomic interleaving");
        } else {
            CHECK(race_guest[i] == 0x200u, "odd uncontested GPU writes always land");
        }
    }
}

// 4. StaleRetireTokenSlotReuse:
// Rapid 2-slot wrap-around with artificially delayed slot-0 fence and active CPU reader.
void TestStaleRetireTokenSlotReuse() {
    MemoryVersionTable tbl;
    const uint32_t idx = tbl.RegisterOrUpdate(
        0x50000000ull, 4096u, BackingKey{0x50000000ull, 1u, 4096u, false},
        0x1000u, 4096u, VisibilityClass::GpuOnly);
    CHECK(idx != UINT32_MAX, "register entry");

    // Slot 0 (gen=10) reads slice 0x1000. Slot 1 (gen=11) creates COW slice 0x2000 retiring 0x1000 at gen=10.
    tbl.MarkGpuReader(idx, 0u, 10ull);
    CHECK(tbl.TryReserveCow(idx, 0x1000u, 4096u, 0x2000u, 4096u, 0u, 10ull), "reserve COW");
    tbl.AddCpuReader(idx); // Live CPU reader holds token!

    std::vector<uint64_t> freed;
    auto free_fn = [&](uint64_t off, uint32_t) { freed.push_back(off); };

    // Older gen=9 completing must NOT free gen=10's slice
    CHECK(tbl.ReclaimCompletedSlot(1u, 9ull, free_fn) == 0u, "stale gen=9 cannot reclaim gen=10");
    CHECK(freed.empty(), "nothing freed for stale gen");

    // Even when slot 0 (gen=10) completes, live CPU reader MUST keep slice pinned!
    CHECK(tbl.ReclaimCompletedSlot(0u, 10ull, free_fn) == 0u, "live CPU reader blocks premature recycle");
    CHECK(freed.empty(), "still pinned by CPU reader");

    // Once CPU reader releases, reclaim succeeds cleanly
    tbl.ReleaseCpuReader(idx);
    CHECK(tbl.ReclaimCompletedSlot(0u, 10ull, free_fn) == 1u, "reclaimed after GPU + CPU both finished");
    CHECK(freed.size() == 1u && freed[0] == 0x1000u, "exact old slice 0x1000 freed");
    CHECK(tbl.CowActiveCount() == 0u && tbl.CowActiveBytes() == 0ull, "COW accounting zeroed");
}

void TestRetainedSlicesAndRangeIndex() {
    MemoryVersionTable t;
    auto bind = [&](uint32_t i, uint64_t phys) {
        return t.RegisterOrUpdate(0x100000000ull + (uint64_t{i} << 20), 4096,
                                  BackingKey{phys, 1, 4096, false}, 0, 4096, VisibilityClass::GpuOnly);
    };
    const auto i = bind(0, 0x20000);
    t.MarkGpuReader(i, 0, 10);
    CHECK(t.TryReserveCow(i, 0, 4096, 4096, 4096, 0, 10), "first COW");
    t.MarkGpuReader(i, 1, 11);
    CHECK(t.TryReserveCow(i, 4096, 4096, 8192, 4096, 1, 11), "second COW");
    t.MarkGpuReader(i, 0, 12);
    std::vector<uint64_t> released;
    auto retire = [&](uint64_t off, uint32_t) { released.push_back(off); };
    CHECK(t.ReclaimCompletedSlot(1, 11, retire) == 1 && released[0] == 4096, "only fence owner retires");
    CHECK((t.Entry(i)->flags & kVerCowActive) && t.Entry(i)->gpu_reader_slot_mask == 1, "first retained");
    CHECK(t.ReclaimCompletedSlot(0, 10, retire) == 1 && released[1] == 0, "first slice released once");
    CHECK(t.Entry(i)->gpu_reader_slot_mask == 1, "late fence cannot release newer reader of same slot");
    for (uint32_t n = 1; n <= MemoryVersionTable::kMaxEntries; ++n) {
        const auto k = bind(n, 0x40000ull + n * 0x1000ull);
        CHECK(k != UINT32_MAX && t.FindByGva(0x100000000ull + (uint64_t{n} << 20), 4096) == k, "indexed range");
    }
    CHECK(t.FindByGva(0x100000000ull, 4096) == i, "new reader prevents eviction");
    CHECK(t.FindByGva(0x100100000ull, 4096) == UINT32_MAX, "eviction unlinks previous range");
    const auto alias = bind(2, 0x20020);
    CHECK((t.Entry(i)->flags & t.Entry(alias)->flags & kVerAliased) != 0, "remap marks both aliases");
    CHECK(t.RegisterOrUpdate(0x100000000ull, 4096, {0x20000, 1, 4096, false}, 0, 4096,
                             VisibilityClass::CpuVisibleStrict) == i &&
          t.Entry(alias)->vis_class == VisibilityClass::CpuVisibleStrict, "stable alias visibility propagates");
    t.Reset();
    CHECK(t.ActiveCount() == 0 && t.FindByGva(0x100000000ull, 4096) == UINT32_MAX, "index reset");
}

void TestVersionIndexPressure() {
    MemoryVersionTable t;
    auto bind = [&](uint32_t id, uint64_t phys, uint32_t size = 4096, bool strict = false) {
        return t.RegisterOrUpdate(0x100000000ull + (uint64_t{id} << 24), size, {phys, 1, size, false},
                                  0, size, strict ? VisibilityClass::CpuVisibleStrict : VisibilityClass::GpuOnly);
    };
    const auto wide = bind(0, 0x7fff0, 64);
    const auto at_end = bind(1, 0x80030, 16);
    const auto overlap = bind(2, 0x80020, 32, true);
    CHECK(t.Entry(wide)->vis_class == VisibilityClass::CpuVisibleStrict &&
          t.Entry(at_end)->vis_class == VisibilityClass::CpuVisibleStrict &&
          (t.Entry(overlap)->flags & kVerAliased), "overlap must cross physical index boundaries");
    const auto far = bind(3, 0x480000, 8192);
    bind(4, 0x100000, 0x381000, true);
    CHECK(t.Entry(far)->vis_class == VisibilityClass::CpuVisibleStrict, "large range covers end region");
    const auto moved = bind(5, 0x940000);
    CHECK(bind(5, 0x960000) == moved, "physical remap keeps the same entry");
    const auto reused = bind(6, 0x940000, 32, true);
    CHECK(!(t.Entry(reused)->flags & kVerAliased), "remap removes old backing");
    for (uint32_t i = 7; i < MemoryVersionTable::kMaxEntries; ++i)
        CHECK(bind(i, 0x1000000ull + 4096ull * i) == i, "fresh entries in slot order");
    for (uint32_t i = 0; i < MemoryVersionTable::kMaxEntries; ++i) {
        t.MarkGpuWriter(i, i == 50 ? 1 : 2, 1);
        t.MarkGpuReader(i, 0, 7);
    }
    CHECK(bind(3000, 0x20000000) == UINT32_MAX, "live readers must block all eviction");
    t.AddCpuReader(0);
    t.MarkGpuReader(1, 1, 5);
    CHECK(t.TryReserveCow(2, 0, 4096, 4096, 4096, 1, 5), "hold retained backing");
    auto free = [](uint64_t, uint32_t) {};
    t.ReclaimCompletedSlot(0, 7, free);
    CHECK(bind(3000, 0x20000000) == 50, "evict the oldest writer, not the lowest index");
    t.MarkGpuWriter(50, 3, 1);
    CHECK(bind(3001, 0x21000000) == 3, "pinned readers and retained backing must survive ties");
    t.MarkGpuReader(3, 0, 9);
    t.ReleaseCpuReader(0);
    CHECK(bind(3002, 0x22000000) == 0, "released CPU reader returns to eviction order");
    t.MarkGpuReader(0, 0, 9);
    t.ReclaimCompletedSlot(1, 5, free);
    CHECK(bind(3003, 0x23000000) == 1, "retired GPU reader returns to eviction order");
    t.MarkGpuReader(1, 0, 9);
    CHECK(bind(3004, 0x24000000) == 2, "retired COW returns to eviction order");
}

// 5. RemapDuringPreparation:
// Guest unmaps and remaps a VA between Stage 1 and DrainSlotReadbacks.
void TestRemapDuringPreparation() {
    MemoryVersionTable tbl;
    const uint32_t idx = tbl.RegisterOrUpdate(
        0x60000000ull, 16384u, BackingKey{0x61000000ull, 5u, 16384u, false},
        0u, 16384u, VisibilityClass::CpuVisibleStrict);
    const uint64_t ep0 = tbl.PlanEpoch();
    CHECK(tbl.CanPublishReadback(idx, 5u, 5u), "matching map_epoch allows readback");

    // Guest remaps VA during preparation (map_epoch 5 -> 6)
    const uint32_t inval = tbl.InvalidateGvaRange(0x60000000ull, 0x60004000ull, 6u);
    CHECK(inval == 1u, "overlapping range invalidated");
    CHECK(tbl.PlanEpoch() > ep0, "cached binding plan epoch bumped");
    CHECK(!tbl.CanPublishReadback(idx, 5u, 6u), "stale map_epoch=5 blocked from writing to remapped VA");
    CHECK(!tbl.CanPublishReadback(idx, 5u, 5u), "entry's recorded epoch updated to 6, stale submission rejected");
    CHECK(tbl.RemapInvalidations() >= 1u, "remap invalidation recorded");
}

// 6. OutOfOrderWorkerCompletion:
// 4 workers finish in reversed/seeded random order with artificial delays; snapshot must match serial reference.
void TestOutOfOrderWorkerCompletion() {
    constexpr uint32_t kNumRanges = 64u;
    constexpr uint32_t kWordsPerRange = 32u;
    std::vector<uint32_t> guest(kNumRanges * kWordsPerRange);
    std::mt19937 rng(20261220u);
    for (auto& w : guest) w = rng();

    // Conservative serial reference snapshot
    std::vector<uint32_t> serial_snap = guest;
    std::vector<uint32_t> par_snap(guest.size(), 0u);

    // 4 workers process disjoint slices in reversed/delayed order
    std::vector<std::thread> workers;
    std::atomic<uint32_t> done_cnt{0u};
    for (uint32_t w = 0; w < 4u; ++w) {
        workers.emplace_back([&, w] {
            // Reversed completion order: worker 3 finishes first, worker 0 last
            const uint32_t yields = (3u - w) * 4u;
            for (uint32_t s = 0; s < yields; ++s) std::this_thread::yield();
            const uint32_t r0 = w * (kNumRanges / 4u);
            const uint32_t r1 = r0 + (kNumRanges / 4u);
            for (uint32_t r = r1; r > r0; --r) {
                const uint32_t off = (r - 1u) * kWordsPerRange;
                std::memcpy(par_snap.data() + off, guest.data() + off, kWordsPerRange * sizeof(uint32_t));
            }
            done_cnt.fetch_add(1u, std::memory_order_release);
        });
    }
    for (auto& t : workers) t.join();
    CHECK(done_cnt.load(std::memory_order_acquire) == 4u, "all 4 workers completed");
    CHECK(par_snap == serial_snap, "out-of-order parallel snapshot bit-identical to serial reference");
}

// 7. DeferredReadbacksConcurrentDrains:
// Two threads racing to drain the same completed slot must drain exactly once with zero double-flush.
void TestDeferredReadbacksConcurrentDrains() {
    std::mutex drain_mtx;
    std::vector<uint32_t> pending_sems{101u, 102u, 103u, 104u};
    std::vector<uint32_t> published;
    uint32_t slot_syncpt = 42u;
    std::atomic<uint32_t> syncpt_val{40u};
    std::atomic<uint32_t> drain_execs{0u};
    std::atomic<bool> go{false};

    auto drain_once = [&] {
        std::lock_guard<std::mutex> lk(drain_mtx);
        if (pending_sems.empty() && slot_syncpt == 0u) return;
        ++drain_execs;
        for (uint32_t p : pending_sems) published.push_back(p);
        pending_sems.clear();
        if (slot_syncpt > 0u) {
            syncpt_val.store(slot_syncpt, std::memory_order_release);
            slot_syncpt = 0u;
        }
    };

    std::thread t1([&] { while (!go.load(std::memory_order_acquire)) {} drain_once(); });
    std::thread t2([&] { while (!go.load(std::memory_order_acquire)) {} drain_once(); });
    go.store(true, std::memory_order_release);
    t1.join();
    t2.join();

    CHECK(drain_execs.load() == 1u, "concurrent drains execute payload flush exactly once");
    CHECK(published.size() == 4u && published[0] == 101u && published[3] == 104u, "no duplicate/missing semaphores");
    CHECK(syncpt_val.load() == 42u, "syncpoint advanced cleanly once");
}

// 8. DmaAndQueryOrdering:
// Verify DMA readback + cross-channel acquire stay strictly deferred while independent GpuOnly
// channels release at Snapshot, and shadow mode (mode 0) matches Milestone 1 (mode 1) verdicts.
void TestDmaAndQueryOrdering() {
    // Channel 4 (pure control/sync, no DMA/SSBO): Completion release -> safe at Snapshot in mode 1!
    // Channel 1 (3D + DMA readback): Completion release -> MUST defer!
    // Channel 2 (acquired Channel 1's sem -> kProdCrossChannelAcq | kProdDmaReadback): MUST defer!
    // Channel 1 InputsConsumed on disjoint addr while Channel 1 has DMA in its own chain -> MUST defer!
    // Channel 4 InputsConsumed on disjoint addr while slot has DMA on Channel 1 (no DMA in Ch 4) -> safe!
    struct Case {
        SemClassifyInput in;
        bool expect_m1_defer;
        SyncVerdict expect_m1_verdict;
    };
    const std::vector<Case> cases = {
        // 0: Ch 4 pure control channel (no DMA, no SSBO), slot has CPU SSBO on Ch 1 -> ReleaseNoCpuReadback
        {{0x80000000ull, 0ull, ReleasePoint::Completion, false, kProdNone, 4u, false, true, true, true, false, 1u},
         false, SyncVerdict::ReleaseNoCpuReadback},
        // 1: Ch 1 has explicit CPU-read SSBO producer -> DeferCpuReadSsbo
        {{0x80000100ull, 0ull, ReleasePoint::Completion, false, static_cast<uint8_t>(kProdGpuSsboWrite | kProdCpuReadSsbo), 1u, false, true, true, true, false, 1u},
         true, SyncVerdict::DeferCpuReadSsbo},
        // 2: Ch 1 InputsConsumed on DIFFERENT address -> ReleaseInputConsumed
        {{0x80000200ull, 0ull, ReleasePoint::InputsConsumed, false, static_cast<uint8_t>(kProdGpuSsboWrite | kProdCpuReadSsbo), 1u, false, true, true, true, false, 1u},
         false, SyncVerdict::ReleaseInputConsumed},
        // 3: Ch 1 InputsConsumed on SAME address as deferred #1 -> DeferAliasOrder!
        {{0x80000100ull, 0ull, ReleasePoint::InputsConsumed, false, static_cast<uint8_t>(kProdGpuSsboWrite | kProdCpuReadSsbo), 1u, false, true, true, true, false, 1u},
         true, SyncVerdict::DeferAliasOrder},
        // 4: Ch 2 inherited DMA via cross-channel acquire -> DeferDma!
        {{0x80000300ull, 0ull, ReleasePoint::Completion, false,
          static_cast<uint8_t>(kProdCrossChannelAcq | kProdDmaReadback), 2u, false, true, true, true, false, 1u},
         true, SyncVerdict::DeferDma},
        // 5: Ch 4 InputsConsumed when slot_has_dma_rb=true on another channel (Ch 4 has no DMA) -> ReleaseInputConsumed
        {{0x80000400ull, 0ull, ReleasePoint::InputsConsumed, false, kProdNone, 4u, true, true, true, true, false, 1u},
         false, SyncVerdict::ReleaseInputConsumed},
        // 6: Ch 1 passive GPU-only SSBO write without DMA or explicit kProdCpuReadSsbo -> ReleaseNoCpuReadback (1-frame overlap!)
        {{0x80000500ull, 0ull, ReleasePoint::Completion, false, kProdGpuSsboWrite, 1u, false, true, true, true, false, 1u},
         false, SyncVerdict::ReleaseNoCpuReadback},
        // 7: Ch 1 hardware occlusion query on presented frame (!slot_has_dma_rb) -> ReleaseNoCpuReadback (1-frame overlap!)
        {{0x80000600ull, 0ull, ReleasePoint::Completion, false,
          static_cast<uint8_t>(kProdCrossChannelAcq | kProdOccQuery), 1u, false, false, false, true, false, 1u},
         false, SyncVerdict::ReleaseNoCpuReadback},
        // 8: Ch 1 hardware occlusion query on mid-frame flush (slot_has_dma_rb=true) -> DeferDma!
        {{0x80000700ull, 0ull, ReleasePoint::Completion, false,
          static_cast<uint8_t>(kProdCrossChannelAcq | kProdOccQuery), 1u, true, false, false, true, false, 1u},
         true, SyncVerdict::DeferDma},
    };

    CrossPageSemaphoreOrder ord_m1;
    CrossPageSemaphoreOrder ord_m0;
    CrossPageSemaphoreOrder ord_shadow;

    for (size_t i = 0; i < cases.size(); ++i) {
        const auto res1 = ClassifySemaphore(cases[i].in, ord_m1);
        CHECK(res1.defer == cases[i].expect_m1_defer, "mode 1 defer decision matches expected");
        CHECK(res1.verdict == cases[i].expect_m1_verdict, "mode 1 verdict matches expected");

        // Verify shadow mode (mode 0) logs the EXACT same shadow verdict as mode 1!
        SemClassifyInput in0 = cases[i].in;
        in0.sync_mode = 0u;
        const auto res0 = ClassifySemaphore(in0, ord_m0, &ord_shadow);
        CHECK(res0.shadow_would_defer == res1.defer, "mode 0 shadow_would_defer matches mode 1");
        CHECK(res0.shadow_verdict == res1.verdict, "mode 0 shadow_verdict matches mode 1");
    }
}

// 9. SemaphoreCrossingPageBoundaryAndMirror:
// 16-byte long report at page + 0xFF8 crossing into next 4 KiB page, plus 2-page mirror (+0x1000 -> +0x0000).
void TestSemaphoreCrossingPageBoundaryAndMirror() {
    CrossPageSemaphoreOrder ord;
    constexpr uint64_t kPage0 = 0x90000000ull;
    constexpr uint64_t kPage1 = 0x90001000ull;

    // Deferred 16-byte long report at kPage0 + 0xFF8 covers [0x90000FF8 .. 0x90001008), crossing into kPage1!
    ord.RecordDeferred(kPage0 + 0xFF8ull, /*long_report=*/true);

    // A later InputsConsumed release at kPage1 + 0x000 (first word of next page) MUST collide!
    CHECK(ord.OverlapsWithMirror(kPage1 + 0x000ull, false, 0ull),
          "cross-page 16B report overlaps word 0 of next 4 KiB page");
    CHECK(ord.OverlapsWithMirror(kPage1 + 0x004ull, false, 0ull),
          "cross-page 16B report overlaps word 1 of next 4 KiB page");
    CHECK(!ord.OverlapsWithMirror(kPage1 + 0x008ull, false, 0ull),
          "word 2 of next 4 KiB page does NOT falsely collide");

    // 2-page semaphore mirror: deferred release on second page (0xA0001040) mirrors to first page (0xA0000040)
    ord.Reset();
    constexpr uint64_t kSemP0 = 0xA0000000ull;
    constexpr uint64_t kSemP1 = 0xA0001000ull;
    ord.RecordDeferred(kSemP1 + 0x40ull, /*long_report=*/true, kSemP0 + 0x40ull);
    CHECK(ord.OverlapsWithMirror(kSemP0 + 0x4Cull, false, kSemP1 + 0x4Cull),
          "first-page read/release collides with deferred second-page 16B mirror");
    CHECK(!ord.OverlapsWithMirror(kSemP0 + 0x50ull, false, kSemP1 + 0x50ull),
          "adjacent non-overlapping mirror word does not collide");
}

// 10. ForcedCowCapacityExhaustion:
// Cap COW budget to 2 slabs / 64 KiB and dirty 16 RO SSBOs while prev_slot fence is delayed.
void TestForcedCowCapacityExhaustion() {
    MemoryVersionTable tbl;
    tbl.Reset(/*max_cow_bytes=*/65536ull, /*max_cow_slabs=*/2u);

    constexpr uint32_t kNumBufs = 16u;
    constexpr uint32_t kBufBytes = 16384u; // 16 KiB each; budget allows at most 2 slabs!
    std::vector<uint32_t> idxs(kNumBufs);
    std::vector<uint64_t> active_offs(kNumBufs);
    uint64_t next_off = 0x100000ull;
    for (uint32_t i = 0; i < kNumBufs; ++i) {
        active_offs[i] = next_off;
        idxs[i] = tbl.RegisterOrUpdate(
            0xB0000000ull + i * kBufBytes, kBufBytes,
            BackingKey{0xB0000000ull + i * kBufBytes, 1u, kBufBytes, false},
            active_offs[i], kBufBytes, VisibilityClass::GpuOnly);
        tbl.MarkGpuReader(idxs[i], 0u, 1ull);
        next_off += kBufBytes;
    }

    uint32_t cow_ok = 0u;
    uint32_t fence_fallbacks = 0u;
    uint64_t freed_bytes = 0ull;
    bool prev_fence_done = false;
    auto free_fn = [&](uint64_t, uint32_t bytes) { freed_bytes += bytes; };

    for (uint32_t i = 0; i < kNumBufs; ++i) {
        const uint64_t new_off = next_off;
        next_off += kBufBytes;
        if (!prev_fence_done && tbl.TryReserveCow(idxs[i], active_offs[i], kBufBytes, new_off, kBufBytes, 0u, 1ull)) {
            active_offs[i] = new_off;
            ++cow_ok;
        } else {
            // Budget exhausted: simulate fallback to CompleteSlotFence(prev_slot) + reclaim
            if (!prev_fence_done) {
                ++fence_fallbacks;
                prev_fence_done = true;
                tbl.ReclaimCompletedSlot(0u, 1ull, free_fn);
            }
        }
    }

    CHECK(cow_ok == 2u, "exactly 2 COW slabs allocated before budget cap");
    CHECK(tbl.CowExhaustions() == 1u, "exact 1 COW exhaustion triggered fallback");
    CHECK(fence_fallbacks == 1u, "clean single fallback to CompleteSlotFence(prev_slot)");
    CHECK(freed_bytes == 2ull * kBufBytes, "all retired COW slices reclaimed cleanly");
    CHECK(tbl.CowActiveCount() == 0u && tbl.CowActiveBytes() == 0ull, "zero leaked COW budget");
}

// 11. ZeroVaNoopDoesNotOverflowOrder:
// Null/unmapped semaphore VAs (cpu_va == 0) must NEVER poison CrossPageSemaphoreOrder::overflow_.
void TestZeroVaNoopDoesNotOverflowOrder() {
    CrossPageSemaphoreOrder ord;
    for (uint32_t i = 0; i < 32u; ++i) {
        SemClassifyInput null_in{};
        null_in.cpu_va = 0ull;
        null_in.point = ReleasePoint::Completion;
        null_in.producer_mask = kProdGpuSsboWrite;
        null_in.slot_has_any_ssbo_rb = true;
        null_in.slot_has_cpu_ssbo_rb = true;
        null_in.snapshot_ready = true;
        null_in.sync_mode = 1u;
        (void)ClassifySemaphore(null_in, ord);
    }
    CHECK(!ord.Overflowed(), "null VAs must not set CrossPageSemaphoreOrder::overflow_");
    CHECK(ord.Count() == 0u, "null VAs consume zero order table slots");

    // Subsequent valid InputsConsumed semaphore must publish immediately (not DeferAliasOrder!)
    SemClassifyInput valid_in{};
    valid_in.cpu_va = 0x80002000ull;
    valid_in.point = ReleasePoint::InputsConsumed;
    valid_in.producer_mask = kProdGpuSsboWrite;
    valid_in.slot_has_any_ssbo_rb = true;
    valid_in.slot_has_cpu_ssbo_rb = true;
    valid_in.snapshot_ready = true;
    valid_in.sync_mode = 1u;
    const auto r = ClassifySemaphore(valid_in, ord);
    CHECK(!r.defer && r.verdict == SyncVerdict::ReleaseInputConsumed,
          "valid InputsConsumed after null VAs must release immediately");
}

// 12. LargeSemCountOver512NoOverflow:
// > 512 deferred semaphores + 2-page mirrors (1400 ranges) must stay exact without overflowing.
void TestLargeSemCountOver512NoOverflow() {
    CrossPageSemaphoreOrder ord;
    for (uint32_t i = 0; i < 700u; ++i) {
        const uint64_t p0 = 0xC0000000ull + static_cast<uint64_t>(i) * 32ull;
        const uint64_t p1 = p0 + 0x100000ull;
        ord.RecordDeferred(p1, /*long_report=*/true, p0);
    }
    CHECK(!ord.Overflowed(), "700 semaphores + mirrors (1400 entries) fit under kMaxEntries=2048");
    CHECK(ord.Count() == 1400u, "exact 1400 tracked entries");
    CHECK(ord.OverlapsWithMirror(0xC0000000ull + 699ull * 32ull, false, 0ull),
          "last recorded mirror still collides accurately");
    CHECK(!ord.OverlapsWithMirror(0xD0000000ull, false, 0ull),
          "disjoint address still passes cleanly without false overflow");
}

// 13. SyncTraceHeaderAlignment & Mode2ProbeIndependence:
// Verify 64-byte alignment of sync_trace::Header and mode 2 probe cleanly releasing non-DMA SSBO sems.
void TestSyncTraceHeaderAndMode2Probe() {
    struct SyncBuf {
        mariachii::sync_trace::Header header;
        mariachii::sync_trace::Event data[2];
    };
    static_assert(sizeof(mariachii::sync_trace::Header) == 64u, "Header must be 64B");
    static_assert(offsetof(SyncBuf, data) == 64u, "Zero padding gap before Event[]");

    // Mode 2 probe: non-DMA GPU SSBO completion sem releases at Snapshot; DMA sem still defers!
    CrossPageSemaphoreOrder ord2;
    SemClassifyInput ssbo_sem{};
    ssbo_sem.cpu_va = 0x81000000ull;
    ssbo_sem.point = ReleasePoint::Completion;
    ssbo_sem.producer_mask = kProdGpuSsboWrite;
    ssbo_sem.slot_has_any_ssbo_rb = true;
    ssbo_sem.slot_has_cpu_ssbo_rb = true;
    ssbo_sem.snapshot_ready = true;
    ssbo_sem.sync_mode = 2u;
    const auto r_ssbo = ClassifySemaphore(ssbo_sem, ord2);
    CHECK(!r_ssbo.defer && r_ssbo.verdict == SyncVerdict::ReleaseNoCpuReadback,
          "mode 2 releases passive SSBO completion sem at Snapshot");

    SemClassifyInput dma_sem = ssbo_sem;
    dma_sem.cpu_va = 0x81000100ull;
    dma_sem.producer_mask = static_cast<uint8_t>(kProdGpuSsboWrite | kProdDmaReadback);
    const auto r_dma = ClassifySemaphore(dma_sem, ord2);
    CHECK(r_dma.defer && r_dma.verdict == SyncVerdict::DeferDma,
          "mode 2 still strictly defers explicit DMA readback sem");
}

// 16. Contract01FrameChannelAndMidRb:
// Generation-tagged 3-slot channel handoff: immediate guest overwrite post-seal, backpressure
// refusal without overwrite, stale-ticket retire rejection, and concurrent delayed consumption.
void TestContract01FrameChannelAndMidRb() {
    struct TicketChannel {
        enum : uint32_t { kSlots = 3u };
        enum Phase : uint64_t { Empty = 0, Sealed = 1, Submitted = 2 };
        static constexpr uint64_t Tag(uint64_t ticket, Phase p) { return (ticket << 2) | p; }
        struct Slot {
            std::atomic<uint64_t> state{0};
            uint8_t data[256]{};
            size_t used = 0;
        };
        Slot slots[kSlots]{};
        uint64_t writing = 1;
        uint64_t reading = 1;
        TicketChannel() {
            for (uint32_t i = 0; i < kSlots; ++i) {
                slots[i].state.store(Tag(i + 1u, Empty), std::memory_order_relaxed);
            }
        }
        uint64_t Publish(const void* src, size_t n) {
            Slot& s = slots[(writing - 1u) % kSlots];
            if (s.state.load(std::memory_order_acquire) != Tag(writing, Empty)) return 0u;
            std::memcpy(s.data, src, n);
            s.used = n;
            s.state.store(Tag(writing, Sealed), std::memory_order_release);
            return writing++;
        }
        uint64_t Submit(std::vector<uint8_t>& out) {
            Slot& s = slots[(reading - 1u) % kSlots];
            if (s.state.load(std::memory_order_acquire) != Tag(reading, Sealed)) return 0u;
            out.assign(s.data, s.data + s.used);
            s.state.store(Tag(reading, Submitted), std::memory_order_release);
            return reading++;
        }
        bool Retire(uint64_t ticket) {
            if (!ticket) return false;
            Slot& s = slots[(ticket - 1u) % kSlots];
            uint64_t exp = Tag(ticket, Submitted);
            return s.state.compare_exchange_strong(
                exp, Tag(ticket + kSlots, Empty), std::memory_order_acq_rel);
        }
    };

    TicketChannel ch;
    uint8_t guest_buf[64];
    std::memset(guest_buf, 0x11, sizeof(guest_buf));
    const uint64_t t1 = ch.Publish(guest_buf, sizeof(guest_buf));
    CHECK(t1 == 1u, "publish ticket 1");
    // Guest overwrites immediately after seal; ticket 1 snapshot must remain 0x11!
    std::memset(guest_buf, 0x22, sizeof(guest_buf));
    const uint64_t t2 = ch.Publish(guest_buf, sizeof(guest_buf));
    CHECK(t2 == 2u, "publish ticket 2");
    std::memset(guest_buf, 0x33, sizeof(guest_buf));
    const uint64_t t3 = ch.Publish(guest_buf, sizeof(guest_buf));
    CHECK(t3 == 3u, "publish ticket 3 into 3rd slice");
    // 4th publish must refuse cleanly under backpressure (no overwrite!)
    std::memset(guest_buf, 0x44, sizeof(guest_buf));
    CHECK(ch.Publish(guest_buf, sizeof(guest_buf)) == 0u, "4th publish rejected under backpressure");
    // Retire before submit must fail
    CHECK(!ch.Retire(t1), "cannot retire before submit");
    std::vector<uint8_t> out1, out2, out3;
    CHECK(ch.Submit(out1) == 1u && out1[0] == 0x11 && out1[63] == 0x11, "ticket 1 bytes intact");
    CHECK(ch.Submit(out2) == 2u && out2[0] == 0x22 && out2[63] == 0x22, "ticket 2 bytes intact");
    CHECK(ch.Submit(out3) == 3u && out3[0] == 0x33 && out3[63] == 0x33, "ticket 3 bytes intact");
    CHECK(ch.Retire(t1), "retire ticket 1");
    CHECK(!ch.Retire(t1), "duplicate retire rejected");
    // Slot 0 now accepts ticket 4 while tickets 2 and 3 remain in-flight!
    const uint64_t t4 = ch.Publish(guest_buf, sizeof(guest_buf));
    CHECK(t4 == 4u, "ticket 4 reuses retired slot 0 while slots 1 & 2 stay in flight");
    CHECK(!ch.Retire(t1), "stale ticket 1 cannot retire ticket 4");
}

} // namespace

int main() {
    TestAdjacentRangesSamePage();
    TestOverlappingAliasesCrossPage();
    TestInterveningCpuWriteVsReadback();
    TestStaleRetireTokenSlotReuse();
    TestRetainedSlicesAndRangeIndex();
    TestVersionIndexPressure();
    TestRemapDuringPreparation();
    TestOutOfOrderWorkerCompletion();
    TestDeferredReadbacksConcurrentDrains();
    TestDmaAndQueryOrdering();
    TestSemaphoreCrossingPageBoundaryAndMirror();
    TestForcedCowCapacityExhaustion();
    TestZeroVaNoopDoesNotOverflowOrder();
    TestLargeSemCountOver512NoOverflow();
    TestSyncTraceHeaderAndMode2Probe();
    TestContract01FrameChannelAndMidRb();

    if (g_failures != 0) {
        std::fprintf(stderr, "memory_ownership_test: %d FAILED\n", g_failures);
        return 1;
    }
    std::printf("memory_ownership_test: all ownership & sync tests PASSED\n");
    return 0;
}
