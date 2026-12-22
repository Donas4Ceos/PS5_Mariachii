// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: MIT
#include "kernel/deadline_sched.h"
#include "kernel/guest_trace.h"
#include "kernel/vi_work.h"
#include "gpu/worker_completion.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>

namespace {

int g_failures = 0;

void Check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [line %d]: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) Check((expr), #expr, __LINE__)

void TestFlushedSubmissions() {
    mariachii::kernel::FlushedWork work;
    CHECK(!work.Produced(0, 1, true));
    work.Record(10, true);
    work.draws = 40;
    work.Record(11, true);
    work.failures = 1;
    auto batch = work.Take();
    CHECK(batch.draws == 40 && batch.failures == 1);
    CHECK(batch.Produced(10, 12, true) && batch.Produced(11, 12, true));
    CHECK(!batch.Produced(9, 12, true) && !batch.Produced(12, 12, true));
    CHECK(!batch.Produced(11, 13, true) && !batch.Produced(11, 12, false));
    CHECK(!work.Produced(11, 12, true) && !work.draws && !work.failures);
    work.Record(13, true);
    work.Record(15, true);
    CHECK(!work.Take().Produced(14, 16, true));
    work.Record(16, false);
    CHECK(!work.Take().Produced(16, 17, true));
    work.Record(0, true);
    CHECK(!work.Take().Produced(0, 1, true));
}

void TestSampledSafepoints() {
    using namespace mariachii::guest_trace;
    Sampler sampler;
    std::atomic<uint32_t> flag{0};
    auto buf = std::make_unique<Buffer>();
    Sample s{1, 12, 8, 0, 3, static_cast<uint32_t>(mariachii::cpu::HaltReason::SliceDone)};
    sampler.Begin(*buf);
    sampler.Tick();
    CHECK(flag == 0);
    for (uint32_t flags : {0u, 1u, 0x80000000u, 0x80000001u}) {
        flag.store(flags);
        sampler.Enter(3, flag);
        sampler.Tick();
        sampler.Tick();
        CHECK(flag == (flags | kRequest));
        CHECK(sampler.Leave(3, flag, s) == (flags == 0));
        CHECK(flag == flags);
    }
    CHECK(buf->count == 4 && buf->samples[0].pc == 12);
    flag.store(0);
    sampler.Enter(3, flag);
    sampler.Tick();
    s.reason = static_cast<uint32_t>(mariachii::cpu::HaltReason::Svc);
    CHECK(!sampler.Leave(3, flag, s));
    CHECK(flag == 0 && buf->count == 5);
    sampler.Enter(3, flag);
    sampler.Tick();
    sampler.End();
    CHECK(flag == 0 && !enabled.load());
    sampler.Begin(*buf);
    CHECK(!sampler.Leave(3, flag, s));
    CHECK(buf->count == 5);
    sampler.End();
}

void TestAffinityTopology() {
    using namespace mariachii::sched;

    // 1. CPU 5 is exclusively protected for presentation/display.
    CHECK(kDisplayCpu == 5u);
    CHECK(kDisplayCpuMask == (1ull << 5));
    CHECK((kAllCpusMask & kDisplayCpuMask) == kDisplayCpuMask);
    CHECK(kAllCpusMask == 0x1FFFull);

    // 2. Even-only default guest mapping: cores 0..5 -> logical CPUs {0, 2, 4, 6, 8, 10}.
    uint64_t all_even_guests = 0ull;
    for (uint32_t c = 0u; c < 6u; ++c) {
        const uint64_t mask = GuestHostAffinityMask(1ull << c, c, /*pair_mode=*/false);
        CHECK(mask == (1ull << (c * 2u)));
        CHECK((mask & kDisplayCpuMask) == 0ull);
        CHECK((mask & kSoloCpuMask) == 0ull);
        all_even_guests |= mask;
    }
    CHECK(all_even_guests == kEvenGuestCpusMask);

    // Multi-core guest affinity mask maps cleanly to union of even CPUs.
    CHECK(GuestHostAffinityMask(0x3Full, 0u, false) == kEvenGuestCpusMask);
    CHECK((GuestHostAffinityMask(0x3Full, 0u, false) & kDisplayCpuMask) == 0ull);
    CHECK(GuestHostAffinityMask(0ull, 2u, false) == (1ull << 4));

    // 3. Pair-mode override maps cores 0..5 -> (0,1), (2,3), (4,5), (6,7), (8,9), (10,11).
    for (uint32_t c = 0u; c < 6u; ++c) {
        const uint64_t pmask = GuestHostAffinityMask(1ull << c, c, /*pair_mode=*/true);
        CHECK(pmask == (3ull << (c * 2u)));
        CHECK((pmask & kSoloCpuMask) == 0ull);
    }
    CHECK(GuestHostAffinityMask(0x3Full, 0u, true) == 0x0FFFull);

    // Runtime override toggle works deterministically.
    SetGuestPairAffinityOverride(false);
    CHECK(!GuestPairAffinityEnabled());
    CHECK(GuestHostAffinityMask(1ull << 2, 2u) == (1ull << 4));
    CHECK(GuestHostAffinityMaskWithPolicy(1ull << 2, 2u, kEvenGuestCpusMask) == (1ull << 4));
    CHECK(GuestHostAffinityMaskWithPolicy(0x3Full, 0u, kEvenGuestCpusMask) == kEvenGuestCpusMask);
    CHECK(GuestHostAffinityMaskWithPolicy(2, 1, 0x55d) == (3ull << 2));
    CHECK(WorkerAffinity(3, 0x282) == (1ull << 1));
    for (uint64_t allowed = 0; allowed <= kAllCpusMask; ++allowed) {
        uint64_t taken = 0;
        for (uint32_t id = 1; id <= 3; ++id) {
            const uint64_t assigned = WorkerAffinity(id, allowed);
            CHECK(assigned && (allowed ? !(assigned & ~allowed) : assigned == kWorkerCpuMasks[id]));
            if (__builtin_popcountll(allowed) >= 3) {
                CHECK(!(assigned & (assigned - 1)) && !(assigned & taken));
                taken |= assigned;
            }
        }
    }
    CHECK(GuestHostAffinityMaskWithPolicy(1ull << 2, 2u, 0x0FFFull) == (3ull << 4));
    // Pairs except CPU 5 (0xFDF): core 2 stays on CPU 4 only, core 0 gets pair (0,1).
    CHECK(GuestHostAffinityMaskWithPolicy(1ull << 2, 2u, 0x0FDFull) == (1ull << 4));
    CHECK(GuestHostAffinityMaskWithPolicy(1ull << 0, 0u, 0x0FDFull) == 3ull);
    CHECK(GuestHostAffinityMaskWithPolicy(1ull << 2, 2u, 0ull) == (1ull << 4));
    CHECK(GuestDispatchMask(4, 2, 0x55d, 1) == 0x12);
    CHECK(GuestDispatchMask(4, 2, 0x55d, 7) == 0x90);
    CHECK(GuestDispatchMask(4, 2, 0x55d, 0) == 0x10);
    CHECK(GuestDispatchMask(4, 2, 0x55d, 5) == 0x10);
    CHECK(GuestDispatchMask(6, 2, 0x55d, 1) == 0x1c);
    CHECK(GuestDispatchMask(1, 0, 0xfdd, 1) == 0x3);
    CHECK(GuestDispatchMask(1, 0, 0xfdd, 0) == 0x1);
    CHECK(GuestDispatchMask(4, 2, 0xfdd, 1) == 0x12);
    CHECK(GuestDispatchMask(0x38, 4, 0xfdd, 1) == 0xfc0);
    for (uint32_t core = 0; core < 6; ++core) {
        CHECK(__builtin_popcountll(GuestDispatchMask(1ull << core, core, 0xfdd, 1)) >= 2);
    }
    for (uint64_t lanes = 0; lanes <= kAllCpusMask; ++lanes) {
        for (uint32_t core = 0; core < 6; ++core) {
            const uint64_t mask = GuestDispatchMask(1ull << core, core, lanes, 1);
            CHECK(mask && !(mask & (kDisplayCpuMask | kSoloCpuMask)));
        }
    }
    CHECK(SanitizeAffinityMask(0ull, kDisplayCpuMask) == kDisplayCpuMask);
    CHECK(SanitizeAffinityMask(1ull << 11, kDisplayCpuMask) == (1ull << 11));
    CHECK(SanitizeAffinityMask(1ull << 20, kDisplayCpuMask) == kDisplayCpuMask);
    SetGuestPairAffinityOverride(true);
    CHECK(GuestPairAffinityEnabled());
    CHECK(GuestHostAffinityMask(1ull << 2, 2u) == (3ull << 4));
    CHECK(GuestHostAffinityMaskWithPolicy(1ull << 2, 2u, kEvenGuestCpusMask) == (3ull << 4));
    SetGuestPairAffinityOverride(false);

    // 4. Zero overlap with CPU 5 for audio, renderer, Stage 2 workers, Stage A/BgAco, and background.
    CHECK((kAudioCpuMask & kDisplayCpuMask) == 0ull);
    CHECK((kAudioCpuMask & kSoloCpuMask) == 0ull);
    CHECK((kRendererCpuMask & kDisplayCpuMask) == 0ull);
    CHECK((kBackgroundCpuMask & kDisplayCpuMask) == 0ull);
    CHECK((kBackgroundCpuMask & kEvenGuestCpusMask) == 0ull);
    for (uint64_t wm : kWorkerCpuMasks) {
        CHECK((wm & kDisplayCpuMask) == 0ull);
        CHECK((wm & kEvenGuestCpusMask) == 0ull);
        CHECK((wm & ~kAllCpusMask) == 0ull);
    }
    for (uint64_t am : kStageACpuMasks) {
        CHECK((am & kDisplayCpuMask) == 0ull);
        CHECK((am & kEvenGuestCpusMask) == 0ull);
        CHECK((am & ~kAllCpusMask) == 0ull);
    }
    for (uint64_t bm : kBgAcoCpuMasks) {
        CHECK((bm & kDisplayCpuMask) == 0ull);
        CHECK((bm & kEvenGuestCpusMask) == 0ull);
        CHECK((bm & ~kAllCpusMask) == 0ull);
    }

    // 5. Priority ordering invariants (lower PS5 SCHED_FIFO value = higher priority).
    CHECK(kPrioVsyncTicker < kPrioFlipDriver);
    CHECK(kPrioFlipDriver < kPrioPresent);
    CHECK(kPrioPresent < kPrioFrameCritical);
    CHECK(kPrioFrameCritical < kPrioUrgentPromoted);
    CHECK(kPrioUrgentPromoted < kPrioGuestUniform);
    CHECK(kPrioAudio < kPrioGuestUniform);
    CHECK(kPrioGuestUniform < kPrioStageABg);
    CHECK(kPrioStageABg < kPrioBgAco);
    CHECK(kPrioBgAco < kPrioStock);
    CHECK(kPrioStock < kPrioPacker);
    CHECK(kPrioPacker < kPrioPrefetch);
}

void TestLptChunkBalancer() {
    using namespace mariachii::sched;

    // Skewed workload: 100 small passes (1..8 draws) + late massive pass (1,139 draws split into 18 chunks,
    // including mesh-heavy and barrier chunks) — models real multi-pass 3D frames where late geometry
    // passes otherwise create a tail straggler in naive linear order.
    std::vector<uint32_t> weights;
    std::vector<uint16_t> pass_ids;
    for (uint16_t p = 0u; p < 100u; ++p) {
        const uint32_t draws = 1u + (p % 8u);
        weights.push_back(ComputePassChunkWeight(draws, 0u, (p % 10u) == 0u, 0u));
        pass_ids.push_back(p);
    }
    // Late pass 100: 1,139 draws split into 64-draw chunks (last chunk 51 draws), some mesh-heavy.
    uint32_t rem = 1139u;
    uint32_t ci = 0u;
    while (rem > 0u) {
        const uint32_t take = (rem > 64u) ? 64u : rem;
        const uint32_t mesh = (ci % 3u == 0u) ? (take / 2u) : 0u;
        weights.push_back(ComputePassChunkWeight(take, mesh, ci == 0u, (ci % 4u == 0u) ? 2u : 0u));
        pass_ids.push_back(100u);
        rem -= take;
        ++ci;
    }
    // Final heavy post-process/UI pass 101 with 96 draws.
    weights.push_back(ComputePassChunkWeight(96u, 16u, true, 1u));
    pass_ids.push_back(101u);

    const uint32_t n = static_cast<uint32_t>(weights.size());
    std::vector<uint16_t> lpt_to_orig(n), orig_to_lpt(n);
    BuildLptChunkOrder(weights.data(), pass_ids.data(), n, lpt_to_orig.data(), orig_to_lpt.data());

    // 1. Verify exact bijection (every chunk preserved, orig_to_lpt is exact inverse of lpt_to_orig).
    std::vector<uint8_t> seen(n, 0u);
    for (uint32_t lpt = 0u; lpt < n; ++lpt) {
        const uint16_t orig = lpt_to_orig[lpt];
        CHECK(orig < n);
        CHECK(seen[orig] == 0u);
        seen[orig] = 1u;
        CHECK(orig_to_lpt[orig] == lpt);
        if (lpt > 0u) {
            const uint16_t prev = lpt_to_orig[lpt - 1u];
            CHECK(weights[prev] >= weights[orig]);
            if (weights[prev] == weights[orig]) {
                CHECK(pass_ids[prev] < pass_ids[orig] ||
                      (pass_ids[prev] == pass_ids[orig] && prev < orig));
            }
        }
    }

    // 2. Compare makespan across 4 workers: LPT vs linear FIFO.
    uint32_t lpt_loads[4]{}, fifo_loads[4]{};
    const uint32_t lpt_ms = SimulateChunkMakespan(weights.data(), lpt_to_orig.data(), n, 4u, lpt_loads);
    const uint32_t fifo_ms = SimulateChunkMakespan(weights.data(), nullptr, n, 4u, fifo_loads);
    uint64_t total_w = 0ull;
    for (uint32_t w : weights) total_w += w;
    const double ideal = static_cast<double>(total_w) / 4.0;
    const double lpt_ratio = static_cast<double>(lpt_ms) / ideal;
    CHECK(lpt_ms <= fifo_ms);
    CHECK(lpt_ratio <= 1.05); // Tight balance (<5% over ideal makespan on skewed workload)

    // 3. Also test extreme skew: 100 tiny chunks (weight 4) followed by 1 giant chunk (weight 600).
    std::vector<uint32_t> skew_w(100u, 4u);
    std::vector<uint16_t> skew_p(100u, 0u);
    for (uint16_t i = 0u; i < 100u; ++i) skew_p[i] = i;
    skew_w.push_back(600u);
    skew_p.push_back(100u);
    const uint32_t sn = static_cast<uint32_t>(skew_w.size());
    std::vector<uint16_t> s_lpt(sn), s_inv(sn);
    BuildLptChunkOrder(skew_w.data(), skew_p.data(), sn, s_lpt.data(), s_inv.data());
    const uint32_t s_lpt_ms = SimulateChunkMakespan(skew_w.data(), s_lpt.data(), sn, 4u);
    const uint32_t s_fifo_ms = SimulateChunkMakespan(skew_w.data(), nullptr, sn, 4u);
    CHECK(s_lpt[0] == 100u);
    CHECK(s_lpt_ms == 600u);        // Optimal! Other 3 workers finish all 100 small chunks in parallel.
    CHECK(s_fifo_ms == 700u);       // FIFO wastes 100 units before starting the giant chunk.
    CHECK(s_lpt_ms < s_fifo_ms);
}

void TestDeadlineBudgetHysteresisAndPromotion() {
    using namespace mariachii::sched;

    DeadlineBudget b{};
    b.Reset();

    // Unarmed deadline: no throttling, default background priorities.
    CHECK(!b.ShouldThrottleBackground(1'000'000ull, false));
    CHECK(b.EffectiveStageAPrio(false) == kPrioStageABg);
    CHECK(b.EffectiveStageAPrio(true) == kPrioUrgentPromoted);
    CHECK(b.EffectiveBgAcoPrio() == kPrioBgAco);
    CHECK(b.EffectiveResidencyPrio(kPrioPacker) == kPrioPacker);

    // Arm deadline at t = 20.0 ms.
    b.UpdateDeadline(20'000'000ull, 16'666'667ull);
    CHECK(b.RemainingHeadroomNs(10'000'000ull) == 10'000'000ll);
    CHECK(!b.ShouldThrottleBackground(10'000'000ull, false)); // 10 ms > 4 ms

    // At 4.5 ms headroom: hysteresis keeps unthrottled running, keeps throttled paused!
    CHECK(!b.ShouldThrottleBackground(15'500'000ull, false)); // 4.5 ms >= 4.0 ms pause threshold
    CHECK(b.ShouldThrottleBackground(15'500'000ull, true));   // 4.5 ms < 5.0 ms resume threshold

    // At 3.9 ms headroom (< 4.0 ms): pauses background!
    CHECK(b.ShouldThrottleBackground(16'100'000ull, false));
    CHECK(b.ShouldThrottleBackground(16'100'000ull, true));

    // Past deadline (negative headroom): still throttled.
    CHECK(b.RemainingHeadroomNs(21'000'000ull) == -1'000'000ll);
    CHECK(b.ShouldThrottleBackground(21'000'000ull, false));

    // At 5.1 ms headroom (>= 5.0 ms): resumes background cleanly.
    CHECK(!b.ShouldThrottleBackground(14'900'000ull, true));

    // Priority promotion on blocking compile: promotes Stage A & BgAco above guest (600) to 385,
    // and throttles non-critical background even with abundant headroom!
    {
        ScopedBlockingCompile guard(&b);
        CHECK(b.blocking_compile_active.load() == 1u);
        CHECK(b.ShouldThrottleBackground(10'000'000ull, false));
        CHECK(b.EffectiveStageAPrio(false) == kPrioUrgentPromoted);
        CHECK(b.EffectiveBgAcoPrio() == kPrioUrgentPromoted);
        CHECK(b.EffectiveResidencyPrio(kPrioPacker) == kPrioPacker);
    }
    CHECK(b.blocking_compile_active.load() == 0u);
    CHECK(b.EffectiveBgAcoPrio() == kPrioBgAco);

    // Priority promotion on urgent residency: promotes residency above guest (600) to 385.
    {
        ScopedUrgentResidency guard(&b);
        CHECK(b.residency_urgent.load() == 1u);
        CHECK(b.ShouldThrottleBackground(10'000'000ull, false));
        CHECK(b.EffectiveResidencyPrio(kPrioPacker) == kPrioUrgentPromoted);
        CHECK(b.EffectiveResidencyPrio(kPrioPrefetch) == kPrioUrgentPromoted);
    }
    CHECK(b.residency_urgent.load() == 0u);
    CHECK(!b.ShouldThrottleBackground(10'000'000ull, false));
}

void TestCanSpinOnCoreAndBoundedWait() {
    using namespace mariachii::sched;

    SleepSpinBudget budget;
    CHECK(!budget.TryReserve(1, 1));
    CHECK(!budget.TryReserve(1, 2 + SleepSpinBudget::kTailNs));
    CHECK(budget.TryReserve(1, 20'001));
    CHECK(!budget.TryReserve(1, 20'001));
    CHECK(!budget.TryReserve(22'001, 42'001));
    CHECK(budget.TryReserve(220'001, 240'001));
    SleepSpinBudget short_budget;
    CHECK(short_budget.TryReserve(0, 10'000, true));
    CHECK(!short_budget.TryReserve(29'999, 39'999, true));
    CHECK(short_budget.TryReserve(30'000, 100'000, true));
    CHECK(!short_budget.TryReserve(169'999, 179'999, true));
    CHECK(short_budget.TryReserve(170'000, 370'000, true));

    CoreSpinSnapshot snap{};
    snap.is_idle = true;
    snap.has_direct_waiters = false;
    snap.preempt_requested = false;

    // All 6 idle cores with empty queues can spin; out-of-range cores are rejected.
    for (int c = 0; c < 6; ++c) {
        CHECK(CanSpinOnCoreState(c, snap));
    }
    CHECK(!CanSpinOnCoreState(-1, snap));
    CHECK(!CanSpinOnCoreState(6, snap));

    // Non-idle core cannot spin.
    snap.is_idle = false;
    CHECK(!CanSpinOnCoreState(2, snap));
    snap.is_idle = true;

    // Preempt requested blocks spinning.
    snap.preempt_requested = true;
    CHECK(!CanSpinOnCoreState(2, snap));
    snap.preempt_requested = false;

    // Direct waiter blocks spinning.
    snap.has_direct_waiters = true;
    CHECK(!CanSpinOnCoreState(2, snap));
    snap.has_direct_waiters = false;

    // Cross-core multi-affinity waiter on core 0 whose mask allows core 2 & core 4 blocks spinning on 2 & 4,
    // while leaving unrelated idle cores 1, 3, 5 eligible to spin.
    snap.multi_wait_masks[0] = (1ull << 2) | (1ull << 4);
    CHECK(!CanSpinOnCoreState(2, snap));
    CHECK(!CanSpinOnCoreState(4, snap));
    CHECK(CanSpinOnCoreState(0, snap));
    CHECK(CanSpinOnCoreState(1, snap));
    CHECK(CanSpinOnCoreState(3, snap));
    CHECK(CanSpinOnCoreState(5, snap));

    // BoundedSpinWait completes cleanly when flipped by another thread (exercises both pause and yield path).
    std::atomic<bool> flag{false};
    std::thread waker([&]() {
        sched_yield();
        flag.store(true, std::memory_order_release);
    });
    BoundedSpinWait([&]() { return flag.load(std::memory_order_acquire); }, 16u);
    CHECK(flag.load(std::memory_order_acquire));
    waker.join();
}

void TestWorkerCompletion() {
    mariachii::gpu::WorkerCompletion gate;
    std::atomic<unsigned> epoch{0};
    constexpr unsigned rounds = 5000;
    unsigned produced[3]{};
    std::vector<std::thread> workers;
    for (unsigned w = 0; w < 3; ++w) {
        workers.emplace_back([&, w] {
            for (unsigned i = 1; i <= rounds; ++i) {
                while (epoch.load(std::memory_order_acquire) < i) std::this_thread::yield();
                if ((i + w) % 5 == 0) std::this_thread::yield();
                produced[w] = i;
                gate.Finish();
            }
        });
    }
    for (unsigned i = 1; i <= rounds; ++i) {
        gate.Reset();
        epoch.store(i, std::memory_order_release);
        if (i % 2) gate.Finish();
        const unsigned count = 3u + i % 2;
        gate.Wait(count);
        CHECK(gate.Count() == count);
        for (unsigned v : produced) CHECK(v == i);
    }
    for (auto& worker : workers) worker.join();
}

} // namespace

int main() {
    TestFlushedSubmissions();
    TestWorkerCompletion();
    TestSampledSafepoints();
    TestAffinityTopology();
    TestLptChunkBalancer();
    TestDeadlineBudgetHysteresisAndPromotion();
    TestCanSpinOnCoreAndBoundedWait();
    if (g_failures != 0) {
        std::fprintf(stderr, "scheduler_tests: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("scheduler_tests: ALL PASSED\n");
    return 0;
}
