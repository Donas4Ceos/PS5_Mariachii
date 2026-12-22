// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: MIT
#pragma once

#include "platform/hot_config.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <sched.h>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace mariachii::sched {

// PS5 Pro Zen 2 verified topology (13 logical CPUs 0..12):
//   SMT pairs: (0,1), (2,3), (4,5), (6,7), (8,9), (10,11)
//   Solo non-SMT logical CPU: 12 (OS holds sibling)
inline constexpr uint32_t kLogicalCpuCount = 13u;
inline constexpr uint64_t kAllCpusMask = (1ull << kLogicalCpuCount) - 1ull; // 0x1FFF

// Exclusive display / presentation core (vsync-ticker, videoout_flip_thread, PresentThreadLoop, flip_observer).
// Guest threads, Stage 2 workers, background shader compilers, audio, and memory maintenance MUST NEVER touch CPU 5.
inline constexpr uint32_t kDisplayCpu = 5u;
inline constexpr uint64_t kDisplayCpuMask = 1ull << kDisplayCpu;

// Solo non-SMT core: Stage 1 parser (prio 384) + preemptible background memory maintenance (650..730).
inline constexpr uint32_t kSoloCpu = 12u;
inline constexpr uint64_t kSoloCpuMask = 1ull << kSoloCpu;

// Even primary logical CPUs for Horizon Guest Cores 0..5: {0, 2, 4, 6, 8, 10}.
inline constexpr uint64_t kEvenGuestCpusMask =
    (1ull << 0) | (1ull << 2) | (1ull << 4) | (1ull << 6) | (1ull << 8) | (1ull << 10);

// Audio output thread: dedicated off CPU 5 and off solo CPU 12 so 5.33 ms audio grains never stall
// behind Stage 1 parsing or interfere with HDMI flip timing.
inline constexpr uint32_t kAudioCpu = 1u;
inline constexpr uint64_t kAudioCpuMask = 1ull << kAudioCpu;

// Wave 2B renderer/worker/background affinity policy masks (zero overlap with kDisplayCpuMask):
inline constexpr uint64_t kRendererCpuMask = 1ull << 11;
inline constexpr uint64_t kWorkerCpuMasks[4] = {
    1ull << 11, // Worker 0 (inline on render_thread)
    1ull << 9,  // Worker 1
    1ull << 7,  // Worker 2
    1ull << 3,  // Worker 3 (leaves CPU 1 free for guest.0 SMT headroom + audio)
};
inline constexpr uint64_t kStageACpuMasks[6] = {
    1ull << 12, 1ull << 11, 1ull << 9, 1ull << 7, 1ull << 3, 1ull << 1,
};
inline constexpr uint64_t kBgAcoCpuMasks[2] = {
    (1ull << 12) | (1ull << 11) | (1ull << 9) | (1ull << 7),
    (1ull << 3) | (1ull << 1),
};
inline constexpr uint64_t kBackgroundCpuMask = (1ull << 12) | (1ull << 1);

static_assert((kEvenGuestCpusMask & kDisplayCpuMask) == 0ull);
static_assert((kAudioCpuMask & kDisplayCpuMask) == 0ull);
static_assert((kRendererCpuMask & kDisplayCpuMask) == 0ull);
static_assert((kBackgroundCpuMask & kDisplayCpuMask) == 0ull);

// PS5 SCHED_FIFO priority bands (lower number = strictly higher real-time priority).
// Guest threads MUST stay uniform at kPrioGuestUniform (600); Horizon 0..63 preemption is enforced by CoreSched.
inline constexpr int kPrioVsyncTicker = 340;
inline constexpr int kPrioFlipDriver = 350;
inline constexpr int kPrioPresent = 355;
inline constexpr int kPrioFrameGen = 356;
inline constexpr int kPrioFrameCritical = 384;
inline constexpr int kPrioUrgentPromoted = 385; // Promoted blocking shader/residency above guest 600, below 384
inline constexpr int kPrioFlipObserver = 390;
inline constexpr int kPrioAudio = 550;
inline constexpr int kPrioDebugServer = 590;
inline constexpr int kPrioGuestUniform = 600;
inline constexpr int kPrioStageABg = 610;
inline constexpr int kPrioBgAco = 620;
inline constexpr int kPrioStock = 650;
inline constexpr int kPrioPacker = 710;
inline constexpr int kPrioPrefetch = 730;
inline constexpr int kPrioMemDiag = 730;

// Default guest affinity is even-only ({0,2,4,6,8,10}): zero cross-sibling bouncing, zero CPU 5 spill.
// Set MARIACHII_GUEST_PAIR_AFFINITY=1 to A/B test legacy sibling-pair affinity (3 << (core * 2)).
// State: 0 = uninitialized, 1 = even-only, 2 = pair-mode.
inline std::atomic<uint8_t> g_guest_pair_affinity_state{0u};

inline bool GuestPairAffinityEnabled() {
    uint8_t st = g_guest_pair_affinity_state.load(std::memory_order_acquire);
    if (st == 0u) {
        const char* env = std::getenv("MARIACHII_GUEST_PAIR_AFFINITY");
        const bool pair = (env != nullptr && env[0] != '\0' && env[0] != '0');
        const uint8_t desired = pair ? 2u : 1u;
        uint8_t expected = 0u;
        if (g_guest_pair_affinity_state.compare_exchange_strong(expected, desired, std::memory_order_acq_rel)) {
            st = desired;
        } else {
            st = expected;
        }
    }
    return st == 2u;
}

inline void SetGuestPairAffinityOverride(bool pair_mode) {
    g_guest_pair_affinity_state.store(pair_mode ? 2u : 1u, std::memory_order_release);
}

inline uint64_t GuestHostAffinityMask(uint64_t core_mask, uint32_t fallback_core, bool pair_mode) {
    const uint64_t lane_bits = pair_mode ? 3ull : 1ull;
    uint64_t hm = 0ull;
    const uint64_t m = core_mask & 0x3Full;
    for (uint32_t c = 0u; c < 6u; ++c) {
        if ((m & (1ull << c)) != 0ull) {
            hm |= (lane_bits << (c * 2u));
        }
    }
    return hm != 0ull ? hm : (lane_bits << ((fallback_core % 6u) * 2u));
}

inline uint64_t SanitizeAffinityMask(uint64_t configured_mask, uint64_t fallback_mask) {
    const uint64_t masked = configured_mask & kAllCpusMask;
    return masked != 0ull ? masked : fallback_mask;
}

// Keep any permitted preferred lanes, then distribute displaced workers
// over the remaining CPUs. Startup and live mask changes must agree.
inline uint64_t WorkerAffinity(uint32_t wid, uint64_t configured) {
    const uint32_t slot = wid & 3u;
    const uint64_t preferred = kWorkerCpuMasks[slot];
    if (slot == 0) return preferred; // inline on the renderer
    const uint64_t allowed = SanitizeAffinityMask(configured, preferred);
    if (allowed & preferred) return preferred;
    constexpr uint64_t reserved = kWorkerCpuMasks[1] | kWorkerCpuMasks[2] | kWorkerCpuMasks[3];
    uint64_t spare = allowed & ~reserved;
    uint32_t ordinal = 0;
    for (uint32_t i = 1; i < slot; ++i)
        if (!(allowed & kWorkerCpuMasks[i])) ++ordinal;
    while (spare && ordinal) {
        spare &= spare - 1u;
        --ordinal;
    }
    if (spare) return spare & (0ull - spare);
    // Fewer physical choices than workers.
    return allowed;
}

inline uint64_t GuestHostAffinityMask(uint64_t core_mask, uint32_t fallback_core) {
    return GuestHostAffinityMask(core_mask, fallback_core, GuestPairAffinityEnabled());
}

// Honors live HotConfig::aff_guest_mask (0x55d adds a FIFO peer CPU for core 1, or 0xFFF for pair mode,
// or 0xFDF for pairs minus CPU 5) while still honoring the explicit MARIACHII_GUEST_PAIR_AFFINITY=1 override.
inline uint64_t GuestHostAffinityMaskWithPolicy(uint64_t core_mask, uint32_t fallback_core,
                                                uint64_t allowed_host_mask) {
    if (GuestPairAffinityEnabled()) {
        return GuestHostAffinityMask(core_mask, fallback_core, /*pair_mode=*/true);
    }
    const uint64_t allowed = allowed_host_mask & kAllCpusMask;
    if (allowed == 0ull) {
        return GuestHostAffinityMask(core_mask, fallback_core, /*pair_mode=*/false);
    }
    uint64_t hm = 0ull;
    const uint64_t m = core_mask & 0x3Full;
    for (uint32_t c = 0u; c < 6u; ++c) {
        if ((m & (1ull << c)) != 0ull) {
            hm |= ((3ull << (c * 2u)) & allowed);
        }
    }
    if (hm != 0ull) return hm;
    const uint64_t fb = (3ull << ((fallback_core % 6u) * 2u)) & allowed;
    return fb != 0ull ? fb : allowed;
}

// Any guest core left with only a single host FIFO lane (e.g. Core 2 losing CPU 5
// to display, or Core 0 losing CPU 1 under aff_guest_mask=0xfdd) cannot run a newly
// spawned or woken peer host thread while the running FIFO thread holds that CPU.
// Allow a second spare SMT lane while the guest scheduler remains the sole arbiter
// of the virtual core.
inline uint64_t GuestDispatchMask(uint64_t core_mask, uint32_t ideal, uint64_t lanes,
                                  uint32_t assist_cpu) {
    uint64_t mask = GuestHostAffinityMaskWithPolicy(core_mask, ideal, lanes) &
                    ~(kDisplayCpuMask | kSoloCpuMask);
    if (!mask) mask = GuestHostAffinityMask(core_mask, ideal, false);
    if ((mask & (mask - 1ull)) == 0ull && assist_cpu < kSoloCpu && (assist_cpu & 1u) &&
        assist_cpu != kDisplayCpu) {
        mask |= 1ull << assist_cpu;
    }
    return mask;
}

inline void CpuRelax() {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#endif
}

// Bounded short pause before yielding so spinning never burns an SMT sibling or starves peers.
template<class Pred>
inline void BoundedSpinWait(Pred&& ready, uint32_t max_pauses = 96u) {
    uint32_t spins = 0u;
    while (!ready()) {
        if (spins < max_pauses) {
            CpuRelax();
            ++spins;
        } else {
            sched_yield();
            spins = 0u;
        }
    }
}

// Lock-free deadline-aware scheduling & priority-promotion state shared across display,
// frame recording, shader compilation, and residency workers. Zero thread_local, zero heap allocs.
struct alignas(64) DeadlineBudget {
    static constexpr uint64_t kDefaultFramePeriodNs = 16'666'667ull;
    static constexpr uint64_t kTargetProductionNs = 14'000'000ull;
    static constexpr int64_t kBgPauseHeadroomNs = 4'000'000ll;  // Pause background when < 4.0 ms to deadline
    static constexpr int64_t kBgResumeHeadroomNs = 5'000'000ll; // Resume background when >= 5.0 ms (1 ms hysteresis)

    std::atomic<uint64_t> next_deadline_ns{0ull};
    std::atomic<uint64_t> frame_period_ns{kDefaultFramePeriodNs};
    std::atomic<uint32_t> blocking_compile_active{0u};
    std::atomic<uint32_t> residency_urgent{0u};
    std::atomic<uint32_t> critical_frame_active{0u};

    void Reset() {
        next_deadline_ns.store(0ull, std::memory_order_release);
        frame_period_ns.store(kDefaultFramePeriodNs, std::memory_order_release);
        blocking_compile_active.store(0u, std::memory_order_release);
        residency_urgent.store(0u, std::memory_order_release);
        critical_frame_active.store(0u, std::memory_order_release);
    }

    void UpdateDeadline(uint64_t next_vblank_ns, uint64_t period_ns = kDefaultFramePeriodNs) {
        if (period_ns > 0ull) {
            frame_period_ns.store(period_ns, std::memory_order_relaxed);
        }
        next_deadline_ns.store(next_vblank_ns, std::memory_order_release);
    }

    int64_t RemainingHeadroomNs(uint64_t now_ns) const {
        const uint64_t dl = next_deadline_ns.load(std::memory_order_acquire);
        if (dl == 0ull) return static_cast<int64_t>(kDefaultFramePeriodNs);
        return (dl >= now_ns) ? static_cast<int64_t>(dl - now_ns)
                              : -static_cast<int64_t>(now_ns - dl);
    }

    bool ShouldThrottleBackground(uint64_t now_ns, bool was_throttled = false) const {
        if (blocking_compile_active.load(std::memory_order_acquire) != 0u ||
            residency_urgent.load(std::memory_order_acquire) != 0u) {
            return true;
        }
        const uint64_t dl = next_deadline_ns.load(std::memory_order_acquire);
        if (dl == 0ull) return false;
        const int64_t rem = RemainingHeadroomNs(now_ns);
        const int64_t bias_ns = static_cast<int64_t>(HOT_PARAM(pacing_headroom_us)) * 1000ll;
        const int64_t pause_ns = std::clamp<int64_t>(kBgPauseHeadroomNs + bias_ns, 500'000ll, 10'000'000ll);
        const int64_t resume_ns = std::clamp<int64_t>(kBgResumeHeadroomNs + bias_ns, 500'000ll, 10'000'000ll);
        const int64_t threshold = was_throttled ? resume_ns : pause_ns;
        return rem < threshold;
    }

    int EffectiveStageAPrio(bool is_sync_critical) const {
        if (is_sync_critical || blocking_compile_active.load(std::memory_order_acquire) != 0u) {
            return kPrioUrgentPromoted;
        }
        return kPrioStageABg;
    }

    int EffectiveBgAcoPrio() const {
        return (blocking_compile_active.load(std::memory_order_acquire) != 0u)
                   ? kPrioUrgentPromoted
                   : kPrioBgAco;
    }

    int EffectiveResidencyPrio(int base_prio) const {
        return (residency_urgent.load(std::memory_order_acquire) != 0u)
                   ? kPrioUrgentPromoted
                   : base_prio;
    }
};

inline DeadlineBudget g_deadline_budget{};

struct ScopedBlockingCompile {
    DeadlineBudget* budget;
    explicit ScopedBlockingCompile(DeadlineBudget* b = &g_deadline_budget) : budget(b) {
        if (budget) budget->blocking_compile_active.fetch_add(1u, std::memory_order_acq_rel);
    }
    ~ScopedBlockingCompile() {
        if (budget) budget->blocking_compile_active.fetch_sub(1u, std::memory_order_acq_rel);
    }
    ScopedBlockingCompile(const ScopedBlockingCompile&) = delete;
    ScopedBlockingCompile& operator=(const ScopedBlockingCompile&) = delete;
};

struct ScopedUrgentResidency {
    DeadlineBudget* budget;
    explicit ScopedUrgentResidency(DeadlineBudget* b = &g_deadline_budget) : budget(b) {
        if (budget) budget->residency_urgent.fetch_add(1u, std::memory_order_acq_rel);
    }
    ~ScopedUrgentResidency() {
        if (budget) budget->residency_urgent.fetch_sub(1u, std::memory_order_acq_rel);
    }
    ScopedUrgentResidency(const ScopedUrgentResidency&) = delete;
    ScopedUrgentResidency& operator=(const ScopedUrgentResidency&) = delete;
};

struct ScopedCriticalFrame {
    DeadlineBudget* budget;
    explicit ScopedCriticalFrame(DeadlineBudget* b = &g_deadline_budget) : budget(b) {
        if (budget) budget->critical_frame_active.fetch_add(1u, std::memory_order_acq_rel);
    }
    ~ScopedCriticalFrame() {
        if (budget) budget->critical_frame_active.fetch_sub(1u, std::memory_order_acq_rel);
    }
    ScopedCriticalFrame(const ScopedCriticalFrame&) = delete;
    ScopedCriticalFrame& operator=(const ScopedCriticalFrame&) = delete;
};

// Stage-2 LPT (Longest-Processing-Time-first) pass-chunk weight & permutation builder.
// Assigns heaviest chunks first to eliminate late-frame worker stragglers while primary CB
// execution uses orig_to_lpt[oi] to preserve 100% exact pass & draw submission order.
inline uint32_t ComputePassChunkWeight(uint32_t draw_count, uint32_t mesh_draws,
                                       bool has_clear_or_barrier, uint32_t occ_spans) {
    return draw_count * 4u + mesh_draws * 12u + occ_spans * 4u + (has_clear_or_barrier ? 8u : 0u);
}

inline void BuildLptChunkOrder(const uint32_t* weights, const uint16_t* pass_indices, uint32_t count,
                               uint16_t* out_lpt_to_orig, uint16_t* out_orig_to_lpt) {
    for (uint32_t i = 0u; i < count; ++i) {
        out_lpt_to_orig[i] = static_cast<uint16_t>(i);
    }
    std::sort(out_lpt_to_orig, out_lpt_to_orig + count, [&](uint16_t a, uint16_t b) {
        if (weights[a] != weights[b]) return weights[a] > weights[b];
        if (pass_indices != nullptr && pass_indices[a] != pass_indices[b]) {
            return pass_indices[a] < pass_indices[b];
        }
        return a < b;
    });
    for (uint32_t lpt = 0u; lpt < count; ++lpt) {
        out_orig_to_lpt[out_lpt_to_orig[lpt]] = static_cast<uint16_t>(lpt);
    }
}

// Helper for deterministic offline & CTest verification of LPT load balance across M workers.
inline uint32_t SimulateChunkMakespan(const uint32_t* weights, const uint16_t* order, uint32_t count,
                                      uint32_t workers, uint32_t* out_worker_loads = nullptr) {
    if (count == 0u || workers == 0u) return 0u;
    uint32_t loads[16]{};
    const uint32_t nw = (workers < 16u) ? workers : 16u;
    for (uint32_t i = 0u; i < count; ++i) {
        uint32_t best_w = 0u;
        for (uint32_t w = 1u; w < nw; ++w) {
            if (loads[w] < loads[best_w]) best_w = w;
        }
        const uint32_t idx = (order != nullptr) ? order[i] : i;
        loads[best_w] += weights[idx];
    }
    uint32_t makespan = 0u;
    for (uint32_t w = 0u; w < nw; ++w) {
        if (out_worker_loads != nullptr) out_worker_loads[w] = loads[w];
        if (loads[w] > makespan) makespan = loads[w];
    }
    return makespan;
}

// Pure runnable-queue / spin-eligibility predicate shared by Microkernel::CanSpinOnCore and
// standalone host tests. Returns false whenever the target core is busy, has a preemption
// request, has a direct waiter, OR has a multi-core waiter on any core 0..5 whose allowed
// core_mask includes `core_id`.
struct CoreSpinSnapshot {
    bool is_idle = true;
    bool has_direct_waiters = false;
    bool preempt_requested = false;
    uint64_t multi_wait_masks[6]{};
};

// A host FIFO peer returning from a condition variable isn't visible in the
// guest run queue until it gets CPU time. Bound short, positive delay loops
// even when the guest core appears idle between every pair of sleeps.
struct alignas(64) SleepSpinBudget {
    static constexpr uint64_t kTailNs = 200'000ull;
    static constexpr uint64_t kQuietNs = 200'000ull;

    bool TryReserve(uint64_t now, uint64_t deadline, bool proportional = false) {
        if (deadline <= now || deadline - now > kTailNs) return false;
        uint64_t next = eligible.load(std::memory_order_relaxed);
        // Never spend more time spinning than yielding to the other FIFO
        // threads. Very short sleeps still leave a minimum quiet period.
        const uint64_t quiet = proportional ? std::max<uint64_t>(20'000u, deadline - now) : kQuietNs;
        return now >= next && eligible.compare_exchange_strong(
            next, deadline + quiet, std::memory_order_relaxed);
    }

private:
    std::atomic<uint64_t> eligible{0};
};

inline bool HasRunnableWaitersForCore(uint32_t core_id, bool has_direct_waiters,
                                      const uint64_t multi_wait_masks[6]) {
    if (has_direct_waiters) return true;
    const uint64_t bit = 1ull << (core_id % 6u);
    for (uint32_t other = 0u; other < 6u; ++other) {
        if ((multi_wait_masks[other] & bit) != 0ull) return true;
    }
    return false;
}

inline bool CanSpinOnCoreState(int core_id, const CoreSpinSnapshot& snap) {
    if (core_id < 0 || core_id >= 6) return false;
    if (!snap.is_idle || snap.preempt_requested) return false;
    return !HasRunnableWaitersForCore(static_cast<uint32_t>(core_id),
                                      snap.has_direct_waiters, snap.multi_wait_masks);
}

} // namespace mariachii::sched
