// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <cstdint>

namespace mariachii::gpu {

enum class ReleasePoint : uint8_t { Completion = 0, InputsConsumed = 1 };

enum ProducerBits : uint8_t {
    kProdNone = 0u,
    kProdDmaReadback = 1u << 0,      // DmaBufferCopy / DmaImageToBuffer / Fermi2DBlit(linear)
    kProdOccQuery = 1u << 1,         // Occlusion query emitted on channel
    kProdGpuSsboWrite = 1u << 2,     // Compute dispatch or graphics SSBO write on channel
    kProdCpuReadSsbo = 1u << 3,      // GPU-written SSBO with CPU-visible readback requirement
    kProdCrossChannelAcq = 1u << 4,  // Channel acquired a GPU semaphore from another channel
};

enum class SyncVerdict : uint8_t {
    ReleaseInputConsumed = 0,  // SEMAPHORED.RELEASE_WFI_DIS with no overlapping deferred release
    ReleaseNoCpuReadback = 1,  // Channel chain has zero DMA/CPU-visible SSBO producers
    DeferDma = 2,              // Producer chain includes explicit DMA readback
    DeferCpuReadSsbo = 3,      // Producer chain includes CPU-visible SSBO write
    DeferAliasOrder = 4,       // Overlaps an earlier deferred release or its 2-page mirror
    DeferConservative = 5,     // Mode 0 conservative fallback, !snapshot_ready, or overflow
    DeferOccQuery = 6,         // Producer chain includes hardware occlusion query report
};

// Tracks deferred semaphore 4-byte word intervals across full 64-bit translated
// CPU addresses so 16-byte long reports crossing a 4 KiB page boundary and
// 2-page semaphore mirror regions (+0x1000 <-> +0x0000) never reorder past an
// older deferred release. Bounded fixed capacity; overflow conservatively defers.
class CrossPageSemaphoreOrder {
public:
    static constexpr uint32_t kMaxEntries = 2048u;

    void Reset() {
        count_ = 0u;
        overflow_ = false;
    }

    static uint32_t WordCount(uint64_t cpu_va, bool long_report) {
        const uint32_t bytes = long_report ? 16u : 4u;
        const uint64_t first = cpu_va >> 2u;
        const uint64_t last = (cpu_va + bytes - 1ull) >> 2u;
        return static_cast<uint32_t>(last - first + 1ull);
    }

    bool OverlapsRange(uint64_t cpu_va, bool long_report) const {
        if (cpu_va == 0ull) return false; // unmapped/null VA writes zero bytes to guest RAM
        if (overflow_) return true;
        const uint64_t lo = cpu_va >> 2u;
        const uint64_t hi = lo + WordCount(cpu_va, long_report);
        for (uint32_t i = 0u; i < count_; ++i) {
            if (lo < entries_[i].hi && entries_[i].lo < hi) return true;
        }
        return false;
    }

    bool OverlapsWithMirror(uint64_t cpu_va, bool long_report, uint64_t mirror_va) const {
        if (cpu_va == 0ull) return false;
        if (OverlapsRange(cpu_va, long_report)) return true;
        if (mirror_va != 0ull && mirror_va != cpu_va && OverlapsRange(mirror_va, long_report)) return true;
        return false;
    }

    void RecordDeferred(uint64_t cpu_va, bool long_report, uint64_t mirror_va = 0ull) {
        if (cpu_va == 0ull) return; // never let a null/unmapped no-op VA poison overflow_!
        RecordSingle(cpu_va, long_report);
        if (mirror_va != 0ull && mirror_va != cpu_va) {
            RecordSingle(mirror_va, long_report);
        }
    }

    bool Overflowed() const { return overflow_; }
    uint32_t Count() const { return count_; }

private:
    void RecordSingle(uint64_t cpu_va, bool long_report) {
        if (cpu_va == 0ull) return;
        if (count_ >= kMaxEntries) {
            overflow_ = true;
            return;
        }
        const uint64_t lo = cpu_va >> 2u;
        const uint64_t hi = lo + WordCount(cpu_va, long_report);
        entries_[count_++] = {lo, hi};
    }

    struct WordRange {
        uint64_t lo = 0ull;
        uint64_t hi = 0ull;
    };
    WordRange entries_[kMaxEntries]{};
    uint32_t count_ = 0u;
    bool overflow_ = false;
};

struct SemClassifyInput {
    uint64_t cpu_va = 0ull;
    uint64_t mirror_va = 0ull; // non-zero for 2-page semaphore mirror alias (first<->second page)
    ReleasePoint point = ReleasePoint::Completion;
    bool long_report = false;
    uint8_t producer_mask = kProdNone;
    uint8_t syncpt_id = 1u;
    bool slot_has_dma_rb = false;
    bool slot_has_any_ssbo_rb = false;
    bool slot_has_cpu_ssbo_rb = false;
    bool snapshot_ready = false;
    bool prior_pending_nonempty = false; // slot already had unmodeled deferred sems from earlier flush
    uint32_t sync_mode = 1u; // 0=C1 conservative+shadow, 1=Milestone 1 sound, 2=diag A/B probe
};

struct SemClassifyResult {
    bool defer = true;
    SyncVerdict verdict = SyncVerdict::DeferConservative;
    SyncVerdict shadow_verdict = SyncVerdict::DeferConservative;
    bool shadow_would_defer = true;
};

// Pure, deterministic classifier comparing shadow Milestone 1 rules against
// the active sync_mode (0/1/2). Mutates `order` with any actually-deferred sem.
inline SemClassifyResult ClassifySemaphore(const SemClassifyInput& in,
                                           CrossPageSemaphoreOrder& order,
                                           CrossPageSemaphoreOrder* shadow_order = nullptr) {
    auto eval_m1 = [&](CrossPageSemaphoreOrder& ord, bool allow_passive_ssbo_release) -> std::pair<bool, SyncVerdict> {
        if (!in.snapshot_ready || in.prior_pending_nonempty) {
            ord.RecordDeferred(in.cpu_va, in.long_report, in.mirror_va);
            return {true, SyncVerdict::DeferConservative};
        }
        // Explicit SEMAPHORED.RELEASE_WFI_DIS without DMA in its own channel chain only waits
        // for guest input snapshot; enforce strict same-address ordering without blocking ring
        // releases on the opposite 2-page mirror (mirror_va != cpu_va).
        if (in.point == ReleasePoint::InputsConsumed && (in.producer_mask & kProdDmaReadback) == 0u) {
            if (ord.OverlapsRange(in.cpu_va, in.long_report)) {
                ord.RecordDeferred(in.cpu_va, in.long_report, in.mirror_va);
                return {true, SyncVerdict::DeferAliasOrder};
            }
            return {false, SyncVerdict::ReleaseInputConsumed};
        }
        const bool overlaps = ord.OverlapsWithMirror(in.cpu_va, in.long_report, in.mirror_va);
        if (overlaps) {
            ord.RecordDeferred(in.cpu_va, in.long_report, in.mirror_va);
            return {true, SyncVerdict::DeferAliasOrder};
        }
        // Explicit DMA readback on this producer chain (or whole-slot DMA fallback when producer unknown)
        const bool dma_dep = (in.producer_mask & kProdDmaReadback) != 0u || in.slot_has_dma_rb;
        if (dma_dep) {
            ord.RecordDeferred(in.cpu_va, in.long_report, in.mirror_va);
            return {true, SyncVerdict::DeferDma};
        }
        // Note: On presented frames (!slot_has_dma_rb) in sync_mode >= 1, hardware occlusion
        // queries drain asynchronously on prev_slot (multi-frame pipelined NVN culling) so
        // Frame N+1 CPU overlaps Frame N GPU. Synchronous mid-frame flushes set slot_has_dma_rb=true
        // and still defer above via DeferDma; sync_mode == 0 keeps conservative DeferOccQuery below.
        const bool has_cpu_ssbo_prod = (in.producer_mask & kProdCpuReadSsbo) != 0u;
        if (!allow_passive_ssbo_release) {
            if (has_cpu_ssbo_prod) {
                ord.RecordDeferred(in.cpu_va, in.long_report, in.mirror_va);
                return {true, SyncVerdict::DeferCpuReadSsbo};
            }
        }
        // Channel producer chain has zero DMA readbacks and zero CPU-visible SSBO writes:
        // guest inputs are already snapshotted, so releasing at Snapshot is 100% sound.
        return {false, SyncVerdict::ReleaseNoCpuReadback};
    };

    SemClassifyResult res{};
    if (in.sync_mode == 0u) {
        // Compute shadow Milestone 1 verdict independently.
        if (shadow_order != nullptr) {
            const auto sh = eval_m1(*shadow_order, false);
            res.shadow_would_defer = sh.first;
            res.shadow_verdict = sh.second;
        }
        // Actual mode 0 behavior = C1 conservative baseline.
        if (in.slot_has_dma_rb || in.prior_pending_nonempty) {
            order.RecordDeferred(in.cpu_va, in.long_report, in.mirror_va);
            res.defer = true;
            res.verdict = in.slot_has_dma_rb ? SyncVerdict::DeferDma : SyncVerdict::DeferConservative;
        } else if (in.point == ReleasePoint::Completion && (in.producer_mask & kProdOccQuery) != 0u) {
            order.RecordDeferred(in.cpu_va, in.long_report, in.mirror_va);
            res.defer = true;
            res.verdict = SyncVerdict::DeferOccQuery;
        } else if (!in.slot_has_any_ssbo_rb) {
            res.defer = false;
            res.verdict = SyncVerdict::ReleaseNoCpuReadback;
        } else if (!in.snapshot_ready) {
            order.RecordDeferred(in.cpu_va, in.long_report, in.mirror_va);
            res.defer = true;
            res.verdict = SyncVerdict::DeferConservative;
        } else if (in.point == ReleasePoint::InputsConsumed && in.cpu_va != 0ull &&
                   !order.OverlapsWithMirror(in.cpu_va, in.long_report, in.mirror_va)) {
            res.defer = false;
            res.verdict = SyncVerdict::ReleaseInputConsumed;
        } else {
            const bool alias = (in.point == ReleasePoint::InputsConsumed);
            order.RecordDeferred(in.cpu_va, in.long_report, in.mirror_va);
            res.defer = true;
            res.verdict = alias ? SyncVerdict::DeferAliasOrder : SyncVerdict::DeferCpuReadSsbo;
        }
        if (shadow_order == nullptr) {
            res.shadow_would_defer = res.defer;
            res.shadow_verdict = res.verdict;
        }
        return res;
    }

    const bool diag_probe = (in.sync_mode >= 2u);
    const auto m1 = eval_m1(order, diag_probe);
    res.defer = m1.first;
    res.verdict = m1.second;
    res.shadow_would_defer = m1.first;
    res.shadow_verdict = m1.second;
    return res;
}

} // namespace mariachii::gpu
