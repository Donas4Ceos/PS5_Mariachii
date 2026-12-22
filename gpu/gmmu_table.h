// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace mariachii::gpu {

// Lock-free 2 MiB bucketed Switch 2 GMMU GPU-VA -> CPU-VA translation table with per-thread L1 TLBs.
// Shared between PS5 IpcHle, native Linux unit tests, and Linux Vulkan single-frame replay.
class GmmuTable {
public:
    struct MapEntry {
        uint64_t gpu_va;
        uint64_t cpu_va;
        uint64_t size;
        uint32_t handle;
        uint64_t mem_offset;
    };

    static constexpr size_t kMaxMaps = 32768;
    static constexpr size_t kBuckets = 4096;
    static constexpr size_t kMaxNodes = 262144;
    static constexpr size_t kMaxBigMaps = 512;
    static constexpr size_t kTlbEntries = 4096;
    static constexpr size_t kMaxWorkers = 4;

    GmmuTable() { Reset(); }

    void Reset() {
        for (size_t i = 0; i < kBuckets; ++i) buckets_[i].store(-1, std::memory_order_relaxed);
        nodes_.resize(kMaxNodes);
        node_used_ = 0;
        big_count_.store(0, std::memory_order_relaxed);
        overflow_.store(false, std::memory_order_relaxed);
        map_count_.store(0, std::memory_order_relaxed);
        for (size_t i = 0; i < kMaxMaps; ++i) map_overlapped_[i].store(0, std::memory_order_relaxed);
        tlb_epoch_.store(1, std::memory_order_relaxed);
        tlb_seen_epoch_ = 0;
        for (size_t w = 0; w < kMaxWorkers; ++w) worker_tlb_epoch_[w] = 0;
        std::memset(tlb_, 0, sizeof(tlb_));
        std::memset(worker_tlb_, 0, sizeof(worker_tlb_));
    }

    void AddMap(const MapEntry& m, bool bump_tlb = true) {
        const size_t mc = map_count_.load(std::memory_order_relaxed);
        if (mc >= kMaxMaps || m.size == 0) return;
        const uint64_t m_end = m.gpu_va + m.size;
        const uint64_t b0 = m.gpu_va >> 21;
        const uint64_t b1 = (m_end - 1ull) >> 21;
        const uint64_t nb = (b1 >= b0) ? (b1 - b0 + 1ull) : 1ull;

        // Mark any older maps overlapped by this new mapping so TLB caching clips around remaps.
        bool overlapped_any = false;
        if (nb <= 128ull && !overflow_.load(std::memory_order_relaxed) && !nodes_.empty()) {
            const Node* nds = nodes_.data();
            for (uint64_t b = b0; b <= b1; ++b) {
                const uint32_t bi = static_cast<uint32_t>(b & (kBuckets - 1u));
                int32_t ni = buckets_[bi].load(std::memory_order_relaxed);
                while (ni >= 0) {
                    const uint32_t oidx = nds[ni].map_idx;
                    const auto& om = maps_[oidx];
                    if (om.gpu_va < m_end && om.gpu_va + om.size > m.gpu_va) {
                        map_overlapped_[oidx].store(1, std::memory_order_release);
                        overlapped_any = true;
                    }
                    ni = nds[ni].next;
                }
            }
            const size_t bc = big_count_.load(std::memory_order_relaxed);
            for (size_t i = 0; i < bc; ++i) {
                const uint32_t oidx = big_maps_[i];
                const auto& om = maps_[oidx];
                if (om.gpu_va < m_end && om.gpu_va + om.size > m.gpu_va) {
                    map_overlapped_[oidx].store(1, std::memory_order_release);
                    overlapped_any = true;
                }
            }
        } else {
            for (size_t i = 0; i < mc; ++i) {
                const auto& om = maps_[i];
                if (om.gpu_va < m_end && om.gpu_va + om.size > m.gpu_va) {
                    map_overlapped_[i].store(1, std::memory_order_release);
                    overlapped_any = true;
                }
            }
        }

        maps_[mc] = m;
        map_overlapped_[mc].store(0, std::memory_order_release);
        map_count_.store(mc + 1u, std::memory_order_release);
        if (nb <= 128ull && node_used_ + nb <= kMaxNodes && !nodes_.empty()) {
            for (uint64_t b = b0; b <= b1; ++b) {
                const uint32_t bi = static_cast<uint32_t>(b & (kBuckets - 1u));
                const uint32_t ni = node_used_++;
                const int32_t prev = buckets_[bi].load(std::memory_order_relaxed);
                nodes_[ni] = {static_cast<uint32_t>(mc), prev};
                buckets_[bi].store(static_cast<int32_t>(ni), std::memory_order_release);
            }
        } else {
            const size_t bc = big_count_.load(std::memory_order_relaxed);
            if (bc < kMaxBigMaps) {
                big_maps_[bc] = static_cast<uint32_t>(mc);
                big_count_.store(bc + 1u, std::memory_order_release);
            } else {
                overflow_.store(true, std::memory_order_release);
            }
        }
        if (bump_tlb || overlapped_any) BumpTlbEpoch();
    }

    void BumpTlbEpoch() {
        tlb_epoch_.fetch_add(1, std::memory_order_release);
    }

    const MapEntry* FindLockFree(uint64_t gpu_va) const {
        if (overflow_.load(std::memory_order_acquire) || nodes_.empty()) {
            return FindLinear(gpu_va);
        }
        int32_t best = -1;
        const uint32_t bi = static_cast<uint32_t>((gpu_va >> 21) & (kBuckets - 1u));
        int32_t ni = buckets_[bi].load(std::memory_order_acquire);
        const Node* nds = nodes_.data();
        while (ni >= 0) {
            const auto& nd = nds[ni];
            const auto& m = maps_[nd.map_idx];
            if (gpu_va >= m.gpu_va && gpu_va < m.gpu_va + m.size) {
                best = static_cast<int32_t>(nd.map_idx);
                break;
            }
            ni = nd.next;
        }
        const size_t bc = big_count_.load(std::memory_order_acquire);
        for (size_t i = bc; i > 0; --i) {
            const uint32_t idx = big_maps_[i - 1u];
            if (static_cast<int32_t>(idx) <= best) break;
            const auto& m = maps_[idx];
            if (gpu_va >= m.gpu_va && gpu_va < m.gpu_va + m.size) {
                best = static_cast<int32_t>(idx);
                break;
            }
        }
        return (best >= 0) ? &maps_[best] : nullptr;
    }

    const MapEntry* FindLinear(uint64_t gpu_va) const {
        for (size_t i = map_count_.load(std::memory_order_acquire); i > 0; --i) {
            const auto& m = maps_[i - 1u];
            if (gpu_va >= m.gpu_va && gpu_va < m.gpu_va + m.size) return &m;
        }
        return nullptr;
    }

    MapEntry MakeTlbEntry(const MapEntry* m, uint64_t gpu_va) const {
        const uint32_t idx = static_cast<uint32_t>(m - maps_);
        if (map_overlapped_[idx].load(std::memory_order_acquire) == 0u) {
            return *m;
        }
        // Clipped safe slice within the current 2 MiB bucket, excluding any newer overriding maps.
        const uint64_t b_lo = gpu_va & ~0x1FFFFFull;
        const uint64_t b_hi = b_lo + 0x200000ull;
        uint64_t lo = (m->gpu_va > b_lo) ? m->gpu_va : b_lo;
        uint64_t hi = (m->gpu_va + m->size < b_hi) ? (m->gpu_va + m->size) : b_hi;
        auto clip_newer = [&](const MapEntry& nm) {
            const uint64_t n_end = nm.gpu_va + nm.size;
            if (n_end <= gpu_va && n_end > lo) lo = n_end;
            else if (nm.gpu_va > gpu_va && nm.gpu_va < hi) hi = nm.gpu_va;
        };
        if (overflow_.load(std::memory_order_acquire) || nodes_.empty()) {
            const size_t mc = map_count_.load(std::memory_order_acquire);
            for (size_t i = idx + 1u; i < mc; ++i) clip_newer(maps_[i]);
        } else {
            const uint32_t bi = static_cast<uint32_t>((gpu_va >> 21) & (kBuckets - 1u));
            int32_t ni = buckets_[bi].load(std::memory_order_acquire);
            const Node* nds = nodes_.data();
            while (ni >= 0) {
                const auto& nd = nds[ni];
                if (nd.map_idx <= idx) break;
                clip_newer(maps_[nd.map_idx]);
                ni = nd.next;
            }
            const size_t bc = big_count_.load(std::memory_order_acquire);
            for (size_t i = bc; i > 0; --i) {
                const uint32_t bidx = big_maps_[i - 1u];
                if (bidx <= idx) break;
                clip_newer(maps_[bidx]);
            }
        }
        return {lo, m->cpu_va + (lo - m->gpu_va), hi - lo, m->handle, m->mem_offset};
    }

    uint64_t TranslateMapped(uint64_t gpu_va) const {
        const uint64_t ep = tlb_epoch_.load(std::memory_order_acquire);
        if (ep != tlb_seen_epoch_) {
            std::memset(tlb_, 0, sizeof(tlb_));
            tlb_seen_epoch_ = ep;
        }
        const size_t slot = static_cast<size_t>(((gpu_va >> 16) ^ (gpu_va >> 28)) & (kTlbEntries - 1u));
        const auto& t = tlb_[slot];
        if (t.size != 0 && gpu_va >= t.gpu_va && gpu_va < t.gpu_va + t.size) {
            return t.cpu_va + (gpu_va - t.gpu_va);
        }
        if (const MapEntry* m = FindLockFree(gpu_va)) {
            const MapEntry e = MakeTlbEntry(m, gpu_va);
            tlb_[slot] = e;
            return e.cpu_va + (gpu_va - e.gpu_va);
        }
        return 0;
    }

    uint64_t TranslateSpan(uint64_t gpu_va, uint64_t* out_contig) const {
        const uint64_t ep = tlb_epoch_.load(std::memory_order_acquire);
        if (ep != tlb_seen_epoch_) {
            std::memset(tlb_, 0, sizeof(tlb_));
            tlb_seen_epoch_ = ep;
        }
        const size_t slot = static_cast<size_t>(((gpu_va >> 16) ^ (gpu_va >> 28)) & (kTlbEntries - 1u));
        const auto& t = tlb_[slot];
        if (t.size != 0 && gpu_va >= t.gpu_va && gpu_va < t.gpu_va + t.size) {
            if (out_contig) *out_contig = (t.gpu_va + t.size) - gpu_va;
            return t.cpu_va + (gpu_va - t.gpu_va);
        }
        if (const MapEntry* m = FindLockFree(gpu_va)) {
            const MapEntry e = MakeTlbEntry(m, gpu_va);
            tlb_[slot] = e;
            if (out_contig) *out_contig = (e.gpu_va + e.size) - gpu_va;
            return e.cpu_va + (gpu_va - e.gpu_va);
        }
        if (out_contig) *out_contig = 0;
        return 0;
    }

    uint64_t TranslateSpanTS(uint64_t gpu_va, uint64_t* out_contig, uint32_t worker_id) const {
        const uint32_t wid = worker_id & (kMaxWorkers - 1u);
        const uint64_t ep = tlb_epoch_.load(std::memory_order_acquire);
        if (ep != worker_tlb_epoch_[wid]) {
            std::memset(worker_tlb_[wid], 0, sizeof(worker_tlb_[wid]));
            worker_tlb_epoch_[wid] = ep;
        }
        const size_t slot = static_cast<size_t>(((gpu_va >> 16) ^ (gpu_va >> 28)) & (kTlbEntries - 1u));
        const auto& t = worker_tlb_[wid][slot];
        if (t.size != 0 && gpu_va >= t.gpu_va && gpu_va < t.gpu_va + t.size) {
            if (out_contig) *out_contig = (t.gpu_va + t.size) - gpu_va;
            return t.cpu_va + (gpu_va - t.gpu_va);
        }
        if (const MapEntry* m = FindLockFree(gpu_va)) {
            const MapEntry e = MakeTlbEntry(m, gpu_va);
            worker_tlb_[wid][slot] = e;
            if (out_contig) *out_contig = (e.gpu_va + e.size) - gpu_va;
            return e.cpu_va + (gpu_va - e.gpu_va);
        }
        if (out_contig) *out_contig = 0;
        return 0;
    }

    size_t Count() const { return map_count_.load(std::memory_order_acquire); }
    const MapEntry* Data() const { return maps_; }

private:
    struct Node {
        uint32_t map_idx;
        int32_t next;
    };

    MapEntry maps_[kMaxMaps]{};
    std::atomic<uint8_t> map_overlapped_[kMaxMaps]{};
    std::atomic<size_t> map_count_{0};
    std::atomic<int32_t> buckets_[kBuckets]{};
    std::vector<Node> nodes_;
    uint32_t node_used_ = 0;
    uint32_t big_maps_[kMaxBigMaps]{};
    std::atomic<size_t> big_count_{0};
    std::atomic<bool> overflow_{false};
    std::atomic<uint64_t> tlb_epoch_{1};
    mutable uint64_t tlb_seen_epoch_ = 0;
    mutable MapEntry tlb_[kTlbEntries]{};
    mutable uint64_t worker_tlb_epoch_[kMaxWorkers]{};
    mutable MapEntry worker_tlb_[kMaxWorkers][kTlbEntries]{};
};

} // namespace mariachii::gpu
