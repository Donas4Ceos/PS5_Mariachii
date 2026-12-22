// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "cpu/cpu_state.h"
#include "platform/ps5/log.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace mariachii::gpu {

// Lock-free hardware-exact detector of Guest A64 CPU reads (LDR/LDP/LDUR/LDAR/LD1)
// targeting GPU-written SSBO guest backing ranges.
//
// Hot path (A64Jit): 1 read-only L1/L2 byte check against table_[(cpu_va >> 10) & 0x7FFFF].
// Cold path (rare bloom hits): wait-free binary search over sorted [cpu_lo, cpu_hi) ranges.
// Classifies observed CPU reads by exact frame age relative to the currently in-flight frame:
//   - age == 0 (kTierSameFrame): CPU reads Frame F's in-flight GPU-written bytes -> must defer Frame F semaphore
//   - age == 1 (kTierPrevFrame): CPU reads Frame F-1 (2-frame ping-pong) -> drain prev_slot at snapshot (0 ms stall)
//   - age >= 2 (kTierAsyncRing): CPU reads Frame F-2+ (3/4-frame async ring) -> background drain (0 ms stall)
class SsboReadWatcher {
public:
    static constexpr size_t kMaxWatched = 8192u;
    static constexpr size_t kObservedSlots = 16384u; // power-of-two open-addressed atomic set (>10k buffers)
    static constexpr size_t kMaxObservedProbes = 128u;
    static constexpr uint64_t kLoadPadBytes = 16ull; // covers 16-byte LDR Q across 1 KiB boundary without adjacent false hits

    static constexpr uint8_t kTierSameFrame = 1u << 0; // age == 0 (in-flight Frame F read -> defer semaphore)
    static constexpr uint8_t kTierPrevFrame = 1u << 1; // age == 1 (2-frame ping-pong -> sync prev_slot at snap)
    static constexpr uint8_t kTierAsyncRing = 1u << 2; // age >= 2 (3/4-frame ring -> already drained)

    struct WatchedRange {
        uint64_t cpu_lo = 0;
        uint64_t cpu_hi = 0;
        uint64_t guest_va = 0;
        uint32_t ssbo_idx = 0;
        uint32_t write_frame = 0;
        uint32_t byte_off = 0;
        uint32_t pad = 0;
    };

    SsboReadWatcher() { Reset(); }

    const uint8_t* Table() const { return table_; }

    void Reset() {
        std::memset(table_, 0, sizeof(table_));
        active_buf_.store(0u, std::memory_order_release);
        count_[0] = 0u;
        count_[1] = 0u;
        buf_frame_[0] = 0u;
        buf_frame_[1] = 0u;
        min_cpu_[0] = UINT64_MAX;
        max_cpu_[0] = 0ull;
        min_cpu_[1] = UINT64_MAX;
        max_cpu_[1] = 0ull;
        reader_cnt_[0].store(0u, std::memory_order_relaxed);
        reader_cnt_[1].store(0u, std::memory_order_relaxed);
        for (size_t i = 0; i < kObservedSlots; ++i) {
            observed_[i].gva.store(0ull, std::memory_order_relaxed);
            observed_[i].tier.store(0u, std::memory_order_relaxed);
            observed_[i].last_sf_frame.store(0u, std::memory_order_relaxed);
        }
        observed_count_.store(0u, std::memory_order_relaxed);
        observed_overflow_.store(false, std::memory_order_relaxed);
        overflow_.store(false, std::memory_order_relaxed);
        latest_active_frame_.store(0u, std::memory_order_relaxed);
        last_geo_hash_ = 0ull;
        last_full_hash_ = 0ull;
        last_raw_hash0_ = 0ull;
        last_raw_hash1_ = 0ull;
        last_raw_count_ = UINT32_MAX;
        last_raw_overflow_ = false;
        log_count_.store(0u, std::memory_order_relaxed);
    }

    bool Overflowed() const {
        return overflow_.load(std::memory_order_acquire) ||
               observed_overflow_.load(std::memory_order_acquire);
    }

    bool ObservedOverflowed() const {
        return observed_overflow_.load(std::memory_order_acquire);
    }

    uint32_t ObservedCount() const {
        return observed_count_.load(std::memory_order_relaxed);
    }

    uint32_t WatchedCount() const {
        const uint32_t bi = active_buf_.load(std::memory_order_acquire) & 1u;
        return count_[bi];
    }

    uint8_t GetObservedTier(uint64_t guest_va) const {
        if (observed_overflow_.load(std::memory_order_acquire)) return kTierSameFrame;
        if (guest_va == 0ull || observed_count_.load(std::memory_order_acquire) == 0u) return 0u;
        size_t sl = HashVa(guest_va);
        for (size_t pr = 0; pr < kMaxObservedProbes; ++pr) {
            const uint64_t cur = observed_[sl].gva.load(std::memory_order_acquire);
            if (cur == guest_va) return observed_[sl].tier.load(std::memory_order_acquire);
            if (cur == 0ull) return 0u;
            sl = (sl + 1u) & (kObservedSlots - 1u);
        }
        return 0u;
    }

    bool IsSameFrameRecent(uint64_t guest_va, uint32_t cur_frame, uint32_t window = 60u) const {
        bool recent = false;
        (void)GetTierAndRecent(guest_va, cur_frame, window, &recent);
        return recent;
    }

    uint8_t GetTierAndRecent(uint64_t guest_va, uint32_t cur_frame, uint32_t window,
                             bool* out_sf_recent) const {
        if (observed_overflow_.load(std::memory_order_acquire)) {
            if (out_sf_recent) *out_sf_recent = true;
            return kTierSameFrame;
        }
        if (guest_va == 0ull || observed_count_.load(std::memory_order_acquire) == 0u) {
            if (out_sf_recent) *out_sf_recent = false;
            return 0u;
        }
        size_t sl = HashVa(guest_va);
        for (size_t pr = 0; pr < kMaxObservedProbes; ++pr) {
            const uint64_t cur = observed_[sl].gva.load(std::memory_order_acquire);
            if (cur == guest_va) {
                const uint8_t tier = observed_[sl].tier.load(std::memory_order_acquire);
                if (out_sf_recent) {
                    if ((tier & kTierSameFrame) == 0u) {
                        *out_sf_recent = false;
                    } else {
                        const uint32_t lf = observed_[sl].last_sf_frame.load(std::memory_order_acquire);
                        *out_sf_recent = (lf != 0u && cur_frame <= lf + window);
                    }
                }
                return tier;
            }
            if (cur == 0ull) break;
            sl = (sl + 1u) & (kObservedSlots - 1u);
        }
        if (out_sf_recent) *out_sf_recent = false;
        return 0u;
    }

    bool IsObserved(uint64_t guest_va, uint64_t /*cpu_va*/ = 0ull) const {
        return (GetObservedTier(guest_va) & kTierSameFrame) != 0u;
    }

    // Called from gpu_thread once per frame with all currently-watched GPU-modified SSBO subranges
    // and the current in-flight frame number `active_frame`.
    // Rebuilds the 512 KiB bloom table ONLY when (cpu_lo, cpu_hi) geometry changes (0 writes in steady state).
    void Publish(const WatchedRange* items, size_t n, bool did_overflow, uint32_t active_frame = 0u) {
        const bool is_ovf = did_overflow || n > kMaxWatched;
        overflow_.store(is_ovf, std::memory_order_release);
        const size_t use_n = (n <= kMaxWatched) ? n : kMaxWatched;

        // Quick unsorted 128-bit digest of (cpu_lo, cpu_hi, guest_va, byte_off, rel_age):
        // when identical to the prior frame (and not overflowed), skip memcpy, std::sort,
        // and the 512 KiB bloom rebuild while keeping latest_active_frame_ fresh for timestamps.
        uint64_t raw_h0 = 14695981039346656037ull ^ static_cast<uint64_t>(use_n);
        uint64_t raw_h1 = 0x9e3779b97f4a7c15ull ^ (static_cast<uint64_t>(use_n) * 0xbf58476d1ce4e5b9ull);
        for (size_t i = 0; i < use_n; ++i) {
            const auto& it = items[i];
            const uint32_t rel_age = (active_frame >= it.write_frame) ? (active_frame - it.write_frame) : 0u;
            const uint64_t k0 = it.cpu_lo ^ (static_cast<uint64_t>(rel_age) << 48);
            const uint64_t k1 = it.cpu_hi ^ (static_cast<uint64_t>(it.byte_off) << 32);
            raw_h0 = (raw_h0 ^ k0) * 1099511628211ull;
            raw_h0 = (raw_h0 ^ k1) * 1099511628211ull;
            raw_h1 ^= it.guest_va + 0x9e3779b97f4a7c15ull + (raw_h1 << 6) + (raw_h1 >> 2);
            raw_h1 ^= (k0 ^ (k1 * 0x94d049bb133111ebull));
            raw_h1 *= 0xbf58476d1ce4e5b9ull;
        }
        if (!is_ovf && !last_raw_overflow_ && static_cast<uint32_t>(use_n) == last_raw_count_ &&
            raw_h0 == last_raw_hash0_ && raw_h1 == last_raw_hash1_) {
            latest_active_frame_.store(active_frame, std::memory_order_release);
            return;
        }

        const uint32_t cur = active_buf_.load(std::memory_order_relaxed) & 1u;
        const uint32_t nxt = cur ^ 1u;
        while (reader_cnt_[nxt].load(std::memory_order_acquire) != 0u) {
            // Wait for any rare in-flight cold reader on the old inactive buffer to exit.
        }

        auto* dst = bufs_[nxt];
        if (use_n > 0u) {
            std::memcpy(dst, items, use_n * sizeof(WatchedRange));
            std::sort(dst, dst + use_n, [](const WatchedRange& a, const WatchedRange& b) {
                return (a.cpu_lo != b.cpu_lo) ? (a.cpu_lo < b.cpu_lo) : (a.cpu_hi < b.cpu_hi);
            });
        }

        uint64_t geo_h = 14695981039346656037ull ^ static_cast<uint64_t>(use_n);
        uint64_t full_h = geo_h ^ (static_cast<uint64_t>(active_frame) * 0x9e3779b97f4a7c15ull);
        uint64_t min_v = UINT64_MAX;
        uint64_t max_v = 0ull;
        for (size_t i = 0; i < use_n; ++i) {
            geo_h ^= dst[i].cpu_lo;
            geo_h *= 1099511628211ull;
            geo_h ^= dst[i].cpu_hi;
            geo_h *= 1099511628211ull;
            full_h ^= dst[i].cpu_lo ^ (static_cast<uint64_t>(dst[i].write_frame) << 32);
            full_h *= 1099511628211ull;
            full_h ^= dst[i].cpu_hi ^ dst[i].guest_va;
            full_h *= 1099511628211ull;
            if (dst[i].cpu_lo < min_v) min_v = dst[i].cpu_lo;
            if (dst[i].cpu_hi > max_v) max_v = dst[i].cpu_hi;
        }
        if (geo_h == 0ull) geo_h = 1ull;
        if (full_h == 0ull) full_h = 1ull;

        latest_active_frame_.store(active_frame, std::memory_order_release);
        last_raw_hash0_ = raw_h0;
        last_raw_hash1_ = raw_h1;
        last_raw_count_ = static_cast<uint32_t>(use_n);
        last_raw_overflow_ = is_ovf;

        const bool geo_changed = (geo_h != last_geo_hash_ || count_[cur] != static_cast<uint32_t>(use_n));
        if (!geo_changed && full_h == last_full_hash_ && buf_frame_[cur] == active_frame) {
            return;
        }

        count_[nxt] = static_cast<uint32_t>(use_n);
        buf_frame_[nxt] = active_frame;
        min_cpu_[nxt] = min_v;
        max_cpu_[nxt] = max_v;

        // Publish new sorted range buffer + active_frame atomically BEFORE updating bloom table so any
        // newly enabled bloom bit immediately sees its corresponding range and exact write_frame.
        active_buf_.store(nxt, std::memory_order_release);
        last_full_hash_ = full_h;

        if (geo_changed) {
            std::memset(table_, 0, sizeof(table_));
            for (size_t i = 0; i < use_n; ++i) {
                const uint64_t lo = (dst[i].cpu_lo > kLoadPadBytes) ? (dst[i].cpu_lo - kLoadPadBytes) : 0ull;
                const uint64_t hi = (dst[i].cpu_hi > 0ull) ? (dst[i].cpu_hi - 1ull) : 0ull;
                const uint64_t b0 = lo >> cpu::kReadWatchShift;
                const uint64_t b1 = hi >> cpu::kReadWatchShift;
                for (uint64_t b = b0; b <= b1; ++b) {
                    __atomic_store_n(&table_[b & cpu::kReadWatchMask], 1u, __ATOMIC_RELAXED);
                }
            }
            last_geo_hash_ = geo_h;
        }
    }

    static void OnGuestReadTrampoline(uint64_t cpu_va, void* ctx) {
        if (ctx != nullptr) {
            static_cast<SsboReadWatcher*>(ctx)->OnGuestRead(cpu_va);
        }
    }

    void OnGuestRead(uint64_t cpu_va) {
        const uint32_t bi = active_buf_.load(std::memory_order_acquire) & 1u;
        reader_cnt_[bi].fetch_add(1u, std::memory_order_acq_rel);
        const uint32_t bi2 = active_buf_.load(std::memory_order_acquire) & 1u;
        if (bi2 != bi) {
            reader_cnt_[bi].fetch_sub(1u, std::memory_order_release);
            reader_cnt_[bi2].fetch_add(1u, std::memory_order_acq_rel);
        }
        const uint32_t use_bi = bi2;
        const uint32_t n = count_[use_bi];
        if (n > 0u && cpu_va + kLoadPadBytes > min_cpu_[use_bi] && cpu_va < max_cpu_[use_bi]) {
            const auto* arr = bufs_[use_bi];
            const uint32_t act_f = buf_frame_[use_bi];
            const uint64_t probe_hi = cpu_va + kLoadPadBytes;
            uint32_t lo = 0u, hi = n;
            while (lo < hi) {
                const uint32_t mid = (lo + hi) >> 1;
                if (arr[mid].cpu_lo < probe_hi) lo = mid + 1u;
                else hi = mid;
            }
            // All watched SSBOs are <= 64 KiB, so any overlapping entry has cpu_lo >= cpu_va - 65536.
            const uint64_t stop_lo = (cpu_va > 65536ull) ? (cpu_va - 65536ull) : 0ull;
            for (uint32_t i = lo; i > 0u; ) {
                --i;
                const auto& r = arr[i];
                if (r.cpu_lo < stop_lo) break;
                if (cpu_va < r.cpu_hi && probe_hi > r.cpu_lo) {
                    const uint32_t age = (act_f >= r.write_frame) ? (act_f - r.write_frame) : 0u;
                    const uint32_t latest_f = latest_active_frame_.load(std::memory_order_acquire);
                    const uint32_t stamp_f = (latest_f >= act_f) ? latest_f : act_f;
                    const uint8_t tier = (age == 0u) ? kTierSameFrame
                                       : (age == 1u) ? kTierPrevFrame
                                                     : kTierAsyncRing;
                    if (RecordTier(r.guest_va, tier, stamp_f)) {
                        const uint32_t lc = log_count_.fetch_add(1u, std::memory_order_relaxed);
                        if (lc < 32u) {
                            const uint64_t rel_off = (cpu_va >= r.cpu_lo)
                                ? (r.byte_off + (cpu_va - r.cpu_lo))
                                : r.byte_off;
                            platform::Log("gpu_read_watch: LDR gva=0x%llx off=+0x%llx sz=%llu age=%u (wf=%u af=%u tier=%u)",
                                          static_cast<unsigned long long>(r.guest_va),
                                          static_cast<unsigned long long>(rel_off),
                                          static_cast<unsigned long long>(r.cpu_hi - r.cpu_lo),
                                          age, r.write_frame, stamp_f, static_cast<unsigned>(tier));
                        }
                    }
                }
            }
        }
        reader_cnt_[use_bi].fetch_sub(1u, std::memory_order_release);
    }

private:
    struct ObservedSlot {
        std::atomic<uint64_t> gva{0ull};
        std::atomic<uint32_t> last_sf_frame{0u};
        std::atomic<uint8_t> tier{0u};
    };

    static inline size_t HashVa(uint64_t va) {
        uint64_t h = (va >> 4) * 0x9e3779b97f4a7c15ull;
        h ^= h >> 33;
        return static_cast<size_t>(h) & (kObservedSlots - 1u);
    }

    bool RecordTier(uint64_t gva, uint8_t tier_bit, uint32_t act_f) {
        if (gva == 0ull || tier_bit == 0u) return false;
        const uint32_t stamp = (act_f != 0u) ? act_f : 1u;
        size_t sl = HashVa(gva);
        for (size_t pr = 0; pr < kMaxObservedProbes; ++pr) {
            uint64_t cur = observed_[sl].gva.load(std::memory_order_acquire);
            if (cur == gva) {
                if (tier_bit == kTierSameFrame) {
                    observed_[sl].last_sf_frame.store(stamp, std::memory_order_release);
                }
                const uint8_t prev = observed_[sl].tier.fetch_or(tier_bit, std::memory_order_acq_rel);
                return (prev & tier_bit) == 0u;
            }
            if (cur == 0ull) {
                if (observed_[sl].gva.compare_exchange_strong(cur, gva, std::memory_order_acq_rel,
                                                              std::memory_order_acquire)) {
                    observed_count_.fetch_add(1u, std::memory_order_release);
                    if (tier_bit == kTierSameFrame) {
                        observed_[sl].last_sf_frame.store(stamp, std::memory_order_release);
                    }
                    const uint8_t prev = observed_[sl].tier.fetch_or(tier_bit, std::memory_order_acq_rel);
                    return (prev & tier_bit) == 0u;
                }
                if (cur == gva) {
                    if (tier_bit == kTierSameFrame) {
                        observed_[sl].last_sf_frame.store(stamp, std::memory_order_release);
                    }
                    const uint8_t prev = observed_[sl].tier.fetch_or(tier_bit, std::memory_order_acq_rel);
                    return (prev & tier_bit) == 0u;
                }
            }
            sl = (sl + 1u) & (kObservedSlots - 1u);
        }
        observed_overflow_.store(true, std::memory_order_release);
        return false;
    }

    alignas(64) uint8_t table_[cpu::kReadWatchEntries]{};
    WatchedRange bufs_[2][kMaxWatched]{};
    uint32_t count_[2]{};
    uint32_t buf_frame_[2]{};
    uint64_t min_cpu_[2]{UINT64_MAX, UINT64_MAX};
    uint64_t max_cpu_[2]{0ull, 0ull};
    std::atomic<uint32_t> active_buf_{0u};
    std::atomic<uint32_t> reader_cnt_[2]{{0u}, {0u}};
    ObservedSlot observed_[kObservedSlots]{};
    std::atomic<uint32_t> observed_count_{0u};
    std::atomic<bool> observed_overflow_{false};
    std::atomic<bool> overflow_{false};
    std::atomic<uint32_t> latest_active_frame_{0u};
    std::atomic<uint32_t> log_count_{0u};
    uint64_t last_geo_hash_ = 0ull;
    uint64_t last_full_hash_ = 0ull;
    uint64_t last_raw_hash0_ = 0ull;
    uint64_t last_raw_hash1_ = 0ull;
    uint32_t last_raw_count_ = UINT32_MAX;
    bool last_raw_overflow_ = false;
};

} // namespace mariachii::gpu
