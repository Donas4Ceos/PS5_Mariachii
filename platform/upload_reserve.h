// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>

namespace mariachii::platform {

// Last resort for RADV's window32 upload buffers. Unlike ordinary large BOs
// these need physically contiguous DM. RADV still owns mapping, VA validation,
// cache policy, fence retirement and unmapping. Recycle only on its final free.
class UploadReserve {
public:
    static constexpr size_t kBytes = 8u << 20;
    static constexpr size_t kAlign = 2u << 20;
    // The driver rounds the byte count to 16 KiB, independently of the
    // physical start alignment. Uploads start at one page and can grow by
    // the exact size of a large command, not just by powers of two.
    static constexpr size_t kUnit = 16u << 10;
    static constexpr size_t kPages = kBytes / kUnit;
    enum class Release { Foreign, Returned, Invalid };

    // Called with the device quiescent. The entire range is charged once.
    bool Init(int64_t base) {
        if (base < 0 || base % kAlign || base > INT64_MAX - int64_t(kBytes) || Base() >= 0) return false;
        for (auto& length : lengths_) length.store(0);
        granted_.store(0);
        misses_.store(0);
        base_.store(base, std::memory_order_release);
        return true;
    }

    int64_t Base() const { return base_.load(std::memory_order_acquire); }
    uint64_t Granted() const { return granted_.load(std::memory_order_relaxed); }
    uint64_t Misses() const { return misses_.load(std::memory_order_relaxed); }

    static constexpr bool Eligible(uint64_t bytes, uint64_t alignment, bool window32) {
        return window32 && bytes >= kUnit && bytes <= kBytes &&
               alignment <= kAlign && !(alignment & (alignment - 1));
    }

    // Never register ordinary allocations, replay addresses or another thread.
    // The retry is synchronous and may consume at most one matching range.
    template<class F>
    bool Retry(uintptr_t caller, size_t bytes, F allocate) {
        if (!caller || Base() < 0 || !Eligible(bytes, 1, true)) return false;
        for (auto& attempt : attempts_) {
            uintptr_t empty = 0;
            if (!attempt.owner.compare_exchange_strong(empty, caller, std::memory_order_acquire)) continue;
            attempt.bytes = (bytes + kUnit - 1) & ~(kUnit - 1);
            const bool ok = allocate();
            attempt.owner.store(0, std::memory_order_release);
            if (!ok) misses_.fetch_add(1, std::memory_order_relaxed);
            return ok;
        }
        misses_.fetch_add(1, std::memory_order_relaxed);
        return false;
    }

    bool Take(uintptr_t caller, int64_t lo, int64_t hi, size_t bytes, size_t align, int64_t* out) {
        const int64_t base = Base();
        if (!caller || !out || base < 0 || !align || bytes % kUnit || !Eligible(bytes, align, true)) return false;
        for (auto& attempt : attempts_) {
            if (attempt.owner.load(std::memory_order_relaxed) != caller || attempt.bytes != bytes) continue;
            attempt.bytes = 0;
            const size_t n = bytes / kUnit;
            for (size_t i = 0; i + n <= kPages; ++i) {
                const int64_t addr = base + static_cast<int64_t>(i * kUnit);
                if (addr < lo || addr + static_cast<int64_t>(bytes) > hi || addr % align) continue;
                size_t claimed = 0;
                for (; claimed < n; ++claimed) {
                    uint16_t free = 0;
                    if (!lengths_[i + claimed].compare_exchange_strong(free, kBusy, std::memory_order_acquire)) break;
                }
                if (claimed != n) {
                    GiveBack(i, claimed);
                    i += claimed; // Skip the occupied page, without waiting on its owner.
                    continue;
                }
                lengths_[i].store(static_cast<uint16_t>(n), std::memory_order_release);
                granted_.fetch_add(bytes, std::memory_order_relaxed);
                *out = addr;
                return true;
            }
            break;
        }
        return false;
    }

    Release Return(int64_t addr, size_t bytes) {
        const int64_t base = Base();
        if (base < 0 || addr < base || addr >= base + int64_t(kBytes)) return Release::Foreign;
        const size_t offset = static_cast<size_t>(addr - base);
        if (offset % kUnit || bytes % kUnit || !Eligible(bytes, 1, true) || bytes > kBytes - offset)
            return Release::Invalid;
        const size_t i = offset / kUnit;
        uint16_t n = static_cast<uint16_t>(bytes / kUnit);
        if (!lengths_[i].compare_exchange_strong(n, kBusy, std::memory_order_acq_rel)) return Release::Invalid;
        GiveBack(i, n);
        return Release::Returned;
    }

    // Quiescent teardown. Any outstanding range passes to its driver owner
    // for eventual normal release and must not be freed underneath it.
    template<class F>
    void Shutdown(F release) {
        const int64_t base = base_.exchange(-1, std::memory_order_acq_rel);
        if (base < 0) return;
        for (size_t i = 0; i < kPages;) {
            if (lengths_[i].load()) { ++i; continue; }
            const size_t first = i++;
            while (i < kPages && !lengths_[i].load()) ++i;
            release(base + static_cast<int64_t>(first * kUnit), (i - first) * kUnit);
        }
    }

private:
    static constexpr uint16_t kBusy = UINT16_MAX;
    static_assert(kPages < kBusy && std::atomic<uint16_t>::is_always_lock_free);
    void GiveBack(size_t start, size_t n) {
        while (n) lengths_[start + --n].store(0, std::memory_order_release);
    }
    struct Attempt {
        std::atomic<uintptr_t> owner{0};
        size_t bytes = 0; // Only the owning thread reads or writes this field.
    };
    Attempt attempts_[8]{};
    std::atomic<int64_t> base_{-1};
    std::atomic<uint64_t> granted_{0}, misses_{0};
    std::atomic<uint16_t> lengths_[kPages]{};
};

} // namespace mariachii::platform
