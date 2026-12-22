// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "gpu/vk_context.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <pthread.h>

namespace mariachii::gpu {

// Linear / range-managed GPU buffer with optional 4 MiB demand-backed sparse residency
// and idle chunk reclaim (>2 s untouched + GPU-quiescent).
class DeviceBumpBuffer {
public:
    static constexpr size_t kSparseChunkShift = 22u; // 4 MiB (2x PS5 2 MiB large page granule)
    static constexpr size_t kSparseChunkBytes = 1ull << kSparseChunkShift;
    static constexpr size_t kMaxSparseChunks = 256u; // Up to 1 GiB per buffer
    static constexpr uint32_t kMaxSlots = 3u;
    static constexpr size_t SliceBytes(size_t cap, uint32_t num_slots = kMaxSlots) {
        if (num_slots == 0u) return cap;
        const size_t raw = cap / num_slots;
        if (raw >= kSparseChunkBytes) return raw & ~(kSparseChunkBytes - 1u);
        return raw & ~size_t{255u};
    }

    using CanReclaimChunkFn = bool (*)(size_t chunk_off, size_t chunk_len, void* user);

    DeviceBumpBuffer() = default;
    ~DeviceBumpBuffer() { Shutdown(); }

    DeviceBumpBuffer(const DeviceBumpBuffer&) = delete;
    DeviceBumpBuffer& operator=(const DeviceBumpBuffer&) = delete;

    bool Init(VkContext* ctx, size_t size_bytes, VkBufferUsageFlags usage,
              bool demand_sparse = false, bool gpu_only = false);
    void Shutdown();

    void ResetSlotRange(uint32_t slot, size_t off, size_t limit) {
        auto& s = slots_[slot % kMaxSlots];
        const size_t o = off <= size_ ? off : 0;
        s.offset.store(o, std::memory_order_relaxed);
        s.limit = (limit <= size_ && limit >= o) ? limit : size_;
    }
    void Reset() { ResetSlotRange(0u, 0u, size_); }
    void ResetTo(size_t off) { ResetSlotRange(0u, off, size_); }
    void ResetRange(size_t off, size_t limit) { ResetSlotRange(0u, off, limit); }

    // Ensures all 4 MiB sparse chunks overlapping [offset, offset + size) are physically bound
    // and refreshes their frame/coarse-clock residency timestamps. Zero-cost inline fast path
    // on both standard committed buffers and already-touched-this-frame sparse chunks.
    inline bool EnsureRangeCommitted(size_t offset, size_t size) {
        if (__builtin_expect(!is_sparse_, 1)) return true;
        if (__builtin_expect(size == 0u, 0)) return true;
        if (__builtin_expect(offset >= size_ || size > size_ - offset, 0)) return false;
        const uint32_t c0 = static_cast<uint32_t>(offset >> kSparseChunkShift);
        const uint32_t c1 = static_cast<uint32_t>((offset + size - 1u) >> kSparseChunkShift);
        if (__builtin_expect(c0 == c1 && c0 < num_chunks_ &&
                             chunk_resident_[c0].load(std::memory_order_acquire) != 0u &&
                             chunk_last_frame_[c0].load(std::memory_order_relaxed) ==
                                 cur_frame_.load(std::memory_order_relaxed), 1)) {
            return true;
        }
        return EnsureSparseRangeCommitted(offset, size);
    }

    void SetCurrentFrame(uint64_t frame_id) {
        cur_frame_.store(frame_id, std::memory_order_relaxed);
    }

    // Poll the unbind fence independently of the (much slower) idle scan.
    size_t ReapCompletedChunks();
    // Only between writers, using the last completed GPU submission, never a display counter.
    size_t TrimIdleChunks(uint64_t completed_submit, uint64_t idle_timeout_ms = 2000ull,
                          uint32_t min_reclaim_chunk = 0u,
                          CanReclaimChunkFn can_reclaim = nullptr, void* user = nullptr);

    // Per-slot allocation (disjoint cursors allow Stage 1 slot N+1 and Stage 2 slot N concurrently).
    inline bool AllocateSlot(uint32_t slot, size_t size, size_t align, void** out_cpu,
                             uint64_t* out_gpu_va, uint32_t* out_offset = nullptr) {
        auto& s = slots_[slot % kMaxSlots];
        const size_t mask = align > 1 ? (align - 1) : 0;
        const size_t cur = s.offset.load(std::memory_order_relaxed);
        const size_t aligned = (cur + mask) & ~mask;
        const size_t cap = (s.limit > 0 && s.limit <= size_) ? s.limit : size_;
        if (__builtin_expect(aligned < cur || aligned > cap || size > cap - aligned, 0)) {
            LogOverflow(aligned, size, cap, false);
            return false;
        }
        if (__builtin_expect(!EnsureRangeCommitted(aligned, size), 0)) {
            return false;
        }
        s.offset.store(aligned + size, std::memory_order_relaxed);
        if (out_cpu) *out_cpu = mapped_ ? (mapped_ + aligned) : nullptr;
        if (out_gpu_va) *out_gpu_va = gpu_va_ + aligned;
        if (out_offset) *out_offset = static_cast<uint32_t>(aligned);
        return true;
    }

    inline bool AllocateAtomicSlot(uint32_t slot, size_t size, size_t align, void** out_cpu,
                                   uint64_t* out_gpu_va, uint32_t* out_offset = nullptr) {
        auto& s = slots_[slot % kMaxSlots];
        const size_t mask = align > 1 ? (align - 1) : 0;
        const size_t cap = (s.limit > 0 && s.limit <= size_) ? s.limit : size_;
        size_t cur = s.offset.load(std::memory_order_relaxed);
        for (;;) {
            const size_t aligned = (cur + mask) & ~mask;
            const size_t next = aligned + size;
            if (__builtin_expect(aligned < cur || next < aligned || next > cap, 0)) {
                LogOverflow(aligned, size, cap, true);
                return false;
            }
            if (s.offset.compare_exchange_weak(cur, next, std::memory_order_relaxed, std::memory_order_relaxed)) {
                if (__builtin_expect(!EnsureRangeCommitted(aligned, size), 0)) {
                    // Do not consume capacity on a failed tail reservation. A concurrent
                    // reservation owns its cursor, so never rewind past it.
                    size_t tail = next;
                    s.offset.compare_exchange_strong(tail, cur, std::memory_order_relaxed);
                    return false;
                }
                if (out_cpu) *out_cpu = mapped_ ? (mapped_ + aligned) : nullptr;
                if (out_gpu_va) *out_gpu_va = gpu_va_ + aligned;
                if (out_offset) *out_offset = static_cast<uint32_t>(aligned);
                return true;
            }
        }
    }

    inline bool PushCopySlot(uint32_t slot, const void* data, size_t size, size_t align,
                             uint64_t* out_gpu_va) {
        void* dst = nullptr;
        if (__builtin_expect(!AllocateSlot(slot, size, align, &dst, out_gpu_va) || dst == nullptr, 0)) {
            return false;
        }
        std::memcpy(dst, data, size);
        return true;
    }

    // Allocates `size` bytes aligned to `align` (power of 2) from slot 0.
    inline bool Allocate(size_t size, size_t align, void** out_cpu, uint64_t* out_gpu_va,
                         uint32_t* out_offset = nullptr) {
        return AllocateSlot(0u, size, align, out_cpu, out_gpu_va, out_offset);
    }

    // Lock-free multi-worker bump allocation (relaxed CAS) from slot 0.
    inline bool AllocateAtomic(size_t size, size_t align, void** out_cpu, uint64_t* out_gpu_va,
                               uint32_t* out_offset = nullptr) {
        return AllocateAtomicSlot(0u, size, align, out_cpu, out_gpu_va, out_offset);
    }

    // Copies uniform data into slot 0 and returns its GPU VA.
    inline bool PushCopy(const void* data, size_t size, size_t align, uint64_t* out_gpu_va) {
        return PushCopySlot(0u, data, size, align, out_gpu_va);
    }

    // Flushes written range if memory is non-coherent.
    void FlushWritten();
    void FlushAll();
    // Explicit CPU<->GPU cache line maintenance for small readback/status buffers.
    // On PS5 Direct Memory (WB, non-snooped by GPU), FlushCpuRange writes back and
    // evicts CPU-written lines before GPU access, and InvalidateCpuRange evicts
    // stale CPU lines after GPU completion before CPU reads.
    void FlushCpuRange(size_t offset, size_t bytes);
    void InvalidateCpuRange(size_t offset, size_t bytes);

    uint8_t* MappedBase() const { return mapped_; }
    uint64_t GpuBase() const { return gpu_va_; }
    VkBuffer Handle() const { return buffer_; }
    size_t UsedBytesSlot(uint32_t slot) const {
        return slots_[slot % kMaxSlots].offset.load(std::memory_order_relaxed);
    }
    size_t LimitSlot(uint32_t slot) const {
        const size_t l = slots_[slot % kMaxSlots].limit;
        return (l > 0 && l <= size_) ? l : size_;
    }
    size_t UsedBytes() const { return UsedBytesSlot(0u); }
    size_t Capacity() const { return size_; }
    size_t Limit() const { return LimitSlot(0u); }
    bool IsCoherent() const { return coherent_; }
    bool IsCached() const { return cached_; }
    bool IsSparse() const { return is_sparse_; }
    size_t CommittedBytes() const {
        return is_sparse_ ? bound_bytes_.load(std::memory_order_relaxed)
                          : (memory_ != VK_NULL_HANDLE ? alloc_bytes_ : 0u);
    }
    void SetQuietFull(bool quiet) { quiet_full_ = quiet; }
    void InitHostMock(uint8_t* mapped, uint64_t gpu_va, size_t size_bytes) {
        mapped_ = mapped;
        gpu_va_ = gpu_va;
        size_ = size_bytes;
        is_sparse_ = false;
        coherent_ = true;
        for (uint32_t i = 0; i < kMaxSlots; ++i) {
            slots_[i].offset.store(0, std::memory_order_relaxed);
            slots_[i].limit = size_bytes;
        }
    }

private:
    struct alignas(64) SlotCursor {
        std::atomic<size_t> offset{0};
        size_t limit = 0;
    };

    bool EnsureSparseRangeCommitted(size_t offset, size_t size);
    size_t ReapCompletedChunksLocked(bool wait);
    void LogOverflow(size_t aligned, size_t size, size_t cap, bool is_atomic) const;
    size_t ChunkBytes(uint32_t chunk_idx) const {
        const size_t off = static_cast<size_t>(chunk_idx) << kSparseChunkShift;
        if (off >= sparse_total_bytes_) return 0u;
        const size_t rem = sparse_total_bytes_ - off;
        return (rem < kSparseChunkBytes) ? rem : kSparseChunkBytes;
    }

    VkContext* ctx_ = nullptr;
    VkBuffer buffer_ = VK_NULL_HANDLE;
    VkDeviceMemory memory_ = VK_NULL_HANDLE;
    uint8_t* mapped_ = nullptr;
    uint64_t gpu_va_ = 0;
    size_t size_ = 0;
    size_t alloc_bytes_ = 0;
    SlotCursor slots_[kMaxSlots]{};
    bool coherent_ = false;
    bool cached_ = false;
    bool quiet_full_ = false;
    bool gpu_only_ = false;

    bool is_sparse_ = false;
    uint32_t sparse_mem_type_ = UINT32_MAX;
    uint32_t num_chunks_ = 0;
    size_t sparse_total_bytes_ = 0;
    VkFence sparse_bind_fence_ = VK_NULL_HANDLE;
    VkFence sparse_unbind_fence_ = VK_NULL_HANDLE;
    struct SparseState;
    SparseState* sparse_ = nullptr;
    std::atomic<bool> deferred_free_pending_{false};
    pthread_mutex_t sparse_mtx_ = PTHREAD_MUTEX_INITIALIZER;
    std::atomic<uint64_t> cur_frame_{1};
    std::atomic<size_t> bound_bytes_{0};
    std::atomic<uint8_t> chunk_resident_[kMaxSparseChunks]{};
    std::atomic<uint64_t> chunk_last_frame_[kMaxSparseChunks]{};
    std::atomic<uint64_t> chunk_last_touch_ms_[kMaxSparseChunks]{};
};

} // namespace mariachii::gpu
