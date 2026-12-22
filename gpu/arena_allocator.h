// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace mariachii::gpu {

// Coalescing best-fit address-ordered free-list sub-allocator for fixed GPU arenas
// (RtMemoryArena for RT/Depth VkDeviceMemory chunks and SsboArena for ssbo_pool_).
class FreeListAllocator {
public:
    struct Block {
        uint64_t offset = 0;
        uint64_t size = 0;
    };

    void Init(uint64_t total_size) {
        total_size_ = total_size;
        used_bytes_ = 0;
        free_blocks_.clear();
        if (total_size > 0) {
            free_blocks_.push_back({0ull, total_size});
        }
    }

    void Reset() { Init(total_size_); }

    // Compare compatible holes across arenas without splitting a block until
    // a winner is known. Waste includes any leading alignment padding.
    bool BestHole(uint64_t size, uint64_t align, bool high, uint64_t& offset, uint64_t& waste) const {
        if (!size || !align || (align & (align - 1)) || size > FreeBytes()) return false;
        uint64_t best = UINT64_MAX;
        const uint64_t mask = align - 1;
        for (const auto& block : free_blocks_) {
            if (block.size < size || block.size - size >= best) continue;
            const uint64_t last = block.offset + (block.size - size);
            const uint64_t pos = high ? last & ~mask : (block.offset + mask) & ~mask;
            if (pos < block.offset || pos > last) continue;
            best = block.size - size;
            offset = pos;
            if (!best) break;
        }
        if (best == UINT64_MAX) return false;
        waste = best;
        return true;
    }

    // Snapshot replay restores device offsets, including holes between live slices.
    bool ReserveAt(uint64_t offset, uint64_t size) {
        if (!size || offset > total_size_ || size > total_size_ - offset) return false;
        for (size_t i = 0; i < free_blocks_.size(); ++i) {
            const Block block = free_blocks_[i];
            if (offset < block.offset) return false;
            const uint64_t end = block.offset + block.size;
            if (offset + size > end) continue;
            const uint64_t left = offset - block.offset, right = end - (offset + size);
            if (left) {
                free_blocks_[i].size = left;
                if (right) free_blocks_.insert(free_blocks_.begin() + i + 1, Block{offset + size, right});
            } else if (right) {
                free_blocks_[i] = {offset + size, right};
            } else {
                free_blocks_.erase(free_blocks_.begin() + i);
            }
            used_bytes_ += size;
            return true;
        }
        return false;
    }

    // Best-fit aligned allocation. Splits any leading alignment padding back into the
    // free list so Free() only ever needs the exact (offset, size) returned here.
    bool Alloc(uint64_t size, uint64_t align, uint64_t* out_offset) {
        if (size == 0 || out_offset == nullptr) return false;
        if (align == 0) align = 1;
        const uint64_t align_mask = align - 1ull;
        size_t best_idx = free_blocks_.size();
        uint64_t best_waste = UINT64_MAX;
        uint64_t best_aligned = 0;
        for (size_t i = 0; i < free_blocks_.size(); ++i) {
            const auto& b = free_blocks_[i];
            const uint64_t aligned = (b.offset + align_mask) & ~align_mask;
            if (aligned < b.offset) continue;
            const uint64_t pad = aligned - b.offset;
            if (b.size < pad || (b.size - pad) < size) continue;
            const uint64_t rem = b.size - pad - size;
            if (rem < best_waste) {
                best_waste = rem;
                best_idx = i;
                best_aligned = aligned;
                if (rem == 0 && pad == 0) break;
            }
        }
        if (best_idx == free_blocks_.size()) return false;
        const Block orig = free_blocks_[best_idx];
        const uint64_t pad = best_aligned - orig.offset;
        const uint64_t tail_off = best_aligned + size;
        const uint64_t tail_sz = (orig.offset + orig.size) - tail_off;
        if (pad > 0 && tail_sz > 0) {
            free_blocks_[best_idx] = {orig.offset, pad};
            free_blocks_.insert(free_blocks_.begin() + static_cast<ptrdiff_t>(best_idx + 1),
                                {tail_off, tail_sz});
        } else if (pad > 0) {
            free_blocks_[best_idx] = {orig.offset, pad};
        } else if (tail_sz > 0) {
            free_blocks_[best_idx] = {tail_off, tail_sz};
        } else {
            free_blocks_.erase(free_blocks_.begin() + static_cast<ptrdiff_t>(best_idx));
        }
        used_bytes_ += size;
        *out_offset = best_aligned;
        return true;
    }

    // Best-fit aligned allocation restricted to [0, max_end). Ensures a tighter hole
    // above max_end (e.g. a top-down jumbo reserve) never masks a fitting block below max_end.
    bool AllocBelow(uint64_t size, uint64_t align, uint64_t max_end, uint64_t* out_offset) {
        if (size == 0 || out_offset == nullptr || max_end < size) return false;
        if (align == 0) align = 1;
        const uint64_t align_mask = align - 1ull;
        size_t best_idx = free_blocks_.size();
        uint64_t best_waste = UINT64_MAX;
        uint64_t best_aligned = 0;
        for (size_t i = 0; i < free_blocks_.size(); ++i) {
            const auto& b = free_blocks_[i];
            if (b.offset >= max_end) break;
            const uint64_t aligned = (b.offset + align_mask) & ~align_mask;
            if (aligned < b.offset) continue;
            const uint64_t pad = aligned - b.offset;
            if (b.size < pad || (b.size - pad) < size) continue;
            if (aligned + size > max_end) continue;
            const uint64_t eff_end = (b.offset + b.size < max_end) ? (b.offset + b.size) : max_end;
            const uint64_t rem = eff_end - (aligned + size);
            if (rem < best_waste) {
                best_waste = rem;
                best_idx = i;
                best_aligned = aligned;
                if (rem == 0 && pad == 0) break;
            }
        }
        if (best_idx == free_blocks_.size()) return false;
        const Block orig = free_blocks_[best_idx];
        const uint64_t pad = best_aligned - orig.offset;
        const uint64_t tail_off = best_aligned + size;
        const uint64_t tail_sz = (orig.offset + orig.size) - tail_off;
        if (pad > 0 && tail_sz > 0) {
            free_blocks_[best_idx] = {orig.offset, pad};
            free_blocks_.insert(free_blocks_.begin() + static_cast<ptrdiff_t>(best_idx + 1),
                                {tail_off, tail_sz});
        } else if (pad > 0) {
            free_blocks_[best_idx] = {orig.offset, pad};
        } else if (tail_sz > 0) {
            free_blocks_[best_idx] = {tail_off, tail_sz};
        } else {
            free_blocks_.erase(free_blocks_.begin() + static_cast<ptrdiff_t>(best_idx));
        }
        used_bytes_ += size;
        *out_offset = best_aligned;
        return true;
    }

    // High-address aligned allocation (top-down from the highest fitting free block).
    // Placing large transient read-only allocations at the top of a shared arena keeps
    // them disjoint from bottom-up persistent allocations so area transitions coalesce cleanly.
    bool AllocTop(uint64_t size, uint64_t align, uint64_t* out_offset) {
        if (size == 0 || out_offset == nullptr) return false;
        if (align == 0) align = 1;
        const uint64_t align_mask = align - 1ull;
        for (size_t i = free_blocks_.size(); i > 0; --i) {
            const size_t idx = i - 1u;
            const Block orig = free_blocks_[idx];
            if (orig.size < size) continue;
            const uint64_t end = orig.offset + orig.size;
            const uint64_t aligned = (end - size) & ~align_mask;
            if (aligned < orig.offset) continue;
            const uint64_t pad = aligned - orig.offset;
            const uint64_t tail_off = aligned + size;
            const uint64_t tail_sz = end - tail_off;
            if (pad > 0 && tail_sz > 0) {
                free_blocks_[idx] = {orig.offset, pad};
                free_blocks_.insert(free_blocks_.begin() + static_cast<ptrdiff_t>(idx + 1),
                                    {tail_off, tail_sz});
            } else if (pad > 0) {
                free_blocks_[idx] = {orig.offset, pad};
            } else if (tail_sz > 0) {
                free_blocks_[idx] = {tail_off, tail_sz};
            } else {
                free_blocks_.erase(free_blocks_.begin() + static_cast<ptrdiff_t>(idx));
            }
            used_bytes_ += size;
            *out_offset = aligned;
            return true;
        }
        return false;
    }

    void Free(uint64_t offset, uint64_t size) {
        if (size == 0) return;
        used_bytes_ = (used_bytes_ >= size) ? (used_bytes_ - size) : 0;
        size_t lo = 0, hi = free_blocks_.size();
        while (lo < hi) {
            const size_t mid = lo + ((hi - lo) >> 1);
            if (free_blocks_[mid].offset < offset) lo = mid + 1;
            else hi = mid;
        }
        const bool merge_prev = (lo > 0 && free_blocks_[lo - 1].offset + free_blocks_[lo - 1].size == offset);
        const bool merge_next = (lo < free_blocks_.size() && offset + size == free_blocks_[lo].offset);
        if (merge_prev && merge_next) {
            free_blocks_[lo - 1].size += size + free_blocks_[lo].size;
            free_blocks_.erase(free_blocks_.begin() + static_cast<ptrdiff_t>(lo));
        } else if (merge_prev) {
            free_blocks_[lo - 1].size += size;
        } else if (merge_next) {
            free_blocks_[lo].offset = offset;
            free_blocks_[lo].size += size;
        } else {
            free_blocks_.insert(free_blocks_.begin() + static_cast<ptrdiff_t>(lo), {offset, size});
        }
    }

    uint64_t TotalSize() const { return total_size_; }
    uint64_t UsedBytes() const { return used_bytes_; }
    uint64_t FreeBytes() const { return total_size_ >= used_bytes_ ? (total_size_ - used_bytes_) : 0; }
    size_t FreeBlockCount() const { return free_blocks_.size(); }

    // Returns true if [off, off + len) lies entirely within a single coalesced free block.
    bool IsRangeCompletelyFree(uint64_t off, uint64_t len) const {
        if (len == 0) return true;
        if (off > total_size_ || len > total_size_ - off) return false;
        size_t lo = 0, hi = free_blocks_.size();
        while (lo < hi) {
            const size_t mid = lo + ((hi - lo) >> 1);
            if (free_blocks_[mid].offset <= off) lo = mid + 1;
            else hi = mid;
        }
        if (lo == 0) return false;
        const Block& b = free_blocks_[lo - 1u];
        return b.offset <= off && (off + len) <= (b.offset + b.size);
    }

private:
    uint64_t total_size_ = 0;
    uint64_t used_bytes_ = 0;
    std::vector<Block> free_blocks_;
};

} // namespace mariachii::gpu
