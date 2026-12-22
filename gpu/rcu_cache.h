// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace mariachii::gpu {

struct RcuBufferEntry {
    uint64_t guest_gpu_va = 0; // key (0 = empty)
    uint64_t host_gpu_va = 0;
    uint32_t size = 0;
    uint32_t generation = 0;
};

struct RcuTextureEntry {
    uint64_t guest_gpu_va = 0; // key (0 = empty)
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t format = 0;
    uint32_t tic_index = 0;
    uint8_t descriptor[32]{};  // pre-baked RADV VK_EXT_descriptor_buffer image descriptor
};

// Immutable open-addressed hash table snapshot read lock-free by Stage 2 CCX-1 workers.
// Zero mutexes, zero atomic refcounts per draw.
template <typename Entry, size_t Capacity = 4096>
class RcuTable {
public:
    static_assert((Capacity & (Capacity - 1)) == 0, "Capacity must be power of 2");

    struct Snapshot {
        Entry slots[Capacity]{};
        uint32_t count = 0;
        uint64_t epoch = 0;

        const Entry* Find(uint64_t key) const {
            if (key == 0) return nullptr;
            size_t idx = Hash(key);
            for (size_t probe = 0; probe < 32; ++probe) {
                const Entry& e = slots[(idx + probe) & (Capacity - 1)];
                if (e.guest_gpu_va == key) return &e;
                if (e.guest_gpu_va == 0) return nullptr;
            }
            return nullptr;
        }
    };

    RcuTable() {
        active_idx_ = 0;
        published_.store(&buffers_[0], std::memory_order_relaxed);
    }

    // Stage 2 workers: single acquire load, completely lock-free!
    const Snapshot* AcquireSnapshot() const {
        return published_.load(std::memory_order_acquire);
    }

    // Stage 1 (single writer): upserts entry into the back snapshot.
    bool InsertStaging(const Entry& entry) {
        if (entry.guest_gpu_va == 0) return false;
        Snapshot& dst = buffers_[active_idx_ ^ 1u];
        size_t idx = Hash(entry.guest_gpu_va);
        for (size_t probe = 0; probe < 32; ++probe) {
            Entry& slot = dst.slots[(idx + probe) & (Capacity - 1)];
            if (slot.guest_gpu_va == 0) {
                slot = entry;
                ++dst.count;
                return true;
            }
            if (slot.guest_gpu_va == entry.guest_gpu_va) {
                slot = entry;
                return true;
            }
        }
        return false;
    }

    // Stage 1: begins a new staging copy from the currently published snapshot.
    void BeginUpdate() {
        const Snapshot& src = buffers_[active_idx_];
        Snapshot& dst = buffers_[active_idx_ ^ 1u];
        std::memcpy(&dst, &src, sizeof(Snapshot));
        dst.epoch = src.epoch + 1;
    }

    // Stage 1: atomically swaps the new snapshot live for all Stage 2 workers.
    void Publish() {
        active_idx_ ^= 1u;
        published_.store(&buffers_[active_idx_], std::memory_order_release);
    }

private:
    static size_t Hash(uint64_t key) {
        key ^= key >> 33;
        key *= 0xff51afd7ed558ccdull;
        key ^= key >> 33;
        return static_cast<size_t>(key) & (Capacity - 1);
    }

    Snapshot buffers_[2]{};
    uint32_t active_idx_ = 0;
    std::atomic<const Snapshot*> published_{nullptr};
};

using RcuBufferCache = RcuTable<RcuBufferEntry, 4096>;
using RcuTextureCache = RcuTable<RcuTextureEntry, 4096>;

} // namespace mariachii::gpu
