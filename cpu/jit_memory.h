// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <pthread.h>

#ifndef MARIACHII_HOST_BUILD
#include <ps5platform/exec.h>
#include <ps5platform/shm.h>
#endif

namespace mariachii::cpu {

struct JitSlice {
    uint8_t* rw = nullptr;
    uint8_t* rx = nullptr;
    size_t offset = 0;
    size_t capacity = 0;
};

// PS5 dual-alias JIT code cache shared across all 4 guest cores:
// - One RX mapping (128 MiB) executed by all cores
// - One RW alias mapping written by the compiler
// - Lock-free atomic guest_pc -> rx_code hash table for ~3 ns block dispatch
class JitMemory {
public:
    static constexpr size_t kDefaultCacheSize = 64ull * 1024 * 1024; // 64 MiB shared cache
    static constexpr size_t kTableCapacity = 2097152;                // power of 2 (2M blocks)

    JitMemory() = default;
    ~JitMemory();

    JitMemory(const JitMemory&) = delete;
    JitMemory& operator=(const JitMemory&) = delete;

    bool Init(size_t cache_bytes = kDefaultCacheSize, bool allocate_lookup_table = true);
    void Shutdown();

    // Optional callback invoked when PS5 lazy direct-memory commit fails due to transient DM pressure.
    using DmReclaimHook = void (*)(void*, bool begin);
    void SetDmReclaimHook(DmReclaimHook hook, void* user) {
        dm_reclaim_hook_ = hook;
        dm_reclaim_user_ = user;
    }

    // Reserves a writable/executable slice (16-byte aligned).
    JitSlice Reserve(size_t max_bytes);

    // Commits actual bytes emitted from a slice (advances write cursor when sequential).
    void Commit(const JitSlice& slice, size_t used_bytes);

    // Converts a writable pointer inside rw_base_ to its executable RX counterpart.
    uint8_t* ToRx(const uint8_t* rw_ptr) const {
        return rx_base_ + (rw_ptr - rw_base_);
    }
    uint8_t* ToRw(const uint8_t* rx_ptr) const {
        return rw_base_ + (rx_ptr - rx_base_);
    }

    // Lock-free lookup & publish in the shared guest_pc -> rx_ptr table.
    void* Lookup(uint64_t guest_pc) const;
    bool Publish(uint64_t guest_pc, void* rx_ptr);
    void NotePublishedBlock() { published_blocks_.fetch_add(1, std::memory_order_relaxed); }

    // Quiesced-only reclamation: clears the non-flat lookup table (if dirty), rewinds
    // write_offset_ to `reset_offset` (inside Chunk 0, preserving Page 0 + trampoline),
    // and decommits Direct Memory chunks above the first 4 MiB chunk back to PS5 OS.
    // Returns bytes decommitted/reclaimed.
    size_t ResetAndDecommitAfterFirstChunk(size_t reset_offset);

    bool IsLazyVrange() const { return lazy_vrange_; }
    size_t UsedBytes() const { return write_offset_.load(std::memory_order_relaxed); }
    size_t CommittedBytes() const { return committed_bytes_.load(std::memory_order_relaxed); }
    size_t TotalBytes() const { return cache_size_; }
    const uint8_t* RxBase() const { return rx_base_; }
    uint64_t PublishedBlocks() const { return published_blocks_.load(std::memory_order_relaxed); }

private:
    struct Entry {
        std::atomic<uint64_t> pc{0};
        std::atomic<void*> code{nullptr};
    };

    static size_t HashPc(uint64_t pc) {
        pc >>= 2; // A64 instructions are 4-byte aligned
        pc ^= pc >> 33;
        pc *= 0xff51afd7ed558ccdull;
        pc ^= pc >> 33;
        return static_cast<size_t>(pc) & (kTableCapacity - 1);
    }

    static constexpr size_t kLazyChunkBytes = 4ull * 1024 * 1024; // 4 MiB lazy direct-memory commit chunks

    bool EnsureCommitted(size_t needed_bytes);

#ifndef MARIACHII_HOST_BUILD
    ps5_exec_region exec_region_{};
#endif
    bool lazy_vrange_ = false;
    uint8_t* rx_base_ = nullptr;
    uint8_t* rw_base_ = nullptr;
    size_t cache_size_ = 0;

    std::atomic<size_t> committed_bytes_{0};
    pthread_mutex_t commit_mtx_ = PTHREAD_MUTEX_INITIALIZER;
    std::atomic<size_t> write_offset_{0};
    std::atomic<uint64_t> published_blocks_{0};
    Entry* table_ = nullptr;
    bool table_mmapped_ = false;
    std::atomic<bool> table_dirty_{false};
    DmReclaimHook dm_reclaim_hook_ = nullptr;
    void* dm_reclaim_user_ = nullptr;
    bool initialized_ = false;
};

} // namespace mariachii::cpu
