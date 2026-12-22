// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "jit_memory.h"
#include "platform/ps5/log.h"

#ifndef MARIACHII_HOST_BUILD
#include "platform/memory_account.h"
#include <ps5platform/kernel.h>
#endif
#include <sys/mman.h>

#include <cstring>
#include <new>
#include <unistd.h>

namespace mariachii::cpu {

JitMemory::~JitMemory() {
    Shutdown();
}

bool JitMemory::Init(size_t cache_bytes, bool allocate_lookup_table) {
    if (initialized_) {
        return true;
    }

    // Align cache size to 64 KiB. Prefer lazy on-demand backing (ps5_vrange_reserve +
    // ps5_vrange_commit RWX in 4 MiB chunks) so a 512 MiB JIT reservation only consumes
    // the ~80-120 MiB actually emitted, leaving ~400 MiB more direct memory for TextureCache.
    cache_bytes = (cache_bytes + 0xffffull) & ~0xffffull;
    lazy_vrange_ = false;
    committed_bytes_.store(0, std::memory_order_relaxed);

#ifdef MARIACHII_HOST_BUILD
    void* vbase = mmap(nullptr, cache_bytes, PROT_READ | PROT_WRITE | PROT_EXEC,
                       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (vbase == MAP_FAILED || vbase == nullptr) {
        platform::Log("jit_mem: host mmap(%zu, RWX) failed", cache_bytes);
        return false;
    }
    rx_base_ = static_cast<uint8_t*>(vbase);
    rw_base_ = static_cast<uint8_t*>(vbase);
    cache_size_ = cache_bytes;
    committed_bytes_.store(cache_size_, std::memory_order_release);
#else
    for (size_t try_vbytes = cache_bytes; try_vbytes >= 65536u;) {
        void* vbase = nullptr;
        if (ps5_vrange_reserve(try_vbytes, nullptr, 65536, &vbase) == 0 && vbase != nullptr) {
            const size_t init_chunk = try_vbytes < kLazyChunkBytes ? try_vbytes : kLazyChunkBytes;
            if (ps5_vrange_commit(vbase, init_chunk, PS5_SHM_READ | PS5_SHM_WRITE | PS5_SHM_EXEC) == 0) {
                rx_base_ = static_cast<uint8_t*>(vbase);
                rw_base_ = static_cast<uint8_t*>(vbase);
                cache_size_ = try_vbytes;
                committed_bytes_.store(init_chunk, std::memory_order_release);
                lazy_vrange_ = true;
                break;
            }
            ps5_vrange_release(vbase, try_vbytes);
        }
        if (try_vbytes <= 256ull * 1024 * 1024) break;
        try_vbytes >>= 1;
    }

    if (!lazy_vrange_) {
        // Firmware 13.60+ forbids direct-memory execute, requiring JIT shared memory from the title's
        // 1 GiB flexible pool (param.json kernel.flexibleMemorySize). Step down cleanly if needed.
        const size_t min_bytes = cache_bytes < (64ull * 1024 * 1024) ? cache_bytes : (64ull * 1024 * 1024);
        size_t try_bytes = cache_bytes;
        int rc = -1;
        for (;;) {
            ps5_exec_request req{};
            req.bytes = try_bytes;
            req.flags = PS5_EXEC_DUAL_VIEW;
            rc = ps5_exec_alloc(&req, &exec_region_);
            if (rc == 0 && exec_region_.base != nullptr && exec_region_.write_view != nullptr) {
                break;
            }
            exec_region_ = {};
            if (try_bytes <= min_bytes) break;
            if (try_bytes > 256ull * 1024 * 1024) {
                try_bytes -= 128ull * 1024 * 1024;
            } else {
                try_bytes >>= 1;
            }
            if (try_bytes < min_bytes) try_bytes = min_bytes;
        }
        if (rc != 0 || exec_region_.base == nullptr || exec_region_.write_view == nullptr) {
            platform::Log("jit_mem: ps5_exec_alloc(%zu, DUAL_VIEW) failed: 0x%x", cache_bytes, rc);
            return false;
        }
        rx_base_ = static_cast<uint8_t*>(exec_region_.base);
        rw_base_ = static_cast<uint8_t*>(exec_region_.write_view);
        cache_size_ = exec_region_.bytes;
        committed_bytes_.store(cache_size_, std::memory_order_release);
    }
#endif

    if (allocate_lookup_table) {
        // Demand-paged anonymous mapping: 0 Direct Memory, and 0 Flexible Memory touched
        // for titles whose code falls inside A64Jit's flat_table_ window.
        void* tm = mmap(nullptr, kTableCapacity * sizeof(Entry), PROT_READ | PROT_WRITE,
                        MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (tm != MAP_FAILED && tm != nullptr) {
            table_ = static_cast<Entry*>(tm);
            table_mmapped_ = true;
        } else {
            table_ = new (std::nothrow) Entry[kTableCapacity];
            table_mmapped_ = false;
        }
        if (table_ == nullptr) {
            Shutdown();
            return false;
        }
    } else {
        table_ = nullptr;
        table_mmapped_ = false;
    }

    write_offset_.store(0, std::memory_order_relaxed);
    published_blocks_.store(0, std::memory_order_relaxed);
    table_dirty_.store(false, std::memory_order_relaxed);
    initialized_ = true;
#ifndef MARIACHII_HOST_BUILD
    platform::MemoryAccount::AddPoolBytes(platform::MemPool::JitReserved,
        static_cast<int64_t>(cache_size_) * (rx_base_ == rw_base_ ? 1 : 2));
    platform::MemoryAccount::AddPoolBytes(lazy_vrange_ ? platform::MemPool::JitDirect : platform::MemPool::JitFlex,
        static_cast<int64_t>(committed_bytes_.load(std::memory_order_relaxed)));
#endif

    platform::Log("jit_mem: init OK | shared cache=%.1f MiB (%s, committed=%.1f MiB) | rx=%p | rw=%p",
                  static_cast<double>(cache_size_) / (1024.0 * 1024.0),
                  lazy_vrange_ ? "lazy-on-demand" : "eager-dual-view",
                  static_cast<double>(committed_bytes_.load(std::memory_order_relaxed)) / (1024.0 * 1024.0),
                  rx_base_, rw_base_);
    return true;
}

void JitMemory::Shutdown() {
    if (table_ != nullptr) {
        if (table_mmapped_) {
            munmap(table_, kTableCapacity * sizeof(Entry));
        } else {
            delete[] table_;
        }
        table_ = nullptr;
        table_mmapped_ = false;
    }

#ifdef MARIACHII_HOST_BUILD
    if (rx_base_ != nullptr && cache_size_ > 0) {
        munmap(rx_base_, cache_size_);
    }
#else
    if (initialized_) {
        platform::MemoryAccount::AddPoolBytes(platform::MemPool::JitReserved,
            -static_cast<int64_t>(cache_size_) * (rx_base_ == rw_base_ ? 1 : 2));
        platform::MemoryAccount::AddPoolBytes(lazy_vrange_ ? platform::MemPool::JitDirect : platform::MemPool::JitFlex,
            -static_cast<int64_t>(committed_bytes_.load(std::memory_order_relaxed)));
    }
    if (lazy_vrange_ && rx_base_ != nullptr) {
        ps5_vrange_release(rx_base_, cache_size_);
        lazy_vrange_ = false;
    } else if (exec_region_.base != nullptr) {
        ps5_exec_free(&exec_region_);
        exec_region_ = {};
    }
#endif
    rw_base_ = nullptr;
    rx_base_ = nullptr;
    cache_size_ = 0;
    committed_bytes_.store(0, std::memory_order_relaxed);
    initialized_ = false;
}

bool JitMemory::EnsureCommitted(size_t needed_bytes) {
    if (needed_bytes <= committed_bytes_.load(std::memory_order_acquire)) {
        return true;
    }
#ifdef MARIACHII_HOST_BUILD
    return false;
#else
    if (!lazy_vrange_ || needed_bytes > cache_size_) {
        return false;
    }
    pthread_mutex_lock(&commit_mtx_);
    size_t cur = committed_bytes_.load(std::memory_order_relaxed);
    const size_t before = cur;
    bool ok = true;
    while (cur < needed_bytes) {
        size_t chunk = kLazyChunkBytes;
        if (cur + chunk > cache_size_) chunk = cache_size_ - cur;
        if (ps5_vrange_commit(rx_base_ + cur, chunk, PS5_SHM_READ | PS5_SHM_WRITE | PS5_SHM_EXEC) == 0) {
            cur += chunk;
            committed_bytes_.store(cur, std::memory_order_release);
            continue;
        }
        // Fragmentation / transient DM dip fallback: commit incrementally in 64 KiB slices
        // (up to at least needed_bytes, preferring 256 KiB cushion) and wait up to 3 s for background
        // DM reclaim before ever failing and halting guest threads.
        size_t req_end = (needed_bytes + 65535u) & ~size_t(65535u);
        if (req_end > cache_size_) req_end = cache_size_;
        size_t soft_end = cur + (256u * 1024u);
        if (soft_end < req_end) soft_end = req_end;
        if (soft_end > cache_size_) soft_end = cache_size_;
        bool sub_ok = true;
        bool armed_reclaim = false;
        while (cur < soft_end) {
            const size_t sub = (soft_end - cur < 65536u) ? (soft_end - cur) : 65536u;
            int rc = ps5_vrange_commit(rx_base_ + cur, sub, PS5_SHM_READ | PS5_SHM_WRITE | PS5_SHM_EXEC);
            if (rc != 0 && cur >= needed_bytes) {
                break; // Required bytes are already committed; skip optional cushion for now.
            }
            if (rc != 0 && !armed_reclaim && dm_reclaim_hook_ != nullptr) {
                armed_reclaim = true;
                dm_reclaim_hook_(dm_reclaim_user_, true);
            }
            for (uint32_t tries = 0; rc != 0 && tries < 120u; ++tries) {
                usleep(25000);
                rc = ps5_vrange_commit(rx_base_ + cur, sub, PS5_SHM_READ | PS5_SHM_WRITE | PS5_SHM_EXEC);
            }
            if (rc != 0) {
                sub_ok = false;
                break;
            }
            cur += sub;
            committed_bytes_.store(cur, std::memory_order_release);
        }
        if (armed_reclaim && dm_reclaim_hook_ != nullptr) {
            dm_reclaim_hook_(dm_reclaim_user_, false);
        }
        if (!sub_ok) {
            platform::Log("jit_mem: lazy commit failed at %zu/%zu MiB", cur >> 20, cache_size_ >> 20);
            ok = false;
            break;
        }
    }
    platform::MemoryAccount::AddPoolBytes(platform::MemPool::JitDirect, static_cast<int64_t>(cur - before));
    pthread_mutex_unlock(&commit_mtx_);
    return ok;
#endif
}

JitSlice JitMemory::Reserve(size_t max_bytes) {
    const size_t aligned = (max_bytes + 15ull) & ~15ull;
    const size_t off = write_offset_.fetch_add(aligned, std::memory_order_relaxed);
    if (off + aligned > cache_size_) {
        return {};
    }
    if (off + aligned > committed_bytes_.load(std::memory_order_acquire)) {
        if (!EnsureCommitted(off + aligned)) {
            return {};
        }
    }
    return {rw_base_ + off, rx_base_ + off, off, aligned};
}

void JitMemory::Commit(const JitSlice& slice, size_t used_bytes) {
    // Reclaim unused tail if no other allocation happened in between
    const size_t aligned_used = (used_bytes + 15ull) & ~15ull;
    if (aligned_used < slice.capacity) {
        size_t expected = slice.offset + slice.capacity;
        write_offset_.compare_exchange_strong(expected, slice.offset + aligned_used,
                                              std::memory_order_relaxed);
    }
}

void* JitMemory::Lookup(uint64_t guest_pc) const {
    if (table_ == nullptr || guest_pc == 0) {
        return nullptr;
    }
    size_t idx = HashPc(guest_pc);
    for (size_t probe = 0; probe < 64; ++probe) {
        const Entry& e = table_[(idx + probe) & (kTableCapacity - 1)];
        const uint64_t k = e.pc.load(std::memory_order_acquire);
        if (k == guest_pc) {
            return e.code.load(std::memory_order_acquire);
        }
        if (k == 0) {
            return nullptr;
        }
    }
    return nullptr;
}

bool JitMemory::Publish(uint64_t guest_pc, void* rx_ptr) {
    if (table_ == nullptr || guest_pc == 0 || rx_ptr == nullptr) {
        return false;
    }
    size_t idx = HashPc(guest_pc);
    for (size_t probe = 0; probe < 64; ++probe) {
        Entry& e = table_[(idx + probe) & (kTableCapacity - 1)];
        uint64_t expected = 0;
        if (e.pc.compare_exchange_strong(expected, guest_pc, std::memory_order_acq_rel,
                                         std::memory_order_acquire)) {
            e.code.store(rx_ptr, std::memory_order_release);
            table_dirty_.store(true, std::memory_order_relaxed);
            published_blocks_.fetch_add(1, std::memory_order_relaxed);
            return true;
        }
        if (expected == guest_pc) {
            // Another core already published this block
            return false;
        }
    }
    return false;
}

size_t JitMemory::ResetAndDecommitAfterFirstChunk(size_t reset_offset) {
    if (!initialized_ || rx_base_ == nullptr) return 0u;
    const size_t aligned_reset = (reset_offset + 15ull) & ~15ull;
    const size_t keep = (cache_size_ < kLazyChunkBytes) ? cache_size_ : kLazyChunkBytes;
    if (aligned_reset > keep) return 0u;

    pthread_mutex_lock(&commit_mtx_);
    if (table_ != nullptr && table_dirty_.exchange(false, std::memory_order_acq_rel)) {
        for (size_t i = 0; i < kTableCapacity; ++i) {
            table_[i].pc.store(0, std::memory_order_relaxed);
            table_[i].code.store(nullptr, std::memory_order_relaxed);
        }
    }
    const size_t prev_used = write_offset_.exchange(aligned_reset, std::memory_order_acq_rel);
    (void)prev_used;
    published_blocks_.store(0u, std::memory_order_relaxed);
    size_t freed = 0u;
#ifdef MARIACHII_HOST_BUILD
    if (prev_used > keep) {
        const size_t adv_len = ((prev_used - keep) + 4095ull) & ~4095ull;
        const size_t max_len = (cache_size_ > keep) ? (cache_size_ - keep) : 0u;
        const size_t len = (adv_len < max_len) ? adv_len : max_len;
        if (len > 0u) {
            (void)madvise(rx_base_ + keep, len, MADV_DONTNEED);
        }
    }
    freed = (prev_used > aligned_reset) ? (prev_used - aligned_reset) : 0u;
#else
    if (lazy_vrange_) {
        const size_t cur = committed_bytes_.load(std::memory_order_relaxed);
        if (cur > keep) {
            const size_t decommit_bytes = cur - keep;
            if (ps5_vrange_decommit(rx_base_ + keep, decommit_bytes) == 0) {
                committed_bytes_.store(keep, std::memory_order_release);
                platform::MemoryAccount::AddPoolBytes(
                    platform::MemPool::JitDirect, -static_cast<int64_t>(decommit_bytes));
                freed = decommit_bytes;
            }
        }
    }
#endif
    pthread_mutex_unlock(&commit_mtx_);
    return freed;
}

} // namespace mariachii::cpu
