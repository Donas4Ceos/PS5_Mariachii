// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "memory/packed_slab.h"
#include "platform/memory_account.h"
#include "platform/ps5/log.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <pthread.h>
#include <time.h>
#include <vector>

namespace mariachii::memory {

constexpr size_t kGuestPageSize = 4096;
constexpr size_t kKernelPageSize = 16384;
constexpr size_t kUnitSize = 65536; // 64 KiB PS5 direct-memory unit
constexpr size_t kUnitShift = 16;

constexpr size_t kGuestDramSize = 24ull * 1024 * 1024 * 1024; // 24 GiB virtual backing (zero DM until touched)
constexpr size_t kTotalUnits = kGuestDramSize / kUnitSize;    // 393,216 units
constexpr size_t kTotalPages = kGuestDramSize / kGuestPageSize; // 6,291,456 pages
constexpr size_t kFastmemSize = 256ull * 1024 * 1024 * 1024;  // 256 GiB (38-bit VA)

enum class UnitState : uint64_t {
    Unbacked = 0,
    Warm = 1,
    Parked = 2,
    Packed = 3,
};

struct FaultStats {
    uint64_t backing_faults = 0;
    uint64_t rewarm_faults = 0;
    uint64_t unpack_faults = 0;
    uint64_t packed_units = 0;
    uint64_t packed_zero_units = 0;
    uint64_t packed_swap_units = 0;
    uint64_t packed_clean_ro_units = 0;
    uint64_t packed_bytes = 0;
    uint64_t compacted_blocks = 0;
    uint32_t dm_free_subunits = 0;
    uint64_t stock_hits = 0;
    uint64_t stock_misses = 0;
    uint64_t total_fault_ns = 0;
    uint64_t max_fault_ns = 0;
    // Cumulative, overlapping durations. Lazy reads are a subset of synchronous swap reads.
    uint64_t signal_ns = 0, pin_ns = 0, lazy_ns = 0, swap_ns = 0, lazy_swap_ns = 0, writes_ns = 0;
    uint64_t lock_ns = 0, map_ns = 0, alloc_ns = 0, decomp_ns = 0;
    uint64_t swap_reads = 0, swap_writes = 0, lazy_reads = 0;
    uint64_t prefetch_warmed = 0, prefetch_useful = 0, prefetch_wasted = 0;
    uint64_t prefetch_enqueued = 0, prefetch_coalesced = 0, prefetch_cancelled = 0;
    uint64_t prefetch_preempted = 0, prefetch_throttled = 0;
};

// Lock-free atomic dirty-page bitmap (1 bit per 4 KiB guest page).
class DirtyBitmap {
public:
    static constexpr size_t kWordCount = kTotalPages / 64;

    void ClearAll();
    void MarkRange(uint64_t guest_offset, size_t size);
    bool ConsumeRange(uint64_t guest_offset, size_t size);
    bool IsPageDirty(size_t page_index) const;

private:
    std::atomic<uint64_t> words_[kWordCount]{};
};

// PS5-native 64 KiB touch-backed guest memory with:
// - Per-unit 64-bit atomic lock & state (zero global trim mutex)
// - Background zero-unit stock helper thread (512 pre-zeroed 64 KiB units)
// - Parked cooling (sceKernelReserveVirtualRange fixed) + ~2 us re-warming
// - 256 GiB 16 KiB-aligned fastmem virtual window
// - Lock-free atomic dirty-page bitmap
class GuestMemory {
public:
    GuestMemory() = default;
    ~GuestMemory();

    GuestMemory(const GuestMemory&) = delete;
    GuestMemory& operator=(const GuestMemory&) = delete;

    bool Init();
    void Shutdown();

    uint8_t* BackingBase() const { return backing_base_; }
    uint8_t* FastmemBase() const { return fastmem_base_; }

    struct WarmTimings {
        uint64_t lock_ns = 0, alloc_ns = 0, map_ns = 0, swap_ns = 0, unpack_ns = 0;
        uint32_t swap_units = 0, fallback_units = 0, overwritten = 0;
    };
    // Ensures unit is backed and warm (can also be triggered transparently via SIGSEGV).
    // When fastmem_gva != 0, maps fastmem_base_ + fastmem_gva atomically under the same unit lock.
    bool EnsureWarm(size_t unit_index, uint64_t fastmem_gva = 0, WarmTimings* timings = nullptr);

    // Parks a contiguous batch of warm units [first_unit, first_unit + count).
    // Returns number of units successfully parked.
    size_t CoolRange(size_t first_unit, size_t count);

    // Maps a single guest backing unit into the fastmem window at guest_va (64 KiB aligned).
    bool MapFastmemUnit(uint64_t guest_va, size_t unit_index);

    // Atomically pins unit_index (refcounted) before warming and mapping both src_gva and dst_gva
    // under the unit lock so the packer/compactor can never park, pack, or relocate it mid-alias.
    bool PinAndAliasUnit(size_t unit_index, uint64_t src_gva, uint64_t dst_gva);

    // Refcounted pin keeping a unit resident at its current physical Direct Memory address while
    // hardware-aliased. Kept separate from park_sec_ so EnsureWarm / packer cooldowns never clear it.
    bool IsUnitPinned(size_t unit_index) const {
        return pin_count_ != nullptr && unit_index < kTotalUnits &&
               pin_count_[unit_index].load(std::memory_order_acquire) != 0u;
    }
    void PinUnit(size_t unit_index) {
        if (pin_count_ != nullptr && unit_index < kTotalUnits) {
            const uint64_t w = LockUnit(unit_index);
            const uint16_t cur = pin_count_[unit_index].load(std::memory_order_relaxed);
            if (cur < UINT16_MAX) {
                pin_count_[unit_index].store(static_cast<uint16_t>(cur + 1u), std::memory_order_release);
            }
            UnlockUnit(unit_index, w);
        }
    }
    void UnpinUnit(size_t unit_index) {
        if (pin_count_ != nullptr && unit_index < kTotalUnits) {
            const uint64_t w = LockUnit(unit_index);
            const uint16_t cur = pin_count_[unit_index].load(std::memory_order_relaxed);
            if (cur > 0u && cur < UINT16_MAX) {
                pin_count_[unit_index].store(static_cast<uint16_t>(cur - 1u), std::memory_order_release);
            }
            UnlockUnit(unit_index, w);
        }
    }

    // Reserves over a released fastmem VA range [guest_va, guest_va + size) so reused units never alias old VAs.
    bool ReserveFastmemRange(uint64_t guest_va, size_t size);

    // Ensures every lazy-heap unit covering [guest_va, guest_va + size) is warm before a host syscall (pread/pwrite).
    bool EnsureFastmemRangeResident(uint64_t guest_va, size_t size);

    // Per-range refcounted pin handle for host I/O syscalls (pread/pwrite into guest fastmem).
    struct HostIoPin {
        struct Span {
            size_t first_unit = 0;
            size_t count = 0;
        };
        static constexpr size_t kInlineSpans = 16;
        WarmTimings timings{};
        size_t first_unit = 0;
        size_t count = 0;
        size_t span_count = 0;
        Span spans[kInlineSpans]{};
        std::vector<Span> overflow_spans;
    };
    // Pins and warms only the lazy-heap units overlapping [guest_va, guest_va + size) so the
    // packer/compactor never unmaps the active I/O buffer while staying unblocked on all other
    // units (avoiding deadlock when warming enters AllocateDirectUnitFallback under OOM).
    // Leaves *out_pin empty on failure; always pair with EndHostIoRange(*out_pin).
    bool BeginHostIoRange(uint64_t guest_va, size_t size, HostIoPin* out_pin);
    void EndHostIoRange(const HostIoPin& pin);

    // Advisory only. WriteStagedHostIo rechecks residency under the per-unit lock.
    bool HasPackedOverwrite(uint64_t guest_va, size_t size) const;
    // Source must be private, non-guest storage containing exactly the bytes successfully read.
    // Returns the committed prefix. Partial units preserve every byte outside the write.
    size_t WriteStagedHostIo(uint64_t guest_va, const uint8_t* src, size_t actual_size,
                             WarmTimings* timings = nullptr);

    // Pin/unpin packer parking while host I/O syscalls touch guest fastmem buffers.
    // Dekker-style seq_cst handshake with a PTHREAD_PRIO_INHERIT slow-path mutex so a prio-600
    // guest I/O thread boosts the prio-720 packer instead of spinning on sched_yield().
    void BeginHostIo() {
        host_io_active_.fetch_add(1u, std::memory_order_seq_cst);
        if (packer_parking_.load(std::memory_order_seq_cst) != 0u) {
            platform::ScopedStallNote note(platform::StallWaitKind::HostIoWait);
            pthread_mutex_lock(&park_io_mtx_);
            pthread_mutex_unlock(&park_io_mtx_);
        }
    }
    void EndHostIo() { host_io_active_.fetch_sub(1u, std::memory_order_acq_rel); }

    UnitState GetUnitState(size_t unit_index) const;
    // Debug server helpers over the lazy heap; only resident (Warm) units are read, nothing is faulted in.
    size_t DebugPeek(uint64_t guest_va, uint8_t* out, size_t len) const;
    size_t DebugPoke(uint64_t guest_va, const uint8_t* src, size_t len);
    size_t DebugScanF32(float lo, float hi, float ratio1, float ratio2, uint64_t* out_vas, size_t max_hits) const;
    int64_t GetUnitPhysical(size_t unit_index) const;

    DirtyBitmap& DirtyPages() { return dirty_bitmap_; }
    FaultStats GetFaultStats() const;
    void ResetFaultStats();

    // Signal handler entry point (called from SIGSEGV handler).
    bool HandleFault(void* fault_addr);

    // Zero-fault read of a guest fastmem range without unpacking Packed/Parked units to Direct Memory.
    // Returns fastmem_ptr directly (zero-copy) if all units are already Warm, else copies/decompresses
    // into dst_buf (in parallel across pfor workers when >= 16 units) and returns dst_buf.
    const uint8_t* ReadFastmemNoUnpack(const uint8_t* fastmem_ptr, size_t len,
                                       uint8_t* dst_buf, size_t dst_cap,
                                       platform::GuestParallelForFn pfor, void* pctx);

    // Marks whole interior unpinned 64 KiB lazy-heap units overlapping an uploaded texture's
    // guest fastmem range so PackWorkerLoop prioritizes cooling and packing them first.
    void CoolUploadedTextureFastmem(const uint8_t* fastmem_ptr, size_t len);

    // src_off identifies the complete underlying 64 KiB page, even on split reads.
    // Only uninterrupted reads from private staging can produce a discard candidate.
    // A pin prevents remapping but does not exclude guest or GPU stores.
    void NoteCleanRoRead(uint64_t guest_va, size_t bytes, int src_fd, uint64_t generation,
                         uint64_t src_off, const uint8_t* data, const char* src_path = nullptr);
    void NoteUntrackedRead(size_t bytes, bool stage_busy) {
        if (stage_busy) {
            residency_.ro_unavailable.fetch_add(1, std::memory_order_relaxed);
            residency_.ro_stage_busy.fetch_add(1, std::memory_order_relaxed);
        } else {
            residency_.ro_no_source.fetch_add(bytes, std::memory_order_relaxed);
        }
    }

    // Registers the primary lazy touch-on-demand fastmem range (slot 0, e.g. Horizon guest heap).
    void SetLazyFastmemRange(uint64_t guest_va, uint64_t size, size_t first_backing_unit);
    // Registers an additional disjoint lazy touch-on-demand fastmem range (e.g. multi-GiB svcMapPhysicalMemory).
    bool AddLazyFastmemRange(uint64_t guest_va, uint64_t size, size_t first_backing_unit);
    // Updates or removes an additional lazy fastmem range (exact, tail shrink, or split) and releases unmapped units.
    bool RemoveLazyFastmemSubrange(uint64_t guest_va, uint64_t size,
                                   size_t* out_released_first = nullptr, size_t* out_released_count = nullptr);
    // Releases backing/DM/packed state for a range of unmapped lazy units so they can be reused zeroed.
    void ReleaseLazyUnits(size_t first_unit, size_t count);

    // 0 = Auto (Smart Boot/Race), 1 = Aggressive (Base PS5), 2 = Off
    void SetPackerMode(uint32_t mode) { packer_mode_.store(mode, std::memory_order_release); }
    uint32_t PackedMiB() const {
        return static_cast<uint32_t>((packed_units_.load(std::memory_order_relaxed) * kUnitSize) >> 20);
    }
    uint64_t PackedDmBytes() const {
        return packed_dm_bytes_.load(std::memory_order_relaxed);
    }

    // Loading-screen / map-change full reclaim: expires old-map unpack cooldowns and runs
    // unthrottled in-RAM Zstd packing + 2 MiB DmBlock compaction until the new 3D scene begins.
    void BeginSceneTransitionReclaim();
    void EndSceneTransitionReclaim();
    void SetSteadyRendering(bool steady) { steady_rendering_.store(steady, std::memory_order_relaxed); }

    // External Direct Memory waiter (e.g. JIT code-cache lazy commit) requesting immediate
    // release of stocked/trapped 64 KiB DM sub-units and emergency compaction back to PS5 OS DM.
    void BeginExternalDmWait() { external_dm_waiters_.fetch_add(1u, std::memory_order_acq_rel); }
    void EndExternalDmWait() { external_dm_waiters_.fetch_sub(1u, std::memory_order_release); }

    static constexpr uint64_t kGameplayColdWater = 3328ull << 20;
    static constexpr uint64_t kGameplayColdEnterWater = 3072ull << 20;
    static constexpr uint64_t kGameplayColdExitWater = 3584ull << 20;
    static constexpr uint64_t kGameplaySwapCapWater = 3072ull << 20;
    static constexpr uint64_t kPrefetchMinFreeDm = 512ull << 20;
    static constexpr size_t kPrefetchMinStockUnits = 128u;
    static constexpr size_t kPrefetchQueueCap = 64u;

    // Active reclamation has its own lower threshold. ColdReserve never revokes a mapping.
    bool UpdateGameplayColdBand(uint64_t dm_free_bytes, bool gameplay);

    // Parking revokes working mappings but frees no physical memory itself.
    // Continue reclaiming already parked units while the reserve is healthy.
    static constexpr bool KeepActiveMappings(bool gameplay, bool emergency, uint64_t free_bytes,
                                              uint64_t largest, uint32_t reserve_mib) {
        return gameplay && !emergency && free_bytes >= (uint64_t{reserve_mib} << 20) &&
               largest >= (64ull << 20);
    }

    // Asynchronous coalescing/cancellable predictive residency queue (Packed Flex/Clean-RO/Swap + Parked).
    bool EnqueuePrefetchUnits(size_t first_unit, size_t unit_count, uint8_t priority = 1u,
                              uint64_t epoch = 0ull);
    bool PrefetchFastmemRange(const uint8_t* fastmem_ptr, size_t len, uint8_t priority = 1u);
    void CancelPendingPrefetch();
    void SetPrefetchEnabled(bool enabled) { prefetch_enabled_.store(enabled, std::memory_order_release); }
    uint64_t CurrentPrefetchEpoch() const { return prefetch_epoch_.load(std::memory_order_acquire); }

    // Lock-free hot working-set protection for GPU-referenced guest ranges (VB/IB/SSBO/textures).
    void MarkGpuActiveUnits(uint64_t cpu_va, size_t bytes, uint32_t now_sec = 0u);

#ifndef MARIACHII_PUBLIC_BUILD
    // Dev-only PS5 Fat/Slim Direct Memory simulator: reserves/releases real unmapped kernel
    // Direct Memory ballast so ps5_memory_query(), RADV, TextureCache, and zstd1_packer hit
    // the exact non-Pro DM ceiling. Returns actual held ballast in MiB.
    uint32_t SyncSimDmBallast(uint32_t target_mib);
    uint32_t SimDmBallastMiB() const {
        return static_cast<uint32_t>(sim_dm_ballast_bytes_.load(std::memory_order_relaxed) >> 20);
    }
#endif

private:
#ifdef MARIACHII_HOST_BUILD
    friend struct GuestResidencyTest;
    friend struct ResidencyUnitTest;
#endif
    bool PrivateIoSource(const uint8_t* src, size_t size) const;
    static constexpr uint64_t kStateMask = 0x3ull;
    static constexpr uint64_t kBusyBit = 0x4ull;
    // Only the single packer can set this bit. Every intervening unlock cancels the snapshot.
    static constexpr uint64_t kSnapshotBit = 0x8ull;
    static constexpr uint64_t kMissingFastmemBit = 0x10ull;
    static constexpr uint64_t kMissingBackingBit = 0x20ull;
    // Cheap filter for low-water prefetch. Confirm the slot under the unit lock.
    static constexpr uint64_t kReserveRamBit = 0x40ull;
    static constexpr uint64_t kPrefetchedBit = 0x80ull; // Hint, prefetched_bits_ is authoritative.
    static constexpr uint64_t kPhysShift = 16;

    static constexpr size_t kStockCapacity = 512;
    static constexpr size_t kStockChunkUnits = 64; // 4 MiB per direct alloc

    uint64_t LockUnit(size_t unit_index);
    bool TryLockUnit(size_t unit_index, uint64_t& word);
    void UnlockUnit(size_t unit_index, uint64_t new_word);
    bool WarmUnit(size_t unit_index, uint64_t fastmem_gva, WarmTimings* timings, const uint8_t* full_unit,
                  bool primary_fault = false);
    template<class F> bool WithDebugUnit(size_t unit_index, F access) const;
    bool ReserveUnitViews(size_t first, size_t count, uint64_t* words, uint8_t* fastmem);
    void NoteHostIo(size_t u, uint32_t now_sec);
    void ProtectFromSwap(size_t u, uint32_t until_sec);

    bool PopStockUnit(int64_t* out_phys);
    size_t PopStockRun(size_t limit, int64_t& first_phys);
    bool TryWarmStockRun(size_t first, uint64_t gva, size_t count, WarmTimings* timings);
    void StockWorkerLoop();
    static void* StockWorkerEntry(void* arg);
    void PackWorkerLoop();
    static void* PackWorkerEntry(void* arg);

    bool AllocateDirectUnitFallback(int64_t* out_phys);
    size_t AllocPhys64KBatch(int64_t* out_phys, size_t max_count, bool allow_64k_fallback, int32_t* out_last_rc = nullptr);
    void RankDenseDestinations();
    bool AllocDenseSubunit(int64_t* out_phys, size_t exclude_idx, uint32_t src_free_bits);
    size_t CompactNearlyEmptyDmBlocks(uint32_t max_blocks, bool urgent, bool critical = false);
    size_t ReleaseTrappedDmSubunits(size_t max_subunits, size_t keep_pool_subunits);
    void FreePhys64K(int64_t phys);
    void LockDmBlocks() {
        uint32_t spins = 0u;
        while (dm_block_lock_.exchange(1u, std::memory_order_acquire) != 0u) {
            if (++spins < 256u) {
                __builtin_ia32_pause();
            } else {
                // Async-signal-safe sleep prevents SCHED_FIFO spinlock deadlock when a
                // higher-priority guest/GPU fault handler waits on PackWorker/StockWorker.
                const struct timespec ts { 0, 50000 };
                nanosleep(&ts, nullptr);
                spins = 0u;
            }
        }
    }
    void UnlockDmBlocks() { dm_block_lock_.store(0u, std::memory_order_release); }

    static constexpr size_t kDmBlockSize = 2ull * 1024 * 1024; // 2 MiB = 32 x 64 KiB units
    static constexpr size_t kDmBlockShift = 21;
    static constexpr size_t kDmBlockUnits = kDmBlockSize / kUnitSize; // 32
    static constexpr size_t kMaxDmBlocks = 8192; // covers up to 16 GiB of Direct Memory in 2 MiB blocks
    static constexpr size_t kDmViewBytes = kMaxDmBlocks * kDmBlockSize;
    struct DmBlock {
        uint32_t free_mask = 0;     // bit i = 1 => 64 KiB sub-unit i is owned & free
        std::atomic<uint32_t> missing_views{0}; // failed partial remaps must use private staging
        uint32_t released_mask = 0; // bit i = 1 => 64 KiB sub-unit i was returned to PS5 Direct Memory
        uint8_t active = 0;
        std::atomic<uint8_t> view_mapped{0};
        uint8_t pad[2]{};
    };
    static constexpr uint32_t kDmOwnerNone = UINT32_MAX;
    DmBlock* dm_blocks_ = nullptr;
    std::atomic<uint32_t>* dm_owner_unit_ = nullptr; // kMaxDmBlocks * 32 reverse hint: phys sub-unit -> guest unit
    uint64_t dm_has_free_bits_[kMaxDmBlocks / 64]{};
    uint64_t dm_has_released_bits_[kMaxDmBlocks / 64]{};
    std::atomic<uint32_t> dm_block_lock_{0};
    std::atomic_flag dm_refill_busy_ = ATOMIC_FLAG_INIT;
    std::atomic<uint32_t> standalone_units_{0};
    std::atomic<uint64_t> flex_slab_bytes_{0};
    std::atomic<uint64_t> packed_dm_bytes_{0};
    std::atomic<uint32_t> dm_blocks_live_{0};
    std::atomic<uint32_t> dm_lower_blocks_live_{0};
    std::atomic<uint32_t> dm_free_subunits_{0};
    std::atomic<uint32_t> dm_released_subunits_{0};
    std::atomic<uint64_t> compacted_blocks_{0};
    std::atomic_flag compact_busy_ = ATOMIC_FLAG_INIT;
    // Private to the owner of compact_busy_. One-based indices, zero ends a bin.
    struct CompactPlan {
        static constexpr size_t kUpper = 5632u / 2u;
        uint16_t head[4][kDmBlockUnits + 1];
        uint16_t next[kMaxDmBlocks];
        uint64_t used[kMaxDmBlocks / 64];
        bool built;
    } compact_plan_{};

    uint8_t* backing_base_ = nullptr;
    uint8_t* fastmem_base_ = nullptr;
    uint8_t* dm_phys_view_base_ = nullptr; // 16 GiB 2M-superpage CPU RW view of dm_blocks_ (zero per-64K VM syscalls)
    uint8_t* staging_base_ = nullptr;
    uint8_t* pack_staging_ = nullptr;
    uint8_t* compact_staging_ = nullptr;
    uint8_t* read_staging_ = nullptr;
    pthread_mutex_t read_staging_mtx_ = PTHREAD_MUTEX_INITIALIZER;

    uint8_t* PhysViewPtr(int64_t phys) const {
        if (dm_phys_view_base_ == nullptr || dm_blocks_ == nullptr || phys < 0) return nullptr;
        const size_t idx = static_cast<size_t>(phys) >> kDmBlockShift;
        if (idx >= kMaxDmBlocks) return nullptr;
        if (dm_blocks_[idx].view_mapped.load(std::memory_order_acquire) == 0u) return nullptr;
        const size_t sub = (static_cast<size_t>(phys) >> kUnitShift) & (kDmBlockUnits - 1u);
        if (dm_blocks_[idx].missing_views.load(std::memory_order_relaxed) & (1u << sub)) return nullptr;
        return dm_phys_view_base_ + static_cast<size_t>(phys);
    }

    // One entry per guest backing unit.
    std::atomic<uint64_t>* unit_table_ = nullptr;
    // Per-unit park timestamp in seconds (0 = not parked, >now = unpack cooldown)
    std::atomic<uint32_t>* park_sec_ = nullptr;
    struct AccessHistory {
        std::atomic<uint32_t> no_swap_until{0};
        std::atomic<uint32_t> source_sec{0};
        uint32_t last_io_sec = 0; // unit lock
        uint32_t last_swap_sec = 0; // unit lock
    };
    // Protected by the unit lock. Preserve recently reused I/O buffers across a scene switch.
    AccessHistory* history_ = nullptr;
    // Per-unit saturating hardware-alias pin refcount (non-zero => never park, pack, or compact)
    std::atomic<uint16_t>* pin_count_ = nullptr;

    // 1-bit per-unit incompressible memo (skips redundant Zstd attempts on Parked ASTC/BCn/.zs data),
    // 1-bit uploaded-texture cold hint, 1-bit clean-RO discardable file-backing hint, and
    // 1-bit speculative prefetch tracking (48 KiB each).
    static constexpr size_t kUnitBitWords = (kTotalUnits + 63u) / 64u;
    std::atomic<uint64_t> incompressible_bits_[kUnitBitWords]{};
    std::atomic<uint64_t> large_payload_bits_[kUnitBitWords]{};
    std::atomic<uint64_t> tex_cold_bits_[kUnitBitWords]{};
    std::atomic<uint64_t> clean_ro_bits_[kUnitBitWords]{};
    std::atomic<uint64_t> prefetched_bits_[kUnitBitWords]{};

    struct CleanRoMeta {
        uint64_t tag_off = 0; // high 8 bits = (fd_slot + 1), 0 = none; low 56 bits = byte offset
        uint64_t hash_lo = 0;
        uint64_t hash_hi = 0;
    };
    struct CleanRoFragment;
    static constexpr size_t kFragmentSlots = 256u;
    CleanRoFragment* clean_ro_fragments_ = nullptr;
    struct CleanRoFdSlot {
        int src_fd = -1;
        int dup_fd = -1;
        uint64_t generation = 0;
    };
    static constexpr size_t kMaxCleanRoFds = 64u;
    CleanRoMeta* clean_ro_ = nullptr;
    CleanRoFdSlot clean_ro_fds_[kMaxCleanRoFds]{};
    std::atomic<uint32_t> clean_ro_fd_count_{0};
    pthread_mutex_t clean_ro_fd_mtx_ = PTHREAD_MUTEX_INITIALIZER;
    int RegisterCleanRoFd(int src_fd, uint64_t generation, const char* src_path = nullptr);
    bool ReadCleanRo(uint16_t fd_slot, uint64_t file_off, uint8_t* dst, size_t size, bool lazy);

    bool IsUnitIncompressible(size_t u) const {
        if (u >= kTotalUnits) return false;
        return ((incompressible_bits_[u >> 6].load(std::memory_order_relaxed) >> (u & 63u)) & 1ull) != 0ull;
    }
    void SetUnitIncompressible(size_t u, bool v) {
        if (u >= kTotalUnits) return;
        const uint64_t mask = 1ull << (u & 63u);
        if (v) incompressible_bits_[u >> 6].fetch_or(mask, std::memory_order_relaxed);
        else {
            incompressible_bits_[u >> 6].fetch_and(~mask, std::memory_order_relaxed);
            // The next parking of this unit can have different contents.
            if (large_payload_bits_[u >> 6].load(std::memory_order_relaxed) & mask)
                large_payload_bits_[u >> 6].fetch_and(~mask, std::memory_order_relaxed);
        }
    }
    bool IsUnitTexCold(size_t u) const {
        if (u >= kTotalUnits) return false;
        return ((tex_cold_bits_[u >> 6].load(std::memory_order_relaxed) >> (u & 63u)) & 1ull) != 0ull;
    }
    void SetUnitTexCold(size_t u, bool v) {
        if (u >= kTotalUnits) return;
        const uint64_t mask = 1ull << (u & 63u);
        if (v) tex_cold_bits_[u >> 6].fetch_or(mask, std::memory_order_relaxed);
        else tex_cold_bits_[u >> 6].fetch_and(~mask, std::memory_order_relaxed);
    }
    bool IsUnitCleanRo(size_t u) const {
        if (u >= kTotalUnits) return false;
        return ((clean_ro_bits_[u >> 6].load(std::memory_order_relaxed) >> (u & 63u)) & 1ull) != 0ull;
    }
    void SetUnitCleanRo(size_t u, bool v) {
        if (u >= kTotalUnits) return;
        const uint64_t mask = 1ull << (u & 63u);
        if (v) clean_ro_bits_[u >> 6].fetch_or(mask, std::memory_order_relaxed);
        else clean_ro_bits_[u >> 6].fetch_and(~mask, std::memory_order_relaxed);
    }
    bool ClearUnitPrefetched(size_t u) {
        if (u >= kTotalUnits) return false;
        const uint64_t mask = 1ull << (u & 63u);
        if ((prefetched_bits_[u >> 6].load(std::memory_order_relaxed) & mask) == 0ull) return false;
        return (prefetched_bits_[u >> 6].fetch_and(~mask, std::memory_order_relaxed) & mask) != 0ull;
    }
    void SetUnitPrefetched(size_t u) {
        if (u >= kTotalUnits) return;
        prefetched_bits_[u >> 6].fetch_or(1ull << (u & 63u), std::memory_order_relaxed);
    }
    bool RecordPrefetchConsumed(size_t u) {
        if (!ClearUnitPrefetched(u)) return false;
        residency_.prefetch_useful.fetch_add(1u, std::memory_order_relaxed);
        return true;
    }
    void RecordPrefetchWasted(size_t u) {
        if (ClearUnitPrefetched(u)) residency_.prefetch_wasted.fetch_add(1u, std::memory_order_relaxed);
    }
    size_t StockCount() const {
        const uint64_t head = stock_head_.load(std::memory_order_acquire);
        const uint64_t tail = stock_tail_.load(std::memory_order_acquire);
        return (tail > head) ? static_cast<size_t>(tail - head) : 0u;
    }
    bool IsPrefetchThrottled(uint8_t priority) const;
    bool ReserveReadAheadFull() const;
    void NoteReserveReturn(size_t unit, uint64_t now_ns);
    void ContinueReserveStride(size_t u);
    bool PrefetchSingleUnit(size_t u, uint64_t req_epoch, bool reserve_only = false);
    void PushSignalSafeStrideHint(size_t first_unit, uint8_t unit_count, bool reserve_only = false);
    void DrainStrideRingLocked();
    void SyncMemoryAccount() const;

    // Pre-allocated slab table for zstd-1 + SSD-swap packed cold units (never resized; safe in SIGSEGV).
    // Prefer Flexible Memory. Overflow uses standalone Direct Memory slabs.
    static constexpr size_t kMaxPackedSlots = 131072; // up to 8 GiB of cold guest RAM
    static constexpr uint32_t kSwapSizeMarker = 0xFFFFFFFFu;
    static constexpr uint32_t kSwapCompFlag = 0x80000000u;
    // Bit 30 only: disjoint from kSwapCompFlag (bit 31), kSwapSizeMarker, and 0..PackedSlab::kMaxPayload.
    static constexpr uint32_t kCleanRoMarker = 0x40000000u;
    static constexpr size_t kSwapCompUnitSentinel = SIZE_MAX;
    static constexpr bool IsSwapCompSize(uint32_t sz) {
        return sz != kSwapSizeMarker && (sz & kSwapCompFlag) != 0u;
    }
    static constexpr bool IsAnySwapSize(uint32_t sz) {
        return sz == kSwapSizeMarker || ((sz & kSwapCompFlag) != 0u);
    }
    static constexpr uint32_t MakeSwapCompSize(uint32_t off_bytes, uint32_t comp_len) {
        return kSwapCompFlag | (((off_bytes >> 4) & 0x0FFFu) << 16) | (comp_len & 0xFFFFu);
    }
    static constexpr uint32_t SwapCompOffset(uint32_t sz) {
        return ((sz >> 16) & 0x0FFFu) << 4;
    }
    static constexpr uint32_t SwapCompLen(uint32_t sz) {
        return sz & 0xFFFFu;
    }
    static constexpr size_t kMaxSwapBlocks = 65472; // up to ~4 GiB compact reused SSD swap blocks (< 0xFFFF kFlexSlabMalloc)
    static constexpr size_t kPreallocSwapBlocks = 57600; // 3600 MiB preallocated in-place swap window (exact multiple of 64)
    static constexpr size_t kFlexPackSlabBytes = PackedSlab::kBytes;
    static constexpr size_t kMaxFlexPackSlabs = 1536; // up to 3072 MiB Flex + DM Zstd slabs (~7+ GiB cold guest RAM in RAM)
    static constexpr uint16_t kFlexSlabMalloc = 0xFFFFu;
    struct FlexSlab {
        PackedSlab pool;
        int64_t dm_phys = -1; // >= 0 when backed by a contiguous 2 MiB Direct Memory overflow slab
        int64_t dm_sub_phys[kDmBlockUnits]{}; // populated when dm_sub_count > 0 (piecewise 64 KiB sub-unit slab)
        uint8_t dm_sub_count = 0;
        uint32_t created_sec = 0;
    };
    struct PackedSlot {
        uint8_t* data = nullptr;
        uint32_t size = 0; // 0 = all-zero, 1..57344 = compressed in Flex/DM RAM, kSwapSizeMarker = 64 KiB in cold_swap.bin[slot]
        uint16_t slab_idx = kFlexSlabMalloc;
        std::atomic<uint8_t> state{0}; // 0=free, 1=live, 2=retired(pending free on packer thread)
        bool idle_reserve = false; // Nonzero compressed payloads use IdlePage, including after spill.
    };
    static_assert(sizeof(PackedSlot) == 16);
    void RetirePackedSlot(PackedSlot& slot);
    void ReapPackedSlots();
    uint8_t* FlexPackAlloc(const uint8_t* src, uint32_t bytes, uint16_t* out_slab_idx,
                           size_t* flex_avail_inout, bool allow_dm_overflow);
    const uint8_t* PackedSource(const PackedSlot& slot, uint8_t* scratch, size_t cap);
    void FlexPackFree(uint8_t* ptr, uint16_t slab_idx, uint32_t bytes);
    struct SwapCache;
    SwapCache* swap_cache_ = nullptr;
    static void* PrefetchEntry(void* arg);
    bool ReadSwap(uint16_t block, size_t offset, uint8_t* dst, size_t size, bool lazy);
    bool ReadSwapCompressed(uint16_t block, uint32_t offset, uint8_t* dst, uint32_t comp_len, bool lazy);
    bool ReadSwapRun(uint16_t block, size_t offset, uint8_t* dst, size_t size, bool lazy);
    void InitSwapFile();
    void GrowSwapPreallocStep(uint8_t* zero_chunk, size_t chunk_bytes);
    bool WriteSwap(uint16_t block, size_t u, const uint8_t* src);
    bool WriteSwapRun(uint16_t start_block, const size_t* units, size_t count, const uint8_t* src);
    uint16_t TryReuseSwap(size_t u, const uint8_t* src);
    void NoteStorageLatency(uint64_t end_ns, uint64_t duration_ns);
    static constexpr uint64_t kSpeculativeWriteLimit = (6144ull << 20) / kUnitSize;
    bool BackgroundWriteAllowed(uint64_t now_ns, uint64_t free_bytes,
                                bool transition, bool gameplay = false) const;
    struct ResidencyCounters {
        std::atomic<uint64_t> faults{}, fault_ns{}, max_fault_ns{}, lock_ns{}, alloc_ns{}, map_ns{}, unpack_ns{};
        std::atomic<uint64_t> pins{}, pin_ns{}, overwritten{}, lazy_ns{}, lazy_lock_ns{}, lazy_unpack_ns{};
        std::atomic<uint64_t> reads{}, read_ns{}, max_read_ns{}, lazy_reads{}, lazy_read_ns{}, errors{};
        std::atomic<uint64_t> coalesced{}, hits{}, prefetched{}, prefetch_hits{}, prefetch_ns{};
        std::atomic<uint64_t> prefetch_warmed{}, prefetch_useful{}, prefetch_wasted{};
        std::atomic<uint64_t> prefetch_enqueued{}, prefetch_coalesced{}, prefetch_cancelled{};
        std::atomic<uint64_t> prefetch_preempted{}, prefetch_throttled{};
        std::atomic<uint64_t> shortages{}, emergency_packed{}, emergency_spills{}, released{}, partial_remap_failures{};
        std::atomic<uint64_t> writes{}, write_ns{}, max_write_ns{}, cancelled{}, refaults{}, compact_ns{};
        std::atomic<uint64_t> reused_blocks{}, image_spills{}, storage_backoffs{}, gathered{};
        std::atomic<uint64_t> clean_ro_discards{}, clean_ro_reads{}, clean_ro_read_ns{};
        std::atomic<uint64_t> ro_full{}, ro_split{}, ro_no_source{}, ro_gaps{}, ro_changed{}, ro_unavailable{};
        std::atomic<uint64_t> ro_no_lazy{}, ro_bad_fd{}, ro_bad_state{}, ro_stage_busy{};
        std::atomic<uint64_t> ram_relocated{}, ram_returned{}, reserve_units{}, reserve_faults{};
    } residency_;
    void LogResidency();
#ifndef MARIACHII_PUBLIC_BUILD
    struct ColdInventory {
        uint32_t mapped{}, parked{}, protected_units{}, poor_fit{}, candidates{}, file_hints{};
    };
    ColdInventory CountColdUnits(uint32_t now_sec) const;
#endif
    std::atomic<uint32_t> swap_readers_{0};
    std::atomic<uint64_t> last_swap_read_ns_{0};
    std::atomic<uint64_t> write_after_ns_{0};
    uint16_t AllocSwapBlock();
    uint16_t AllocSwapRun(size_t count);
    void FreeSwapBlock(uint16_t blk);
    void FreeSwapSlot(uint16_t blk, uint32_t size_word);
    FlexSlab flex_slabs_[kMaxFlexPackSlabs]{};
    size_t flex_slab_count_ = 0;
    PackedSlot* packed_slots_ = nullptr;
    uint32_t packed_cursor_ = 0;
    uint64_t swap_block_used_[kMaxSwapBlocks / 64]{};
    uint16_t swap_block_refcnt_[kMaxSwapBlocks]{};
    int swap_fd_ = -1;
    bool swap_o_direct_ = false;
    std::atomic<bool> swap_preallocated_{false};
    std::atomic<size_t> swap_prealloc_blocks_{0};

    // Lock-free single-producer / multi-consumer stock ring of pre-zeroed 64 KiB phys offsets
    struct StockSlot {
        std::atomic<uint64_t> seq{0};
        // A range consumer can inspect an offset before winning the head CAS.
        std::atomic<int64_t> phys{-1};
    };
    StockSlot stock_ring_[kStockCapacity]{};
    std::atomic<uint64_t> stock_head_{0};
    std::atomic<uint64_t> stock_tail_{0};

    pthread_t stock_thread_{};
    bool stock_thread_running_ = false;
    pthread_t pack_thread_{};
    bool pack_thread_running_ = false;
    pthread_t prefetch_thread_{};
    bool prefetch_thread_running_ = false;
    std::atomic<bool> stop_stock_{false};

    DirtyBitmap dirty_bitmap_{};

    std::atomic<uint64_t> backing_faults_{0};
    std::atomic<uint64_t> rewarm_faults_{0};
    std::atomic<uint64_t> unpack_faults_{0};
    std::atomic<uint64_t> packed_units_{0};
    std::atomic<uint64_t> total_packed_units_{0};
    std::atomic<uint64_t> packed_zero_units_{0};
    std::atomic<uint64_t> packed_swap_units_{0};
    std::atomic<uint64_t> live_uncomp_swap_units_{0};
    std::atomic<uint64_t> packed_clean_ro_units_{0};
    std::atomic<uint64_t> packed_bytes_{0};
    std::atomic<uint64_t> stock_hits_{0};
    std::atomic<uint64_t> stock_misses_{0};
    std::atomic<uint64_t> total_fault_ns_{0};
    std::atomic<uint64_t> max_fault_ns_{0};

    static constexpr size_t kMaxLazyRanges = 2048;
    struct LazyRangeSlot {
        std::atomic<uint64_t> va{0};
        std::atomic<uint64_t> size{0};
        std::atomic<size_t> first_unit{0};
    };
    struct LazyRangeSnap {
        uint64_t va = 0;
        uint64_t size = 0;
        size_t first_unit = 0;
        size_t count = 0;
        size_t slot = 0;
    };
    size_t SnapshotLazyRanges(LazyRangeSnap* out) const;
    size_t CompactPackedDm(uint8_t* scratch, const LazyRangeSnap* ranges, size_t count, size_t limit);
    size_t DrainPackedDmToSwapStep(void* dctx_ptr, uint8_t* gather_tmp, uint8_t* comp_tmp,
                                   uint8_t* swap_batch_buf, size_t max_batch,
                                   const LazyRangeSnap* ranges, size_t range_cnt,
                                   uint32_t cur_now_sec, uint64_t dm_free_bytes,
                                   size_t max_slabs, size_t max_units, bool pace_sleep,
                                   bool allow_flex_rotate = false, bool gameplay = false);
    bool FindLazyRangeForVa(uint64_t gva, size_t len, LazyRangeSnap* out) const;
    bool FindLazyRangeForUnit(size_t u, LazyRangeSnap* out) const;

    LazyRangeSlot lazy_ranges_[kMaxLazyRanges]{};
    std::atomic<size_t> lazy_range_hi_{1};
    std::atomic<uint64_t> lazy_ranges_gen_{1};
    static_assert(kMaxPackedSlots % 64 == 0);
    std::atomic<uint64_t> retired_packed_bits_[kMaxPackedSlots / 64]{};
    std::atomic<uint32_t> packer_mode_{0};
    std::atomic<uint32_t> scene_transition_reclaim_{0};
    std::atomic<uint32_t> transition_start_sec_{0};
    std::atomic<uint32_t> transition_end_sec_{0};
    std::atomic<uint32_t> transition_reset_cursor_{0};
    std::atomic<uint32_t> transition_pass_done_{1};
    std::atomic<uint32_t> host_io_active_{0};
    std::atomic<uint32_t> packer_parking_{0};
    std::atomic<uint32_t> emergency_reclaim_waiters_{0};
    std::atomic<uint32_t> external_dm_waiters_{0};
    std::atomic<uint32_t> fault_active_{0};
    std::atomic<bool> gameplay_cold_active_{false};
    std::atomic<bool> steady_rendering_{false};
    std::atomic<bool> prefetch_enabled_{true};

    struct PrefetchRequest {
        static constexpr uint8_t kReserveOnly = 4u;
        size_t unit_begin = 0;
        uint16_t unit_count = 0;
        uint8_t priority = 2u; // 0 = demand-ahead, 1 = resource-plan, 2 = stride
        uint8_t flags = 0u;
        uint64_t epoch = 0ull;
    };
    pthread_mutex_t prefetch_mtx_ = PTHREAD_MUTEX_INITIALIZER;
    pthread_cond_t prefetch_cv_ = PTHREAD_COND_INITIALIZER;
    PrefetchRequest prefetch_q_[kPrefetchQueueCap]{};
    size_t prefetch_q_count_ = 0;
    std::atomic<uint64_t> prefetch_epoch_{1};
    std::atomic<uint64_t> prefetch_inflight_bits_[4]{};
    static constexpr size_t kStrideRingCap = 16u;
    static constexpr uint64_t kReserveStride = 1ull << 31;
    std::atomic<uint64_t> stride_ring_[kStrideRingCap]{};
    std::atomic<uint32_t> stride_ring_write_{0};
    std::atomic<uint32_t> stride_ring_pending_{0};
    std::atomic<size_t> last_fault_unit_{SIZE_MAX};
    std::atomic<uint64_t> last_prefetch_read_{UINT64_MAX};
    std::atomic<uint32_t> stride_streak_{0};
    // One miss history per MiB. Time and epoch are only prediction keys.
    static constexpr size_t kNeighborhood = 16;
    std::atomic<uint64_t> reserve_history_[kTotalUnits / kNeighborhood]{};

    pthread_mutex_t park_io_mtx_ = PTHREAD_MUTEX_INITIALIZER;
    uint64_t launch_ns_ = 0;

#ifndef MARIACHII_PUBLIC_BUILD
    struct SimDmBallastChunk {
        int64_t phys = -1;
        size_t bytes = 0;
    };
    static constexpr size_t kMaxSimDmBallastChunks = 512u;
    pthread_mutex_t sim_dm_ballast_mtx_ = PTHREAD_MUTEX_INITIALIZER;
    SimDmBallastChunk sim_dm_ballast_chunks_[kMaxSimDmBallastChunks]{};
    size_t sim_dm_ballast_count_ = 0u;
    std::atomic<uint64_t> sim_dm_ballast_bytes_{0ull};
#endif

    bool initialized_ = false;
};

} // namespace mariachii::memory
