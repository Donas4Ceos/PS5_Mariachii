// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#ifdef MARIACHII_HOST_BUILD
#include <vector>
#endif

namespace mariachii::platform {

enum class MemPool : uint32_t {
    GuestWarm = 0,       // Active 64 KiB units backed by Direct Memory in GuestMemory
    GuestPoolFree = 1,   // Free 64 KiB subunits cached in GuestMemory 2 MiB DM blocks / stock ring
    TexSlabsUsed = 2,    // Live suballocated texture blocks inside TextureCache slabs
    TexSlabsFree = 3,    // Free suballocated capacity inside TextureCache slabs
    TexDedicated = 4,    // Dedicated texture VkDeviceMemory + sparse tiles + ASTC GPU scratch
    RtArenasUsed = 5,    // Live RT/depth allocations inside ParallelRecorder RtMemoryArena
    RtArenasFree = 6,    // Free capacity inside ParallelRecorder RtMemoryArena chunks
    GpuFixedRings = 7,   // Committed non-sparse DeviceBumpBuffers (readback, counters, small rings)
    GpuSparseChunks = 8, // Bound physical chunks in demand-backed sparse DeviceBumpBuffers
    HeapPw = 9,          // Piecewise Direct Memory fallback allocations (heap_fallback.cpp)
    PackedDm = 10,       // Physical slabs backing packed pages outside the guest block pool
    JitDirect = 11,      // Committed lazy JIT backing in Direct Memory
    ShaderReserve = 12,  // Pre-reserved Direct Memory arenas for shader compilation fallback
    VolPool = 13,        // Dedicated 3D/Cube/2D-Array volume render target Direct Memory
    DepthDedicated = 14, // Dedicated non-arena depth/shadow buffer Direct Memory
    FlexPack = 15,       // Flexible memory slab and read cache capacity (informational)
    // Additional views of physical owners or reservations, excluded from the budget sum.
    JitReserved = 16,    // Virtual bytes across RX/RW mappings
    JitFlex = 17,        // Eager JIT shared backing, counted once for both views
    SparseReserved = 18, // Sparse ring VA, including unbound chunks
    TexRetired = 19,     // Pending reaping at last texture eviction check
    Count = 20
};

constexpr bool IsDirectMemoryPool(MemPool pool) {
    return static_cast<uint32_t>(pool) < static_cast<uint32_t>(MemPool::FlexPack);
}

const char* MemPoolName(MemPool pool);

struct DmBudgetFigures {
    uint64_t pool_total_bytes = 0;
    uint64_t budget_bytes = 0;
    uint64_t target_bytes = 0;
    uint64_t usage_bytes = 0;
    uint64_t free_bytes = 0;
    uint64_t largest_free_bytes = 0;
    uint64_t over_target_bytes = 0;
    uint64_t over_budget_bytes = 0;
    bool valid = false;
};

struct MemoryScoreboardSnapshot {
    uint64_t pool_bytes[static_cast<size_t>(MemPool::Count)]{};
    uint64_t tracked_dm_bytes = 0;
    uint64_t untracked_dm_bytes = 0;
    DmBudgetFigures budget{};
};

namespace MemoryAccount {

// Independent physical allocation ledger. Logical pool totals can overlap this
// view and must not be added to it. Captures include partially released blocks.
struct DirectStats {
    uint64_t live_bytes = 0, peak_bytes = 0, faults = 0;
};
DirectStats DirectUsage();
#ifndef MARIACHII_HOST_BUILD
void InitUploadReserve();
void ShutdownUploadReserve();
#endif
// A short reservation from entering the driver through success or rollback.
// Mandatory requests always proceed. Speculative expansion must leave space
// for earlier requests and the command upload reserve.
class GpuRequest {
public:
    explicit GpuRequest(uint64_t bytes);
    ~GpuRequest();
    GpuRequest(const GpuRequest&) = delete;
    GpuRequest& operator=(const GpuRequest&) = delete;
    bool Leaves(uint64_t reserve) const;
    static constexpr uint64_t kCommandReserve = 112ull << 20;

private:
    uint64_t before_ = 0, bytes_ = 0;
};
// Available for additional allocations. Pending bytes never affect physical telemetry.
// Largest contiguous range is a hint from the last hardware survey.
bool QueryImageHeadroom(uint64_t& free_bytes, uint64_t* largest_hint = nullptr);
void RecordImageReclaim(uint64_t elapsed_ns, bool denied);
uint64_t LastImageDenialNs();
#ifdef MARIACHII_HOST_BUILD
void HostDirectAlloc(int64_t base, size_t bytes, uintptr_t caller);
void HostDirectFree(int64_t base, size_t bytes);
struct HostDmExtent {
    struct Run { int64_t offset; size_t bytes; };
    int64_t offset = -1;
    size_t bytes = 0;
    std::vector<Run> pieces;
};
bool ReserveHostGpuDm(size_t bytes, HostDmExtent& out);
void ReleaseHostGpuDm(HostDmExtent& extent);
#endif

void AddPoolBytes(MemPool pool, int64_t delta_bytes);
void SetPoolBytes(MemPool pool, uint64_t bytes);
uint64_t GetPoolBytes(MemPool pool);

void OnDmStatsRefreshed(uint64_t total_bytes, uint64_t free_bytes, uint64_t largest_bytes);
void SetBudgetOverrideMiB(uint64_t mib);

DmBudgetFigures QueryDmBudget(uint64_t frame_id = 0);
MemoryScoreboardSnapshot Snapshot(uint64_t frame_id = 0);

void LogScoreboard(const char* tag, uint64_t frame_id = 0);
void MaybeLogPeriodic(uint64_t frame_id = 0);

} // namespace MemoryAccount

using GuestPrefetchHintFn = void (*)(const uint8_t* fastmem_ptr, size_t len, uint8_t priority, void* ctx);
struct GuestPrefetchHintReg {
    std::atomic<GuestPrefetchHintFn> fn{nullptr};
    std::atomic<void*> ctx{nullptr};
};
inline GuestPrefetchHintReg& GlobalGuestPrefetchHint() {
    static GuestPrefetchHintReg reg{};
    return reg;
}
inline void RegisterGuestPrefetchHint(GuestPrefetchHintFn fn, void* ctx) {
    GlobalGuestPrefetchHint().ctx.store(ctx, std::memory_order_relaxed);
    GlobalGuestPrefetchHint().fn.store(fn, std::memory_order_release);
}
inline void PrefetchGuestRange(const uint8_t* fastmem_ptr, size_t len, uint8_t priority = 1u) {
    auto fn = GlobalGuestPrefetchHint().fn.load(std::memory_order_acquire);
    if (fn != nullptr) {
        fn(fastmem_ptr, len, priority, GlobalGuestPrefetchHint().ctx.load(std::memory_order_relaxed));
    }
}

using GuestGpuActiveFn = void (*)(uint64_t cpu_va, size_t bytes, void* ctx);
struct GuestGpuActiveReg {
    std::atomic<GuestGpuActiveFn> fn{nullptr};
    std::atomic<void*> ctx{nullptr};
};
inline GuestGpuActiveReg& GlobalGuestGpuActive() {
    static GuestGpuActiveReg reg{};
    return reg;
}
inline void RegisterGuestGpuActiveHook(GuestGpuActiveFn fn, void* ctx) {
    GlobalGuestGpuActive().ctx.store(ctx, std::memory_order_relaxed);
    GlobalGuestGpuActive().fn.store(fn, std::memory_order_release);
}
inline void MarkGuestGpuActiveRange(uint64_t cpu_va, size_t bytes) {
    auto fn = GlobalGuestGpuActive().fn.load(std::memory_order_acquire);
    if (fn != nullptr) {
        fn(cpu_va, bytes, GlobalGuestGpuActive().ctx.load(std::memory_order_relaxed));
    }
}

enum class StallWaitKind : uint32_t {
    None = 0,
    DmFallbackWait = 1,
    UnitLockSpin = 2,
    HostIoWait = 3,
    VkFenceWait = 4,
    VkQueueLock = 5,
    PipelineCompile = 6,
    GuestCoreWait = 7,
    TexCacheWait = 8,
};

const char* StallWaitKindName(StallWaitKind kind);

struct alignas(64) StallSlot {
    std::atomic<uint32_t> occupied{0};
    std::atomic<uint32_t> logical_tid{0};
    std::atomic<uint32_t> kind{0};
    std::atomic<uint32_t> depth{0};
    std::atomic<uint64_t> arg{0};
    std::atomic<uint64_t> since_ms{0};
    static constexpr size_t kNameBytes = 32;
    std::atomic<char> name[kNameBytes]{};
};
static_assert(sizeof(StallSlot) == 64, "StallSlot must occupy one 64B cache line");

namespace StallWatchdog {

void TickCoarseClock(uint64_t now_ms);
uint64_t CoarseNowMs();

void SetCurrentThreadName(const char* name);
StallSlot* GetCurrentThreadSlot();
StallSlot* TryGetInitializedThreadSlot() noexcept;

void OnFramePresented();
uint32_t ActiveWaitCount();
void DumpActiveWaits(const char* reason);
bool CheckAndDumpIfStalled(uint64_t threshold_ms);

} // namespace StallWatchdog

class ScopedStallNote {
public:
    explicit ScopedStallNote(StallWaitKind kind, uint64_t arg = 0) noexcept {
        slot_ = StallWatchdog::GetCurrentThreadSlot();
        if (!slot_) return;
        const uint32_t d = slot_->depth.load(std::memory_order_relaxed);
        prev_kind_ = slot_->kind.load(std::memory_order_relaxed);
        prev_arg_ = slot_->arg.load(std::memory_order_relaxed);
        prev_since_ = slot_->since_ms.load(std::memory_order_relaxed);
        slot_->depth.store(d + 1u, std::memory_order_relaxed);
        slot_->arg.store(arg, std::memory_order_relaxed);
        slot_->since_ms.store(StallWatchdog::CoarseNowMs(), std::memory_order_relaxed);
        slot_->kind.store(static_cast<uint32_t>(kind), std::memory_order_release);
    }

    ~ScopedStallNote() noexcept {
        if (!slot_) return;
        const uint32_t d = slot_->depth.load(std::memory_order_relaxed);
        const uint32_t next_d = (d > 0u) ? (d - 1u) : 0u;
        slot_->depth.store(next_d, std::memory_order_relaxed);
        if (next_d == 0u) {
            slot_->kind.store(static_cast<uint32_t>(StallWaitKind::None), std::memory_order_release);
            slot_->arg.store(0ull, std::memory_order_relaxed);
            slot_->since_ms.store(0ull, std::memory_order_relaxed);
        } else {
            slot_->arg.store(prev_arg_, std::memory_order_relaxed);
            slot_->since_ms.store(prev_since_, std::memory_order_relaxed);
            slot_->kind.store(prev_kind_, std::memory_order_release);
        }
    }

    ScopedStallNote(const ScopedStallNote&) = delete;
    ScopedStallNote& operator=(const ScopedStallNote&) = delete;

private:
    StallSlot* slot_ = nullptr;
    uint32_t prev_kind_ = 0;
    uint64_t prev_arg_ = 0;
    uint64_t prev_since_ = 0;
};

// Async-signal-safe variant that updates an already-registered thread slot without allocating
// or calling snprintf (safe inside SIGSEGV fault handlers such as EnsureWarm).
class ScopedSignalSafeStallNote {
public:
    explicit ScopedSignalSafeStallNote(StallWaitKind kind, uint64_t arg = 0) noexcept {
        slot_ = StallWatchdog::TryGetInitializedThreadSlot();
        if (!slot_) return;
        const uint32_t d = slot_->depth.load(std::memory_order_relaxed);
        prev_kind_ = slot_->kind.load(std::memory_order_relaxed);
        prev_arg_ = slot_->arg.load(std::memory_order_relaxed);
        prev_since_ = slot_->since_ms.load(std::memory_order_relaxed);
        slot_->depth.store(d + 1u, std::memory_order_relaxed);
        slot_->arg.store(arg, std::memory_order_relaxed);
        slot_->since_ms.store(StallWatchdog::CoarseNowMs(), std::memory_order_relaxed);
        slot_->kind.store(static_cast<uint32_t>(kind), std::memory_order_release);
    }

    ~ScopedSignalSafeStallNote() noexcept {
        if (!slot_) return;
        const uint32_t d = slot_->depth.load(std::memory_order_relaxed);
        const uint32_t next_d = (d > 0u) ? (d - 1u) : 0u;
        slot_->depth.store(next_d, std::memory_order_relaxed);
        if (next_d == 0u) {
            slot_->kind.store(static_cast<uint32_t>(StallWaitKind::None), std::memory_order_release);
            slot_->arg.store(0ull, std::memory_order_relaxed);
            slot_->since_ms.store(0ull, std::memory_order_relaxed);
        } else {
            slot_->arg.store(prev_arg_, std::memory_order_relaxed);
            slot_->since_ms.store(prev_since_, std::memory_order_relaxed);
            slot_->kind.store(prev_kind_, std::memory_order_release);
        }
    }

    ScopedSignalSafeStallNote(const ScopedSignalSafeStallNote&) = delete;
    ScopedSignalSafeStallNote& operator=(const ScopedSignalSafeStallNote&) = delete;

private:
    StallSlot* slot_ = nullptr;
    uint32_t prev_kind_ = 0;
    uint64_t prev_arg_ = 0;
    uint64_t prev_since_ = 0;
};

} // namespace mariachii::platform
