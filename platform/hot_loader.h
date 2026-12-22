// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "platform/hot_abi.h"

#include <atomic>
#include <csetjmp>
#include <cstddef>
#include <cstdint>
#include <pthread.h>
#include <string>
#include <utility>
#include <vector>

#if !defined(MARIACHII_HOST_BUILD) && !defined(MARIACHII_PUBLIC_BUILD)
#include <ps5platform/exec.h>
#endif

namespace mariachii::hot {

struct HotFaultInfo {
    HotSlot slot = HotSlot::SyncPolicy;
    uint32_t gen = 0;
    uintptr_t rx_base = 0;
    size_t code_bytes = 0;
    size_t offset = 0;
};

#ifdef MARIACHII_PUBLIC_BUILD

// Zero-overhead public build stub: compiles completely away, zero ELF code, zero allocations.
class HotLoader {
public:
    static constexpr uint32_t kRollbackDepth = 4u;
    static constexpr uint32_t kMaxQsbrCores = kMaxHotReaders;

    void Init(const HotHostApi* /*host_api*/ = nullptr) {}
    void Shutdown() {}

    bool LoadModule(HotSlot /*slot*/, const uint8_t* /*elf*/, size_t /*len*/,
                    std::string* out_json = nullptr) {
        if (out_json) *out_json = "{\"ok\":false,\"error\":\"disabled in public build\"}";
        return false;
    }
    bool UnloadSlot(HotSlot /*slot*/, std::string* out_json = nullptr) {
        if (out_json) *out_json = "{\"ok\":false,\"error\":\"disabled in public build\"}";
        return false;
    }
    bool RollbackSlot(HotSlot /*slot*/, std::string* out_json = nullptr) {
        if (out_json) *out_json = "{\"ok\":false,\"error\":\"disabled in public build\"}";
        return false;
    }
    bool StageRestoreBaseline(std::string* out_json = nullptr) {
        if (out_json) *out_json = "{\"ok\":false,\"error\":\"disabled in public build\"}";
        return false;
    }
    void CommitPendingAtFrameBoundary(uint64_t /*frame_seq*/) {}
    void TryReclaimRetired() {}

    bool HasActive(HotSlot /*slot*/) const noexcept { return false; }
    uint32_t AcquireDynamicReaderId() noexcept { return UINT32_MAX; }
    void ReleaseDynamicReaderId(uint32_t /*reader_id*/) noexcept {}

    void EnterReadEpoch(uint32_t /*core_id*/) noexcept {}
    void ExitReadEpoch(uint32_t /*core_id*/) noexcept {}

    const void* AcquireActive(HotSlot /*slot*/, void** out_state = nullptr) const noexcept {
        if (out_state) *out_state = nullptr;
        return nullptr;
    }
    bool ContainsCodeAddress(uintptr_t /*rip*/, HotFaultInfo* /*out*/ = nullptr) const noexcept {
        return false;
    }
    bool TryRecoverFault(uintptr_t /*rip*/, uintptr_t /*fault_addr*/, int /*sig*/) noexcept {
        return false;
    }
    void MarkSlotFaulted(HotSlot /*slot*/) noexcept {}
    void InstallSignalHandlersForTests() {}

    uint64_t CommitSeq() const noexcept { return 0ull; }
    uint64_t CurrentFrame() const noexcept { return 0ull; }
    uint32_t ActiveGen(HotSlot /*slot*/) const noexcept { return 0u; }
    uint32_t PendingGen(HotSlot /*slot*/) const noexcept { return 0u; }
    bool HasPending(HotSlot /*slot*/) const noexcept { return false; }
    uint64_t Invocations(HotSlot /*slot*/) const noexcept { return 0ull; }
    bool IsFaulted(HotSlot /*slot*/) const noexcept { return false; }
    uint32_t FaultCount(HotSlot /*slot*/) const noexcept { return 0u; }
    bool FaultRecovered(HotSlot /*slot*/) const noexcept { return false; }

    std::string FormatStatusJson() const { return "[]"; }
};

inline HotLoader& GlobalHotLoader() {
    static HotLoader inst;
    return inst;
}

template <typename OpsType>
struct HotActiveGuard {
    const OpsType* ops = nullptr;
    void* state = nullptr;
    uint32_t gen = 0u;
    uint32_t reader_id = 0u;

    HotActiveGuard(HotSlot, HotReaderId) noexcept {}
    HotActiveGuard(HotSlot, uint32_t) noexcept {}
    ~HotActiveGuard() noexcept = default;
    HotActiveGuard(const HotActiveGuard&) = delete;
    HotActiveGuard& operator=(const HotActiveGuard&) = delete;
    HotActiveGuard(HotActiveGuard&&) noexcept = default;
    HotActiveGuard& operator=(HotActiveGuard&&) noexcept = default;

    constexpr explicit operator bool() const noexcept { return false; }

    template <typename FnPtr, typename Ret, typename... Args>
    constexpr bool Call(FnPtr, Ret*, Args&&...) const noexcept {
        return false;
    }
    template <typename FnPtr, typename... Args>
    constexpr bool CallVoid(FnPtr, Args&&...) const noexcept {
        return false;
    }
};

#define MARIACHII_HOT_HAS_ACTIVE(slot) (false)
#define MARIACHII_HOT_SCOPED_ACQUIRE(var, slot, OpsType, reader_id) \
    ::mariachii::hot::HotActiveGuard<OpsType> var((slot), (reader_id))
#define MARIACHII_HOT_CALL_GUARDED(slot, OpsType, reader_id, fn_field, out_ok, out_ret, ...) \
    do {                                                                                      \
        (out_ok) = false;                                                                     \
    } while (0)
#define MARIACHII_HOT_CALL_GUARDED_VOID(slot, OpsType, reader_id, fn_field, out_ok, ...) \
    do {                                                                                 \
        (out_ok) = false;                                                                \
    } while (0)

#else

class HotLoader {
public:
    static constexpr uint32_t kRollbackDepth = 4u;
    static constexpr uint32_t kMaxQsbrCores = kMaxHotReaders;
    static constexpr size_t kMaxLiveSlabs = 64u;

    struct LoadedModule {
        HotSlot slot = HotSlot::SyncPolicy;
        uint32_t gen = 0;
        char sha256[65]{};
        void* exec_base = nullptr;
        void* write_base = nullptr;
        size_t rx_bytes = 0;
        size_t total_bytes = 0;
        uint64_t applied_frame = 0;
        uint64_t retire_epoch = 0;
        const void* ops = nullptr;
        uint32_t ops_size = 0;
        void* mod_state = nullptr;
        HotModuleInitFn init_fn = nullptr;
        HotModuleDetachFn detach_fn = nullptr;
        int32_t slab_index = -1;
        bool initialized = false;
        std::atomic<uint32_t> inflight{0u};
        std::atomic<uint64_t> invocations{0ull};
        std::atomic<uint64_t> first_exec_frame{0ull};
        std::atomic<uint64_t> last_exec_frame{0ull};
#ifndef MARIACHII_HOST_BUILD
        ps5_exec_region ps5_region{};
        bool ps5_region_valid = false;
#endif
    };

    struct alignas(64) HotFaultFrame {
        std::atomic<uint32_t> armed{0u};
        std::atomic<uintptr_t> thread_id{0u};
        HotSlot slot = HotSlot::SyncPolicy;
        uint32_t gen = 0u;
        bool is_lifecycle = false;
        sigjmp_buf env{};
        volatile uintptr_t fault_rip = 0u;
        volatile uintptr_t fault_addr = 0u;
        volatile int fault_sig = 0;
    };

    HotLoader();
    ~HotLoader();

    HotLoader(const HotLoader&) = delete;
    HotLoader& operator=(const HotLoader&) = delete;

    // Initializes host callback table (uses built-in defaults if host_api == nullptr).
    void Init(const HotHostApi* host_api = nullptr);
    void Shutdown();

    // Parses, validates, relocates, and initializes an ELF64 ET_REL x86-64 .o module into pending_[slot].
    // Does not activate until CommitPendingAtFrameBoundary(frame_seq).
    bool LoadModule(HotSlot slot, const uint8_t* elf, size_t len, std::string* out_json = nullptr);

    // Stages clearing active_[slot] back to built-in default on next frame boundary.
    bool UnloadSlot(HotSlot slot, std::string* out_json = nullptr);

    // Stages previous generation from rollback ring, or unloads gen 1 back to built-in default (gen 0).
    bool RollbackSlot(HotSlot slot, std::string* out_json = nullptr);

    // Stages unloading all slots back to built-in defaults and clearing history/fault state.
    bool StageRestoreBaseline(std::string* out_json = nullptr);

    // Quiescent swap of all pending slots at frame boundary + QSBR reclamation of evicted/quarantined modules.
    void CommitPendingAtFrameBoundary(uint64_t frame_seq);

    // Attempts to reclaim retired/quarantined modules whose QSBR grace period has elapsed.
    void TryReclaimRetired();

    // Ultra-fast (~0.5 ns) check before entering QSBR or arming a fault frame.
    bool HasActive(HotSlot slot) const noexcept {
        const uint32_t si = static_cast<uint32_t>(slot);
        if (si >= kHotSlotCount) return false;
        return active_[si].load(std::memory_order_relaxed) != nullptr &&
               !faulted_[si].load(std::memory_order_relaxed);
    }

    // Lock-free dynamic reader slot allocator over [DynamicBase..MaxReaders-1] (zero thread_local).
    uint32_t AcquireDynamicReaderId() noexcept;
    void ReleaseDynamicReaderId(uint32_t reader_id) noexcept;

    // Lock-free per-core QSBR reader epochs (zero thread_local, zero locks).
    void EnterReadEpoch(uint32_t reader_id) noexcept {
        if (reader_id >= kMaxQsbrCores) return;
        const uint64_t ep = global_epoch_.load(std::memory_order_acquire);
        qsbr_[reader_id].epoch.store(ep, std::memory_order_seq_cst);
    }
    void ExitReadEpoch(uint32_t reader_id) noexcept {
        if (reader_id >= kMaxQsbrCores) return;
        qsbr_[reader_id].epoch.store(0ull, std::memory_order_release);
    }

    // Acquires active module under QSBR + inflight refcount + invocation telemetry.
    // Returns nullptr (with zero QSBR writes on idle slots) if no active non-faulted module.
    LoadedModule* AcquireModuleGuarded(HotSlot slot, uint32_t reader_id,
                                       const void** out_ops, void** out_state,
                                       uint32_t* out_gen = nullptr) noexcept;
    void ReleaseModuleGuarded(LoadedModule* mod, uint32_t reader_id) noexcept;

    // Arm/disarm per-reader fault recovery frame (zero thread_local, async-signal-safe).
    HotFaultFrame* ArmFaultFrame(uint32_t reader_id, HotSlot slot, uint32_t gen,
                                 bool is_lifecycle = false) noexcept;
    void DisarmFaultFrame(uint32_t reader_id) noexcept;

    // Non-inlined sigsetjmp trampoline: executes fn(ctx) inside an armed HotFaultFrame.
    // Returns true on normal completion, false if recovered from SIGSEGV/SIGILL/SIGBUS/SIGFPE.
    bool InvokeGuardedRaw(uint32_t reader_id, HotSlot slot, uint32_t gen,
                          void (*fn)(void* ctx), void* ctx,
                          bool is_lifecycle = false, int* out_fault_sig = nullptr) noexcept;

    // Legacy lock-free active dispatch (retained for backward compatibility during transition).
    const void* AcquireActive(HotSlot slot, void** out_state = nullptr) const noexcept;

    // Lock-free, async-signal-safe RX slab address lookup (safe inside signal handlers).
    bool ContainsCodeAddress(uintptr_t rip, HotFaultInfo* out = nullptr) const noexcept;

    // Async-signal-safe fault recovery called from SIGSEGV/SIGILL/SIGBUS/SIGFPE handlers.
    // If calling thread is inside an armed HotFaultFrame, quarantines module and siglongjmps (never returns!).
    // Otherwise checks ContainsCodeAddress and marks slot faulted before returning false.
    bool TryRecoverFault(uintptr_t rip, uintptr_t fault_addr, int sig) noexcept;

    // Marks slot as faulted (atomic, signal-safe).
    void MarkSlotFaulted(HotSlot slot) noexcept;

    // Installs SIGSEGV/SIGILL/SIGBUS/SIGFPE recovery handlers for standalone Linux host tests.
    void InstallSignalHandlersForTests();

    uint64_t CommitSeq() const noexcept { return commit_seq_.load(std::memory_order_acquire); }
    uint64_t CurrentFrame() const noexcept { return current_frame_.load(std::memory_order_acquire); }
    uint32_t ActiveGen(HotSlot slot) const noexcept;
    uint32_t PendingGen(HotSlot slot) const noexcept;
    bool HasPending(HotSlot slot) const noexcept;
    uint64_t Invocations(HotSlot slot) const noexcept;
    bool IsFaulted(HotSlot slot) const noexcept;
    uint32_t FaultCount(HotSlot slot) const noexcept;
    bool FaultRecovered(HotSlot slot) const noexcept;

    std::string FormatStatusJson() const;

    const HotHostApi& HostApi() const { return host_api_; }

private:
    struct alignas(64) QsbrSlot {
        std::atomic<uint64_t> epoch{0};
    };

    // Lock-free async-signal-safe descriptor table for ContainsCodeAddress().
    struct LiveSlabEntry {
        std::atomic<uint64_t> seq{0};
        std::atomic<uintptr_t> rx_base{0};
        std::atomic<size_t> rx_bytes{0};
        std::atomic<uint32_t> slot{0};
        std::atomic<uint32_t> gen{0};
    };

    struct PendingSlot {
        LoadedModule* mod = nullptr;
        bool has_pending = false;
        bool is_rollback = false;
        bool is_unload = false;
    };

    static HotHostApi DefaultHostApi();
    bool AllocateSlab(size_t rx_bytes, size_t total_bytes, LoadedModule* mod, std::string* err);
    bool FinalizeSlabProtection(LoadedModule* mod, std::string* err);
    void FreeModule(LoadedModule* mod);
    int32_t RegisterLiveSlab(const LoadedModule* mod);
    void UnregisterLiveSlab(int32_t idx);
    bool IsModuleQuiescent(const LoadedModule* mod) const noexcept;
    void SweepFaultQuarantineLocked();
    void ReclaimRetiredLocked();
    void DestroyPendingLocked(uint32_t si);

    mutable pthread_mutex_t mtx_ = PTHREAD_MUTEX_INITIALIZER;
    HotHostApi host_api_{};
    bool initialized_ = false;

    std::atomic<LoadedModule*> active_[kHotSlotCount]{};
    std::atomic<LoadedModule*> fault_quarantine_[kHotSlotCount]{};
    std::atomic<bool> faulted_[kHotSlotCount]{};
    std::atomic<uint32_t> fault_count_[kHotSlotCount]{};
    std::atomic<int> fault_sig_[kHotSlotCount]{};
    std::atomic<uintptr_t> fault_rip_[kHotSlotCount]{};
    std::atomic<uintptr_t> fault_addr_[kHotSlotCount]{};
    std::atomic<uint32_t> fault_gen_[kHotSlotCount]{};
    std::atomic<bool> fault_recovered_[kHotSlotCount]{};
    std::atomic<bool> has_pending_atomic_[kHotSlotCount]{};
    std::atomic<uint32_t> pending_gen_atomic_[kHotSlotCount]{};

    PendingSlot pending_[kHotSlotCount]{};
    LoadedModule* history_[kHotSlotCount][kRollbackDepth]{};
    uint32_t history_count_[kHotSlotCount]{};
    uint32_t next_gen_[kHotSlotCount]{};

    std::vector<LoadedModule*> retired_;
    std::atomic<uint64_t> global_epoch_{1};
    std::atomic<uint64_t> current_frame_{0};
    std::atomic<uint64_t> commit_seq_{0};
    std::atomic<uint32_t> dynamic_reader_mask_{0u};
    QsbrSlot qsbr_[kMaxQsbrCores]{};
    HotFaultFrame fault_frames_[kMaxQsbrCores]{};
    LiveSlabEntry live_slabs_[kMaxLiveSlabs]{};
};

HotLoader& GlobalHotLoader();

inline const void* AcquireActiveOpsGlobal(HotSlot slot, void** out_state) {
    return GlobalHotLoader().AcquireActive(slot, out_state);
}

// RAII QSBR + inflight + fault-guarded active module handle (zero thread_local).
template <typename OpsType>
class HotActiveGuard {
public:
    const OpsType* ops = nullptr;
    void* state = nullptr;
    uint32_t gen = 0u;
    uint32_t reader_id = UINT32_MAX;

    HotActiveGuard(HotSlot slot, HotReaderId rid, HotLoader* loader = nullptr) noexcept
        : HotActiveGuard(slot, static_cast<uint32_t>(rid), loader) {}

    HotActiveGuard(HotSlot slot, uint32_t rid, HotLoader* loader = nullptr) noexcept
        : slot_(slot), loader_(loader ? loader : &GlobalHotLoader()) {
        if (!loader_->HasActive(slot)) return;
        if (rid == UINT32_MAX) {
            reader_id = loader_->AcquireDynamicReaderId();
            owns_dynamic_rid_ = (reader_id != UINT32_MAX);
        } else {
            reader_id = rid;
        }
        const void* raw_ops = nullptr;
        mod_ = loader_->AcquireModuleGuarded(slot, reader_id, &raw_ops, &state, &gen);
        if (mod_ != nullptr) {
            ops = static_cast<const OpsType*>(raw_ops);
        } else if (owns_dynamic_rid_) {
            loader_->ReleaseDynamicReaderId(reader_id);
            owns_dynamic_rid_ = false;
            reader_id = UINT32_MAX;
        }
    }

    ~HotActiveGuard() noexcept { Reset(); }

    HotActiveGuard(const HotActiveGuard&) = delete;
    HotActiveGuard& operator=(const HotActiveGuard&) = delete;

    HotActiveGuard(HotActiveGuard&& other) noexcept
        : ops(other.ops),
          state(other.state),
          gen(other.gen),
          reader_id(other.reader_id),
          slot_(other.slot_),
          loader_(other.loader_),
          mod_(other.mod_),
          owns_dynamic_rid_(other.owns_dynamic_rid_) {
        other.ops = nullptr;
        other.state = nullptr;
        other.gen = 0u;
        other.reader_id = UINT32_MAX;
        other.mod_ = nullptr;
        other.owns_dynamic_rid_ = false;
    }

    HotActiveGuard& operator=(HotActiveGuard&& other) noexcept {
        if (this != &other) {
            Reset();
            ops = other.ops;
            state = other.state;
            gen = other.gen;
            reader_id = other.reader_id;
            slot_ = other.slot_;
            loader_ = other.loader_;
            mod_ = other.mod_;
            owns_dynamic_rid_ = other.owns_dynamic_rid_;
            other.ops = nullptr;
            other.state = nullptr;
            other.gen = 0u;
            other.reader_id = UINT32_MAX;
            other.mod_ = nullptr;
            other.owns_dynamic_rid_ = false;
        }
        return *this;
    }

    explicit operator bool() const noexcept { return ops != nullptr && mod_ != nullptr; }

    void Reset() noexcept {
        if (mod_ != nullptr && loader_ != nullptr) {
            loader_->ReleaseModuleGuarded(mod_, reader_id);
        }
        if (owns_dynamic_rid_ && loader_ != nullptr) {
            loader_->ReleaseDynamicReaderId(reader_id);
        }
        ops = nullptr;
        state = nullptr;
        gen = 0u;
        reader_id = UINT32_MAX;
        mod_ = nullptr;
        owns_dynamic_rid_ = false;
    }

    // Invokes (ops->*member)(args..., state) inside an armed sigsetjmp fault frame.
    // Returns true if executed without faulting, false if inactive / null fn / fault recovered.
    template <typename Ret, typename... FnArgs, typename... CallArgs>
    bool Call(Ret (*OpsType::*member)(FnArgs...), Ret* out_ret, CallArgs&&... args) const noexcept {
        if (!ops || !mod_ || !loader_) return false;
        auto fn = ops->*member;
        if (fn == nullptr) return false;
        auto invoke = [&]() {
            Ret r = fn(std::forward<CallArgs>(args)..., state);
            if (out_ret) *out_ret = r;
        };
        using InvokeT = decltype(invoke);
        return loader_->InvokeGuardedRaw(
            reader_id, slot_, gen,
            [](void* p) { (*static_cast<InvokeT*>(p))(); },
            &invoke);
    }

    // Void-returning variant: invokes (ops->*member)(args..., state) inside an armed fault frame.
    template <typename... FnArgs, typename... CallArgs>
    bool CallVoid(void (*OpsType::*member)(FnArgs...), CallArgs&&... args) const noexcept {
        if (!ops || !mod_ || !loader_) return false;
        auto fn = ops->*member;
        if (fn == nullptr) return false;
        auto invoke = [&]() { fn(std::forward<CallArgs>(args)..., state); };
        using InvokeT = decltype(invoke);
        return loader_->InvokeGuardedRaw(
            reader_id, slot_, gen,
            [](void* p) { (*static_cast<InvokeT*>(p))(); },
            &invoke);
    }

private:
    HotSlot slot_ = HotSlot::SyncPolicy;
    HotLoader* loader_ = nullptr;
    HotLoader::LoadedModule* mod_ = nullptr;
    bool owns_dynamic_rid_ = false;
};

#define MARIACHII_HOT_HAS_ACTIVE(slot) (::mariachii::hot::GlobalHotLoader().HasActive((slot)))
#define MARIACHII_HOT_SCOPED_ACQUIRE(var, slot, OpsType, reader_id) \
    ::mariachii::hot::HotActiveGuard<OpsType> var((slot), (reader_id))
#define MARIACHII_HOT_CALL_GUARDED(slot, OpsType, reader_id, fn_field, out_ok, out_ret, ...)            \
    do {                                                                                                \
        (out_ok) = false;                                                                               \
        if (::mariachii::hot::GlobalHotLoader().HasActive((slot))) {                                    \
            ::mariachii::hot::HotActiveGuard<OpsType> _hot_guard_((slot), (reader_id));                 \
            if (_hot_guard_) {                                                                          \
                (out_ok) = _hot_guard_.Call(&OpsType::fn_field, &(out_ret) __VA_OPT__(, ) __VA_ARGS__); \
            }                                                                                           \
        }                                                                                               \
    } while (0)
#define MARIACHII_HOT_CALL_GUARDED_VOID(slot, OpsType, reader_id, fn_field, out_ok, ...)       \
    do {                                                                                       \
        (out_ok) = false;                                                                      \
        if (::mariachii::hot::GlobalHotLoader().HasActive((slot))) {                           \
            ::mariachii::hot::HotActiveGuard<OpsType> _hot_guard_((slot), (reader_id));        \
            if (_hot_guard_) {                                                                 \
                (out_ok) = _hot_guard_.CallVoid(&OpsType::fn_field __VA_OPT__(, ) __VA_ARGS__);\
            }                                                                                  \
        }                                                                                      \
    } while (0)

#endif

} // namespace mariachii::hot
