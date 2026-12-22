// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <cstddef>
#include <cstdint>

namespace mariachii::hot {

inline constexpr uint32_t kHotAbiVersion = 2u;

enum class HotSlot : uint32_t {
    SyncPolicy = 0,
    Stage1Prep = 1,
    Stage2Sched = 2,
    ResidencyPolicy = 3,
    HleServiceHook = 4,
    JitTier2Emit = 5,
    ShaderPolicy = 6,
    ResolvePolicy = 7,
    Count = 8,
};

inline constexpr uint32_t kHotSlotCount = static_cast<uint32_t>(HotSlot::Count);

// Fixed per-thread QSBR + fault-frame reader IDs (zero thread_local!).
enum class HotReaderId : uint32_t {
    GuestCore0 = 0,
    GuestCore1 = 1,
    GuestCore2 = 2,
    GuestCore3 = 3,
    GuestCore4 = 4,
    GuestCore5 = 5,
    RenderThread = 6,
    Stage2Worker1 = 7,
    Stage2Worker2 = 8,
    Stage2Worker3 = 9,
    Stage1GpuThread = 10,
    DisplayThread = 11,
    AudioThread = 12,
    AsyncCompile0 = 13,
    AsyncCompile1 = 14,
    AsyncCompile2 = 15,
    AsyncCompile3 = 16,
    BgAco0 = 17,
    BgAco1 = 18,
    PrefetchThread = 19,
    DebugThread = 20,
    DynamicBase = 21,
    MaxReaders = 32,
};

inline constexpr uint32_t kMaxHotReaders = static_cast<uint32_t>(HotReaderId::MaxReaders);

inline const char* HotSlotName(HotSlot slot) {
    switch (slot) {
        case HotSlot::SyncPolicy: return "sync_policy";
        case HotSlot::Stage1Prep: return "stage1_prep";
        case HotSlot::Stage2Sched: return "stage2_sched";
        case HotSlot::ResidencyPolicy: return "residency_policy";
        case HotSlot::HleServiceHook: return "hle_service_hook";
        case HotSlot::JitTier2Emit: return "jit_tier2_emit";
        case HotSlot::ShaderPolicy: return "shader_policy";
        case HotSlot::ResolvePolicy: return "resolve_policy";
        case HotSlot::Count: break;
    }
    return "unknown";
}

inline bool HotStrEqI(const char* a, const char* b) {
    if (!a || !b) return false;
    while (*a && *b) {
        char ca = *a++;
        char cb = *b++;
        if (ca >= 'A' && ca <= 'Z') ca = static_cast<char>(ca - 'A' + 'a');
        if (cb >= 'A' && cb <= 'Z') cb = static_cast<char>(cb - 'A' + 'a');
        if (ca != cb) return false;
    }
    return *a == '\0' && *b == '\0';
}

inline bool ParseHotSlot(const char* name, HotSlot* out) {
    if (!name || !out) return false;
    if (HotStrEqI(name, "sync_policy") || HotStrEqI(name, "SyncPolicy") || HotStrEqI(name, "0")) {
        *out = HotSlot::SyncPolicy;
        return true;
    }
    if (HotStrEqI(name, "stage1_prep") || HotStrEqI(name, "Stage1Prep") || HotStrEqI(name, "1")) {
        *out = HotSlot::Stage1Prep;
        return true;
    }
    if (HotStrEqI(name, "stage2_sched") || HotStrEqI(name, "Stage2Sched") || HotStrEqI(name, "2")) {
        *out = HotSlot::Stage2Sched;
        return true;
    }
    if (HotStrEqI(name, "residency_policy") || HotStrEqI(name, "ResidencyPolicy") || HotStrEqI(name, "3")) {
        *out = HotSlot::ResidencyPolicy;
        return true;
    }
    if (HotStrEqI(name, "hle_service_hook") || HotStrEqI(name, "HleServiceHook") || HotStrEqI(name, "4")) {
        *out = HotSlot::HleServiceHook;
        return true;
    }
    if (HotStrEqI(name, "jit_tier2_emit") || HotStrEqI(name, "JitTier2Emit") || HotStrEqI(name, "5")) {
        *out = HotSlot::JitTier2Emit;
        return true;
    }
    if (HotStrEqI(name, "shader_policy") || HotStrEqI(name, "ShaderPolicy") || HotStrEqI(name, "6")) {
        *out = HotSlot::ShaderPolicy;
        return true;
    }
    if (HotStrEqI(name, "resolve_policy") || HotStrEqI(name, "ResolvePolicy") || HotStrEqI(name, "7")) {
        *out = HotSlot::ResolvePolicy;
        return true;
    }
    return false;
}

// Plain C-ABI host callback table supplied to every hot-loaded native module.
extern "C" {

struct HotHostApi {
    uint32_t abi_version;
    uint32_t struct_size;
    void (*log_msg)(const char* fmt, ...);
    uint64_t (*now_ns)();
    const void* (*get_hot_config)(); // returns const mariachii::hot::HotConfig*
    void* (*alloc_bytes)(size_t size, size_t align);
    void (*free_bytes)(void* ptr);
    void* (*mem_copy)(void* dst, const void* src, size_t n);
    void* (*mem_set)(void* dst, int v, size_t n);
    int (*mem_cmp)(const void* a, const void* b, size_t n);
    uint64_t (*current_frame)();
};

// Strategy vtable POD structs — each begins with {uint32_t struct_size; uint32_t flags;}.
// Optional function pointers may be nullptr to defer to the host's built-in policy.

struct HotSyncOps {
    uint32_t struct_size;
    uint32_t flags;
    bool (*classify_sem)(const void* input_pod, void* order_obj, void* shadow_order_obj,
                         void* out_result, void* mod_state);
};

struct HotStage1Ops {
    uint32_t struct_size;
    uint32_t flags;
    bool (*on_frame_begin)(uint32_t slot, uint64_t frame_seq, void* mod_state);
    // Returns -1 = default, 0 = skip prefix prep, 1 = prepare prefix.
    int32_t (*should_prepare_prefix)(uint32_t draw_count, uint32_t planned_count, void* mod_state);
    // Returns true if observed/handled.
    bool (*on_mme64_macro)(uint32_t method, uint32_t param_count, uint32_t subch, void* mod_state);
};

struct HotStage2Ops {
    uint32_t struct_size;
    uint32_t flags;
    uint32_t (*pick_chunk_draws)(uint32_t total_draws, uint32_t workers, void* mod_state);
    // Returns 0 = default, or clamped worker count [1..max_workers].
    uint32_t (*pick_worker_count)(uint32_t total_draws, uint32_t max_workers, void* mod_state);
};

struct HotResidencyOps {
    uint32_t struct_size;
    uint32_t flags;
    uint32_t (*score_evict_budget)(uint64_t dm_free_bytes, uint32_t vram_mib, void* mod_state);
    // Returns 0 = default, or override stale age in frames.
    uint32_t (*pick_stale_age)(uint64_t dm_free_bytes, uint32_t vram_mib, uint32_t base_age,
                               void* mod_state);
};

struct HotHleOps {
    uint32_t struct_size;
    uint32_t flags;
    // Returns true if handled/overridden with *out_rc, false to run built-in HLE.
    bool (*on_service_call)(const char* svc_name, uint32_t cmd_id, uint32_t dom_kind,
                            uint32_t* args4, int32_t* out_rc, void* mod_state);
};

struct HotJitOps {
    uint32_t struct_size;
    uint32_t flags;
    bool (*should_promote_tier2)(uint64_t guest_pc, uint32_t exec_count, uint32_t insn_count,
                                 void* mod_state);
    // Returns 0 = default, or override JIT DM reclaim threshold in MiB.
    uint32_t (*pick_reclaim_threshold_mib)(uint64_t dm_free_bytes, uint32_t committed_mib,
                                           void* mod_state);
};

// HotShaderOps::should_defer_bg_aco flags bitmask.
inline constexpr uint32_t kHotShaderFlagHasSsboWrite = 1u << 0;
inline constexpr uint32_t kHotShaderFlagGplReady = 1u << 1;
inline constexpr uint32_t kHotShaderFlagIsMesh = 1u << 2;

struct HotShaderOps {
    uint32_t struct_size;
    uint32_t flags;
    // Returns 0 = default, 1 = force sync compile, 2 = force background ACO compile.
    uint32_t (*should_defer_bg_aco)(uint64_t vs_va, uint64_t fs_va, uint32_t color_att_count,
                                    uint32_t flags, void* mod_state);
};

// HotResolveOps::check_2d_array_promo flags bitmask.
inline constexpr uint32_t kHotResolveFlagEligibility = 1u << 0;
inline constexpr uint32_t kHotResolveFlagHitLayer0Mip0 = 1u << 1;
inline constexpr uint32_t kHotResolveFlagFromVol = 1u << 2;
inline constexpr uint32_t kHotResolveFlagVolIsType5 = 1u << 3;
inline constexpr uint32_t kHotResolveFlagFromRt = 1u << 4;

struct HotResolveOps {
    uint32_t struct_size;
    uint32_t flags;
    // Returns 0 = default, 1 = force allow/promote, 2 = force reject/skip.
    uint32_t (*check_2d_array_promo)(uint64_t tex_gva, uint32_t width, uint32_t height,
                                     uint32_t depth, uint32_t nmip, uint32_t vk_fmt,
                                     uint32_t hit_layers, uint32_t flags, void* mod_state);
    // Returns 0 = default, 1 = force allow sub-slice routing, 2 = force reject.
    uint32_t (*should_route_vol_subslice)(uint64_t tex_gva, uint64_t vol_gva,
                                          uint32_t width, uint32_t height, uint32_t layer,
                                          uint32_t base_mip, uint32_t vl_mips,
                                          uint32_t is_storage, void* mod_state);
    // Returns true to override clear color RGBA, false for built-in default.
    bool (*pick_vol_clear_rgba)(uint64_t tex_gva, uint32_t width, uint32_t height,
                                uint32_t depth, uint32_t vk_fmt,
                                float out_rgba[4], void* mod_state);
};

// Required module entry point ("mariachii_hot_init") and optional teardown ("mariachii_hot_detach").
using HotModuleInitFn = int (*)(const HotHostApi* host, uint32_t slot, void* prev_state,
                                void** out_state, const void** out_ops, uint32_t* out_ops_size);
using HotModuleDetachFn = void (*)(void* state);

} // extern "C"

inline constexpr uint32_t HotSlotExpectedOpsSize(HotSlot slot) {
    switch (slot) {
        case HotSlot::SyncPolicy: return static_cast<uint32_t>(sizeof(HotSyncOps));
        case HotSlot::Stage1Prep: return static_cast<uint32_t>(sizeof(HotStage1Ops));
        case HotSlot::Stage2Sched: return static_cast<uint32_t>(sizeof(HotStage2Ops));
        case HotSlot::ResidencyPolicy: return static_cast<uint32_t>(sizeof(HotResidencyOps));
        case HotSlot::HleServiceHook: return static_cast<uint32_t>(sizeof(HotHleOps));
        case HotSlot::JitTier2Emit: return static_cast<uint32_t>(sizeof(HotJitOps));
        case HotSlot::ShaderPolicy: return static_cast<uint32_t>(sizeof(HotShaderOps));
        case HotSlot::ResolvePolicy: return static_cast<uint32_t>(sizeof(HotResolveOps));
        case HotSlot::Count: break;
    }
    return 0u;
}

template <typename OpsType>
struct HotActiveHandle {
    const OpsType* ops = nullptr;
    void* state = nullptr;
    explicit operator bool() const { return ops != nullptr; }
};

#ifdef MARIACHII_PUBLIC_BUILD

#define MARIACHII_HOT_ACTIVE_OPS(slot, OpsType) (static_cast<const OpsType*>(nullptr))
#define MARIACHII_HOT_ACTIVE_HANDLE(slot, OpsType) (::mariachii::hot::HotActiveHandle<OpsType>{nullptr, nullptr})

#else

class HotLoader;
HotLoader& GlobalHotLoader();
const void* AcquireActiveOpsGlobal(HotSlot slot, void** out_state);

template <typename OpsType>
inline const OpsType* ActiveOpsFor(HotSlot slot) {
    return static_cast<const OpsType*>(AcquireActiveOpsGlobal(slot, nullptr));
}

template <typename OpsType>
inline HotActiveHandle<OpsType> ActiveHandleFor(HotSlot slot) {
    void* st = nullptr;
    const void* ops = AcquireActiveOpsGlobal(slot, &st);
    return {static_cast<const OpsType*>(ops), st};
}

#define MARIACHII_HOT_ACTIVE_OPS(slot, OpsType) (::mariachii::hot::ActiveOpsFor<OpsType>(slot))
#define MARIACHII_HOT_ACTIVE_HANDLE(slot, OpsType) (::mariachii::hot::ActiveHandleFor<OpsType>(slot))

#endif

} // namespace mariachii::hot
