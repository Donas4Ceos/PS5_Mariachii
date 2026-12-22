// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <pthread.h>
#include <string>
#include <utility>
#include <vector>

namespace mariachii::hot {

struct alignas(64) HotConfig {
    // Sync / pacing
    uint32_t sync_mode = 1u;
    uint32_t vtx_static = 1u;
    uint32_t hle_dp_skip = 1u;
    uint32_t async_present = 0u;
    int32_t pacing_headroom_us = 0;

    // Stage 1 / Stage 2
    uint32_t stage2_chunk_draws = 96u;
    uint32_t stage2_workers = 4u;
    uint32_t stage2_spin_mode = 0u;
    uint32_t probe_compute_sync = 0u; // extra visibility before (1) or after (2) a dispatch
    uint32_t binding_plan_cache = 1u;
    uint32_t defer_image_views = 1u;
    uint32_t stage1_early_prefix = 1u;

    // W4 Memory / Residency
    uint32_t tex_vram_soft_mib = 2750u;
    uint32_t tex_vram_hard_mib = 2950u;
    uint32_t tex_vram_cap_mib = 3200u;
    uint32_t tex_reap_pace = 32u;
    uint32_t tex_warm_sources = 1u;
    uint32_t dm_pressure_low_mib = 1536u;
    uint32_t dm_pressure_high_mib = 1792u;
    uint32_t prefetch_max_units = 64u;
    uint32_t rt_retire_grace_frames = 600u;

    // W5 Shaders
    uint32_t pso_async_promote_ms = 0u;
    uint32_t pso_zero_omission = 1u;
    uint32_t pso_early_compile = 1u;

    // W3 JIT
    uint32_t jit_tier2_enable = 0u;
    uint32_t jit_tier2_threshold = 256u;
    uint32_t jit_compact_marks = 1u;
    uint32_t jit_leaf_inline = 1u;
    uint32_t jit_vector_fast = 1u;
    uint32_t jit_reclaim_high_mib = 320u;
    uint32_t jit_reclaim_low_mib = 192u;

    // W6 Affinities (bitmasks, 0 = leave default)
    uint64_t aff_guest_mask = 0xfddull;
    uint64_t aff_display_mask = (1ull << 5);
    uint64_t aff_render_mask = (1ull << 11);
    uint64_t aff_workers_mask = (1ull << 9) | (1ull << 7) | (1ull << 3);
    uint64_t aff_audio_mask = (1ull << 1);

    // HLE dynamic knobs
    uint32_t hle_log_level = 0u;
    uint32_t hle_fs_readahead_kb = 0u;
    uint32_t hle_audio_latency_ms = 80u;

    uint32_t readback_event = 1u;
    uint32_t readback_parallel = 1u;
    uint32_t readback_preempt = 1u;
    uint32_t readback_hash_min_kib = 4u;
    uint32_t arb_direct_wake = 1u;
    uint32_t arb_spin_steps = 0u;
    uint32_t proportional_sleep_budget = 0u;
    uint32_t handoff_spin_steps = 1024u;
    uint32_t guest_wake_yield = 1u;
    uint32_t dm_park_under_mib = 2048u;
    uint32_t scene_residency = 7u;
    uint32_t rescue_slice_us = 350u;
    uint32_t sleeper_grace_us = 100u;
    uint32_t host_slice_us = 700u;
    uint32_t warm_run_units = 16u;
    uint32_t aff_guest_assist_cpu = 1u;
    uint32_t jit_warm_plan = 1u;
    uint32_t spirv_prewarm = 1u;

    // Dev-only PS5 Fat/Slim hardware simulator (0 / 100 = native PS5 Pro; folds out in public builds)
    uint32_t sim_dm_ballast_mib = 0u;
    uint32_t sim_gpu_scale_pct = 100u;
};

inline constexpr HotConfig kDefaultHotConfig{};

#ifdef MARIACHII_PUBLIC_BUILD

struct HotRuntimeTelemetry {
    uint64_t affinity_applied_gen = 0;
    uint64_t jit_invalidate_count = 0;
    uint32_t jit_invalidate_last_scope = 0;
    uint64_t jit_invalidate_last_epoch = 0;
    uint64_t jit_invalidate_last_freed_bytes = 0;
    uint64_t shader_invalidate_count = 0;
    uint64_t shader_invalidate_last_va = 0;
    uint32_t shader_invalidate_last_evicted = 0;
    uint64_t fs_readahead_hits = 0;
    uint64_t fs_readahead_misses = 0;
    uint64_t binding_plan_hits = 0;
    uint64_t binding_plan_bypasses = 0;
    uint64_t jit_tier2_promotions = 0;
    uint64_t hle_hook_calls = 0;
    uint64_t pacing_adjustments = 0;
    uint32_t sim_dm_ballast_actual_mib = 0;
    uint32_t sim_gpu_ballast_copies = 0;
    uint32_t sim_gpu_ballast_actual_us = 0;
    uint32_t sim_gpu_ballast_target_us = 0;
};

class HotConfigManager {
public:
    const HotConfig& Active() const { return kDefaultHotConfig; }
    HotConfig ActiveSnapshot() const { return kDefaultHotConfig; }
    bool StageTransaction(const std::vector<std::pair<std::string, std::string>>&, std::string* err = nullptr) {
        if (err) *err = "hot config disabled in public build";
        return false;
    }
    bool StageReset() { return false; }
    bool StageRestoreBaseline() { return false; }
    bool StageRollback(std::string* err = nullptr) {
        if (err) *err = "hot config disabled in public build";
        return false;
    }
    bool CommitAtFrameBoundary(uint64_t, bool* out_affinity_changed = nullptr) {
        if (out_affinity_changed) *out_affinity_changed = false;
        return false;
    }
    bool ConsumeAffinityDirty() { return false; }
    uint64_t Generation() const { return 0ull; }
    uint64_t AppliedFrame() const { return 0ull; }
    uint32_t RollbackDepth() const { return 0u; }
    bool AffinityDirty() const { return false; }
    static bool IsKnownKey(const std::string&) { return false; }

    void RecordAffinityApplied() noexcept {}
    void RecordJitInvalidate(uint32_t /*scope*/, uint64_t /*epoch*/, uint64_t /*freed_bytes*/) noexcept {}
    void RecordShaderInvalidate(uint64_t /*va*/, uint32_t /*evicted*/) noexcept {}
    void RecordFsReadahead(bool /*hit*/) noexcept {}
    void RecordBindingPlan(bool /*hit*/) noexcept {}
    void RecordBindingPlanBatch(uint32_t /*hits*/, uint32_t /*bypasses*/) noexcept {}
    void RecordJitTier2Promotion() noexcept {}
    void RecordHleHookCall() noexcept {}
    void RecordPacingAdjust() noexcept {}
    void RecordSimDmBallast(uint32_t /*actual_mib*/) noexcept {}
    void RecordSimGpuBallast(uint32_t /*copies*/, uint32_t /*actual_us*/, uint32_t /*target_us*/) noexcept {}
    HotRuntimeTelemetry TelemetrySnapshot() const noexcept { return {}; }
    void ResetTelemetry() noexcept {}

    std::string FormatJson() const { return "{}"; }
};

#else

struct HotRuntimeTelemetry {
    uint64_t affinity_applied_gen = 0;
    uint64_t jit_invalidate_count = 0;
    uint32_t jit_invalidate_last_scope = 0;
    uint64_t jit_invalidate_last_epoch = 0;
    uint64_t jit_invalidate_last_freed_bytes = 0;
    uint64_t shader_invalidate_count = 0;
    uint64_t shader_invalidate_last_va = 0;
    uint32_t shader_invalidate_last_evicted = 0;
    uint64_t fs_readahead_hits = 0;
    uint64_t fs_readahead_misses = 0;
    uint64_t binding_plan_hits = 0;
    uint64_t binding_plan_bypasses = 0;
    uint64_t jit_tier2_promotions = 0;
    uint64_t hle_hook_calls = 0;
    uint64_t pacing_adjustments = 0;
    uint32_t sim_dm_ballast_actual_mib = 0;
    uint32_t sim_gpu_ballast_copies = 0;
    uint32_t sim_gpu_ballast_actual_us = 0;
    uint32_t sim_gpu_ballast_target_us = 0;
};

class HotConfigManager {
public:
    static constexpr uint32_t kHistoryDepth = 4u;

    HotConfigManager() = default;

    const HotConfig& Active() const {
        return slots_[active_idx_.load(std::memory_order_acquire) & 1u];
    }

    HotConfig ActiveSnapshot() const {
        return slots_[active_idx_.load(std::memory_order_acquire) & 1u];
    }

    uint64_t Generation() const {
        return generation_.load(std::memory_order_acquire);
    }

    uint64_t AppliedFrame() const {
        return applied_frame_.load(std::memory_order_acquire);
    }

    uint32_t RollbackDepth() const {
        return hist_count_.load(std::memory_order_acquire);
    }

    bool AffinityDirty() const {
        return affinity_dirty_.load(std::memory_order_acquire);
    }

    bool StageTransaction(const std::vector<std::pair<std::string, std::string>>& kvs, std::string* err = nullptr) {
        if (kvs.empty()) {
            if (err) *err = "empty transaction";
            return false;
        }
        pthread_mutex_lock(&mtx_);
        HotConfig candidate = pending_;
        bool aff_touched = false;
        for (const auto& kv : kvs) {
            if (!ApplyField(candidate, kv.first, kv.second, &aff_touched, err)) {
                pthread_mutex_unlock(&mtx_);
                return false;
            }
        }
        if (!ValidateInvariants(candidate, err)) {
            pthread_mutex_unlock(&mtx_);
            return false;
        }
        PushHistoryLocked(pending_);
        pending_ = candidate;
        pending_dirty_ = true;
        if (aff_touched) pending_affinity_dirty_ = true;
        pending_dirty_atomic_.store(true, std::memory_order_release);
        pthread_mutex_unlock(&mtx_);
        return true;
    }

    bool StageReset() {
        pthread_mutex_lock(&mtx_);
        PushHistoryLocked(pending_);
        const bool aff_diff = AffinityDiffers(pending_, kDefaultHotConfig);
        pending_ = kDefaultHotConfig;
        pending_dirty_ = true;
        if (aff_diff) pending_affinity_dirty_ = true;
        pending_dirty_atomic_.store(true, std::memory_order_release);
        pthread_mutex_unlock(&mtx_);
        return true;
    }

    // Resets pending_ back to kDefaultHotConfig and clears rollback history so baseline is unambiguous.
    bool StageRestoreBaseline() {
        pthread_mutex_lock(&mtx_);
        const bool aff_diff = AffinityDiffers(pending_, kDefaultHotConfig) ||
                              AffinityDiffers(Active(), kDefaultHotConfig);
        pending_ = kDefaultHotConfig;
        hist_head_ = 0u;
        hist_count_.store(0u, std::memory_order_release);
        pending_dirty_ = true;
        if (aff_diff) pending_affinity_dirty_ = true;
        pending_dirty_atomic_.store(true, std::memory_order_release);
        pthread_mutex_unlock(&mtx_);
        return true;
    }

    bool StageRollback(std::string* err = nullptr) {
        pthread_mutex_lock(&mtx_);
        const uint32_t cnt = hist_count_.load(std::memory_order_relaxed);
        if (cnt == 0u) {
            pthread_mutex_unlock(&mtx_);
            if (err) *err = "rollback history empty";
            return false;
        }
        hist_head_ = (hist_head_ + kHistoryDepth - 1u) % kHistoryDepth;
        const HotConfig prev = history_[hist_head_];
        hist_count_.store(cnt - 1u, std::memory_order_release);
        const bool aff_diff = AffinityDiffers(pending_, prev);
        pending_ = prev;
        pending_dirty_ = true;
        if (aff_diff) pending_affinity_dirty_ = true;
        pending_dirty_atomic_.store(true, std::memory_order_release);
        pthread_mutex_unlock(&mtx_);
        return true;
    }

    // Called once per frame at a quiescent boundary on render_thread.
    bool CommitAtFrameBoundary(uint64_t frame_seq, bool* out_affinity_changed = nullptr) {
        if (out_affinity_changed) *out_affinity_changed = false;
        if (!pending_dirty_atomic_.load(std::memory_order_acquire)) {
            return false;
        }
        pthread_mutex_lock(&mtx_);
        if (!pending_dirty_) {
            pending_dirty_atomic_.store(false, std::memory_order_release);
            pthread_mutex_unlock(&mtx_);
            return false;
        }
        const uint32_t next_idx = (active_idx_.load(std::memory_order_relaxed) ^ 1u) & 1u;
        slots_[next_idx] = pending_;
        const bool aff = pending_affinity_dirty_;
        pending_dirty_ = false;
        pending_affinity_dirty_ = false;
        pending_dirty_atomic_.store(false, std::memory_order_release);
        active_idx_.store(next_idx, std::memory_order_release);
        applied_frame_.store(frame_seq, std::memory_order_release);
        if (aff) affinity_dirty_.store(true, std::memory_order_release);
        generation_.fetch_add(1ull, std::memory_order_release);
        pthread_mutex_unlock(&mtx_);
        if (out_affinity_changed) *out_affinity_changed = aff;
        return true;
    }

    bool ConsumeAffinityDirty() {
        return affinity_dirty_.exchange(false, std::memory_order_acq_rel);
    }

    static bool IsKnownKey(const std::string& k) {
        return k == "sync_mode" || k == "vtx_static" || k == "hle_dp_skip" ||
               k == "async_present" || k == "pacing_headroom_us" ||
               k == "stage2_chunk_draws" || k == "stage2_workers" ||
               k == "stage2_spin_mode" || k == "probe_compute_sync" || k == "binding_plan_cache" || k == "defer_image_views" ||
               k == "stage1_early_prefix" ||
               k == "tex_vram_soft_mib" || k == "tex_vram_hard_mib" ||
               k == "tex_vram_cap_mib" || k == "tex_reap_pace" || k == "tex_warm_sources" ||
               k == "dm_pressure_low_mib" || k == "dm_pressure_high_mib" ||
               k == "prefetch_max_units" || k == "rt_retire_grace_frames" ||
               k == "pso_async_promote_ms" || k == "pso_zero_omission" || k == "pso_early_compile" ||
               k == "jit_tier2_enable" || k == "jit_tier2_threshold" || k == "jit_compact_marks" ||
               k == "jit_leaf_inline" || k == "jit_vector_fast" ||
               k == "jit_reclaim_high_mib" || k == "jit_reclaim_low_mib" ||
               k == "aff_guest_mask" || k == "aff_display_mask" ||
               k == "aff_guest_assist_cpu" ||
               k == "aff_render_mask" || k == "aff_workers_mask" ||
               k == "aff_audio_mask" ||
               k == "hle_log_level" || k == "hle_fs_readahead_kb" ||
               k == "hle_audio_latency_ms" || k == "readback_event" ||
               k == "readback_parallel" || k == "readback_preempt" || k == "readback_hash_min_kib" ||
               k == "arb_direct_wake" || k == "arb_spin_steps" || k == "proportional_sleep_budget" ||
               k == "handoff_spin_steps" || k == "guest_wake_yield" || k == "dm_park_under_mib" ||
               k == "scene_residency" ||
               k == "warm_run_units" ||
               k == "jit_warm_plan" || k == "spirv_prewarm" ||
               k == "rescue_slice_us" || k == "sleeper_grace_us" || k == "host_slice_us" ||
               k == "sim_dm_ballast_mib" || k == "sim_gpu_scale_pct";
    }

    // Lock-free runtime telemetry recorders (no-op in MARIACHII_PUBLIC_BUILD).
    void RecordAffinityApplied() noexcept {
        tel_affinity_applied_gen_.fetch_add(1ull, std::memory_order_relaxed);
    }
    void RecordJitInvalidate(uint32_t scope, uint64_t epoch, uint64_t freed_bytes) noexcept {
        tel_jit_inv_last_scope_.store(scope, std::memory_order_relaxed);
        tel_jit_inv_last_epoch_.store(epoch, std::memory_order_relaxed);
        tel_jit_inv_last_freed_.store(freed_bytes, std::memory_order_relaxed);
        tel_jit_inv_count_.fetch_add(1ull, std::memory_order_release);
    }
    void RecordShaderInvalidate(uint64_t va, uint32_t evicted) noexcept {
        tel_shader_inv_last_va_.store(va, std::memory_order_relaxed);
        tel_shader_inv_last_evicted_.store(evicted, std::memory_order_relaxed);
        tel_shader_inv_count_.fetch_add(1ull, std::memory_order_release);
    }
    void RecordFsReadahead(bool hit) noexcept {
        if (hit) tel_fs_ra_hits_.fetch_add(1ull, std::memory_order_relaxed);
        else tel_fs_ra_misses_.fetch_add(1ull, std::memory_order_relaxed);
    }
    void RecordBindingPlan(bool hit) noexcept {
        if (hit) tel_bp_hits_.fetch_add(1ull, std::memory_order_relaxed);
        else tel_bp_bypasses_.fetch_add(1ull, std::memory_order_relaxed);
    }
    void RecordBindingPlanBatch(uint32_t hits, uint32_t bypasses) noexcept {
        if (hits) tel_bp_hits_.fetch_add(hits, std::memory_order_relaxed);
        if (bypasses) tel_bp_bypasses_.fetch_add(bypasses, std::memory_order_relaxed);
    }
    void RecordJitTier2Promotion() noexcept {
        tel_jit_tier2_promos_.fetch_add(1ull, std::memory_order_relaxed);
    }
    void RecordHleHookCall() noexcept {
        tel_hle_hook_calls_.fetch_add(1ull, std::memory_order_relaxed);
    }
    void RecordPacingAdjust() noexcept {
        tel_pacing_adj_.fetch_add(1ull, std::memory_order_relaxed);
    }
    void RecordSimDmBallast(uint32_t actual_mib) noexcept {
        tel_sim_dm_actual_mib_.store(actual_mib, std::memory_order_relaxed);
    }
    void RecordSimGpuBallast(uint32_t copies, uint32_t actual_us, uint32_t target_us) noexcept {
        tel_sim_gpu_copies_.store(copies, std::memory_order_relaxed);
        tel_sim_gpu_actual_us_.store(actual_us, std::memory_order_relaxed);
        tel_sim_gpu_target_us_.store(target_us, std::memory_order_relaxed);
    }

    HotRuntimeTelemetry TelemetrySnapshot() const noexcept {
        HotRuntimeTelemetry t{};
        t.affinity_applied_gen = tel_affinity_applied_gen_.load(std::memory_order_relaxed);
        t.jit_invalidate_count = tel_jit_inv_count_.load(std::memory_order_acquire);
        t.jit_invalidate_last_scope = tel_jit_inv_last_scope_.load(std::memory_order_relaxed);
        t.jit_invalidate_last_epoch = tel_jit_inv_last_epoch_.load(std::memory_order_relaxed);
        t.jit_invalidate_last_freed_bytes = tel_jit_inv_last_freed_.load(std::memory_order_relaxed);
        t.shader_invalidate_count = tel_shader_inv_count_.load(std::memory_order_acquire);
        t.shader_invalidate_last_va = tel_shader_inv_last_va_.load(std::memory_order_relaxed);
        t.shader_invalidate_last_evicted = tel_shader_inv_last_evicted_.load(std::memory_order_relaxed);
        t.fs_readahead_hits = tel_fs_ra_hits_.load(std::memory_order_relaxed);
        t.fs_readahead_misses = tel_fs_ra_misses_.load(std::memory_order_relaxed);
        t.binding_plan_hits = tel_bp_hits_.load(std::memory_order_relaxed);
        t.binding_plan_bypasses = tel_bp_bypasses_.load(std::memory_order_relaxed);
        t.jit_tier2_promotions = tel_jit_tier2_promos_.load(std::memory_order_relaxed);
        t.hle_hook_calls = tel_hle_hook_calls_.load(std::memory_order_relaxed);
        t.pacing_adjustments = tel_pacing_adj_.load(std::memory_order_relaxed);
        t.sim_dm_ballast_actual_mib = tel_sim_dm_actual_mib_.load(std::memory_order_relaxed);
        t.sim_gpu_ballast_copies = tel_sim_gpu_copies_.load(std::memory_order_relaxed);
        t.sim_gpu_ballast_actual_us = tel_sim_gpu_actual_us_.load(std::memory_order_relaxed);
        t.sim_gpu_ballast_target_us = tel_sim_gpu_target_us_.load(std::memory_order_relaxed);
        return t;
    }

    void ResetTelemetry() noexcept {
        tel_affinity_applied_gen_.store(0ull, std::memory_order_relaxed);
        tel_jit_inv_count_.store(0ull, std::memory_order_relaxed);
        tel_jit_inv_last_scope_.store(0u, std::memory_order_relaxed);
        tel_jit_inv_last_epoch_.store(0ull, std::memory_order_relaxed);
        tel_jit_inv_last_freed_.store(0ull, std::memory_order_relaxed);
        tel_shader_inv_count_.store(0ull, std::memory_order_relaxed);
        tel_shader_inv_last_va_.store(0ull, std::memory_order_relaxed);
        tel_shader_inv_last_evicted_.store(0u, std::memory_order_relaxed);
        tel_fs_ra_hits_.store(0ull, std::memory_order_relaxed);
        tel_fs_ra_misses_.store(0ull, std::memory_order_relaxed);
        tel_bp_hits_.store(0ull, std::memory_order_relaxed);
        tel_bp_bypasses_.store(0ull, std::memory_order_relaxed);
        tel_jit_tier2_promos_.store(0ull, std::memory_order_relaxed);
        tel_hle_hook_calls_.store(0ull, std::memory_order_relaxed);
        tel_pacing_adj_.store(0ull, std::memory_order_relaxed);
        tel_sim_dm_actual_mib_.store(0u, std::memory_order_relaxed);
        tel_sim_gpu_copies_.store(0u, std::memory_order_relaxed);
        tel_sim_gpu_actual_us_.store(0u, std::memory_order_relaxed);
        tel_sim_gpu_target_us_.store(0u, std::memory_order_relaxed);
    }

    std::string FormatJson() const {
        const HotConfig c = ActiveSnapshot();
        const uint64_t gen = Generation();
        const uint64_t frame = AppliedFrame();
        const uint32_t rb = RollbackDepth();
        const HotRuntimeTelemetry t = TelemetrySnapshot();
        char buf[4096];
        std::snprintf(
            buf, sizeof(buf),
            "{\"gen\":%llu,\"applied_frame\":%llu,\"rollback_depth\":%u,\"pending\":%u,"
            "\"params\":{"
            "\"sync_mode\":%u,\"vtx_static\":%u,\"hle_dp_skip\":%u,\"async_present\":%u,"
            "\"arb_direct_wake\":%u,\"arb_spin_steps\":%u,\"handoff_spin_steps\":%u,\"guest_wake_yield\":%u,"
            "\"proportional_sleep_budget\":%u,\"dm_park_under_mib\":%u,\"scene_residency\":%u,\"warm_run_units\":%u,"
            "\"jit_warm_plan\":%u,\"spirv_prewarm\":%u,"
            "\"rescue_slice_us\":%u,\"sleeper_grace_us\":%u,\"host_slice_us\":%u,"
            "\"readback_event\":%u,\"readback_parallel\":%u,\"readback_preempt\":%u,\"readback_hash_min_kib\":%u,"
            "\"pacing_headroom_us\":%d,"
            "\"stage2_chunk_draws\":%u,\"stage2_workers\":%u,\"stage2_spin_mode\":%u,\"probe_compute_sync\":%u,"
            "\"binding_plan_cache\":%u,\"defer_image_views\":%u,\"stage1_early_prefix\":%u,"
            "\"tex_vram_soft_mib\":%u,\"tex_vram_hard_mib\":%u,\"tex_vram_cap_mib\":%u,"
            "\"tex_reap_pace\":%u,\"tex_warm_sources\":%u,\"dm_pressure_low_mib\":%u,\"dm_pressure_high_mib\":%u,"
            "\"prefetch_max_units\":%u,\"rt_retire_grace_frames\":%u,"
            "\"pso_async_promote_ms\":%u,\"pso_zero_omission\":%u,\"pso_early_compile\":%u,"
            "\"jit_tier2_enable\":%u,\"jit_tier2_threshold\":%u,\"jit_compact_marks\":%u,\"jit_leaf_inline\":%u,\"jit_vector_fast\":%u,"
            "\"jit_reclaim_high_mib\":%u,\"jit_reclaim_low_mib\":%u,"
            "\"aff_guest_assist_cpu\":%u,\"aff_guest_mask\":\"0x%llx\",\"aff_display_mask\":\"0x%llx\","
            "\"aff_render_mask\":\"0x%llx\",\"aff_workers_mask\":\"0x%llx\","
            "\"aff_audio_mask\":\"0x%llx\","
            "\"hle_log_level\":%u,\"hle_fs_readahead_kb\":%u,\"hle_audio_latency_ms\":%u,"
            "\"sim_dm_ballast_mib\":%u,\"sim_gpu_scale_pct\":%u},"
            "\"telemetry\":{"
            "\"affinity_applied_gen\":%llu,"
            "\"jit_invalidate_count\":%llu,\"jit_invalidate_last_scope\":%u,"
            "\"jit_invalidate_last_epoch\":%llu,\"jit_invalidate_last_freed_bytes\":%llu,"
            "\"shader_invalidate_count\":%llu,\"shader_invalidate_last_va\":\"0x%llx\","
            "\"shader_invalidate_last_evicted\":%u,"
            "\"fs_readahead_hits\":%llu,\"fs_readahead_misses\":%llu,"
            "\"binding_plan_hits\":%llu,\"binding_plan_bypasses\":%llu,"
            "\"jit_tier2_promotions\":%llu,\"hle_hook_calls\":%llu,"
            "\"pacing_adjustments\":%llu,"
            "\"sim_dm_ballast_actual_mib\":%u,\"sim_gpu_ballast_copies\":%u,"
            "\"sim_gpu_ballast_actual_us\":%u,\"sim_gpu_ballast_target_us\":%u}}",
            static_cast<unsigned long long>(gen),
            static_cast<unsigned long long>(frame),
            rb,
            pending_dirty_atomic_.load(std::memory_order_relaxed) ? 1u : 0u,
            c.sync_mode, c.vtx_static, c.hle_dp_skip, c.async_present,
            c.arb_direct_wake, c.arb_spin_steps, c.handoff_spin_steps, c.guest_wake_yield,
            c.proportional_sleep_budget, c.dm_park_under_mib, c.scene_residency, c.warm_run_units,
            c.jit_warm_plan, c.spirv_prewarm,
            c.rescue_slice_us, c.sleeper_grace_us, c.host_slice_us,
            c.readback_event, c.readback_parallel, c.readback_preempt, c.readback_hash_min_kib,
            c.pacing_headroom_us,
            c.stage2_chunk_draws, c.stage2_workers, c.stage2_spin_mode, c.probe_compute_sync,
            c.binding_plan_cache, c.defer_image_views, c.stage1_early_prefix,
            c.tex_vram_soft_mib, c.tex_vram_hard_mib, c.tex_vram_cap_mib,
            c.tex_reap_pace, c.tex_warm_sources, c.dm_pressure_low_mib, c.dm_pressure_high_mib,
            c.prefetch_max_units, c.rt_retire_grace_frames,
            c.pso_async_promote_ms, c.pso_zero_omission, c.pso_early_compile,
            c.jit_tier2_enable, c.jit_tier2_threshold, c.jit_compact_marks, c.jit_leaf_inline, c.jit_vector_fast,
            c.jit_reclaim_high_mib, c.jit_reclaim_low_mib,
            c.aff_guest_assist_cpu, static_cast<unsigned long long>(c.aff_guest_mask),
            static_cast<unsigned long long>(c.aff_display_mask),
            static_cast<unsigned long long>(c.aff_render_mask),
            static_cast<unsigned long long>(c.aff_workers_mask),
            static_cast<unsigned long long>(c.aff_audio_mask),
            c.hle_log_level, c.hle_fs_readahead_kb, c.hle_audio_latency_ms,
            c.sim_dm_ballast_mib, c.sim_gpu_scale_pct,
            static_cast<unsigned long long>(t.affinity_applied_gen),
            static_cast<unsigned long long>(t.jit_invalidate_count),
            t.jit_invalidate_last_scope,
            static_cast<unsigned long long>(t.jit_invalidate_last_epoch),
            static_cast<unsigned long long>(t.jit_invalidate_last_freed_bytes),
            static_cast<unsigned long long>(t.shader_invalidate_count),
            static_cast<unsigned long long>(t.shader_invalidate_last_va),
            t.shader_invalidate_last_evicted,
            static_cast<unsigned long long>(t.fs_readahead_hits),
            static_cast<unsigned long long>(t.fs_readahead_misses),
            static_cast<unsigned long long>(t.binding_plan_hits),
            static_cast<unsigned long long>(t.binding_plan_bypasses),
            static_cast<unsigned long long>(t.jit_tier2_promotions),
            static_cast<unsigned long long>(t.hle_hook_calls),
            static_cast<unsigned long long>(t.pacing_adjustments),
            t.sim_dm_ballast_actual_mib,
            t.sim_gpu_ballast_copies,
            t.sim_gpu_ballast_actual_us,
            t.sim_gpu_ballast_target_us);
        return std::string(buf);
    }

private:
    static bool ParseU32(const std::string& s, uint32_t lo, uint32_t hi, uint32_t* out, std::string* err,
                         const char* key) {
        if (s.empty() || s[0] == '-') {
            if (err) *err = std::string("invalid unsigned value for ") + key;
            return false;
        }
        errno = 0;
        char* end = nullptr;
        const unsigned long v = std::strtoul(s.c_str(), &end, 0);
        if (errno != 0 || end == s.c_str() || *end != '\0' || v < lo || v > hi) {
            char msg[160];
            std::snprintf(msg, sizeof(msg), "%s out of range [%u..%u]: %s", key, lo, hi, s.c_str());
            if (err) *err = msg;
            return false;
        }
        *out = static_cast<uint32_t>(v);
        return true;
    }

    static bool ParseI32(const std::string& s, int32_t lo, int32_t hi, int32_t* out, std::string* err,
                         const char* key) {
        if (s.empty()) {
            if (err) *err = std::string("empty value for ") + key;
            return false;
        }
        errno = 0;
        char* end = nullptr;
        const long v = std::strtol(s.c_str(), &end, 0);
        if (errno != 0 || end == s.c_str() || *end != '\0' || v < lo || v > hi) {
            char msg[160];
            std::snprintf(msg, sizeof(msg), "%s out of range [%d..%d]: %s", key, lo, hi, s.c_str());
            if (err) *err = msg;
            return false;
        }
        *out = static_cast<int32_t>(v);
        return true;
    }

    static bool ParseMask64(const std::string& s, uint64_t max_mask, uint64_t* out, std::string* err,
                            const char* key) {
        if (s.empty() || s[0] == '-') {
            if (err) *err = std::string("invalid mask for ") + key;
            return false;
        }
        errno = 0;
        char* end = nullptr;
        const unsigned long long v = std::strtoull(s.c_str(), &end, 0);
        if (errno != 0 || end == s.c_str() || *end != '\0' || (v & ~max_mask) != 0ull) {
            char msg[160];
            std::snprintf(msg, sizeof(msg), "%s exceeds allowed CPU mask 0x%llx: %s",
                          key, static_cast<unsigned long long>(max_mask), s.c_str());
            if (err) *err = msg;
            return false;
        }
        *out = static_cast<uint64_t>(v);
        return true;
    }

    static bool ApplyField(HotConfig& c, const std::string& k, const std::string& v,
                           bool* aff_touched, std::string* err) {
        constexpr uint64_t kPs5CpuMask = 0x1FFFull; // 13 logical Zen 2 CPUs (0..12)
        if (k == "sync_mode") return ParseU32(v, 0u, 2u, &c.sync_mode, err, k.c_str());
        if (k == "arb_direct_wake") return ParseU32(v, 0u, 1u, &c.arb_direct_wake, err, k.c_str());
        if (k == "arb_spin_steps") return ParseU32(v, 0u, 128u, &c.arb_spin_steps, err, k.c_str());
        if (k == "handoff_spin_steps") return ParseU32(v, 0u, 1024u, &c.handoff_spin_steps, err, k.c_str());
        if (k == "guest_wake_yield") return ParseU32(v, 0u, 3u, &c.guest_wake_yield, err, k.c_str());
        if (k == "dm_park_under_mib") return ParseU32(v, 320u, 8192u, &c.dm_park_under_mib, err, k.c_str());
        if (k == "scene_residency") return ParseU32(v, 0u, 7u, &c.scene_residency, err, k.c_str());
        if (k == "warm_run_units") return ParseU32(v, 1u, 32u, &c.warm_run_units, err, k.c_str());
        if (k == "jit_warm_plan") return ParseU32(v, 0u, 1u, &c.jit_warm_plan, err, k.c_str());
        if (k == "spirv_prewarm") return ParseU32(v, 0u, 1u, &c.spirv_prewarm, err, k.c_str());
        if (k == "rescue_slice_us") return ParseU32(v, 0u, 2000u, &c.rescue_slice_us, err, k.c_str());
        if (k == "sleeper_grace_us") return ParseU32(v, 0u, 2000u, &c.sleeper_grace_us, err, k.c_str());
        if (k == "host_slice_us") return ParseU32(v, 0u, 16'667u, &c.host_slice_us, err, k.c_str());
        if (k == "proportional_sleep_budget") return ParseU32(v, 0u, 1u, &c.proportional_sleep_budget, err, k.c_str());
        if (k == "readback_event") return ParseU32(v, 0u, 1u, &c.readback_event, err, k.c_str());
        if (k == "readback_parallel") return ParseU32(v, 0u, 1u, &c.readback_parallel, err, k.c_str());
        if (k == "readback_preempt") return ParseU32(v, 0u, 1u, &c.readback_preempt, err, k.c_str());
        if (k == "readback_hash_min_kib") return ParseU32(v, 0u, 4096u, &c.readback_hash_min_kib, err, k.c_str());
        if (k == "vtx_static") return ParseU32(v, 0u, 1u, &c.vtx_static, err, k.c_str());
        if (k == "hle_dp_skip") return ParseU32(v, 0u, 1u, &c.hle_dp_skip, err, k.c_str());
        if (k == "async_present") return ParseU32(v, 0u, 2u, &c.async_present, err, k.c_str());
        if (k == "pacing_headroom_us") return ParseI32(v, -4000, 4000, &c.pacing_headroom_us, err, k.c_str());

        if (k == "stage2_chunk_draws") return ParseU32(v, 8u, 2048u, &c.stage2_chunk_draws, err, k.c_str());
        if (k == "stage2_workers") return ParseU32(v, 1u, 4u, &c.stage2_workers, err, k.c_str());
        if (k == "stage2_spin_mode") return ParseU32(v, 0u, 2u, &c.stage2_spin_mode, err, k.c_str());
        if (k == "probe_compute_sync") return ParseU32(v, 0u, 3u, &c.probe_compute_sync, err, k.c_str());
        if (k == "binding_plan_cache") return ParseU32(v, 0u, 1u, &c.binding_plan_cache, err, k.c_str());
        if (k == "defer_image_views") return ParseU32(v, 0u, 1u, &c.defer_image_views, err, k.c_str());
        if (k == "stage1_early_prefix") return ParseU32(v, 0u, 1u, &c.stage1_early_prefix, err, k.c_str());

        if (k == "tex_vram_soft_mib") return ParseU32(v, 512u, 4096u, &c.tex_vram_soft_mib, err, k.c_str());
        if (k == "tex_vram_hard_mib") return ParseU32(v, 512u, 4096u, &c.tex_vram_hard_mib, err, k.c_str());
        if (k == "tex_vram_cap_mib") return ParseU32(v, 512u, 4096u, &c.tex_vram_cap_mib, err, k.c_str());
        if (k == "tex_reap_pace") return ParseU32(v, 1u, 256u, &c.tex_reap_pace, err, k.c_str());
        if (k == "tex_warm_sources") return ParseU32(v, 0u, 1u, &c.tex_warm_sources, err, k.c_str());
        if (k == "dm_pressure_low_mib") return ParseU32(v, 256u, 8192u, &c.dm_pressure_low_mib, err, k.c_str());
        if (k == "dm_pressure_high_mib") return ParseU32(v, 256u, 8192u, &c.dm_pressure_high_mib, err, k.c_str());
        if (k == "prefetch_max_units") return ParseU32(v, 0u, 1024u, &c.prefetch_max_units, err, k.c_str());
        if (k == "rt_retire_grace_frames") return ParseU32(v, 60u, 3600u, &c.rt_retire_grace_frames, err, k.c_str());

        if (k == "pso_async_promote_ms") return ParseU32(v, 0u, 200u, &c.pso_async_promote_ms, err, k.c_str());
        if (k == "pso_zero_omission") return ParseU32(v, 0u, 1u, &c.pso_zero_omission, err, k.c_str());
        if (k == "pso_early_compile") return ParseU32(v, 0u, 1u, &c.pso_early_compile, err, k.c_str());

        if (k == "jit_tier2_enable") return ParseU32(v, 0u, 1u, &c.jit_tier2_enable, err, k.c_str());
        if (k == "jit_tier2_threshold") return ParseU32(v, 16u, 65536u, &c.jit_tier2_threshold, err, k.c_str());
        if (k == "jit_compact_marks") return ParseU32(v, 0u, 1u, &c.jit_compact_marks, err, k.c_str());
        if (k == "jit_vector_fast") return ParseU32(v, 0u, 1u, &c.jit_vector_fast, err, k.c_str());
        if (k == "jit_leaf_inline") return ParseU32(v, 0u, 1u, &c.jit_leaf_inline, err, k.c_str());
        if (k == "jit_reclaim_high_mib") return ParseU32(v, 64u, 4096u, &c.jit_reclaim_high_mib, err, k.c_str());
        if (k == "jit_reclaim_low_mib") return ParseU32(v, 64u, 4096u, &c.jit_reclaim_low_mib, err, k.c_str());

        if (k == "aff_guest_mask") { *aff_touched = true; return ParseMask64(v, kPs5CpuMask, &c.aff_guest_mask, err, k.c_str()); }
        if (k == "aff_display_mask") { *aff_touched = true; return ParseMask64(v, kPs5CpuMask, &c.aff_display_mask, err, k.c_str()); }
        if (k == "aff_guest_assist_cpu") {
            *aff_touched = true;
            if (!ParseU32(v, 0u, 11u, &c.aff_guest_assist_cpu, err, k.c_str())) return false;
            if (c.aff_guest_assist_cpu && (!(c.aff_guest_assist_cpu & 1u) || c.aff_guest_assist_cpu == 5u)) {
                if (err) *err = "expected 0 (off), 1, 3, 7, 9 or 11";
                return false;
            }
            return true;
        }
        if (k == "aff_render_mask") { *aff_touched = true; return ParseMask64(v, kPs5CpuMask, &c.aff_render_mask, err, k.c_str()); }
        if (k == "aff_workers_mask") { *aff_touched = true; return ParseMask64(v, kPs5CpuMask, &c.aff_workers_mask, err, k.c_str()); }
        if (k == "aff_audio_mask") { *aff_touched = true; return ParseMask64(v, kPs5CpuMask, &c.aff_audio_mask, err, k.c_str()); }

        if (k == "hle_log_level") return ParseU32(v, 0u, 4u, &c.hle_log_level, err, k.c_str());
        if (k == "hle_fs_readahead_kb") return ParseU32(v, 0u, 4096u, &c.hle_fs_readahead_kb, err, k.c_str());
        if (k == "hle_audio_latency_ms") return ParseU32(v, 4u, 100u, &c.hle_audio_latency_ms, err, k.c_str());
        if (k == "sim_dm_ballast_mib") return ParseU32(v, 0u, 4096u, &c.sim_dm_ballast_mib, err, k.c_str());
        if (k == "sim_gpu_scale_pct") return ParseU32(v, 100u, 250u, &c.sim_gpu_scale_pct, err, k.c_str());

        if (err) *err = "unknown hot config key: " + k;
        return false;
    }

    static bool ValidateInvariants(const HotConfig& c, std::string* err) {
        if (c.tex_vram_soft_mib > c.tex_vram_hard_mib || c.tex_vram_hard_mib > c.tex_vram_cap_mib) {
            if (err) *err = "require tex_vram_soft_mib <= tex_vram_hard_mib <= tex_vram_cap_mib";
            return false;
        }
        if (c.dm_pressure_low_mib > c.dm_pressure_high_mib) {
            if (err) *err = "require dm_pressure_low_mib <= dm_pressure_high_mib";
            return false;
        }
        if (c.jit_reclaim_low_mib > c.jit_reclaim_high_mib) {
            if (err) *err = "require jit_reclaim_low_mib <= jit_reclaim_high_mib";
            return false;
        }
        return true;
    }

    static bool AffinityDiffers(const HotConfig& a, const HotConfig& b) {
        return a.aff_guest_mask != b.aff_guest_mask ||
               a.aff_guest_assist_cpu != b.aff_guest_assist_cpu ||
               a.aff_display_mask != b.aff_display_mask ||
               a.aff_render_mask != b.aff_render_mask ||
               a.aff_workers_mask != b.aff_workers_mask ||
               a.aff_audio_mask != b.aff_audio_mask;
    }

    void PushHistoryLocked(const HotConfig& snap) {
        history_[hist_head_] = snap;
        hist_head_ = (hist_head_ + 1u) % kHistoryDepth;
        const uint32_t cnt = hist_count_.load(std::memory_order_relaxed);
        if (cnt < kHistoryDepth) hist_count_.store(cnt + 1u, std::memory_order_release);
    }

    HotConfig slots_[2]{kDefaultHotConfig, kDefaultHotConfig};
    std::atomic<uint32_t> active_idx_{0u};
    mutable pthread_mutex_t mtx_ = PTHREAD_MUTEX_INITIALIZER;
    HotConfig pending_{kDefaultHotConfig};
    bool pending_dirty_ = false;
    bool pending_affinity_dirty_ = false;
    std::atomic<bool> pending_dirty_atomic_{false};
    HotConfig history_[kHistoryDepth]{};
    uint32_t hist_head_ = 0u;
    std::atomic<uint32_t> hist_count_{0u};
    std::atomic<uint64_t> generation_{0ull};
    std::atomic<uint64_t> applied_frame_{0ull};
    std::atomic<bool> affinity_dirty_{false};

    std::atomic<uint64_t> tel_affinity_applied_gen_{0ull};
    std::atomic<uint64_t> tel_jit_inv_count_{0ull};
    std::atomic<uint32_t> tel_jit_inv_last_scope_{0u};
    std::atomic<uint64_t> tel_jit_inv_last_epoch_{0ull};
    std::atomic<uint64_t> tel_jit_inv_last_freed_{0ull};
    std::atomic<uint64_t> tel_shader_inv_count_{0ull};
    std::atomic<uint64_t> tel_shader_inv_last_va_{0ull};
    std::atomic<uint32_t> tel_shader_inv_last_evicted_{0u};
    std::atomic<uint64_t> tel_fs_ra_hits_{0ull};
    std::atomic<uint64_t> tel_fs_ra_misses_{0ull};
    std::atomic<uint64_t> tel_bp_hits_{0ull};
    std::atomic<uint64_t> tel_bp_bypasses_{0ull};
    std::atomic<uint64_t> tel_jit_tier2_promos_{0ull};
    std::atomic<uint64_t> tel_hle_hook_calls_{0ull};
    std::atomic<uint64_t> tel_pacing_adj_{0ull};
    std::atomic<uint32_t> tel_sim_dm_actual_mib_{0u};
    std::atomic<uint32_t> tel_sim_gpu_copies_{0u};
    std::atomic<uint32_t> tel_sim_gpu_actual_us_{0u};
    std::atomic<uint32_t> tel_sim_gpu_target_us_{0u};
};

#endif

inline HotConfigManager& GlobalHotConfig() {
    static HotConfigManager instance{};
    return instance;
}

} // namespace mariachii::hot

#ifdef MARIACHII_PUBLIC_BUILD
#define HOT_PARAM(field) (::mariachii::hot::kDefaultHotConfig.field)
#else
#define HOT_PARAM(field) (::mariachii::hot::GlobalHotConfig().Active().field)
#endif
