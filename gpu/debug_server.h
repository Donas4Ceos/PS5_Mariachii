// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "gpu/draw_packet.h"
#include "platform/hot_config.h"
#include "shader/lichii_sass_bridge.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <pthread.h>
#include <string>
#include <vector>

namespace mariachii::gpu {

struct DebugStatusSnapshot {
    uint64_t present_num = 0;
    uint32_t passes = 0;
    uint32_t draws = 0;
    uint32_t macros = 0;
    uint32_t clears = 0;
    uint32_t shaders = 0;
    double parse_ms = 0.0;
    double vb_ms = 0.0;
    double tex_ms = 0.0;
    double rec_ms = 0.0;
    double wait_ms = 0.0;
    double gpu_ms = 0.0;
    double dt_ms = 0.0;
    double p99_ms = 0.0;
    uint32_t vram_mib = 0;
    uint32_t dm_free_mib = 0;
};

struct FrameStatsSample {
    uint64_t present_num = 0;
    float dt_ms = 0.0f;
    float gc_ms = 0.0f;
    float ps_ms = 0.0f;
    float pw_ms = 0.0f;
    float pc_ms = 0.0f;
    float parse_ms = 0.0f;
    float vb_ms = 0.0f;
    float tex_ms = 0.0f;
    float rec_ms = 0.0f;
    float wait_ms = 0.0f;
    float gpu_ms = 0.0f;
    float gw_ms = 0.0f;
    float spw_ms = 0.0f;
    float spg_ms = 0.0f;
    float overlap_ms = 0.0f;
    uint32_t draws = 0;
    uint32_t passes = 0;
    uint32_t macros = 0;
    uint32_t faults = 0;
    float fault_ms = 0.0f;
    uint32_t swap_reads = 0;
    float swap_read_ms = 0.0f;
    uint32_t tex_uploads = 0;
    uint32_t tex_reuploads = 0;
    uint32_t pso_compiles = 0;
    float pso_compile_ms = 0.0f;
    uint32_t jit_compiles = 0;
    uint32_t jit_reclaims = 0;
    bool overlap_eligible = false;
    bool overlap_active = false;
};

struct FrameStatsCollector {
    static constexpr uint32_t kCapacity = 4096;
    static constexpr uint32_t kTopN = 5;
    static constexpr double kDropThresholdMs = 16.85;

    uint32_t dt_us[kCapacity]{};
    FrameStatsSample top5[kTopN]{};
    uint32_t top5_count = 0;
    uint32_t count = 0;
    uint32_t write_idx = 0;
    uint32_t drops = 0;
    uint32_t hitch_gt33 = 0;
    uint32_t hitch_gt50 = 0;
    uint32_t hitch_gt100 = 0;
    uint32_t hitch_gt250 = 0;
    uint32_t overlap_eligible = 0;
    uint32_t overlap_active = 0;
    shader::SpirvCompileStats base_spirv_{};
    shader::PsoCompileStats base_pso_{};
    double sum_pso_compile_ms = 0.0;

    double sum_dt_ms = 0.0;
    double sum_gc_ms = 0.0;
    double sum_ps_ms = 0.0;
    double sum_pw_ms = 0.0;
    double sum_pc_ms = 0.0;
    double sum_parse_ms = 0.0;
    double sum_vb_ms = 0.0;
    double sum_tex_ms = 0.0;
    double sum_rec_ms = 0.0;
    double sum_wait_ms = 0.0;
    double sum_gpu_ms = 0.0;
    double sum_gw_ms = 0.0;
    double sum_spw_ms = 0.0;
    double sum_spg_ms = 0.0;
    double sum_overlap_ms = 0.0;
    uint64_t sum_draws = 0;
    uint64_t sum_passes = 0;
    uint64_t sum_macros = 0;
    uint64_t tot_faults = 0;
    uint64_t tot_swap_reads = 0;
    uint64_t tot_tex_uploads = 0;
    uint64_t tot_tex_reuploads = 0;
    uint64_t tot_pso_compiles = 0;
    uint64_t tot_jit_compiles = 0;
    uint64_t tot_jit_reclaims = 0;

    void Reset() {
        top5_count = 0;
        count = 0;
        write_idx = 0;
        drops = 0;
        hitch_gt33 = hitch_gt50 = hitch_gt100 = hitch_gt250 = 0;
        overlap_eligible = 0;
        overlap_active = 0;
        base_spirv_ = shader::GetSpirvCompileStats();
        base_pso_ = shader::GetGlobalPsoCompileStats();
        sum_pso_compile_ms = 0.0;
        sum_dt_ms = sum_gc_ms = sum_ps_ms = sum_pw_ms = sum_pc_ms = 0.0;
        sum_parse_ms = sum_vb_ms = sum_tex_ms = sum_rec_ms = sum_wait_ms = 0.0;
        sum_gpu_ms = sum_gw_ms = sum_spw_ms = sum_spg_ms = sum_overlap_ms = 0.0;
        sum_draws = sum_passes = sum_macros = 0;
        tot_faults = tot_swap_reads = tot_tex_uploads = tot_tex_reuploads = 0;
        tot_pso_compiles = tot_jit_compiles = tot_jit_reclaims = 0;
        for (auto& t : top5) t = {};
    }

    void Record(const FrameStatsSample& s) {
        if (!(s.dt_ms > 0.0f) || s.dt_ms >= 60000.0f) return;
        const uint32_t us = static_cast<uint32_t>(s.dt_ms * 1000.0f + 0.5f);
        dt_us[write_idx] = us;
        write_idx = (write_idx + 1u) & (kCapacity - 1u);
        ++count;
        if (static_cast<double>(s.dt_ms) > kDropThresholdMs) ++drops;
        if (s.dt_ms > 33.0f) ++hitch_gt33;
        if (s.dt_ms > 50.0f) ++hitch_gt50;
        if (s.dt_ms > 100.0f) ++hitch_gt100;
        if (s.dt_ms > 250.0f) ++hitch_gt250;
        sum_pso_compile_ms += static_cast<double>(s.pso_compile_ms);
        if (s.overlap_eligible) ++overlap_eligible;
        if (s.overlap_active) ++overlap_active;

        sum_dt_ms += static_cast<double>(s.dt_ms);
        sum_gc_ms += static_cast<double>(s.gc_ms);
        sum_ps_ms += static_cast<double>(s.ps_ms);
        sum_pw_ms += static_cast<double>(s.pw_ms);
        sum_pc_ms += static_cast<double>(s.pc_ms);
        sum_parse_ms += static_cast<double>(s.parse_ms);
        sum_vb_ms += static_cast<double>(s.vb_ms);
        sum_tex_ms += static_cast<double>(s.tex_ms);
        sum_rec_ms += static_cast<double>(s.rec_ms);
        sum_wait_ms += static_cast<double>(s.wait_ms);
        sum_gpu_ms += static_cast<double>(s.gpu_ms);
        sum_gw_ms += static_cast<double>(s.gw_ms);
        sum_spw_ms += static_cast<double>(s.spw_ms);
        sum_spg_ms += static_cast<double>(s.spg_ms);
        sum_overlap_ms += static_cast<double>(s.overlap_ms);
        sum_draws += s.draws;
        sum_passes += s.passes;
        sum_macros += s.macros;
        tot_faults += s.faults;
        tot_swap_reads += s.swap_reads;
        tot_tex_uploads += s.tex_uploads;
        tot_tex_reuploads += s.tex_reuploads;
        tot_pso_compiles += s.pso_compiles;
        tot_jit_compiles += s.jit_compiles;
        tot_jit_reclaims += s.jit_reclaims;

        if (top5_count < kTopN || s.dt_ms > top5[top5_count - 1u].dt_ms) {
            uint32_t pos = (top5_count < kTopN) ? top5_count++ : (kTopN - 1u);
            top5[pos] = s;
            while (pos > 0u && top5[pos].dt_ms > top5[pos - 1u].dt_ms) {
                std::swap(top5[pos], top5[pos - 1u]);
                --pos;
            }
        }
    }

    std::string FormatJson() const {
        if (count == 0u) {
            return "{\"frames\":0,\"avg_dt_ms\":0.00,\"avg_fps\":0.00,\"p50_ms\":0.00,\"p95_ms\":0.00,"
                   "\"p99_ms\":0.00,\"p99_fps\":0.00,\"p999_ms\":0.00,\"p999_fps\":0.00,\"max_ms\":0.00,"
                   "\"drops\":0,\"top5\":[]}\n";
        }
        const uint32_t ring_n = (count < kCapacity) ? count : kCapacity;
        std::vector<uint32_t> sorted(ring_n);
        std::memcpy(sorted.data(), dt_us, ring_n * sizeof(uint32_t));
        std::sort(sorted.begin(), sorted.end());
        auto pct = [&](uint32_t permille) -> double {
            const uint32_t idx = (ring_n * permille + 999u) / 1000u;
            const uint32_t clamped = (idx > 0u) ? ((idx <= ring_n) ? (idx - 1u) : (ring_n - 1u)) : 0u;
            return static_cast<double>(sorted[clamped]) / 1000.0;
        };
        const double inv_n = 1.0 / static_cast<double>(count);
        const double avg_dt = sum_dt_ms * inv_n;
        const double p50 = (ring_n & 1u)
                               ? (static_cast<double>(sorted[ring_n / 2u]) / 1000.0)
                               : (0.5 * static_cast<double>(sorted[ring_n / 2u - 1u] + sorted[ring_n / 2u]) / 1000.0);
        const double p95 = pct(950u);
        const double p99 = pct(990u);
        const double p999 = pct(999u);
        const double mx = static_cast<double>(sorted[ring_n - 1u]) / 1000.0;
        const double avg_fps = (avg_dt > 0.0) ? (1000.0 / avg_dt) : 0.0;
        const double p99_fps = (p99 > 0.0) ? (1000.0 / p99) : 0.0;
        const double p999_fps = (p999 > 0.0) ? (1000.0 / p999) : 0.0;
        const double overlap_pct =
            (overlap_eligible > 0u) ? (100.0 * static_cast<double>(overlap_active) / static_cast<double>(overlap_eligible)) : 0.0;

        const auto cur_spv = shader::GetSpirvCompileStats();
        const auto cur_pso = shader::GetGlobalPsoCompileStats();
        auto sub64 = [](uint64_t a, uint64_t b) -> uint64_t { return a >= b ? (a - b) : 0ull; };
        std::string out;
        out.reserve(3072);
        char buf[1536];
        std::snprintf(
            buf, sizeof(buf),
            "{\"frames\":%u,\"ring_n\":%u,\"avg_dt_ms\":%.3f,\"avg_fps\":%.2f,"
            "\"p50_ms\":%.3f,\"p95_ms\":%.3f,\"p99_ms\":%.3f,\"p99_fps\":%.2f,"
            "\"p999_ms\":%.3f,\"p999_fps\":%.2f,\"max_ms\":%.3f,\"drops\":%u,"
            "\"hitch_gt33\":%u,\"hitch_gt50\":%u,\"hitch_gt100\":%u,\"hitch_gt250\":%u,"
            "\"compile_stall_ms\":%.2f,"
            "\"sass_gfx_n\":%llu,\"sass_gfx_ms\":%.2f,\"sass_cs_n\":%llu,\"sass_cs_ms\":%.2f,"
            "\"sass_vs_hits\":%llu,\"sass_fs_hits\":%llu,"
            "\"aco_mono_n\":%llu,\"aco_mono_ms\":%.2f,\"gpl_vs_n\":%llu,\"gpl_vs_ms\":%.2f,"
            "\"gpl_fs_n\":%llu,\"gpl_fs_ms\":%.2f,\"gpl_foi_n\":%llu,"
            "\"gpl_link_n\":%llu,\"gpl_link_ms\":%.2f,\"aco_cs_n\":%llu,\"aco_cs_ms\":%.2f,"
            "\"aco_mesh_n\":%llu,\"aco_mesh_ms\":%.2f,\"async_deferred_draws\":%llu,\"async_completed_n\":%llu,"
            "\"gc_ms\":%.3f,\"ps_ms\":%.3f,\"pw_ms\":%.3f,\"pc_ms\":%.3f,"
            "\"parse_ms\":%.3f,\"vb_ms\":%.3f,\"tex_ms\":%.3f,\"rec_ms\":%.3f,"
            "\"wait_ms\":%.3f,\"gpu_ms\":%.3f,\"gw_ms\":%.3f,\"spw_ms\":%.3f,\"spg_ms\":%.3f,"
            "\"overlap_ms\":%.3f,\"overlap_pct\":%.2f,\"overlap_eligible\":%u,\"overlap_active\":%u,"
            "\"avg_draws\":%.1f,\"avg_passes\":%.1f,\"avg_macros\":%.1f,"
            "\"faults\":%llu,\"swap_reads\":%llu,\"tex_uploads\":%llu,\"tex_reuploads\":%llu,"
            "\"pso_compiles\":%llu,\"jit_compiles\":%llu,\"jit_reclaims\":%llu,\"top5\":[",
            count, ring_n, avg_dt, avg_fps, p50, p95, p99, p99_fps, p999, p999_fps, mx, drops,
            hitch_gt33, hitch_gt50, hitch_gt100, hitch_gt250, sum_pso_compile_ms,
            static_cast<unsigned long long>(sub64(cur_spv.gfx_sass_compiles, base_spirv_.gfx_sass_compiles)),
            static_cast<double>(sub64(cur_spv.gfx_sass_ns, base_spirv_.gfx_sass_ns)) / 1e6,
            static_cast<unsigned long long>(sub64(cur_spv.cs_sass_compiles, base_spirv_.cs_sass_compiles)),
            static_cast<double>(sub64(cur_spv.cs_sass_ns, base_spirv_.cs_sass_ns)) / 1e6,
            static_cast<unsigned long long>(sub64(cur_spv.vs_stage_hits, base_spirv_.vs_stage_hits)),
            static_cast<unsigned long long>(sub64(cur_spv.fs_stage_hits, base_spirv_.fs_stage_hits)),
            static_cast<unsigned long long>(sub64(cur_pso.gfx_monolithic_n, base_pso_.gfx_monolithic_n)),
            static_cast<double>(sub64(cur_pso.gfx_monolithic_ns, base_pso_.gfx_monolithic_ns)) / 1e6,
            static_cast<unsigned long long>(sub64(cur_pso.gpl_vs_lib_n, base_pso_.gpl_vs_lib_n)),
            static_cast<double>(sub64(cur_pso.gpl_vs_lib_ns, base_pso_.gpl_vs_lib_ns)) / 1e6,
            static_cast<unsigned long long>(sub64(cur_pso.gpl_fs_lib_n, base_pso_.gpl_fs_lib_n)),
            static_cast<double>(sub64(cur_pso.gpl_fs_lib_ns, base_pso_.gpl_fs_lib_ns)) / 1e6,
            static_cast<unsigned long long>(sub64(cur_pso.gpl_foi_lib_n, base_pso_.gpl_foi_lib_n)),
            static_cast<unsigned long long>(sub64(cur_pso.gpl_link_n, base_pso_.gpl_link_n)),
            static_cast<double>(sub64(cur_pso.gpl_link_ns, base_pso_.gpl_link_ns)) / 1e6,
            static_cast<unsigned long long>(sub64(cur_pso.cs_aco_n, base_pso_.cs_aco_n)),
            static_cast<double>(sub64(cur_pso.cs_aco_ns, base_pso_.cs_aco_ns)) / 1e6,
            static_cast<unsigned long long>(sub64(cur_pso.mesh_aco_n, base_pso_.mesh_aco_n)),
            static_cast<double>(sub64(cur_pso.mesh_aco_ns, base_pso_.mesh_aco_ns)) / 1e6,
            static_cast<unsigned long long>(sub64(cur_pso.async_deferred_draws, base_pso_.async_deferred_draws)),
            static_cast<unsigned long long>(sub64(cur_pso.async_completed_n, base_pso_.async_completed_n)),
            sum_gc_ms * inv_n, sum_ps_ms * inv_n, sum_pw_ms * inv_n, sum_pc_ms * inv_n,
            sum_parse_ms * inv_n, sum_vb_ms * inv_n, sum_tex_ms * inv_n, sum_rec_ms * inv_n,
            sum_wait_ms * inv_n, sum_gpu_ms * inv_n, sum_gw_ms * inv_n, sum_spw_ms * inv_n, sum_spg_ms * inv_n,
            sum_overlap_ms * inv_n, overlap_pct, overlap_eligible, overlap_active,
            static_cast<double>(sum_draws) * inv_n, static_cast<double>(sum_passes) * inv_n,
            static_cast<double>(sum_macros) * inv_n,
            static_cast<unsigned long long>(tot_faults), static_cast<unsigned long long>(tot_swap_reads),
            static_cast<unsigned long long>(tot_tex_uploads), static_cast<unsigned long long>(tot_tex_reuploads),
            static_cast<unsigned long long>(tot_pso_compiles), static_cast<unsigned long long>(tot_jit_compiles),
            static_cast<unsigned long long>(tot_jit_reclaims));
        out.append(buf);
        for (uint32_t i = 0; i < top5_count; ++i) {
            const auto& t = top5[i];
            std::snprintf(
                buf, sizeof(buf),
                "%s{\"present\":%llu,\"dt_ms\":%.3f,\"gc_ms\":%.2f,\"ps_ms\":%.2f,\"parse_ms\":%.2f,"
                "\"vb_ms\":%.2f,\"tex_ms\":%.2f,\"rec_ms\":%.2f,\"wait_ms\":%.2f,\"gpu_ms\":%.2f,"
                "\"gw_ms\":%.2f,\"spw_ms\":%.2f,\"spg_ms\":%.2f,\"overlap_ms\":%.2f,"
                "\"draws\":%u,\"passes\":%u,\"macros\":%u,"
                "\"faults\":%u,\"fault_ms\":%.2f,\"swap_reads\":%u,\"swap_read_ms\":%.2f,"
                "\"tex_uploads\":%u,\"tex_reuploads\":%u,\"pso_compiles\":%u,\"pso_compile_ms\":%.2f,"
                "\"jit_compiles\":%u,\"jit_reclaims\":%u,\"syncpt_wait_ms\":%.2f}",
                (i > 0u) ? "," : "",
                static_cast<unsigned long long>(t.present_num), t.dt_ms, t.gc_ms, t.ps_ms, t.parse_ms,
                t.vb_ms, t.tex_ms, t.rec_ms, t.wait_ms, t.gpu_ms, t.gw_ms, t.spw_ms, t.spg_ms, t.overlap_ms,
                t.draws, t.passes, t.macros, t.faults, t.fault_ms, t.swap_reads, t.swap_read_ms,
                t.tex_uploads, t.tex_reuploads, t.pso_compiles, t.pso_compile_ms,
                t.jit_compiles, t.jit_reclaims, t.spw_ms + t.spg_ms);
            out.append(buf);
        }
        out.append("]}\n");
        return out;
    }
};
static_assert(sizeof(FrameStatsCollector) < 64u * 1024u, "FrameStatsCollector must stay under 64 KiB");

struct DebugControlState {
    static constexpr uint32_t kMaxRejectedShaders = 32;

    pthread_mutex_t mtx = PTHREAD_MUTEX_INITIALIZER;
    pthread_cond_t cv = PTHREAD_COND_INITIALIZER;

    // Live shader A/B rejection list (zero overhead when reject_count == 0)
    std::atomic<uint32_t> reject_count{0};
    uint64_t reject_vas[kMaxRejectedShaders]{};

    // Runtime A/B toggles
    std::atomic<uint32_t> flag_vtx_static{1};
    std::atomic<uint32_t> flag_hle_dp_skip{1};
    std::atomic<uint32_t> flag_async_present{0};
    std::atomic<uint32_t> flag_profile_once{0};
    std::atomic<uint32_t> flag_sync_mode{1}; // 0=C1 conservative+shadow, 1=Milestone 1 sound, 2=diag A/B probe

    // On-demand GPU thread requests (serviced on next frame)
    // Low two bits hold the scale. A generation rejects late deliveries after timeout.
    std::atomic<uint32_t> screenshot_request{0};
    uint32_t screenshot_generation = 0;
    uint32_t burst_remaining = 0;
    std::vector<uint8_t> screenshot_ppm;
    bool screenshot_done = false;

    // The render thread owns the Vulkan allocation. A network reader may pin the
    // mapped bytes after the last fence, but never the device or command buffers.
    struct NativeBurst {
        std::mutex lock;
        const uint8_t* pixels = nullptr;
        uint64_t width = 0, height = 0, bgra = 0, count = 0;
        uint64_t ids[16]{};
    };
    std::atomic<uint32_t> native_request{0}; // generation and low 5 bits of count
    std::shared_ptr<NativeBurst> native_result;
    bool native_done = false;

    void PublishNativeBurst(uint32_t request, const std::shared_ptr<NativeBurst>& result) {
        pthread_mutex_lock(&mtx);
        if (request && native_request.load(std::memory_order_relaxed) == request) {
            native_result = result;
            native_done = true;
            pthread_cond_broadcast(&cv);
        }
        pthread_mutex_unlock(&mtx);
    }

    std::atomic<uint32_t> req_pass_dump{0};
    bool pass_dump_done = false;

    std::atomic<int32_t> req_pass_draws_idx{-1};
    std::string pass_draws_text;
    bool pass_draws_done = false;

    std::atomic<uint32_t> req_mframe{0};
    std::vector<std::vector<uint8_t>> mframe_chunks;
    bool mframe_done = false;
    bool mframe_ok = false;
    int capture_fd = -1;
    uint32_t capture_sequence = 0;
    uint64_t capture_at = 0; // Optional present selector set before the headless runner starts.
    uint32_t capture_width = 0, capture_height = 0;
    uint32_t capture_seq_frames = 1u; // 1 = single .mframe, 2..8 = multi-frame .mseq
    uint32_t capture_seq_index = 0u;
    bool capture_trigger_pass_delta = false;
    uint32_t capture_prev_passes = 0u;
    bool capture_prev_passes_valid = false;
    uint32_t capture_stage1_wait = 0u;
    bool capture_started = false;
    static bool SendCaptureChunk(void* ctx, uint32_t request, const uint8_t* data, size_t n);

    std::atomic<uint32_t> req_return_to_menu{0};
    std::atomic<bool> req_quit{false};
    std::atomic<bool> req_soft_restart{false};
    std::atomic<uint32_t> req_jit_invalidate{0}; // 0=none, 1=tier2, 2=all
    std::atomic<uint64_t> req_shader_invalidate_va{0};

    // Optional hot-module loader hooks (wired in Phase 2/3; nullptr if unused)
    struct HotSlotState {
        bool has_pending = false;
        uint32_t active_gen = 0u;
        uint64_t applied_frame = 0ull;
        uint64_t invocations = 0ull;
        bool faulted = false;
    };
    using HotLoadFn = bool (*)(void* user, const char* slot_name, const uint8_t* elf_bytes,
                               size_t len, std::string* out_json);
    using HotUnloadModFn = bool (*)(void* user, const char* slot_name, std::string* out_json);
    using HotRollbackModFn = bool (*)(void* user, const char* slot_name, std::string* out_json);
    using HotRestoreBaselineFn = bool (*)(void* user, std::string* out_json);
    using HotSlotStateFn = bool (*)(void* user, const char* slot_name, HotSlotState* out_state);
    using HotStatusModFn = std::string (*)(void* user);
    void* hot_user = nullptr;
    HotLoadFn hot_load_fn = nullptr;
    HotUnloadModFn hot_unload_fn = nullptr;
    HotRollbackModFn hot_rollback_fn = nullptr;
    HotRestoreBaselineFn hot_restore_baseline_fn = nullptr;
    HotSlotStateFn hot_slot_state_fn = nullptr;
    HotStatusModFn hot_status_fn = nullptr;

    // Live remote controller injection via TCP debug server (`pad [--player 1..8] <BTN> [ms] [lx,ly] [rx,ry]`).
    static constexpr uint32_t kMaxRemotePads = 8;
    struct RemotePadState {
        std::atomic<uint64_t> btns{0};
        std::atomic<int32_t> lx{0};
        std::atomic<int32_t> ly{0};
        std::atomic<int32_t> rx{0};
        std::atomic<int32_t> ry{0};
        std::atomic<uint64_t> until_ns{0};
    };
    RemotePadState remote_pads[kMaxRemotePads]{};

    struct LivePadSnapshot {
        int32_t user_id = -1;
        int32_t handle = -1;
        int32_t port_type = 0;
        uint32_t npad_style = 0;
        uint32_t raw_buttons = 0;
        uint64_t nx_buttons = 0;
        int32_t lx = 0, ly = 0, rx = 0, ry = 0;
        bool connected = false;
    };
    LivePadSnapshot live_pads[kMaxRemotePads]{};
    uint32_t live_pad_supported_ids = 0;
    uint32_t live_pad_supported_styles = 0;

    DebugStatusSnapshot last_status{};
    FrameStatsCollector frame_stats{};

    inline bool HasRejectedShaders() const {
        return reject_count.load(std::memory_order_relaxed) != 0u;
    }

    inline bool IsShaderRejected(uint64_t vs_va, uint64_t fs_va) const {
        const uint32_t n = reject_count.load(std::memory_order_acquire);
        if (n == 0u) return false;
        for (uint32_t i = 0; i < n && i < kMaxRejectedShaders; ++i) {
            const uint64_t r = reject_vas[i];
            if (r != 0 && (r == vs_va || r == fs_va)) return true;
        }
        return false;
    }

    void PublishStatus(const DebugStatusSnapshot& s) {
        pthread_mutex_lock(&mtx);
        last_status = s;
        pthread_mutex_unlock(&mtx);
    }

    void PublishStatusAndFrameStats(const DebugStatusSnapshot& s, const FrameStatsSample& f) {
        pthread_mutex_lock(&mtx);
        last_status = s;
        frame_stats.Record(f);
        pthread_mutex_unlock(&mtx);
    }

    void ResetFrameStats() {
        pthread_mutex_lock(&mtx);
        frame_stats.Reset();
        pthread_mutex_unlock(&mtx);
    }

    std::string DumpFrameStatsJson() {
        pthread_mutex_lock(&mtx);
        std::string json = frame_stats.FormatJson();
        pthread_mutex_unlock(&mtx);
        return json;
    }

    void DeliverScreenshot(uint32_t request, uint64_t frame, std::vector<uint8_t>&& ppm) {
        pthread_mutex_lock(&mtx);
        if (request != 0 && screenshot_request.load(std::memory_order_relaxed) == request) {
            if (burst_remaining) {
                const auto* id = reinterpret_cast<const uint8_t*>(&frame);
                screenshot_ppm.insert(screenshot_ppm.end(), id, id + sizeof(frame));
                screenshot_ppm.insert(screenshot_ppm.end(), ppm.begin(), ppm.end());
                --burst_remaining;
            } else {
                screenshot_ppm = std::move(ppm);
            }
            if (!burst_remaining) {
                screenshot_done = true;
                screenshot_request.store(0u, std::memory_order_release);
                pthread_cond_broadcast(&cv);
            }
        }
        pthread_mutex_unlock(&mtx);
    }

    // peek / scan_f32: guest heap access, wired by live_bringup to memory::GuestMemory.
    size_t (*mem_peek)(void* user, uint64_t gva, uint8_t* out, size_t len) = nullptr;
    size_t (*mem_poke)(void* user, uint64_t gva, const uint8_t* src, size_t len) = nullptr;
    // exp <i> <value>: eight experiment switches for code under investigation (read exp[i], no rebuild per toggle).
    std::atomic<int64_t> exp[8]{};
    size_t (*mem_scan_f32)(void* user, float lo, float hi, float ratio1, float ratio2, uint64_t* out_vas, size_t max_hits) = nullptr;
    void* mem_user = nullptr;
    void (*dump_threads)(void* user) = nullptr;
    void* dump_threads_user = nullptr;

    // cs_info: bindings and uniforms of the first dispatch running this compute shader (answered like pass_draws).
    std::atomic<uint64_t> req_cs_info_va{0};

    // pass_image: full RT of the nth pass (-1 = last) rendering to req_pass_image_va, as "MRT1",w,h,vkfmt + texels.
    std::atomic<uint64_t> req_pass_image_va{0};
    std::atomic<int32_t> req_pass_image_nth{-1};
    std::atomic<uint32_t> req_pass_image_flags{0}; // bit 0: center crop, bit 1: compute writes
    std::vector<uint8_t> pass_image;
    bool pass_image_done = false;

    void DeliverPassImage(std::vector<uint8_t>&& img) {
        pthread_mutex_lock(&mtx);
        pass_image = std::move(img);
        pass_image_done = true;
        req_pass_image_va.store(0ull, std::memory_order_release);
        pthread_cond_broadcast(&cv);
        pthread_mutex_unlock(&mtx);
    }

    void DeliverPassDumpDone() {
        pthread_mutex_lock(&mtx);
        pass_dump_done = true;
        req_pass_dump.store(0u, std::memory_order_release);
        pthread_cond_broadcast(&cv);
        pthread_mutex_unlock(&mtx);
    }

    void DeliverPassDraws(std::string&& text) {
        pthread_mutex_lock(&mtx);
        pass_draws_text = std::move(text);
        pass_draws_done = true;
        req_pass_draws_idx.store(-1, std::memory_order_release);
        pthread_cond_broadcast(&cv);
        pthread_mutex_unlock(&mtx);
    }

    // Select the producing frame while the guest is still parked. A later
    // frame may only sample the result and have no record of the producer.
    uint32_t SelectMframe(uint64_t present, const std::vector<PassBatch>& passes,
                          bool has_stage1 = true, uint32_t* out_seq_index = nullptr,
                          uint32_t* out_seq_total = nullptr, bool* out_triggered_delta = nullptr) {
        const uint32_t request = req_mframe.load(std::memory_order_acquire);
        if (!request || present < capture_at) return 0;
        pthread_mutex_lock(&mtx);
        if (req_mframe.load(std::memory_order_relaxed) != request) {
            pthread_mutex_unlock(&mtx);
            return 0;
        }
        const uint32_t seq_total = capture_seq_frames >= 1u ? capture_seq_frames : 1u;
        if (capture_started) {
            if (seq_total <= 1u || capture_seq_index >= seq_total) {
                pthread_mutex_unlock(&mtx);
                return 0;
            }
            const uint32_t idx = capture_seq_index++;
            if (out_seq_index) *out_seq_index = idx;
            if (out_seq_total) *out_seq_total = seq_total;
            if (out_triggered_delta) *out_triggered_delta = capture_trigger_pass_delta;
            pthread_mutex_unlock(&mtx);
            return request;
        }
        if (!has_stage1 && capture_at == 0ull && capture_stage1_wait < 2u) {
            ++capture_stage1_wait;
            pthread_mutex_unlock(&mtx);
            return 0;
        }
        bool match = !capture_width && !capture_height;
        if (!match) {
            for (const auto& pass : passes) {
                if (pass.draw_count && (pass.rt_va || pass.rt_vas[0]) &&
                    (!capture_width || pass.width == capture_width) &&
                    (!capture_height || pass.height == capture_height)) {
                    match = true;
                    break;
                }
            }
        }
        if (match && capture_trigger_pass_delta) {
            const uint32_t cur_passes = static_cast<uint32_t>(passes.size());
            if (!capture_prev_passes_valid) {
                capture_prev_passes = cur_passes;
                capture_prev_passes_valid = true;
                match = false;
            } else {
                match = (cur_passes != capture_prev_passes);
                capture_prev_passes = cur_passes;
            }
        }
        const bool selected = match && !capture_started && req_mframe.load(std::memory_order_relaxed) == request;
        if (selected) {
            capture_started = true;
            capture_seq_index = 1u;
            if (out_seq_index) *out_seq_index = 0u;
            if (out_seq_total) *out_seq_total = seq_total;
            if (out_triggered_delta) *out_triggered_delta = capture_trigger_pass_delta;
            pthread_cond_broadcast(&cv);
        }
        pthread_mutex_unlock(&mtx);
        return selected ? request : 0;
    }

    void DeliverMframe(uint32_t request, bool ok, std::vector<std::vector<uint8_t>>&& data) {
        pthread_mutex_lock(&mtx);
        if (req_mframe.load(std::memory_order_acquire) != request) {
            pthread_mutex_unlock(&mtx);
            return;
        }
        mframe_ok = ok;
        mframe_chunks = std::move(data);
        mframe_done = true;
        req_mframe.store(0u, std::memory_order_release);
        pthread_cond_broadcast(&cv);
        pthread_mutex_unlock(&mtx);
    }
};

// Lightweight POSIX TCP debug server running at idle priority (720) inside PPSA99021.
// Supports instant live queries (status, screenshot, pass_dump, pass_draws, reject_shader,
// runtime A/B flags, log_tail, and single-frame .mframe capture) with 0% CPU cost when idle.
class DebugServer {
public:
    DebugServer() = default;
    ~DebugServer() { Stop(); }

    bool Start(uint16_t port = 6546);
    void Stop();

    DebugControlState* State() { return &state_; }

private:
    static void* ThreadEntry(void* arg);
    void RunLoop();
    void HandleClient(int fd);
    void HandleCommand(int fd, const std::string& line);
    friend struct DebugControlState;
    static bool SendAll(int fd, const void* data, size_t len);
    static bool RecvExact(int fd, uint8_t* dst, size_t len, const std::atomic<bool>& stop);
    void SendText(int fd, const std::string& text);
    void SendBin(int fd, const void* data, size_t len);
    void SendErr(int fd, const char* msg);

    DebugControlState state_{};
    int listen_fd_ = -1;
    pthread_mutex_t client_fd_mtx_ = PTHREAD_MUTEX_INITIALIZER;
    int client_fd_ = -1; // protected by client_fd_mtx_ so Stop() cannot race close()/fd-reuse
    uint16_t port_ = 6546;
    std::atomic<bool> stop_{false};
    pthread_t thread_{};
    bool started_ = false;
};

} // namespace mariachii::gpu
