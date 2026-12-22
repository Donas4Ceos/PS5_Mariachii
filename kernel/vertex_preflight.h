// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: MIT
#pragma once

#include "gpu/constant_plan.h"
#include "gpu/geometry_residency.h"
#include "gpu/index_bounds.h"
#include "gpu/stage1_front.h"
#include "gpu/tegra_regs.h"

#include <atomic>

namespace mariachii::gpu { class ParallelRecorder; }

namespace mariachii::kernel {

class IpcHle;

// Owned by the renderer. During parsing only the renderer fills predictions.
// After the seal its four workers finalize distinct slices of the same arena.
struct VertexPreflight {
    struct PassFmtCache {
        VkFormat att[8];
        VkFormat dfmt;
        uint64_t fmt_sig;
        uint8_t rt_cnt;
        bool is_depth_only;
        bool is_swap;
    };
    struct PipeL1Entry {
        uint64_t vs_va;
        uint64_t gs_va;
        uint64_t fs_va;
        uint64_t fmt_sig;
        uint64_t vi_key;
        uint32_t draw_flags;
        uint32_t topo;
        uint32_t vbm;
        uint32_t cmask;
        uint32_t stencil;
        uint32_t point_size_bits;
        uint32_t hle_cb_bank;
        uint32_t hle_bv_off;
        uint32_t hle_bi_off;
        uint16_t inst_mask;
        uint8_t rt_cnt;
        uint32_t rt_blend[8];
        uint32_t vattr[gpu::kMaxVtxAttribs];
        uint32_t vstr[gpu::kMaxVbStreams];
        uint32_t pid;
        bool uses_vertex_id;
    };
    struct Candidate {
        uint32_t pid;
        uint16_t index;
        bool uses_vertex_id;
        bool geometry;
    };
    struct Context {
        const IpcHle* ipc;
        const uint8_t* fastmem;
        gpu::Stage1FrontEnd::DrawPrefix input;
        gpu::DrawPacket* output;
        gpu::GeometryPlan::CachedDrawVb* out;
        VertexPreflight* plan;
        std::atomic<uint32_t>* cold_pipe_cnt;
        bool dyn13;
        bool dyn_vi;
        uint32_t eds3_mask;
        uint32_t prepared;
        bool translations_valid = false;
        uint64_t sequence = 0, mapping = 0;
        uint32_t draw_count = 0;
        struct alignas(64) Counts {
            uint32_t pipelines, geometry;
            uint64_t scanned, reused;
        } counts[4]{};
        alignas(64) std::atomic<uint32_t> next_index{0};
        alignas(64) std::atomic<uint32_t> next_draw{0};
    };
    PassFmtCache formats[512]{};
    bool matching[512]{};
    size_t pass_count = 0;
    PipeL1Entry pipelines[2048][2]{};
    uint8_t replace_way[2048]{};
    gpu::IndexBounds indices[4][1024]{};
    gpu::IndexPlan index_plan;
    gpu::GeometryResidency residency;
    Candidate candidates[gpu::Stage1FrontEnd::kDrawCapacity]{};
    gpu::ConstantPlan constants;
    uint32_t planned = 0;
    uint32_t last_pass = UINT32_MAX;
    uint64_t swap_va = 0;
    uint64_t map_epoch = 0, map_count = 0, elapsed_ns = 0;
    const gpu::DrawPacket* source = nullptr;
    const gpu::DrawResources* resources = nullptr;

    void ResetPrefix() {
        planned = 0;
        last_pass = UINT32_MAX;
        elapsed_ns = 0;
        source = nullptr;
        resources = nullptr;
    }

    static PassFmtCache DescribePass(const gpu::PassBatch& pass, const gpu::ParallelRecorder& recorder, uint64_t swap);
    static bool SamePipelineFormats(const PassFmtCache& a, const PassFmtCache& b) {
        if (a.fmt_sig != b.fmt_sig || a.rt_cnt != b.rt_cnt || a.dfmt != b.dfmt ||
            a.is_swap != b.is_swap || a.is_depth_only != b.is_depth_only) return false;
        for (uint32_t i = 0; i < a.rt_cnt; ++i) {
            if (a.att[i] != b.att[i]) return false;
        }
        return true;
    }
};

} // namespace mariachii::kernel
