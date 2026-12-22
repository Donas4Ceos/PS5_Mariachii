// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "src/phase3_tests.h"

#include "gpu/lxtrace_stream.h"
#include "gpu/nvn2_hle.h"
#include "gpu/parallel_recorder.h"
#include "gpu/stage1_front.h"
#include "gpu/vk_context.h"
#include "platform/ps5/log.h"

#include <cmath>
#include <cstdint>
#include <vector>

namespace mariachii {

namespace {

struct DrawUbo {
    float offset_scale[4];
    float color[4];
    float pad[24]; // 128 bytes
};
static_assert(sizeof(DrawUbo) == 128);

void BuildWorkload(gpu::ParallelRecorder& rec, uint32_t num_passes, uint32_t total_draws,
                   std::vector<gpu::PassBatch>& passes, std::vector<gpu::DrawPacket>& draws) {
    passes.clear();
    draws.clear();
    passes.reserve(num_passes);
    draws.reserve(total_draws);

    rec.UboRing().Reset();
    const size_t desc_stride = rec.DescriptorStride();
    const uint32_t draws_per_pass = total_draws / num_passes;

    uint32_t draw_idx = 0;
    for (uint32_t p = 0; p < num_passes; ++p) {
        const uint32_t count = (p + 1 == num_passes) ? (total_draws - draw_idx) : draws_per_pass;
        gpu::PassBatch pb{};
        pb.pass_index = p;
        pb.first_draw = draw_idx;
        pb.draw_count = count;
        pb.width = gpu::ParallelRecorder::kRtWidth;
        pb.height = gpu::ParallelRecorder::kRtHeight;
        pb.clear_on_load = (p == 0);
        passes.push_back(pb);

        for (uint32_t i = 0; i < count; ++i) {
            DrawUbo ubo{};
            const float f = static_cast<float>(draw_idx % 64) / 64.0f;
            ubo.offset_scale[0] = (f * 1.8f) - 0.9f;
            ubo.offset_scale[1] = (static_cast<float>(p) / static_cast<float>(num_passes)) * 1.6f - 0.8f;
            ubo.offset_scale[2] = 0.04f;
            ubo.offset_scale[3] = 0.04f;
            ubo.color[0] = f;
            ubo.color[1] = 1.0f - f;
            ubo.color[2] = 0.5f;
            ubo.color[3] = 1.0f;

            uint64_t ubo_va = 0;
            rec.UboRing().PushCopy(&ubo, sizeof(ubo), 256, &ubo_va);

            gpu::DrawPacket pkt{};
            pkt.pass_index = p;
            pkt.pipeline_id = 0;
            pkt.vertex_count = 3;
            pkt.instance_count = 1;
            pkt.descriptor_offset = static_cast<uint32_t>(draw_idx * desc_stride);
            pkt.ubo_size = sizeof(ubo);
            pkt.ubo_gpu_va = ubo_va;
            draws.push_back(pkt);
            ++draw_idx;
        }
    }
}

struct TraceReplayAccum {
    gpu::ParallelRecorder* rec = nullptr;
    uint32_t frames = 0;
    uint64_t submits = 0;
    uint64_t words = 0;
    uint64_t direct_draws = 0;
    uint64_t macro_calls = 0;
    uint64_t dispatches = 0;
    uint64_t passes = 0;
    uint64_t draws_built = 0;
    double parse_ms = 0.0;
    double st_rec_ms = 0.0;
    double mt_rec_ms = 0.0;
    double gpu_busy_ms = 0.0;
    bool ok = true;
};

void OnTracePresent(uint32_t frame_idx, const gpu::Stage1FrontEnd& front, void* user) {
    auto* acc = static_cast<TraceReplayAccum*>(user);
    const auto& st = front.Stats();
    ++acc->frames;
    acc->submits += st.submits;
    acc->words += st.pushbuffer_words;
    acc->direct_draws += st.direct_draws;
    acc->macro_calls += st.macro_calls;
    acc->dispatches += st.dispatches;
    acc->passes += st.passes_built;
    acc->draws_built += st.draws_built;
    acc->parse_ms += st.parse_ms;

    if (!front.Passes().empty() && !front.Draws().empty()) {
        const auto t1 = acc->rec->RenderFrameSingleThread(front.Passes(), front.Draws());
        const auto t4 = acc->rec->RenderFrameParallel(front.Passes(), front.Draws(), 4);
        acc->ok &= (t1.ok && t4.ok);
        acc->st_rec_ms += t1.cpu_record_ms;
        acc->mt_rec_ms += t4.cpu_record_ms;
        acc->gpu_busy_ms += t4.gpu_busy_ms;
        if (frame_idx < 3) {
            platform::Log(
                "lxtrace_frame[%u]: submits=%u words=%u direct=%u macros=%u passes=%u draws=%u | parse=%.2f ms | 1T=%.2f ms vs 4W=%.2f ms | gpu=%.2f ms",
                frame_idx, st.submits, st.pushbuffer_words, st.direct_draws, st.macro_calls,
                st.passes_built, st.draws_built, st.parse_ms, t1.cpu_record_ms, t4.cpu_record_ms,
                t4.gpu_busy_ms);
        }
    }
}

} // namespace

bool RunPhase3GpuPrototype() {
    gpu::VkContext ctx;
    if (!ctx.Init()) {
        platform::Log("phase3_gpu: FAIL | VkContext::Init failed");
        return false;
    }

    gpu::ParallelRecorder rec;
    if (!rec.Init(&ctx)) {
        platform::Log("phase3_gpu: FAIL | ParallelRecorder::Init failed");
        ctx.Shutdown();
        return false;
    }

    // ----------------------------------------------------------------- Benchmark A: Synthetic Workload-A-scale load
    constexpr uint32_t kPasses = 12;
    constexpr uint32_t kDraws = 2500;
    constexpr int kWarmup = 5;
    constexpr int kFrames = 20;

    std::vector<gpu::PassBatch> passes;
    std::vector<gpu::DrawPacket> draws;
    BuildWorkload(rec, kPasses, kDraws, passes, draws);

    for (int i = 0; i < kWarmup; ++i) {
        rec.RenderFrameSingleThread(passes, draws);
        rec.RenderFrameParallel(passes, draws, 4);
    }

    double st_rec_ms = 0.0, mt_rec_ms = 0.0, gpu_ms = 0.0;
    bool bench_ok = true;
    for (int f = 0; f < kFrames; ++f) {
        BuildWorkload(rec, kPasses, kDraws, passes, draws);
        const auto t1 = rec.RenderFrameSingleThread(passes, draws);
        const auto t4 = rec.RenderFrameParallel(passes, draws, 4);
        bench_ok &= (t1.ok && t4.ok);
        st_rec_ms += t1.cpu_record_ms;
        mt_rec_ms += t4.cpu_record_ms;
        gpu_ms += t4.gpu_busy_ms;
    }
    st_rec_ms /= kFrames;
    mt_rec_ms /= kFrames;
    gpu_ms /= kFrames;

    platform::Log(
        "phase3_synth_2500: %s | 1T=%.2f ms vs 4W-CCX1=%.2f ms (%.2fx) | gpu=%.2f ms",
        bench_ok ? "PASS" : "FAIL", st_rec_ms, mt_rec_ms,
        mt_rec_ms > 0.0 ? st_rec_ms / mt_rec_ms : 0.0, gpu_ms);

    // ----------------------------------------------------------------- Phase 6: NVN2 HLE 10,000-Draw / 40-Pass 60 fps Benchmark
    bool nvn2_ok = true;
    {
        gpu::Nvn2HleRecorder nvn2;
        nvn2.Init(&rec.UboRing(), rec.DescriptorStride());
        constexpr int kNvnFrames = 10;
        constexpr uint32_t kNvnPasses = 40;
        constexpr uint32_t kDrawsPerPass = 250; // 10,000 draws/frame!
        double front_ms = 0.0, rec4_ms = 0.0, gpu_nvn_ms = 0.0;

        for (int f = 0; f < kNvnFrames; ++f) {
            nvn2.BeginFrame();
            for (uint32_t p = 0; p < kNvnPasses; ++p) {
                nvn2.CmdSetRenderTargets(gpu::ParallelRecorder::kRtWidth, gpu::ParallelRecorder::kRtHeight, p == 0);
                nvn2.CmdBindProgram(0);
                for (uint32_t d = 0; d < kDrawsPerPass; ++d) {
                    if ((d & 7u) == 0) {
                        const float u[8] = {
                            (static_cast<float>((d + f) & 63u) / 32.0f) - 1.0f,
                            (static_cast<float>(p) / 20.0f) - 1.0f,
                            0.02f, 0.02f,
                            static_cast<float>(p) / 40.0f, 0.7f, 0.9f, 1.0f};
                        nvn2.CmdBindUniformBuffer(u, sizeof(u));
                    }
                    nvn2.CmdDrawElements(3, 1);
                }
            }
            nvn2.EndFrame();
            const auto t4 = rec.RenderFrameParallel(nvn2.Passes(), nvn2.Draws(), 4);
            nvn2_ok &= t4.ok;
            front_ms += nvn2.GetStats().front_ms;
            rec4_ms += t4.cpu_record_ms;
            gpu_nvn_ms += t4.gpu_busy_ms;
        }
        front_ms /= kNvnFrames;
        rec4_ms /= kNvnFrames;
        gpu_nvn_ms /= kNvnFrames;
        const double total_cpu_ms = front_ms + rec4_ms;
        const double total_frame_ms = total_cpu_ms > gpu_nvn_ms ? total_cpu_ms : gpu_nvn_ms;
        nvn2_ok &= (total_frame_ms < 16.67);
        platform::Log(
            "phase6_nvn2_hle_60fps: %s | 10,000 draws / 40 passes @ 1080p | NVN2_HLE=%.2f ms + 4W_CCX1=%.2f ms = %.2f ms CPU | GPU=%.2f ms | headroom=%.2f ms vs 16.67 ms (60 fps)",
            nvn2_ok ? "PASS" : "FAIL", front_ms, rec4_ms, total_cpu_ms, gpu_nvn_ms, 16.67 - total_frame_ms);
    }
    bench_ok &= nvn2_ok;

    // ----------------------------------------------------------------- Benchmark B: Optional real .lxtrace replay
    const char* trace_candidates[] = {
        "/data/mariachii/trace.lxtrace",
    };

    gpu::Stage1FrontEnd front;
    front.Init(&rec.UboRing(), rec.DescriptorStride());

    bool trace_ok = true;
    bool found_trace = false;
    for (const char* path : trace_candidates) {
        TraceReplayAccum acc{};
        acc.rec = &rec;
        const uint64_t t0 = platform::NowNs();
        const auto res = gpu::ReplayLxTraceToStage1(path, front, 15, OnTracePresent, &acc);
        const uint64_t t1 = platform::NowNs();
        if (res.opened) {
            found_trace = true;
            trace_ok &= acc.ok;
            const double nf = acc.frames > 0 ? static_cast<double>(acc.frames) : 1.0;
            platform::Log(
                "phase3_real_lxtrace: %s | %s (v%u, skipped %llu snap recs in %.2f s)",
                acc.ok ? "PASS" : "FAIL", path, res.version,
                static_cast<unsigned long long>(res.snapshot_records_skipped),
                static_cast<double>(t1 - t0) / 1e9);
            platform::Log(
                "phase3_real_avg(%u frames): submits=%.1f words=%.0f direct=%.0f macros=%.0f passes=%.1f draws=%.0f | parse=%.2f ms | 1T=%.2f ms vs 4W=%.2f ms (%.2fx) | gpu=%.2f ms",
                acc.frames, acc.submits / nf, acc.words / nf, acc.direct_draws / nf,
                acc.macro_calls / nf, acc.passes / nf, acc.draws_built / nf,
                acc.parse_ms / nf, acc.st_rec_ms / nf, acc.mt_rec_ms / nf,
                acc.mt_rec_ms > 0.0 ? acc.st_rec_ms / acc.mt_rec_ms : 0.0,
                acc.gpu_busy_ms / nf);
            break;
        }
    }
    if (!found_trace) {
        platform::Log("phase3_real_lxtrace: no trace found");
    }

    rec.Shutdown();
    ctx.Shutdown();
    return bench_ok && trace_ok;
}

} // namespace mariachii
