// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "gpu/nvn2_hle.h"
#include "platform/ps5/log.h"

namespace mariachii::gpu {

void Nvn2HleRecorder::Init(DeviceBumpBuffer* ubo_ring, size_t desc_stride) {
    ubo_ring_ = ubo_ring;
    desc_stride_ = desc_stride > 0 ? desc_stride : 16;
    passes_.reserve(ParallelRecorder::kMaxPassesPerFrame);
    draws_.reserve(16384);
}

void Nvn2HleRecorder::BeginFrame() {
    frame_start_ns_ = platform::NowNs();
    passes_.clear();
    draws_.clear();
    stats_ = {};
    cur_pipeline_ = 0;
    cur_ubo_va_ = 0;
    cur_ubo_size_ = 128;
    if (ubo_ring_) {
        ubo_ring_->Reset();
        const float def[8] = {0.0f, 0.0f, 0.05f, 0.05f, 0.2f, 0.8f, 0.4f, 1.0f};
        ubo_ring_->PushCopy(def, sizeof(def), 256, &cur_ubo_va_);
    }
}

void Nvn2HleRecorder::CmdSetRenderTargets(uint32_t width, uint32_t height, bool clear_color) {
    if (passes_.size() >= ParallelRecorder::kMaxPassesPerFrame) return;
    PassBatch pb{};
    pb.pass_index = static_cast<uint32_t>(passes_.size());
    pb.first_draw = static_cast<uint32_t>(draws_.size());
    pb.draw_count = 0;
    pb.width = width > 0 ? width : ParallelRecorder::kRtWidth;
    pb.height = height > 0 ? height : ParallelRecorder::kRtHeight;
    pb.clear_on_load = clear_color;
    passes_.push_back(pb);
}

void Nvn2HleRecorder::CmdBindProgram(uint16_t pipeline_id) {
    cur_pipeline_ = pipeline_id;
}

void Nvn2HleRecorder::CmdBindUniformBuffer(const void* data, size_t bytes) {
    if (!ubo_ring_ || !data || bytes == 0) return;
    uint64_t va = 0;
    if (ubo_ring_->PushCopy(data, bytes, 256, &va)) {
        cur_ubo_va_ = va;
        cur_ubo_size_ = static_cast<uint32_t>(bytes);
        ++stats_.ubo_binds;
    }
}

void Nvn2HleRecorder::CmdDrawArrays(uint32_t vertex_count, uint32_t instance_count) {
    if (draws_.size() >= 16384) return;
    if (passes_.empty()) CmdSetRenderTargets(ParallelRecorder::kRtWidth, ParallelRecorder::kRtHeight, true);
    PassBatch& cur = passes_.back();
    DrawPacket pkt{};
    pkt.pass_index = cur.pass_index;
    pkt.pipeline_id = cur_pipeline_;
    pkt.vertex_count = vertex_count > 0 ? vertex_count : 3;
    pkt.instance_count = instance_count > 0 ? instance_count : 1;
    pkt.descriptor_offset = static_cast<uint32_t>(draws_.size() * desc_stride_);
    pkt.ubo_size = cur_ubo_size_;
    pkt.ubo_gpu_va = cur_ubo_va_;
    draws_.push_back(pkt);
    ++cur.draw_count;
}

void Nvn2HleRecorder::CmdDrawElements(uint32_t index_count, uint32_t instance_count) {
    CmdDrawArrays(index_count, instance_count);
}

void Nvn2HleRecorder::EndFrame() {
    stats_.passes = static_cast<uint32_t>(passes_.size());
    stats_.draws = static_cast<uint32_t>(draws_.size());
    stats_.front_ms = static_cast<double>(platform::NowNs() - frame_start_ns_) / 1e6;
}

} // namespace mariachii::gpu
