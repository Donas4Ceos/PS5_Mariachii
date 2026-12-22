// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "gpu/draw_packet.h"
#include "gpu/parallel_recorder.h"
#include "gpu/ubo_ring.h"

#include <cstdint>
#include <vector>

namespace mariachii::gpu {

// Phase 6: NVN2 API-Level HLE Direct Accelerator.
// Intercepts Switch 2 NVN2 command-buffer draw/bind/pass calls directly into flat 64-byte
// DrawPackets + PassBatches + UboBumpRing snapshots, completely bypassing the 220K-word
// Maxwell3D pushbuffer + MME64 macro decode path.
class Nvn2HleRecorder {
public:
    struct Stats {
        uint32_t passes = 0;
        uint32_t draws = 0;
        uint32_t ubo_binds = 0;
        double front_ms = 0.0;
    };

    void Init(DeviceBumpBuffer* ubo_ring, size_t desc_stride);
    void BeginFrame();

    // Direct NVN2 HLE command interceptors
    void CmdSetRenderTargets(uint32_t width, uint32_t height, bool clear_color);
    void CmdBindProgram(uint16_t pipeline_id);
    void CmdBindUniformBuffer(const void* data, size_t bytes);
    void CmdDrawArrays(uint32_t vertex_count, uint32_t instance_count = 1);
    void CmdDrawElements(uint32_t index_count, uint32_t instance_count = 1);

    void EndFrame();

    const std::vector<PassBatch>& Passes() const { return passes_; }
    const std::vector<DrawPacket>& Draws() const { return draws_; }
    const Stats& GetStats() const { return stats_; }

private:
    DeviceBumpBuffer* ubo_ring_ = nullptr;
    size_t desc_stride_ = 16;
    uint16_t cur_pipeline_ = 0;
    uint64_t cur_ubo_va_ = 0;
    uint32_t cur_ubo_size_ = 128;
    uint64_t frame_start_ns_ = 0;

    std::vector<PassBatch> passes_;
    std::vector<DrawPacket> draws_;
    Stats stats_{};
};

} // namespace mariachii::gpu
