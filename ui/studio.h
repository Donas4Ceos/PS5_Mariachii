// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "gpu/ubo_ring.h"
#include "gpu/vk_context.h"
#include <cstdint>
#include <vector>

namespace mariachii::ui {
class UiRenderer;

struct StudioView {
    uint32_t model = 0, finish = 0;
    float pitch = 0.0f, yaw = 0.0f, roll = 0.0f, zoom = 1.0f;
    float center_x = 960.0f, center_y = 492.0f, height = 720.0f;
    float sticks[4]{};
    float pressure[32]{};
    int32_t highlight = -1;
    bool dark = false;
    bool by_joint = false;
};

class StudioRenderer {
public:
    static constexpr uint32_t kFrames = 2;
    bool Prepare(UiRenderer& ui, const StudioView& view);
    void Record(UiRenderer& ui, VkCommandBuffer cb, uint32_t slot, VkImageView target);
    void Release(UiRenderer& ui);
    const char* ButtonName(uint32_t joint) const;
    uint32_t Buttons() const { return static_cast<uint32_t>(joints_.size()); }
    int32_t InputIndex(uint32_t joint) const;
    void Point(uint32_t joint, float& x, float& y) const;

private:
    struct Vec {
        float x, y, z;
    };
    struct Header {
        uint32_t magic, vertices, indices, joints, parts, rows, tile, version;
        float height, fov, pitch, yaw, roll;
        char label[28];
    };
    struct Joint {
        char id[16], name[24];
        int32_t index, kind;
        Vec pivot, travel, axis[3], point;
    };
    struct Part {
        uint32_t first, count;
        int32_t joint, light, map;
        uint32_t unlit;
        float grain, alpha;
        Vec color[6], glow[6];
    };
    struct Target {
        VkImage image{};
        VkDeviceMemory mem{};
        VkImageView view{};
    };
    static_assert(sizeof(Header) == 80 && sizeof(Joint) == 120 && sizeof(Part) == 176);
    bool Load(UiRenderer& ui, uint32_t model);
    bool Setup(UiRenderer& ui);
    bool Image(gpu::VkContext& vk, Target& image, bool depth);
    void ResetTargets(gpu::VkContext& vk);
    Header header_{};
    std::vector<Joint> joints_;
    std::vector<Part> parts_;
    StudioView view_{};
    int32_t active_ = -1;
    gpu::DeviceBumpBuffer geometry_{};
    VkSampleCountFlagBits samples_ = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineLayout layout_{};
    VkPipeline studio_{}, backdrop_{};
    Target depth_[kFrames]{}, color_[kFrames]{};
};
} // namespace mariachii::ui
