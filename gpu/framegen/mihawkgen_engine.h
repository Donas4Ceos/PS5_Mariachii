// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "gpu/vk_context.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace mariachii::gpu {

// Built-in MihawkGen neural adaptive frame generator (432,308 parameters, 4-scale optical flow
// + occlusion mask + static-region-exact synthesis). Runs purely on two consecutive RGBA8 color
// frames at arbitrary fractional timestamp t in (0, 1) — zero motion vectors or engine data needed.
// Adapted from PS5_MihawkGen (GPL-3.0-or-later) to dispatch directly through VkContext.
class MihawkGenEngine {
public:
    static constexpr uint32_t kMaxSlots = 4u;
    static constexpr uint32_t kMaxBlocks = 4u;
    static constexpr uint32_t kDescriptorRing = 8u;

    MihawkGenEngine() = default;
    ~MihawkGenEngine() { Shutdown(); }

    MihawkGenEngine(const MihawkGenEngine&) = delete;
    MihawkGenEngine& operator=(const MihawkGenEngine&) = delete;

    // Initializes pipelines and intermediate resources for `width x height` frames.
    // `weights_blob` may be loaded via FindAndLoadDefaultWeights() or provided directly.
    bool Init(VkContext* ctx, uint32_t width, uint32_t height, uint32_t slots,
              const void* weights_blob, size_t weights_size, std::string* out_error = nullptr);

    // Convenience: locates `network.fgw` on console (/app0/framegen/network.fgw) or host tree.
    bool InitWithDefaultWeights(VkContext* ctx, uint32_t width, uint32_t height, uint32_t slots,
                                const char* override_path = nullptr, std::string* out_error = nullptr);

    void Shutdown();

    bool IsReady() const { return ready_; }
    uint32_t Width() const { return width_; }
    uint32_t Height() const { return height_; }
    uint32_t WorkWidth() const { return work_w_; }
    uint32_t WorkHeight() const { return work_h_; }
    uint32_t PassCount() const { return ready_ ? static_cast<uint32_t>(slots_[0].passes.size()) : 0u; }

    // Records all MihawkGen compute passes to synthesize the frame at `t in (0, 1)`.
    // Contract:
    //  - `prev_color` and `next_color` must be in VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
    //    with writes visible to VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT.
    //  - `output_uav` must be an R8G8B8A8_UNORM storage image view in VK_IMAGE_LAYOUT_GENERAL.
    //  - Caller inserts post-barrier after RecordGenerate to consume `output_uav`.
    void RecordGenerate(VkCommandBuffer cmd, uint32_t slot,
                        VkImageView prev_color, VkImageView next_color,
                        float t, VkImageView output_uav);

    // Searches standard locations for MihawkGen's `network.fgw` weight file.
    static bool LoadDefaultWeightsFile(std::vector<uint8_t>& out_bytes,
                                       const char* override_path = nullptr,
                                       std::string* out_resolved_path = nullptr);

private:
    struct Image {
        VkImage image = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        VkImageView view = VK_NULL_HANDLE;
    };

    struct Conv {
        uint32_t cin = 0;
        uint32_t cout = 0;
        uint32_t leaky = 0;
        uint32_t weight_base = 0; // in vec4s
        uint32_t bias_base = 0;
    };

    struct Block {
        uint32_t scale = 0;
        uint32_t width = 0;
        uint32_t convs = 0;
        uint32_t radius = 0;
        uint32_t w = 0;
        uint32_t h = 0;
        std::vector<Conv> layers;
    };

    enum PassKind : uint32_t {
        kDownsample = 0,
        kPool = 1,
        kPrep = 2,
        kConv = 3,
        kUpdate = 4,
        kFinal = 5,
        kKindCount = 6,
    };

    struct Pass {
        int32_t which = -1;
        PassKind kind = kDownsample;
        VkPipeline pipeline = VK_NULL_HANDLE;
        VkDescriptorSet set = VK_NULL_HANDLE;
        uint32_t groups_x = 0;
        uint32_t groups_y = 0;
        uint32_t groups_z = 1;
        uint32_t push[16]{};
        uint32_t push_size = 0;
        bool barrier_before = true;
    };

    struct SlotState {
        Image work[2]{};
        Image pooled[kMaxBlocks][2]{};
        Image features[kMaxBlocks][2]{};
        Image flow[kMaxBlocks]{};
        Image mask[kMaxBlocks]{};
        std::vector<Pass> passes;
        VkDescriptorSet down_sets[kDescriptorRing][2]{};
        VkDescriptorSet final_sets[kDescriptorRing]{};
        uint32_t ring = 0;
        bool initialized = false;
    };

    bool ParseWeights(const uint8_t* blob, size_t size, std::vector<float>& out_weights,
                      std::string* out_error);
    void DestroyImage(Image& img);
    bool CreateImage(Image& img, uint32_t w, uint32_t h, uint32_t layers, bool sampled);

    VkContext* ctx_ = nullptr;
    uint32_t width_ = 0;
    uint32_t height_ = 0;
    uint32_t slot_count_ = 0;
    uint32_t work_w_ = 0;
    uint32_t work_h_ = 0;
    uint32_t block_count_ = 0;
    Block blocks_[kMaxBlocks]{};

    VkSampler sampler_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout set_layouts_[kKindCount]{};
    VkPipelineLayout pipeline_layouts_[kKindCount]{};
    VkPipeline pipelines_[kKindCount]{};
    std::vector<VkPipeline> conv_pipelines_;
    VkDescriptorPool pool_ = VK_NULL_HANDLE;

    VkBuffer weights_buf_ = VK_NULL_HANDLE;
    VkDeviceMemory weights_mem_ = VK_NULL_HANDLE;

    SlotState slots_[kMaxSlots]{};
    bool ready_ = false;
};

} // namespace mariachii::gpu
