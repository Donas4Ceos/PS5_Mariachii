// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "gpu/framegen/lsfg4_loader.h"
#include "gpu/vk_context.h"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace mariachii::gpu {

// Runtime Vulkan compute engine for LSFG 4 (Lossless Scaling 3.3+).
// Dynamically loads and translates the 32 cs_5_0 DXBC shaders (IDs 401..432) from the user's
// own Lossless.dll placed on PS5 storage (/data/mariachii/framegen/Lossless.dll).
// Zero proprietary code, shaders, or weights are shipped in Mariachii.
class Lsfg4Engine {
public:
    static constexpr uint32_t kShaderCount = Lsfg4Inspection::kExpectedShaderCount; // 32 (401..432)
    static constexpr uint32_t kMaxLevels = 10u;
    static constexpr uint32_t kMidLevels = 3u;
    static constexpr uint32_t kScratchBanks = 6u; // Disjoint banks for parallel 2A/2B/3A/3B/3C
    static constexpr uint32_t kCbRing = 32u;

    Lsfg4Engine() = default;
    ~Lsfg4Engine() { Shutdown(); }

    Lsfg4Engine(const Lsfg4Engine&) = delete;
    Lsfg4Engine& operator=(const Lsfg4Engine&) = delete;

    // Initializes the LSFG 4 Vulkan pipeline directly from a user-provided Lossless.dll.
    bool InitFromDll(VkContext* ctx, uint32_t width, uint32_t height,
                     const std::string& dll_path, float flow_scale = 1.0f,
                     std::string* out_error = nullptr);

    // Initializes from an already-loaded Lsfg4ShaderBundle.
    bool InitFromBundle(VkContext* ctx, uint32_t width, uint32_t height,
                        const Lsfg4ShaderBundle& bundle, float flow_scale = 1.0f,
                        std::string* out_error = nullptr);

    void Shutdown();

    bool IsReady() const { return ready_; }
    uint32_t Width() const { return width_; }
    uint32_t Height() const { return height_; }
    uint32_t PyramidLevels() const { return levels_; }
    const Lsfg4Inspection& DllInfo() const { return info_; }

    // Clears temporal history (call on scene cut, resize, or resume).
    void ResetHistory() { frame_index_ = 0u; history_valid_ = false; }

    // Phase 1 (once per new real source frame):
    // Ingests `cur_frame_srv` (VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, W x H),
    // builds MIP pyramid + features + UI mask, and if a previous frame exists, computes
    // coarse-to-fine bidirectional optical flow & disocclusion maps.
    void RecordAnalyzeFrame(VkCommandBuffer cmd, VkImageView cur_frame_srv);

    // Phase 2 (1 fast compute pass per adaptive generated frame at any t in (0, 1)):
    // Synthesizes the interpolated frame at fractional timestamp `t` into `output_uav`
    // (R8G8B8A8_UNORM storage view in VK_IMAGE_LAYOUT_GENERAL).
    void RecordSynthesize(VkCommandBuffer cmd, float t, VkImageView output_uav);

private:
    struct Image {
        VkImage image = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        VkImageView view = VK_NULL_HANDLE;
        uint32_t width = 0;
        uint32_t height = 0;
    };

    struct ShaderPipe {
        VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
        VkPipelineLayout pipe_layout = VK_NULL_HANDLE;
        VkPipeline pipeline = VK_NULL_HANDLE;
        uint32_t local_x = 8u;
        uint32_t local_y = 8u;
        bool uses_cb0 = false;
        uint32_t sampler_mask = 0u;
        uint32_t srv_mask = 0u;
        uint32_t uav_mask = 0u;
    };

    struct PassDispatch {
        uint32_t shader_idx = 0; // 0..31 -> ID 401..432
        VkDescriptorSet set = VK_NULL_HANDLE;
        uint32_t gx = 1u;
        uint32_t gy = 1u;
        bool barrier_before = true;
    };

    bool CreateImg(Image& img, uint32_t w, uint32_t h, VkFormat fmt);
    void DestroyImg(Image& img);
    VkDescriptorSet AllocAndBind(uint32_t shader_id,
                                 const VkImageView* srvs, uint32_t srv_count,
                                 const VkImageView* uavs, uint32_t uav_count,
                                 VkDeviceSize cb_offset = 0u);
    void RecordInitClear(VkCommandBuffer cmd);

    VkContext* ctx_ = nullptr;
    Lsfg4Inspection info_{};
    uint32_t width_ = 0;
    uint32_t height_ = 0;
    uint32_t flow_w_ = 0;
    uint32_t flow_h_ = 0;
    float flow_scale_ = 1.0f;
    uint32_t levels_ = 0;
    uint32_t mid_levels_ = 0;
    uint32_t fine_levels_ = 0;

    VkSampler sampler_border_ = VK_NULL_HANDLE; // s0: linear + transparent black border
    VkSampler sampler_clamp_ = VK_NULL_HANDLE;  // s1: linear + clamp to edge
    std::array<ShaderPipe, kShaderCount> pipes_{};

    VkBuffer cb_buf_ = VK_NULL_HANDLE;
    VkDeviceMemory cb_mem_ = VK_NULL_HANDLE;
    uint8_t* cb_mapped_ = nullptr;
    VkDeviceSize cb_stride_ = 256u;
    uint32_t cb_cursor_ = 0u;

    VkDescriptorPool static_pool_ = VK_NULL_HANDLE;
    VkDescriptorPool dynamic_pool_ = VK_NULL_HANDLE;

    // LSFG 4 intermediate images (all kept in VK_IMAGE_LAYOUT_GENERAL)
    Image dummy_rgba8_{};
    Image dummy_rg16f_{};
    Image dummy_r16f_{};
    Image dummy_r8_{};

    Image frames_[2]{};
    Image mips_[kMaxLevels]{};
    Image feat_[2][kMaxLevels][4]{};
    Image half_feat_[2][2]{};
    Image scratch_[kScratchBanks][kMaxLevels + 3u][8]{};
    Image ui_mask_{};
    Image ui_state_{};
    Image flow0_fwd_[kMaxLevels]{};
    Image flow0_bwd_[kMaxLevels]{};
    Image flow1_fwd_[kMidLevels]{};
    Image flow1_bwd_[kMidLevels]{};
    Image alpha0_fwd_[kMaxLevels]{};
    Image alpha0_bwd_[kMaxLevels]{};
    Image alpha1_fwd_[kMaxLevels]{};
    Image alpha1_bwd_[kMaxLevels]{};
    Image occ_fwd_{};
    Image occ_bwd_{};

    // Pre-built static dispatch plans for parity 0 and parity 1 (even/odd frame index)
    std::vector<PassDispatch> analyze_passes_[2];
    // Dynamic descriptor ring for Pass 1 (shader 401, external input t0) and Pass 53 (shader 404, external output u0 + cb0)
    VkDescriptorSet pass401_sets_[2][kCbRing]{};
    VkDescriptorSet pass404_sets_[2][kCbRing]{};
    uint32_t dyn_ring_ = 0u;

    uint32_t frame_index_ = 0u; // parity toggles 0 <-> 1 on each new real frame
    bool history_valid_ = false;
    bool images_initialized_ = false;
    bool ready_ = false;
};

} // namespace mariachii::gpu
