// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "gpu/framegen/framegen_manager.h"
#include "gpu/ubo_ring.h"
#include "gpu/vk_context.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace mariachii::replay {

namespace detail {

struct TestImage2D {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
};

inline bool CreateTestImage2D(gpu::VkContext& vk, uint32_t w, uint32_t h, VkImageUsageFlags usage,
                              TestImage2D& out) {
    VkImageCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = VK_FORMAT_R8G8B8A8_UNORM;
    ici.extent = {w, h, 1u};
    ici.mipLevels = 1u;
    ici.arrayLayers = 1u;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = usage;
    ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (vk.CreateImage(vk.device, &ici, nullptr, &out.image) != VK_SUCCESS) return false;

    VkMemoryRequirements req{};
    vk.GetImageMemoryRequirements(vk.device, out.image, &req);
    const uint32_t mt = vk.FindMemoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (mt == UINT32_MAX) return false;

    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = mt;
    if (vk.AllocateMemory(vk.device, &mai, nullptr, &out.memory) != VK_SUCCESS) return false;
    if (vk.BindImageMemory(vk.device, out.image, out.memory, 0u) != VK_SUCCESS) return false;

    VkImageViewCreateInfo ivci{};
    ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    ivci.image = out.image;
    ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    ivci.format = VK_FORMAT_R8G8B8A8_UNORM;
    ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
    return vk.CreateImageView(vk.device, &ivci, nullptr, &out.view) == VK_SUCCESS;
}

inline void DestroyTestImage2D(gpu::VkContext& vk, TestImage2D& img) {
    if (img.view) vk.DestroyImageView(vk.device, img.view, nullptr);
    if (img.image) vk.DestroyImage(vk.device, img.image, nullptr);
    if (img.memory) vk.FreeMemory(vk.device, img.memory, nullptr);
    img = {};
}

inline void FillMovingSquareFrame(std::vector<uint8_t>& rgba, uint32_t w, uint32_t h,
                                  uint32_t box_x, uint32_t box_y, uint32_t box_sz) {
    rgba.resize(static_cast<size_t>(w) * h * 4u);
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            const size_t idx = (static_cast<size_t>(y) * w + x) * 4u;
            // Subtle static background gradient so static-region preservation is also exercised.
            const uint8_t bg_r = static_cast<uint8_t>(18u + (x * 24u) / w);
            const uint8_t bg_g = static_cast<uint8_t>(22u + (y * 28u) / h);
            const uint8_t bg_b = 46u;
            const bool in_box = (x >= box_x && x < box_x + box_sz && y >= box_y && y < box_y + box_sz);
            if (in_box) {
                rgba[idx + 0] = 245u;
                rgba[idx + 1] = 210u;
                rgba[idx + 2] = 60u;
                rgba[idx + 3] = 255u;
            } else {
                rgba[idx + 0] = bg_r;
                rgba[idx + 1] = bg_g;
                rgba[idx + 2] = bg_b;
                rgba[idx + 3] = 255u;
            }
        }
    }
}

struct ImageMetrics {
    uint64_t bright_pixels = 0u;
    double bright_cx = 0.0;
    double mean_luma = 0.0;
    uint64_t nonblack_pixels = 0u;
};

inline ImageMetrics AnalyzeRgba(const uint8_t* rgba, uint32_t w, uint32_t h) {
    ImageMetrics m{};
    double sum_x = 0.0;
    double sum_luma = 0.0;
    const size_t count = static_cast<size_t>(w) * h;
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            const size_t idx = (static_cast<size_t>(y) * w + x) * 4u;
            const double r = rgba[idx + 0];
            const double g = rgba[idx + 1];
            const double b = rgba[idx + 2];
            const double luma = 0.299 * r + 0.587 * g + 0.114 * b;
            sum_luma += luma;
            if (r > 4.0 || g > 4.0 || b > 4.0) ++m.nonblack_pixels;
            if (r > 130.0 && g > 110.0) {
                ++m.bright_pixels;
                sum_x += static_cast<double>(x);
            }
        }
    }
    m.mean_luma = count > 0 ? sum_luma / static_cast<double>(count) : 0.0;
    m.bright_cx = m.bright_pixels > 0 ? sum_x / static_cast<double>(m.bright_pixels) : -1.0;
    return m;
}

inline bool UploadAndTransition(gpu::VkContext& vk, VkCommandPool pool, VkCommandBuffer cmd,
                                gpu::DeviceBumpBuffer& staging, const std::vector<uint8_t>& rgba,
                                VkImage dst, uint32_t w, uint32_t h) {
    std::memcpy(staging.MappedBase(), rgba.data(), rgba.size());
    staging.FlushWritten();

    vk.ResetCommandPool(vk.device, pool, 0u);
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vk.BeginCommandBuffer(cmd, &bi) != VK_SUCCESS) return false;

    VkImageMemoryBarrier b{};
    b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = dst;
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
    b.srcAccessMask = 0u;
    b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    vk.CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                          0u, 0u, nullptr, 0u, nullptr, 1u, &b);

    VkBufferImageCopy cp{};
    cp.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
    cp.imageExtent = {w, h, 1u};
    vk.CmdCopyBufferToImage(cmd, staging.Handle(), dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1u, &cp);

    b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    vk.CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                          0u, 0u, nullptr, 0u, nullptr, 1u, &b);

    if (vk.EndCommandBuffer(cmd) != VK_SUCCESS) return false;
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1u;
    si.pCommandBuffers = &cmd;
    return vk.QueueSubmit(vk.graphics_queue, 1u, &si, VK_NULL_HANDLE) == VK_SUCCESS &&
           vk.DeviceWaitIdle(vk.device) == VK_SUCCESS;
}

inline bool RunSingleSynthesisReadback(gpu::VkContext& vk, VkCommandPool pool, VkCommandBuffer cmd,
                                       gpu::FrameGenManager& mgr, uint32_t slot_idx,
                                       VkImageView prev_srv, VkImageView curr_srv,
                                       TestImage2D& out_img, VkImageLayout& out_layout,
                                       gpu::DeviceBumpBuffer& readback, uint32_t w, uint32_t h,
                                       float t, bool analyze_lsfg4, ImageMetrics& out_metrics) {
    vk.ResetCommandPool(vk.device, pool, 0u);
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vk.BeginCommandBuffer(cmd, &bi) != VK_SUCCESS) return false;

    VkImageMemoryBarrier b{};
    b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    b.oldLayout = out_layout;
    b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = out_img.image;
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
    b.srcAccessMask = (out_layout == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL)
                          ? static_cast<VkAccessFlags>(VK_ACCESS_TRANSFER_READ_BIT)
                          : 0u;
    b.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    vk.CmdPipelineBarrier(cmd,
                          (out_layout == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL)
                              ? VK_PIPELINE_STAGE_TRANSFER_BIT
                              : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0u, 0u, nullptr, 0u, nullptr, 1u, &b);

    if (!mgr.RecordOffscreenSynthesize(cmd, slot_idx, prev_srv, curr_srv, t, out_img.view,
                                       analyze_lsfg4)) {
        return false;
    }

    b.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
    b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    b.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    b.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    vk.CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                          0u, 0u, nullptr, 0u, nullptr, 1u, &b);
    out_layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;

    VkBufferImageCopy cp{};
    cp.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
    cp.imageExtent = {w, h, 1u};
    vk.CmdCopyImageToBuffer(cmd, out_img.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                            readback.Handle(), 1u, &cp);

    VkMemoryBarrier mb{};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vk.CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                          0u, 1u, &mb, 0u, nullptr, 0u, nullptr);

    if (vk.EndCommandBuffer(cmd) != VK_SUCCESS) return false;
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1u;
    si.pCommandBuffers = &cmd;
    if (vk.QueueSubmit(vk.graphics_queue, 1u, &si, VK_NULL_HANDLE) != VK_SUCCESS) return false;
    if (vk.DeviceWaitIdle(vk.device) != VK_SUCCESS) return false;

    out_metrics = AnalyzeRgba(readback.MappedBase(), w, h);
    return true;
}

} // namespace detail

inline int RunFrameGenVkSelfTest(bool sw_llvmpipe) {
    if (sw_llvmpipe) setenv("MARIACHII_VK_DEVICE", "llvmpipe", 1);

    gpu::VkContext vk;
    if (!vk.Init(false)) {
        std::fprintf(stderr, "framegen-vk-self-test FAIL: VkContext::Init failed\n");
        return 1;
    }

    constexpr uint32_t kW = 384u;
    constexpr uint32_t kH = 216u;
    constexpr uint32_t kBoxSz = 48u;
    constexpr uint32_t kPrevX = 96u;
    constexpr uint32_t kCurrX = 128u; // +32 px motion to the right
    constexpr uint32_t kBoxY = 84u;

    std::vector<uint8_t> prev_rgba, curr_rgba;
    detail::FillMovingSquareFrame(prev_rgba, kW, kH, kPrevX, kBoxY, kBoxSz);
    detail::FillMovingSquareFrame(curr_rgba, kW, kH, kCurrX, kBoxY, kBoxSz);
    const auto prev_m = detail::AnalyzeRgba(prev_rgba.data(), kW, kH);
    const auto curr_m = detail::AnalyzeRgba(curr_rgba.data(), kW, kH);

    detail::TestImage2D prev_img{}, curr_img{}, out_img{};
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    gpu::DeviceBumpBuffer staging;

    int errs = 0;
    const bool setup_ok =
        detail::CreateTestImage2D(vk, kW, kH,
                                  VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, prev_img) &&
        detail::CreateTestImage2D(vk, kW, kH,
                                  VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, curr_img) &&
        detail::CreateTestImage2D(vk, kW, kH,
                                  VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, out_img) &&
        staging.Init(&vk, static_cast<size_t>(kW) * kH * 4u,
                     VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    if (!setup_ok) {
        std::fprintf(stderr, "framegen-vk-self-test FAIL: failed to allocate test images/staging\n");
        ++errs;
    } else {
        VkCommandPoolCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        cpci.queueFamilyIndex = vk.graphics_queue_family;
        cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        VkCommandBufferAllocateInfo cbai{};
        cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 1u;
        if (vk.CreateCommandPool(vk.device, &cpci, nullptr, &pool) != VK_SUCCESS ||
            (cbai.commandPool = pool, vk.AllocateCommandBuffers(vk.device, &cbai, &cmd) != VK_SUCCESS)) {
            std::fprintf(stderr, "framegen-vk-self-test FAIL: failed to create command pool/buffer\n");
            ++errs;
        } else {
            if (!detail::UploadAndTransition(vk, pool, cmd, staging, prev_rgba, prev_img.image, kW, kH) ||
                !detail::UploadAndTransition(vk, pool, cmd, staging, curr_rgba, curr_img.image, kW, kH)) {
                std::fprintf(stderr, "framegen-vk-self-test FAIL: failed to upload test frames\n");
                ++errs;
            }
        }
    }

    // 1. FrameGenMode::Off must stay zero-overhead passthrough (IsEnabled() == false).
    if (errs == 0) {
        gpu::FrameGenManager off_mgr;
        gpu::FrameGenManager::InitParams p{};
        p.ctx = &vk;
        p.mode = ui::FrameGenMode::Off;
        p.target_fps = 120u;
        p.width = kW;
        p.height = kH;
        std::string err;
        if (!off_mgr.Init(p, &err) || off_mgr.IsEnabled()) {
            std::fprintf(stderr, "framegen-vk-self-test FAIL: Off mode should initialize disabled (%s)\n",
                         err.c_str());
            ++errs;
        }
        off_mgr.Shutdown();
    }

    // 2. FrameGenMode::Lsfg4 with a missing user DLL must fail cleanly without leaking Vulkan state.
    if (errs == 0) {
        gpu::FrameGenManager missing_mgr;
        gpu::FrameGenManager::InitParams p{};
        p.ctx = &vk;
        p.mode = ui::FrameGenMode::Lsfg4;
        p.target_fps = 120u;
        p.width = kW;
        p.height = kH;
        p.lsfg4_dll_override = "/tmp/nonexistent_mariachii_lsfg4_test.dll";
        std::string err;
        const bool ok = missing_mgr.Init(p, &err);
        if (ok || missing_mgr.IsEnabled() || err.empty()) {
            std::fprintf(stderr, "framegen-vk-self-test FAIL: missing LSFG 4 DLL should return clean error\n");
            ++errs;
        } else {
            std::printf("framegen-vk-self-test: missing LSFG 4 DLL clean fallback PASS (%s)\n", err.c_str());
        }
        missing_mgr.Shutdown();
    }

    // 3. Built-in MihawkGen neural compute pipeline across fractional adaptive t = {0.25, 0.50, 0.75}.
    if (errs == 0) {
        gpu::FrameGenManager mg;
        gpu::FrameGenManager::InitParams p{};
        p.ctx = &vk;
        p.mode = ui::FrameGenMode::MihawkGen;
        p.target_fps = 120u;
        p.width = kW;
        p.height = kH;
        std::string err;
        if (!mg.Init(p, &err) || !mg.IsEnabled() || mg.ActiveMode() != ui::FrameGenMode::MihawkGen) {
            std::fprintf(stderr, "framegen-vk-self-test FAIL: MihawkGen Init failed: %s\n", err.c_str());
            ++errs;
        } else {
            const float ts[3] = {0.25f, 0.50f, 0.75f};
            detail::ImageMetrics ms[3]{};
            VkImageLayout out_layout = VK_IMAGE_LAYOUT_UNDEFINED;
            for (int i = 0; i < 3; ++i) {
                if (!detail::RunSingleSynthesisReadback(vk, pool, cmd, mg, static_cast<uint32_t>(i & 1),
                                                        prev_img.view, curr_img.view, out_img, out_layout,
                                                        staging, kW, kH, ts[i], false, ms[i])) {
                    std::fprintf(stderr, "framegen-vk-self-test FAIL: MihawkGen synthesis failed at t=%.2f\n",
                                 ts[i]);
                    ++errs;
                    break;
                }
                std::printf("framegen-vk-self-test: MihawkGen t=%.2f nonblack=%llu bright=%llu cx=%.2f mean_luma=%.1f\n",
                            ts[i], static_cast<unsigned long long>(ms[i].nonblack_pixels),
                            static_cast<unsigned long long>(ms[i].bright_pixels),
                            ms[i].bright_cx, ms[i].mean_luma);
                if (ms[i].nonblack_pixels < (static_cast<uint64_t>(kW) * kH) / 2u ||
                    ms[i].bright_pixels < 400u || !std::isfinite(ms[i].bright_cx)) {
                    std::fprintf(stderr, "framegen-vk-self-test FAIL: MihawkGen invalid output at t=%.2f\n", ts[i]);
                    ++errs;
                }
            }
            // Verify temporal progression across fractional t values between prev and curr.
            if (errs == 0) {
                if (!(ms[0].bright_cx >= prev_m.bright_cx - 2.0 &&
                      ms[2].bright_cx <= curr_m.bright_cx + 2.0 &&
                      ms[0].bright_cx < ms[1].bright_cx &&
                      ms[1].bright_cx < ms[2].bright_cx)) {
                    std::fprintf(stderr,
                                 "framegen-vk-self-test FAIL: MihawkGen centroid progression non-monotonic "
                                 "(prev=%.2f t25=%.2f t50=%.2f t75=%.2f curr=%.2f)\n",
                                 prev_m.bright_cx, ms[0].bright_cx, ms[1].bright_cx, ms[2].bright_cx,
                                 curr_m.bright_cx);
                    ++errs;
                } else {
                    std::printf("framegen-vk-self-test: MihawkGen neural compute pipeline PASS "
                                "(prev=%.1f -> t25=%.1f -> t50=%.1f -> t75=%.1f -> curr=%.1f)\n",
                                prev_m.bright_cx, ms[0].bright_cx, ms[1].bright_cx, ms[2].bright_cx,
                                curr_m.bright_cx);
                }
            }
        }
        mg.Shutdown();
    }

    // 4. Optional local LSFG 4 runtime Vulkan execution test when user supplies MARIACHII_TEST_LSFG4_DLL.
    if (errs == 0) {
        if (const char* dll = std::getenv("MARIACHII_TEST_LSFG4_DLL"); dll && dll[0]) {
            gpu::FrameGenManager lg;
            gpu::FrameGenManager::InitParams p{};
            p.ctx = &vk;
            p.mode = ui::FrameGenMode::Lsfg4;
            p.target_fps = 120u;
            p.width = kW;
            p.height = kH;
            p.lsfg4_dll_override = dll;
            std::string err;
            if (!lg.Init(p, &err) || !lg.IsEnabled() || lg.ActiveMode() != ui::FrameGenMode::Lsfg4) {
                std::fprintf(stderr, "framegen-vk-self-test FAIL: LSFG 4 Init failed: %s\n", err.c_str());
                ++errs;
            } else {
                VkImageLayout out_layout = VK_IMAGE_LAYOUT_UNDEFINED;
                detail::ImageMetrics m_warm{}, m25{}, m50{}, m75{};
                // Warm first real frame analysis on prev_img, then analyze curr_img and synthesize t=0.25/0.50/0.75.
                const bool ok =
                    detail::RunSingleSynthesisReadback(vk, pool, cmd, lg, 0u, prev_img.view, prev_img.view,
                                                       out_img, out_layout, staging, kW, kH, 0.50f, true, m_warm) &&
                    detail::RunSingleSynthesisReadback(vk, pool, cmd, lg, 1u, prev_img.view, curr_img.view,
                                                       out_img, out_layout, staging, kW, kH, 0.25f, true, m25) &&
                    detail::RunSingleSynthesisReadback(vk, pool, cmd, lg, 1u, prev_img.view, curr_img.view,
                                                       out_img, out_layout, staging, kW, kH, 0.50f, false, m50) &&
                    detail::RunSingleSynthesisReadback(vk, pool, cmd, lg, 1u, prev_img.view, curr_img.view,
                                                       out_img, out_layout, staging, kW, kH, 0.75f, false, m75);
                if (!ok || m25.nonblack_pixels < (static_cast<uint64_t>(kW) * kH) / 2u ||
                    m50.nonblack_pixels < (static_cast<uint64_t>(kW) * kH) / 2u ||
                    m75.nonblack_pixels < (static_cast<uint64_t>(kW) * kH) / 2u ||
                    m50.bright_pixels < 400u) {
                    std::fprintf(stderr, "framegen-vk-self-test FAIL: LSFG 4 runtime synthesis invalid\n");
                    ++errs;
                } else {
                    std::printf("framegen-vk-self-test: LSFG 4 runtime Vulkan pipeline PASS "
                                "(t25=%.1f t50=%.1f t75=%.1f bright=%llu/%llu/%llu)\n",
                                m25.bright_cx, m50.bright_cx, m75.bright_cx,
                                static_cast<unsigned long long>(m25.bright_pixels),
                                static_cast<unsigned long long>(m50.bright_pixels),
                                static_cast<unsigned long long>(m75.bright_pixels));
                }
            }
            lg.Shutdown();
        }
    }

    if (pool) vk.DestroyCommandPool(vk.device, pool, nullptr);
    staging.Shutdown();
    detail::DestroyTestImage2D(vk, prev_img);
    detail::DestroyTestImage2D(vk, curr_img);
    detail::DestroyTestImage2D(vk, out_img);
    vk.Shutdown();

    if (errs == 0) std::printf("framegen-vk-self-test: ALL PASSED\n");
    return errs == 0 ? 0 : 1;
}

} // namespace mariachii::replay
