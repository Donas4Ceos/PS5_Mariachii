// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "gpu/vk_context.h"

namespace mariachii::gpu {

// A single frame-local loan for the largest new dedicated depth attachment.
// Never publishes a guest slot, layout or view before the full depth plan.
class DepthReservation {
public:
    explicit DepthReservation(VkContext& ctx) : ctx_(ctx) {}
    ~DepthReservation() { Reset(); }
    DepthReservation(const DepthReservation&) = delete;
    DepthReservation& operator=(const DepthReservation&) = delete;

    static VkImageCreateInfo Describe(uint32_t w, uint32_t h, uint32_t layers, VkFormat format) {
        VkImageCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        info.imageType = VK_IMAGE_TYPE_2D;
        info.format = format;
        info.extent = {w, h, 1};
        info.mipLevels = 1;
        info.arrayLayers = layers;
        info.samples = VK_SAMPLE_COUNT_1_BIT;
        info.tiling = VK_IMAGE_TILING_OPTIMAL;
        info.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                     VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        return info;
    }

    bool Prepare(uint64_t va, uint32_t w, uint32_t h, uint32_t layers, VkFormat format,
                 uint64_t arena_limit) {
        if (image_ || !va || !w || !h || !layers) return false;
        const auto info = Describe(w, h, layers, format);
        VkImage image = VK_NULL_HANDLE;
        if (ctx_.CreateImage(ctx_.device, &info, nullptr, &image) != VK_SUCCESS) return false;
        VkMemoryRequirements req{};
        ctx_.GetImageMemoryRequirements(ctx_.device, image, &req);
        const uint32_t type = ctx_.FindMemoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        VkMemoryAllocateInfo alloc{};
        alloc.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        alloc.allocationSize = req.size;
        alloc.memoryTypeIndex = type;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        if (type == UINT32_MAX || req.size <= arena_limit ||
            ctx_.AllocateMemory(ctx_.device, &alloc, nullptr, &mem) != VK_SUCCESS || !mem) {
            ctx_.DestroyImage(ctx_.device, image, nullptr);
            return false;
        }
        va_ = va;
        shape_ = info;
        image_ = image;
        memory_ = mem;
        return true;
    }

    bool Pending() const { return image_ != VK_NULL_HANDLE; }
    bool Matches(uint64_t va, uint32_t w, uint32_t h, uint32_t layers, VkFormat format) const {
        return image_ && va == va_ && shape_.extent.width == w && shape_.extent.height == h &&
               shape_.arrayLayers == layers && shape_.format == format;
    }
    bool Take(uint64_t va, uint32_t w, uint32_t h, uint32_t layers, VkFormat format,
              VkImage& image, VkDeviceMemory& mem) {
        if (!Matches(va, w, h, layers, format)) return false;
        image = image_;
        mem = memory_;
        image_ = VK_NULL_HANDLE;
        memory_ = VK_NULL_HANDLE;
        return true;
    }

    void Reset() {
        if (image_) ctx_.DestroyImage(ctx_.device, image_, nullptr);
        if (memory_) ctx_.FreeMemory(ctx_.device, memory_, nullptr);
        image_ = VK_NULL_HANDLE;
        memory_ = VK_NULL_HANDLE;
    }

private:
    VkContext& ctx_;
    uint64_t va_ = 0;
    VkImageCreateInfo shape_{};
    VkImage image_ = VK_NULL_HANDLE;
    VkDeviceMemory memory_ = VK_NULL_HANDLE;
};

} // namespace mariachii::gpu
