// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once
#include <cstdint>
#include <vulkan/vulkan.h>

namespace mariachii::gpu {

// Resolve plans the producer before workers visit samples in arbitrary order.
// Only a new dependency on unwritten contents needs an explicit initial load.
struct ColorFirstUse {
    uint32_t first_write = UINT32_MAX;
    uint8_t read_first = 0;

    void Sample(uint32_t pass, VkImageLayout layout) {
        if (layout == VK_IMAGE_LAYOUT_UNDEFINED && pass < first_write) {
            __atomic_store_n(&read_first, 1u, __ATOMIC_RELAXED);
        }
    }
    bool NeedsInitialLoad(VkImageLayout layout) const {
        return layout == VK_IMAGE_LAYOUT_UNDEFINED && __atomic_load_n(&read_first, __ATOMIC_RELAXED);
    }
};

// A load or blend consumes the previous color. Depth and stencil tests may
// read even when the shader does not write the corresponding attachment.
constexpr VkAccessFlags attachment_access(bool depth, bool read, bool write) {
    VkAccessFlags access = 0;
    if (read) access |= depth ? VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT : VK_ACCESS_COLOR_ATTACHMENT_READ_BIT;
    if (write) access |= depth ? VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT : VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    return access;
}

// For imported barriers lacking a load declaration, conservatively include
// the matching read in the same dependency. Preserve unrelated access bits.
constexpr VkAccessFlags preserve_attachment(VkAccessFlags dst) {
    if (dst & VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT) dst |= VK_ACCESS_COLOR_ATTACHMENT_READ_BIT;
    if (dst & VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT) dst |= VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT;
    return dst;
}

// A 3D slice uses a Z offset, whereas an array or cube face is an array
// layer. Dimensions describe the base image, not the attached mip.
constexpr VkImageCopy feedback_slice(uint32_t width, uint32_t height, uint32_t mip,
                                     uint32_t layer, bool is_3d,
                                     uint32_t dst_width, uint32_t dst_height) {
    const uint32_t w = mip < 32 && (width >> mip) ? width >> mip : 1u;
    const uint32_t h = mip < 32 && (height >> mip) ? height >> mip : 1u;
    VkImageCopy copy{};
    copy.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, mip, is_3d ? 0u : layer, 1};
    copy.srcOffset.z = is_3d ? static_cast<int32_t>(layer) : 0;
    copy.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    copy.extent = {w < dst_width ? w : dst_width, h < dst_height ? h : dst_height, 1};
    return copy;
}
} // namespace mariachii::gpu
