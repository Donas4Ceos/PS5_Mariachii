// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "gpu/vk_context.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace mariachii::gpu {

// One slot per possible pass (4096), GPU image copy destination (2048),
// persistent depth arrays and the final scratch image. Pixels allocate on use.
inline constexpr uint32_t kDepthPoolSlots = 8192;

// One tightly packed stripe of a single Vulkan aspect. The guest VA can alias
// several images. Preserve the original pool and slot as well as the view geometry.
struct ImageHistory {
    enum : uint32_t { Color = 1, Depth = 2, Volume = 3, Texture = 4 };
    enum : uint32_t { Rendered = 1, LayoutInit = 2, CopiedBaseDepth = 4 };
    uint64_t gpu_va = 0, frame = 0, last_used_frame = 0, last_render_frame = 0;
    uint64_t layer_stride = 0, z_slab_stride = 0, face_bytes = 0;
    uint32_t kind = 0, slot = 0, format = 0, layout = 0;
    uint32_t width = 0, height = 0, depth = 1, layers = 1, mips = 1, tex_type = 0;
    uint32_t z_block_depth = 0, layer_used_mask = 0, mip_written_mask = 0, flags = 0;
    uint32_t mip_offsets[8]{};
    uint32_t aspect = 0, mip = 0, layer = 0, z = 0, row = 0, rows = 0;
};
static_assert(sizeof(ImageHistory) == 168);
constexpr size_t kImageHistoryChunkBytes = 8u << 20;

using ImageHistorySink = bool (*)(void*, const ImageHistory&, const uint8_t*, size_t);
using TextureHistoryTransfer = bool (*)(void*, const ImageHistory&, uint8_t*, size_t);
struct ImageHistoryRecord {
    ImageHistory header{};
    std::vector<uint8_t> data;
};

// VkBufferImageCopy uses the element size of the selected plane, including
// separate 32-bit depth and 8-bit stencil copies for D32_SFLOAT_S8_UINT.
inline uint32_t ImageHistoryTexelBytes(const ImageHistory& h) {
    const uint32_t f = h.format;
    if (h.kind == ImageHistory::Texture) {
        if (f == VK_FORMAT_D16_UNORM && h.aspect == VK_IMAGE_ASPECT_DEPTH_BIT) return 2;
        if (f == VK_FORMAT_D32_SFLOAT && h.aspect == VK_IMAGE_ASPECT_DEPTH_BIT) return 4;
        if (h.aspect != VK_IMAGE_ASPECT_COLOR_BIT) return 0;
        if (f >= VK_FORMAT_BC1_RGB_UNORM_BLOCK && f <= VK_FORMAT_BC7_SRGB_BLOCK) {
            return f <= VK_FORMAT_BC1_RGBA_SRGB_BLOCK ||
                   (f >= VK_FORMAT_BC4_UNORM_BLOCK && f <= VK_FORMAT_BC4_SNORM_BLOCK) ? 8 : 16;
        }
        if (f == VK_FORMAT_R4G4B4A4_UNORM_PACK16) return 2;
        if (f == VK_FORMAT_E5B9G9R9_UFLOAT_PACK32) return 4;
    }
    if (h.kind == ImageHistory::Depth) {
        if (f == VK_FORMAT_D16_UNORM && h.aspect == VK_IMAGE_ASPECT_DEPTH_BIT) return 2;
        if (f == VK_FORMAT_D32_SFLOAT_S8_UINT) {
            if (h.aspect == VK_IMAGE_ASPECT_DEPTH_BIT) return 4;
            if (h.aspect == VK_IMAGE_ASPECT_STENCIL_BIT) return 1;
        }
        return 0;
    }
    if (h.aspect != VK_IMAGE_ASPECT_COLOR_BIT) return 0;
    if (f >= VK_FORMAT_R8_UNORM && f <= VK_FORMAT_R8_SRGB) return 1;
    if ((f >= VK_FORMAT_R8G8_UNORM && f <= VK_FORMAT_R8G8_SRGB) ||
        (f >= VK_FORMAT_R16_UNORM && f <= VK_FORMAT_R16_SFLOAT) ||
        f == VK_FORMAT_R5G6B5_UNORM_PACK16 || f == VK_FORMAT_A1R5G5B5_UNORM_PACK16) return 2;
    if ((f >= VK_FORMAT_R8G8B8A8_UNORM && f <= VK_FORMAT_A2B10G10R10_SINT_PACK32) ||
        (f >= VK_FORMAT_R16G16_UNORM && f <= VK_FORMAT_R16G16_SFLOAT) ||
        (f >= VK_FORMAT_R32_UINT && f <= VK_FORMAT_R32_SFLOAT) ||
        f == VK_FORMAT_B10G11R11_UFLOAT_PACK32) return 4;
    if (f >= VK_FORMAT_R16G16B16A16_UNORM && f <= VK_FORMAT_R16G16B16A16_SFLOAT) return 8;
    if (f >= VK_FORMAT_R32G32_UINT && f <= VK_FORMAT_R32G32_SFLOAT) return 8;
    if (f >= VK_FORMAT_R32G32B32A32_UINT && f <= VK_FORMAT_R32G32B32A32_SFLOAT) return 16;
    return 0;
}

// A shared opaque mip tail remains backed even after its layer is unbound.
// Also preserve holes whose backing was never proven to contain a known fill.
// Bits 8..11 of `flags` store `min_res_mip` (first physically backed mip on true-extent sparse arrays).
inline uint32_t TextureHistoryMinMip(const ImageHistory& h) {
    return (h.kind == ImageHistory::Texture) ? ((h.flags >> 8) & 0xFu) : 0u;
}
inline bool HasTextureHistoryChunk(const ImageHistory& h, const uint8_t* resident) {
    if (h.mip < TextureHistoryMinMip(h)) return false;
    return !resident || resident[h.layer] || (h.mip_written_mask & (1u << h.mip));
}

inline bool ValidateTextureHistoryShape(const ImageHistory& h) {
    if (h.kind != ImageHistory::Texture || h.layout != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL ||
        !h.width || h.width > 16384 || !h.height || h.height > 16384 ||
        !h.mips || h.mips > 16 || (h.mip_written_mask >> h.mips) ||
        TextureHistoryMinMip(h) >= h.mips ||
        !h.layers || h.layers > 2048 || !h.depth || h.depth > 2048 ||
        (h.tex_type != 0 && h.tex_type != 2) ||
        (h.tex_type == 2 ? h.layers != 1 : h.depth != 1) ||
        (std::max({h.width, h.height, h.depth}) >> (h.mips - 1)) == 0) return false;
    return ImageHistoryTexelBytes(h) != 0;
}

// BC offsets and extents are expressed in texels, while the payload is an
// integral number of blocks. Only the last row may be a partial block.
template<class Emit>
bool ForEachTextureHistoryChunk(ImageHistory h, const uint8_t* resident, Emit emit) {
    if (!ValidateTextureHistoryShape(h)) return false;
    const uint32_t bpb = ImageHistoryTexelBytes(h);
    const uint32_t block = h.format >= VK_FORMAT_BC1_RGB_UNORM_BLOCK && h.format <= VK_FORMAT_BC7_SRGB_BLOCK ? 4 : 1;
    const uint32_t min_mip = TextureHistoryMinMip(h);
    for (h.layer = 0; h.layer < h.layers; ++h.layer) {
        for (h.mip = min_mip; h.mip < h.mips; ++h.mip) {
            if (!HasTextureHistoryChunk(h, resident)) continue;
            const uint32_t width = std::max(1u, h.width >> h.mip);
            const uint32_t height = std::max(1u, h.height >> h.mip);
            const uint32_t pitch = ((width + block - 1) / block) * bpb;
            const uint32_t max_rows = static_cast<uint32_t>(kImageHistoryChunkBytes / pitch) * block;
            for (h.z = 0; h.z < std::max(1u, h.depth >> h.mip); ++h.z) {
                for (h.row = 0; h.row < height; h.row += h.rows) {
                    h.rows = std::min(height - h.row, max_rows);
                    if (!emit(h, size_t(pitch) * ((h.rows + block - 1) / block))) return false;
                }
            }
        }
    }
    return true;
}

inline bool ValidateImageHistory(const ImageHistory& h, size_t bytes) {
    const uint32_t max_dim = (h.kind == ImageHistory::Color || h.kind == ImageHistory::Depth) ? 16384u : 4096u;
    if (!h.gpu_va || h.gpu_va >= (1ull << 48) || h.frame > UINT32_MAX ||
        h.last_used_frame > h.frame + 1 || h.last_render_frame > h.frame + 1 ||
        !h.width || h.width > max_dim || !h.height || h.height > max_dim ||
        !h.depth || h.depth > 512 || !h.mips || h.mips > 8 ||
        h.mip >= h.mips || h.layer >= h.layers ||
        (std::max(h.width, h.height) >> (h.mips - 1)) == 0) return false;
    switch (h.kind) {
    case ImageHistory::Color:
        if (!h.slot || h.slot >= 4096 - 11 || h.depth != 1 || h.layers != 1 ||
            h.mips != 1 || h.tex_type || h.flags > ImageHistory::Rendered) return false;
        break;
    case ImageHistory::Depth:
        if (h.slot >= kDepthPoolSlots - 1u || h.depth != 1 || h.tex_type || h.width < 16 || h.height < 16 ||
            h.layer_used_mask > UINT8_MAX || (h.flags & ~(ImageHistory::LayoutInit | ImageHistory::CopiedBaseDepth))) return false;
        if (h.format == VK_FORMAT_D16_UNORM) {
            if (h.layers < 1 || h.layers > 256) return false;
        } else if (h.layers > 8 || h.mips != 1) return false;
        break;
    case ImageHistory::Volume: {
        if (h.slot >= 384 || h.flags || h.layer_used_mask > UINT16_MAX ||
            (h.z_slab_stride && !h.z_block_depth) ||
            h.mip_written_mask > UINT8_MAX || h.gpu_va < 0x100000u ||
            (h.tex_type != 1 && h.tex_type != 2 && h.tex_type != 3 && h.tex_type != 5 &&
             h.tex_type != 7 && h.tex_type != 8)) return false;
        if ((h.tex_type == 1 || h.tex_type == 7) && h.depth != 1) return false;
        const bool cube = (h.tex_type == 3 || h.tex_type == 8) && h.width == h.height;
        const uint32_t layers = cube ? (h.tex_type == 8 ? h.depth * 6 : 6) : (h.tex_type == 5 ? h.depth : 1);
        if (h.layers != layers) return false;
        break;
    }
    default: return false;
    }
    switch (h.layout) {
    case VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL:
    case VK_IMAGE_LAYOUT_GENERAL:
    case VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL:
    case VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL: break;
    case VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL:
        if (h.kind == ImageHistory::Depth) return false;
        break;
    case VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL:
    case VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL:
        if (h.kind != ImageHistory::Depth) return false;
        break;
    default: return false;
    }
    const uint32_t height = std::max(1u, h.height >> h.mip);
    const uint32_t slices = h.tex_type == 2 ? std::max(1u, h.depth >> h.mip) : 1u;
    if (h.z >= slices || h.row >= height || !h.rows || h.rows > height - h.row) return false;
    return bytes && bytes <= kImageHistoryChunkBytes &&
           bytes == size_t(std::max(1u, h.width >> h.mip)) * h.rows * ImageHistoryTexelBytes(h);
}

// Capture and load share a canonical traversal so a duplicated layer, missing
// plane or truncated tail cannot be accepted as a complete restored image.
template<class Emit>
bool ForEachImageHistoryChunk(ImageHistory h, Emit emit) {
    h.aspect = h.kind == ImageHistory::Depth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
    const uint32_t max_dim = (h.kind == ImageHistory::Color || h.kind == ImageHistory::Depth) ? 16384u : 4096u;
    for (;;) {
        const uint32_t texel = ImageHistoryTexelBytes(h);
        if (!texel || !h.width || h.width > max_dim || !h.height || h.height > max_dim || !h.mips || h.mips > 8) return false;
        for (h.mip = 0; h.mip < h.mips; ++h.mip) {
            const uint32_t pitch = std::max(1u, h.width >> h.mip) * texel;
            const uint32_t height = std::max(1u, h.height >> h.mip);
            const uint32_t slices = h.tex_type == 2 ? std::max(1u, h.depth >> h.mip) : 1u;
            for (h.layer = 0; h.layer < h.layers; ++h.layer) {
                for (h.z = 0; h.z < slices; ++h.z) {
                    for (h.row = 0; h.row < height; h.row += h.rows) {
                        h.rows = std::min<uint32_t>(height - h.row, kImageHistoryChunkBytes / pitch);
                        if (!emit(h, size_t(pitch) * h.rows)) return false;
                    }
                }
            }
        }
        if (h.format != VK_FORMAT_D32_SFLOAT_S8_UINT || h.aspect == VK_IMAGE_ASPECT_STENCIL_BIT) return true;
        h.aspect = VK_IMAGE_ASPECT_STENCIL_BIT;
    }
}

inline bool ValidateImageHistorySequence(const std::vector<ImageHistoryRecord>& records) {
    uint32_t kind = 0, slot = 0;
    size_t i = 0;
    while (i < records.size()) {
        const auto& h = records[i].header;
        if (!ValidateImageHistory(h, records[i].data.size()) || h.frame != records.front().header.frame ||
            h.kind < kind || (h.kind == kind && h.slot <= slot)) return false;
        kind = h.kind;
        slot = h.slot;
        if (!ForEachImageHistoryChunk(h, [&](const ImageHistory& expected, size_t bytes) {
            if (i == records.size()) return false;
            const auto& r = records[i++];
            return std::memcmp(&expected, &r.header, sizeof(expected)) == 0 && r.data.size() == bytes;
        })) return false;
    }
    return true;
}

} // namespace mariachii::gpu
