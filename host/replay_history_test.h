// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "gpu/mframe.h"
#include "gpu/parallel_recorder.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>

namespace mariachii::gpu {

struct MipFeedbackTest {
    static bool Run(ParallelRecorder& r) {
        using H = ImageHistory;
        uint8_t guest = 0;
        r.ResetReplayState(&guest, [](uint64_t, void*) -> uint64_t { return 0; }, nullptr);
        r.BeginFrameSlot(0);
        H h{};
        h.kind = H::Volume;
        h.slot = 1;
        h.frame = h.last_used_frame = 23;
        h.gpu_va = 0x8900000;
        h.format = VK_FORMAT_R8G8B8A8_UNORM;
        h.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        h.aspect = VK_IMAGE_ASPECT_COLOR_BIT;
        h.tex_type = 1;
        h.width = 65;
        h.height = 33;
        h.mips = 4;
        h.mip_offsets[1] = 16384;
        h.mip_offsets[2] = 20480;
        h.mip_offsets[3] = 21504;
        std::vector<ImageHistoryRecord> source;
        if (!ForEachImageHistoryChunk(h, [&](const H& part, size_t bytes) {
            source.push_back({part, std::vector<uint8_t>(bytes, uint8_t(17 + part.mip))});
            return true;
        }) || !r.RestoreImageHistory(source) ||
            !r.EnsureRtSlotSize(r.kMaxRtSlots, 32, 16, static_cast<VkFormat>(h.format), false)) return false;
        auto& chain = r.vol_pool_[h.slot];
        auto& temp = r.rt_pool_[r.kMaxRtSlots];
        auto& vk = *r.ctx_;
        const auto cb = r.primary_cb_;
        VkCommandBufferBeginInfo begin{};
        begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        if (vk.ResetCommandPool(vk.device, r.primary_pool_, 0) != VK_SUCCESS ||
            vk.BeginCommandBuffer(cb, &begin) != VK_SUCCESS) return false;
        // Reuse the larger temporary image. Alter a small region of two levels,
        // preserving the rest of both and the two untouched levels byte for byte.
        for (uint32_t mip : {1u, 2u}) {
            r.CopyFeedbackMip(chain, mip, temp, false);
            VkRenderingAttachmentInfo color{};
            color.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
            color.imageView = temp.view;
            color.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            color.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            VkRenderingInfo ri{};
            ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
            ri.layerCount = 1;
            ri.renderArea = {{3, 1}, {4, 3}};
            ri.colorAttachmentCount = 1;
            ri.pColorAttachments = &color;
            vk.CmdBeginRendering(cb, &ri);
            vk.CmdEndRendering(cb);
            r.CopyFeedbackMip(chain, mip, temp, true);
        }
        VkSubmitInfo submit{};
        submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &cb;
        if (vk.EndCommandBuffer(cb) != VK_SUCCESS || vk.ResetFences(vk.device, 1, &r.fence_) != VK_SUCCESS ||
            vk.QueueSubmit(vk.graphics_queue, 1, &submit, r.fence_) != VK_SUCCESS) return false;
        vk.WaitFence(r.fence_);
        unsigned mask = 0;
        return r.CaptureImageHistory([](void* cookie, const H& part, const uint8_t* data, size_t bytes) {
            if (part.kind != H::Volume || part.mip >= 4) return false;
            const size_t w = part.width >> part.mip;
            if (bytes != w * (part.height >> part.mip) * 4) return false;
            for (size_t i = 0; i < bytes; ++i) {
                const size_t x = i / 4 % w, y = i / 4 / w;
                const bool clear = (part.mip == 1 || part.mip == 2) && x >= 3 && x < 7 && y >= 1 && y < 4;
                if (data[i] != (clear ? 0 : 17 + part.mip)) return false;
            }
            *static_cast<unsigned*>(cookie) |= 1u << part.mip;
            return true;
        }, &mask) && mask == 15;
    }
};

} // namespace mariachii::gpu

namespace mariachii::replay {

// Exercise the actual image allocations, submissions and v4 stream without
// relying on a guest application to generate every supported view type.
inline bool CheckImageHistory(gpu::ParallelRecorder& recorder) {
    using H = gpu::ImageHistory;
    gpu::MframeData source{};
    gpu::MframeCaptureInput input{};
    uint8_t guest = 0;
    input.fastmem_base = &guest;
    input.frame_num = 18;
    input.passes = &source.passes;
    input.draws = &source.draws;
    input.draw_res = &source.draw_res;
    input.translate_span = [](uint64_t, uint64_t*, void*) -> uint64_t { return 0; };

    auto image = [](uint32_t kind, uint32_t slot, VkFormat fmt, uint32_t width, uint32_t height,
                    uint32_t layers, uint32_t mips) {
        H h{};
        h.kind = kind;
        h.slot = slot;
        h.frame = 17;
        h.last_used_frame = 13;
        h.gpu_va = 0x8000000ull + slot * 0x100000ull;
        h.width = width;
        h.height = height;
        h.layers = layers;
        h.mips = mips;
        h.format = fmt;
        h.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        h.aspect = (fmt == VK_FORMAT_D16_UNORM || fmt == VK_FORMAT_D32_SFLOAT ||
                    fmt == VK_FORMAT_D32_SFLOAT_S8_UINT) ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
        return h;
    };
    auto history = [&](H h) {
        if (h.kind == H::Volume) h.z_block_depth = 16;
        return ForEachImageHistoryChunk(h, [&](const H& part, size_t bytes) {
            const uint8_t fill = static_cast<uint8_t>(part.slot + part.aspect + part.layer + part.mip +
                                                      part.z + part.row / 128u);
            source.history.push_back({part, std::vector<uint8_t>(bytes, fill)});
            return true;
        });
    };
    // Cross the 32 MiB batch boundary inside a single mip.
    auto color = image(H::Color, 4, VK_FORMAT_R8G8B8A8_UNORM, 4096, 2128, 1, 1);
    color.flags = H::Rendered;
    color.last_render_frame = 11;
    color.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    auto depth = image(H::Depth, 1, VK_FORMAT_D32_SFLOAT_S8_UINT, 1024, 1024, 2, 1);
    depth.flags = H::LayoutInit;
    depth.layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    auto array = image(H::Depth, 300, VK_FORMAT_D16_UNORM, 128, 128, 8, 4);
    array.layer_stride = 65536;
    array.mip_offsets[1] = 32768;
    auto cube = image(H::Volume, 2, VK_FORMAT_R8G8B8A8_UNORM, 16, 16, 6, 5);
    cube.tex_type = 3;
    auto volume = image(H::Volume, 5, VK_FORMAT_R16G16B16A16_SFLOAT, 32, 32, 1, 1);
    volume.tex_type = 2;
    volume.depth = 8;
    if (!history(color) || !history(depth) || !history(array) || !history(cube) || !history(volume)) return false;
    // The first image is larger than the stripe cap. A duplicated first
    // stripe must be rejected even if its byte count is valid in isolation.
    const H second = source.history[1].header;
    source.history[1].header.row = 0;
    if (ValidateImageHistorySequence(source.history)) return false;
    source.history[1].header = second;

    auto texture = [&](VkFormat fmt, VkImageViewType type, uint32_t w, uint32_t h,
                       uint32_t slices, uint32_t layers, bool sparse) {
        auto& t = source.textures.emplace_back();
        auto& d = t.descriptor;
        auto& im = d.image;
        im = image(H::Texture, static_cast<uint32_t>(source.textures.size()) + 2, fmt, w, h, layers, 4);
        im.depth = slices;
        im.tex_type = type == VK_IMAGE_VIEW_TYPE_3D ? 2u : 0u;
        d.view_key = 0x1234ull + im.slot;
        d.width = w;
        d.height = h;
        d.block_height = 1;
        d.view_type = type;
        d.base_mip = 1;
        d.view_mips = 3;
        if (fmt == VK_FORMAT_R8G8B8A8_UNORM) d.components.r = VK_COMPONENT_SWIZZLE_B;
        if (sparse) {
            t.resident.assign(layers, 1);
            t.resident[1] = 0;
            im.mip_written_mask = 12; // shared tail at mips 2 and 3
        }
        return ForEachTextureHistoryChunk(im, sparse ? t.resident.data() : nullptr, [&](const H& part, size_t bytes) {
            const uint8_t fill = static_cast<uint8_t>(15 + part.layer + part.mip + part.z);
            t.stripes.push_back({part, std::vector<uint8_t>(bytes, fill)});
            return true;
        });
    };
    if (!texture(VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_VIEW_TYPE_2D, 31, 15, 1, 1, false) ||
        !texture(VK_FORMAT_D16_UNORM, VK_IMAGE_VIEW_TYPE_2D_ARRAY, 64, 64, 1, 3, true) ||
        !texture(VK_FORMAT_D32_SFLOAT, VK_IMAGE_VIEW_TYPE_2D, 64, 64, 1, 1, false) ||
        !texture(VK_FORMAT_R16_SFLOAT, VK_IMAGE_VIEW_TYPE_3D, 32, 32, 7, 1, false) ||
        !texture(VK_FORMAT_BC1_RGBA_UNORM_BLOCK, VK_IMAGE_VIEW_TYPE_CUBE, 64, 64, 1, 6, false) ||
        !texture(VK_FORMAT_BC3_SRGB_BLOCK, VK_IMAGE_VIEW_TYPE_2D_ARRAY, 71, 66, 1, 4, true) ||
        !texture(VK_FORMAT_BC7_UNORM_BLOCK, VK_IMAGE_VIEW_TYPE_2D_ARRAY, 1025, 1037, 1, 6, true)) return false;

    for (int iteration = 0; iteration < 2; ++iteration) {
        if (iteration) {
            recorder.ResetReplayState(&guest, [](uint64_t, void*) -> uint64_t { return 0; }, nullptr);
        }
        recorder.BeginFrameSlot(0);
        auto* pixels = const_cast<uint32_t*>(recorder.ReadbackRgbaPtr());
        constexpr size_t count = gpu::ParallelRecorder::kRtWidth * gpu::ParallelRecorder::kRtHeight;
        if (!pixels) return false;
        std::fill_n(pixels, count, 0x12345678u);
        if (!recorder.RestoreImageHistory(source.history) || !recorder.RestoreTextures(source)) return false;
        if (!recorder.HasRenderedSurface(color.gpu_va) || recorder.HasRenderedSurface(0) ||
            recorder.HasRenderedSurface(color.gpu_va + 4096) || recorder.HasRenderedSurface(depth.gpu_va))
            return false;
        gpu::PassBatch probe{};
        probe.rt_va = 0x200000;
        probe.width = probe.height = 6144;
        if (recorder.ResolvePassDepthFormat(probe) != VK_FORMAT_UNDEFINED) return false;
        probe = {};
        probe.zeta_va = array.gpu_va + 4 * array.layer_stride + array.mip_offsets[1];
        if (recorder.ResolvePassDepthFormat(probe) != VK_FORMAT_D16_UNORM) return false;
        probe.zeta_va = depth.gpu_va;
        if (recorder.ResolvePassDepthFormat(probe) != VK_FORMAT_D32_SFLOAT_S8_UINT) return false;
        // Accept the first batch, cancel during the next, then retry immediately.
        unsigned copied = 0;
        auto cancel = [](void* state, const H&, const uint8_t*, size_t) {
            return ++*static_cast<unsigned*>(state) < 5;
        };
        if (!iteration && (recorder.CaptureImageHistory(cancel, &copied) || copied != 5)) return false;
        gpu::MframeStream stream;
        if (!stream.Begin(input) || !recorder.CaptureImageHistory(gpu::MframeStream::SaveHistory, &stream) ||
            !stream.SaveCore(input) || !stream.SaveOutput(pixels, VK_FORMAT_R8G8B8A8_UNORM, {}) ||
            !recorder.CaptureTextures(stream) || !stream.Finish() ||
            !std::all_of(pixels, pixels + count, [](uint32_t c) { return c == 0x12345678u; })) return false;
        std::vector<uint8_t> wire;
        for (const auto& chunk : stream.TakeChunks()) wire.insert(wire.end(), chunk.begin(), chunk.end());
        gpu::MframeData out;
        if (!LoadMframeFromBuffer(wire.data(), wire.size(), &out) ||
            out.history.size() != source.history.size() || out.textures.size() != source.textures.size()) return false;
        for (size_t i = 0; i < out.history.size(); ++i) {
            if (out.history[i].data != source.history[i].data ||
                std::memcmp(&out.history[i].header, &source.history[i].header, sizeof(H))) return false;
        }
        size_t stripes = 0;
        for (size_t i = 0; i < out.textures.size(); ++i) {
            const auto& src = source.textures[i];
            const auto& dst = out.textures[i];
            if (src.descriptor.view_key != dst.descriptor.view_key ||
                src.descriptor.base_mip != dst.descriptor.base_mip ||
                src.descriptor.view_mips != dst.descriptor.view_mips ||
                src.descriptor.components.r != dst.descriptor.components.r) return false;
            size_t j = 0;
            for (const auto& r : dst.stripes) {
                ++stripes;
                // Dense replay materializes nonresident layers. Compare their
                // fill as well as the captured tail that follows each hole.
                if (!src.resident.empty() && r.header.layer == 1 && r.header.mip < 2) {
                    const uint8_t fill = r.header.format == VK_FORMAT_D16_UNORM ? 255 : 0;
                    if (!std::all_of(r.data.begin(), r.data.end(), [fill](uint8_t b) { return b == fill; })) return false;
                } else if (j >= src.stripes.size() || r.data != src.stripes[j++].data) return false;
            }
            if (j != src.stripes.size()) return false;
        }
        std::printf("history: iteration %d matched %zu history and %zu texture stripes\n",
                    iteration + 1, out.history.size(), stripes);
    }
    return true;
}

inline bool ReadUploadedImage(gpu::VkContext& vk, VkCommandBuffer cb, VkImage image,
                              gpu::DeviceBumpBuffer& readback, size_t bytes, uint32_t count,
                              const VkBufferImageCopy* regions) {
    if (!readback.Init(&vk, bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT)) return false;
    VkImageMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    barrier.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    barrier.image = image;
    barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, count, 0, 1};
    vk.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                          0, nullptr, 0, nullptr, 1, &barrier);
    vk.CmdCopyImageToBuffer(cb, image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                            readback.Handle(), count, regions);
    VkMemoryBarrier visible{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                            VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT};
    vk.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0,
                          1, &visible, 0, nullptr, 0, nullptr);
    if (vk.EndCommandBuffer(cb) != VK_SUCCESS) return false;
    VkSubmitInfo submit{};
    submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &cb;
    if (vk.QueueSubmit(vk.graphics_queue, 1, &submit, VK_NULL_HANDLE) != VK_SUCCESS) return false;
    vk.WaitDevice();
    return true;
}

// Each ASTC block is one primary color. Check the BC3 endpoint of every
// block, including partial edges and the transition to the smaller mip.
inline bool CheckTiledAstc(gpu::VkContext& vk, gpu::TextureCache& cache, VkCommandBuffer cb,
                           uint32_t width, uint32_t height, uint64_t va) {
    constexpr uint32_t levels = 2;
    gpu::TegraMipLevelInfo mip[16]{};
    size_t stride = 0;
    gpu::ComputeTegraMipLayout(width, height, 1, 4, 4, 16, 16, 1, 0, levels, false, mip, &stride);
    std::vector<uint8_t> guest(stride);
    VkBufferImageCopy regions[levels]{};
    size_t bytes = 0;
    auto color = [](uint32_t x, uint32_t y, uint32_t m) { return (x + 2 * y + m) % 3; };
    for (uint32_t m = 0; m < levels; ++m) {
        const auto& l = mip[m];
        std::vector<uint16_t> data(size_t(l.blocks_w) * l.blocks_h * 8);
        for (uint32_t y = 0; y < l.blocks_h; ++y) {
            for (uint32_t x = 0; x < l.blocks_w; ++x) {
                auto* block = data.data() + (size_t(y) * l.blocks_w + x) * 8;
                block[0] = 0xfdfc;
                block[1] = block[2] = block[3] = block[7] = 0xffff;
                block[4 + color(x, y, m)] = 0xffff;
            }
        }
        gpu::SwizzleBlockLinear(guest.data() + l.src_offset, reinterpret_cast<uint8_t*>(data.data()),
                                l.blocks_w, l.blocks_h, 16, l.bh_gobs);
        regions[m].bufferOffset = bytes;
        regions[m].imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m, 0, 1};
        regions[m].imageExtent = {l.width, l.height, 1};
        bytes += data.size() * 2;
    }
    const auto* tex = cache.UploadFromTic(cb, va, guest.data(), width, height, 0x40, true,
                                          true, 16, 0, 0, nullptr, 1, 1, 1, 2, 1, 0, 0, 1, stride);
    if (!tex || !tex->view || tex->width != width || tex->height != height) return false;
    cache.FlushAstcBatch(cb);
    cache.FlushStaging();
    gpu::DeviceBumpBuffer readback;
    if (!ReadUploadedImage(vk, cb, tex->image, readback, bytes, levels, regions)) return false;
    for (uint32_t m = 0; m < levels; ++m) {
        const auto& l = mip[m];
        for (uint32_t y = 0; y < l.blocks_h; ++y) {
            for (uint32_t x = 0; x < l.blocks_w; ++x) {
                const auto off = regions[m].bufferOffset + (size_t(y) * l.blocks_w + x) * 16;
                const auto* block = readback.MappedBase() + off;
                const uint16_t endpoints[] = {0xf800, 0x07e0, 0x001f};
                const uint16_t expected = endpoints[color(x, y, m)];
                const uint16_t first = block[8] | (block[9] << 8);
                const uint16_t second = block[10] | (block[11] << 8);
                if (first != expected && second != expected) {
                    std::fprintf(stderr, "history: ASTC %ux%u mip %u block %u,%u expected %04x got %04x/%04x\n",
                                 width, height, m, x, y, expected, first, second);
                    return false;
                }
            }
        }
    }
    std::printf("history: full-resolution ASTC %ux%u and mip verified\n", width, height);
    return true;
}

// The upload crosses two CPU windows and a guest mapping split in the
// middle of a GOB. Compare every byte returned by Vulkan to the scalar decoder.
inline bool CheckVolumeUpload(gpu::VkContext& vk, gpu::TextureCache& cache, VkCommandBuffer cb) {
    constexpr size_t bytes = 64u << 20;
    constexpr size_t base = 1u << 20;
    constexpr size_t split = (23u << 20) + 19u;
    constexpr size_t gap = 1u << 20;
    constexpr uint64_t va = 0x811000000ull;
    std::vector<uint8_t> guest(base + bytes + gap);
    std::vector<uint8_t> expected(bytes);
    auto* raw = guest.data() + base;
    for (size_t i = 0; i < bytes; ++i)
        raw[i] = static_cast<uint8_t>((i * 73u) ^ (i >> 8) ^ (i >> 16) ^ (i >> 24));
    gpu::DeswizzleBlockLinear3D(expected.data(), raw, 512, 512, 64, 4, 1, 16, false);
    std::memmove(raw + split + gap, raw + split, bytes - split);
    std::memset(raw + split, 0x53, gap);
    gpu::CaptureReads reads;
    auto translate = [](uint64_t address, uint64_t* span, void*) -> uint64_t {
        const size_t offset = address - va;
        if (offset >= bytes) return 0;
        *span = (offset < split ? split : bytes) - offset;
        return base + offset + (offset < split ? 0 : gap);
    };
    bool full = false;
    const auto upload = [&] {
        return cache.UploadFromTic(cb, va, raw, 512, 512, 0x09, false, true, 1, 0, 0, &full,
                                   64, 16, 2, 2, 0, 0, 0, 0, split, false,
                                   {guest.data(), translate, nullptr, &reads});
    };
    const auto before = cache.VramBytes();
    if (upload() || !full || cache.VramBytes() != before) return false;
    cache.ResetStagingForSlot(1);
    const auto* image = upload();
    if (!image || !image->view || full || image->guest_bytes != bytes || cache.VramBytes() <= before ||
        upload() != image) return false;
    size_t pages = 0;
    bool recorded_gap = false;
    reads.Visit([&](uint64_t address) {
        ++pages;
        if (address > base + split && address + 4096 <= base + split + gap) recorded_gap = true;
    });
    if (pages != bytes / 4096 + 1 || recorded_gap) return false;

    gpu::DeviceBumpBuffer readback;
    VkBufferImageCopy region{};
    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.imageExtent = {512, 512, 64};
    if (!ReadUploadedImage(vk, cb, image->image, readback, bytes, 1, &region)) return false;
    if (std::memcmp(readback.MappedBase(), expected.data(), bytes) != 0) {
        std::fprintf(stderr, "history: volume contents differ from the reference decoder\n");
        return false;
    }
    std::printf("history: 64 MiB volume and split guest mapping verified byte for byte\n");
    return true;
}

// Fail one operation at a time on the same texture. None may publish a
// negative cache entry or leave an image allocation charged to the frame.
inline bool CheckTextureRetry(gpu::VkContext& vk) {
    auto cache = std::make_unique<gpu::TextureCache>();
    if (!cache->Init(&vk, 128u << 20)) return false;
    cache->ResetStagingForSlot(0);
    VkCommandPool pool = VK_NULL_HANDLE;
    const auto check = [&]() {
        const VkCommandPoolCreateInfo pi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, 0,
                                         vk.graphics_queue_family};
        if (vk.CreateCommandPool(vk.device, &pi, nullptr, &pool) != VK_SUCCESS) return false;
        VkCommandBuffer cb = VK_NULL_HANDLE;
        const VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr,
                                              pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
        const VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, 0, nullptr};
        if (vk.AllocateCommandBuffers(vk.device, &ai, &cb) != VK_SUCCESS ||
            vk.BeginCommandBuffer(cb, &bi) != VK_SUCCESS) return false;
        uint8_t rgba[4096]{};
        gpu::CaptureReads reads;
        auto upload = [&]() {
            return cache->UploadFromTic(cb, 0x12340000, rgba, 32, 32, 0x08, false, false, 1, 128,
                                       0, nullptr, 1, 1, 1, 0, 0, 0, 0, 15, sizeof(rgba), false,
                                       {nullptr, nullptr, nullptr, &reads});
        };
        auto inject = [&](auto& function, auto failure) {
            const auto saved = function;
            function = failure;
            const auto* result = upload();
            function = saved;
            return !result && !cache->VramBytes();
        };
        cache->SetFrame(1);
        if (!inject(vk.CreateImage, [](VkDevice, const VkImageCreateInfo*, const VkAllocationCallbacks*,
                                       VkImage*) { return VK_ERROR_OUT_OF_DEVICE_MEMORY; }) ||
            !inject(vk.BindImageMemory, [](VkDevice, VkImage, VkDeviceMemory, VkDeviceSize) {
                return VK_ERROR_OUT_OF_DEVICE_MEMORY;
            }) ||
            !inject(vk.CreateImageView, [](VkDevice, const VkImageViewCreateInfo*, const VkAllocationCallbacks*,
                                           VkImageView*) { return VK_ERROR_OUT_OF_HOST_MEMORY; })) return false;
        const auto failures = cache->GetFrameUploadStats();
        if (failures.image_failures != 3 || failures.unsupported) return false;
        const auto& missing = reads.MissingTextures();
        if (missing.size() != 1 || missing.begin()->first != 0x12340000 ||
            missing.begin()->second != sizeof(rgba)) return false;
        cache->SetFrame(2);
        const auto* texture = upload();
        if (!texture || !texture->view || !cache->VramBytes() || upload() != texture ||
            cache->GetFrameUploadStats().image_failures || !CheckVolumeUpload(vk, *cache, cb)) return false;
        auto begin = [&] {
            cache->ResetStagingForSlot(0);
            return vk.ResetCommandPool(vk.device, pool, 0) == VK_SUCCESS &&
                   vk.BeginCommandBuffer(cb, &bi) == VK_SUCCESS;
        };
        return begin() && CheckTiledAstc(vk, *cache, cb, 6133, 1467, 0x830000000ull) &&
               begin() && CheckTiledAstc(vk, *cache, cb, 257, 5117, 0x840000000ull);
    };
    const bool ok = check();
    if (pool) vk.DestroyCommandPool(vk.device, pool, nullptr);
    cache->Shutdown();
    if (!ok) std::fprintf(stderr, "history: texture retry after allocation failure failed\n");
    return ok;
}

inline bool CheckGeneratedTargets(gpu::ParallelRecorder& recorder) {
    using H = gpu::ImageHistory;
    uint8_t guest = 0;
    auto translate = [](uint64_t, void*) -> uint64_t { return 0; };
    recorder.ResetReplayState(&guest, translate, nullptr);
    recorder.BeginFrameSlot(0);
    std::vector<gpu::ImageHistoryRecord> source;
    constexpr uint64_t now = 24576;
    auto add = [&](uint32_t slot, uint32_t width, uint32_t height, uint64_t last,
                   VkFormat fmt = VK_FORMAT_R8G8_UNORM, uint64_t va_override = 0) {
        H h{};
        h.kind = H::Color;
        h.slot = slot;
        h.frame = now - 1;
        h.last_render_frame = h.last_used_frame = last;
        h.flags = H::Rendered;
        h.gpu_va = va_override ? va_override : (0x8000000ull + slot * 0x100000ull);
        h.width = width;
        h.height = height;
        h.format = fmt;
        h.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        h.aspect = VK_IMAGE_ASPECT_COLOR_BIT;
        return ForEachImageHistoryChunk(h, [&](const H& part, size_t bytes) {
            source.push_back({part, std::vector<uint8_t>(bytes, static_cast<uint8_t>(slot))});
            return true;
        });
    };
    constexpr uint64_t kAtlasVa = 0x18000000ull;
    if (!add(1, 320, 240, 17) || !add(2, 512, 512, now - 600) || !add(3, 512, 512, now - 601) ||
        !add(4, 4096, 50, 17) || !add(5, 4096, 11264, 17, VK_FORMAT_R8_UNORM, kAtlasVa) ||
        !recorder.RestoreImageHistory(source)) return false;
    auto verify = [&](uint32_t expected) {
        uint32_t mask = 0;
        return recorder.CaptureImageHistory([](void* cookie, const H& h, const uint8_t* data, size_t bytes) {
            const size_t bpp = (h.format == VK_FORMAT_R8_UNORM) ? 1u : 2u;
            const size_t rows = h.rows ? h.rows : h.height;
            if (h.slot > 5 || h.kind != H::Color || bytes != size_t{h.width} * rows * bpp) return false;
            *static_cast<uint32_t*>(cookie) |= 1u << h.slot;
            return std::all_of(data, data + bytes, [&](uint8_t v) { return v == h.slot; });
        }, &mask) && mask == expected;
    };
    std::vector<gpu::PassBatch> passes;
    std::vector<gpu::DrawResources> resources;
    recorder.ResolveDrawTextures(&guest, passes, {}, resources, translate, nullptr);
    if (!verify((1u << 1) | (1u << 2) | (1u << 4) | (1u << 5))) return false;
    recorder.PurgeForSceneTransition(&guest, translate, nullptr);
    if (!verify((1u << 1) | (1u << 4) | (1u << 5))) return false;
    const uint64_t va = source[0].header.gpu_va;
    const std::pair<uint64_t, uint64_t> adjacent{va + source[0].data.size(), 4096};
    const std::pair<uint64_t, uint64_t> remap{va + 65536, 65536};
    const uint64_t strip_va = 0x8000000ull + 4ull * 0x100000ull;
    const std::pair<uint64_t, uint64_t> strip_unmap{strip_va, 4096};
    const std::pair<uint64_t, uint64_t> atlas_unmap{kAtlasVa, 4096};
    recorder.InvalidateTextureRanges(&adjacent, 1, true);
    recorder.InvalidateTextureRanges(&remap, 1);
    if (!verify((1u << 1) | (1u << 4) | (1u << 5))) return false;
    recorder.InvalidateTextureRanges(&remap, 1, true);
    if (!verify((1u << 4) | (1u << 5))) return false;
    recorder.InvalidateTextureRanges(&strip_unmap, 1, true);
    if (!verify(1u << 5)) return false;
    recorder.InvalidateTextureRanges(&atlas_unmap, 1, true);
    return verify(0);
}

inline int RunHistorySelfTest(bool force_sw) {
    if (force_sw) setenv("MARIACHII_VK_DEVICE", "llvmpipe", 1);
    gpu::VkContext vk;
    if (!vk.Init(false)) return 1;
    auto recorder = std::make_unique<gpu::ParallelRecorder>();
    const bool ok = CheckTextureRetry(vk) && recorder->Init(&vk) && CheckImageHistory(*recorder) &&
                    CheckGeneratedTargets(*recorder) && gpu::MipFeedbackTest::Run(*recorder);
    recorder.reset();
    vk.Shutdown();
    if (!ok) std::fprintf(stderr, "history: Vulkan image round-trip failed\n");
    return ok ? 0 : 1;
}

} // namespace mariachii::replay
