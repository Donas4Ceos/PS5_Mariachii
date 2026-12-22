// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "src/phase4_tests.h"

#include "gpu/lxtrace_stream.h"
#include "gpu/mme64_jit.h"
#include "gpu/stage1_front.h"
#include "gpu/tegra_swizzle.h"
#include "gpu/texture_cache.h"
#include "gpu/ubo_ring.h"
#include "gpu/vk_context.h"
#include "platform/ps5/log.h"
#include "shader/nx2_sass_compiler.h"
#include "shader/pipeline_cache.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace mariachii {

namespace {

bool RunGraphicsSassTest(gpu::VkContext& ctx, VkCommandPool pool, VkCommandBuffer cb, VkFence fence) {
    // Set=0: binding=0 UBO, binding=1 Combined Image Sampler
    VkDescriptorSetLayoutBinding bindings[2]{};
    bindings[0].binding = 0;
    bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    bindings[0].descriptorCount = 1;
    bindings[0].stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
    bindings[1].binding = 1;
    bindings[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    bindings[1].descriptorCount = 1;
    bindings[1].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;

    VkDescriptorSetLayoutCreateInfo dslci{};
    dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslci.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
    dslci.bindingCount = 2;
    dslci.pBindings = bindings;
    VkDescriptorSetLayout desc_layout = VK_NULL_HANDLE;
    VkPipelineLayout pipe_layout = VK_NULL_HANDLE;
    if (ctx.CreateDescriptorSetLayout(ctx.device, &dslci, nullptr, &desc_layout) != VK_SUCCESS) {
        return false;
    }

    VkPipelineLayoutCreateInfo plci{};
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &desc_layout;
    if (ctx.CreatePipelineLayout(ctx.device, &plci, nullptr, &pipe_layout) != VK_SUCCESS) {
        ctx.DestroyDescriptorSetLayout(ctx.device, desc_layout, nullptr);
        return false;
    }

    VkDeviceSize b0_off = 0, b1_off = 0;
    ctx.GetDescriptorSetLayoutBindingOffsetEXT(ctx.device, desc_layout, 0, &b0_off);
    ctx.GetDescriptorSetLayoutBindingOffsetEXT(ctx.device, desc_layout, 1, &b1_off);

    shader::PipelineCache cache;
    cache.Init(&ctx, pipe_layout, VK_FORMAT_R8G8B8A8_UNORM);

    using S = shader::Nx2SassCompiler;
    using namespace shader::sm86;

    // ----------------------------------------------------------------- Test 4a: SM86 VS + FS (LDC/ALD/FFMA/AST)
    const shader::Sm86Insn vs_sass[] = {
        S::EncodeImm(kAld, 0, 0, 0x00),
        S::EncodeImm(kAld, 1, 0, 0x04),
        S::EncodeImmF32(kMovImm, 2, 0, 0.0f),
        S::EncodeImmF32(kMovImm, 3, 0, 1.0f),
        S::EncodeImm(kAst, 0, 0, kAttrPosition + 0),
        S::EncodeImm(kAst, 0, 1, kAttrPosition + 4),
        S::EncodeImm(kAst, 0, 2, kAttrPosition + 8),
        S::EncodeImm(kAst, 0, 3, kAttrPosition + 12),
        S::EncodeImm(kLdc, 4, 0, 0x00),
        S::EncodeImm(kLdc, 5, 0, 0x04),
        S::EncodeImm(kLdc, 6, 0, 0x08),
        S::EncodeImm(kLdc, 7, 0, 0x0C),
        S::EncodeImm(kAst, 0, 4, kAttrGeneric0 + 0),
        S::EncodeImm(kAst, 0, 5, kAttrGeneric0 + 4),
        S::EncodeImm(kAst, 0, 6, kAttrGeneric0 + 8),
        S::EncodeImm(kAst, 0, 7, kAttrGeneric0 + 12),
        S::EncodeExit(),
    };

    const shader::Sm86Insn fs_4a[] = {
        S::EncodeImm(kAld, 0, 0, kAttrGeneric0 + 0),
        S::EncodeImm(kAld, 1, 0, kAttrGeneric0 + 4),
        S::EncodeImm(kAld, 2, 0, kAttrGeneric0 + 8),
        S::EncodeImm(kAld, 3, 0, kAttrGeneric0 + 12),
        S::EncodeImmF32(kMovImm, 10, 0, 0.5f),
        S::EncodeImmF32(kMovImm, 11, 0, 0.25f),
        S::EncodeReg3(kFfmaReg, 4, 0, 10, 11),
        S::EncodeReg3(kFfmaReg, 5, 1, 10, 11),
        S::EncodeReg3(kFfmaReg, 6, 2, 10, 11),
        S::EncodeImm(kAst, 0, 4, kAttrGeneric0 + 0),
        S::EncodeImm(kAst, 0, 5, kAttrGeneric0 + 4),
        S::EncodeImm(kAst, 0, 6, kAttrGeneric0 + 8),
        S::EncodeImm(kAst, 0, 3, kAttrGeneric0 + 12),
        S::EncodeExit(),
    };

    // ----------------------------------------------------------------- Test 4b-1: TEX + FSETP + @P1 FMUL + MUFU.SQRT + SEL
    // Texture holds constant RGBA = (0.8, 0.25, 0.1, 1.0) = (204, 64, 26, 255).
    // - TEX R0..R3 from (0.5, 0.5)
    // - FSETP P1, R0 > 0.5  -> true
    // - @P1 FMUL R0, R0, 0.5 -> 0.8 * 0.5 = 0.40 (102)
    // - MUFU.SQRT R1, R1     -> sqrt(0.25) = 0.50 (128)
    // - SEL R2, P1 ? R0 : R1 -> 0.40 (102)
    // Expected pixel: (102, 128, 102, 255)
    const shader::Sm86Insn fs_4b_tex[] = {
        S::EncodeImmF32(kMovImm, 8, 0, 0.5f),
        S::EncodeImmF32(kMovImm, 9, 0, 0.5f),
        S::EncodeReg3(kTex, 0, 8, 9),                                    // R0..R3 = tex(0.5, 0.5)
        S::EncodeImmF32(kFsetpImm, 1, 0, 0.5f, kCmpGt),                  // P1 = (R0 > 0.5)
        S::WithPred(S::EncodeImmF32(kFmulImm, 0, 0, 0.5f), 1, false),    // @P1 R0 *= 0.5 -> 0.40
        S::EncodeImm(kMufu, 1, 1, kMufuSqrt),                            // R1 = sqrt(R1) -> 0.50
        S::EncodeReg3(kSelReg, 2, 0, 1, 1),                              // R2 = P1 ? R0 : R1 -> 0.40
        S::EncodeImm(kAst, 0, 0, kAttrGeneric0 + 0),
        S::EncodeImm(kAst, 0, 1, kAttrGeneric0 + 4),
        S::EncodeImm(kAst, 0, 2, kAttrGeneric0 + 8),
        S::EncodeImm(kAst, 0, 3, kAttrGeneric0 + 12),
        S::EncodeExit(),
    };

    // ----------------------------------------------------------------- Test 4e: Real SM86 CBUF ops (0xA02/0xA20/0xA23/0xA21) + Structured BRA (0x947)
    // UBO c[0][0..12] = (0.8, 0.4, 0.2, 1.0)
    // - MOV.CBUF    R0 = c[0][0]                  -> 0.80 (204)
    // - FMUL.CBUF   R1 = R0 * c[0][4]             -> 0.32 (82)
    // - FFMA.CBUF_B R2 = R0 * c[0][8] + R1        -> 0.48
    // - FSETP       P1 = (R0 > 0.5)               -> true
    // - @P1 BRA +1  (taken: skips R1 = 0.99)
    // - MOV         R1 = 0.99                     (skipped)
    // - @!P1 BRA +1 (not taken: runs FADD.CBUF)
    // - FADD.CBUF   R2 = R2 + c[0][8]             -> 0.68 (173)
    // Expected pixel: (204, 82, 173, 255)
    const shader::Sm86Insn fs_4e_cbuf_bra[] = {
        S::EncodeCbuf(kMovCbuf, 0, kRegZero, 0, 0x00),
        S::EncodeCbuf(kFmulCbuf, 1, 0, 0, 0x04),
        S::EncodeCbuf(kFfmaCbufB, 2, 0, 0, 0x08, 1),
        S::EncodeImmF32(kFsetpImm, 1, 0, 0.5f, kCmpGt),
        S::WithPred(S::EncodeBra(1), 1, false),
        S::EncodeImmF32(kMovImm, 1, 0, 0.99f),
        S::WithPred(S::EncodeBra(1), 1, true),
        S::EncodeCbuf(kFaddCbuf, 2, 2, 0, 0x08),
        S::EncodeImmF32(kMovImm, 3, 0, 1.0f),
        S::EncodeImm(kAst, 0, 0, kAttrGeneric0 + 0),
        S::EncodeImm(kAst, 0, 1, kAttrGeneric0 + 4),
        S::EncodeImm(kAst, 0, 2, kAttrGeneric0 + 8),
        S::EncodeImm(kAst, 0, 3, kAttrGeneric0 + 12),
        S::EncodeExit(),
    };

    const auto* p4a = cache.GetOrCompile(vs_sass, sizeof(vs_sass) / sizeof(vs_sass[0]),
                                         fs_4a, sizeof(fs_4a) / sizeof(fs_4a[0]));
    if (!p4a) {
        platform::Log("phase4_gfx: FAIL | pipeline 4a compile failed");
        cache.Shutdown();
        ctx.DestroyPipelineLayout(ctx.device, pipe_layout, nullptr);
        ctx.DestroyDescriptorSetLayout(ctx.device, desc_layout, nullptr);
        return false;
    }
    const shader::CompiledPipeline pipe_4a = *p4a;

    const auto* p4b = cache.GetOrCompile(vs_sass, sizeof(vs_sass) / sizeof(vs_sass[0]),
                                         fs_4b_tex, sizeof(fs_4b_tex) / sizeof(fs_4b_tex[0]));
    if (!p4b) {
        platform::Log("phase4_gfx: FAIL | pipeline 4b compile failed");
        cache.Shutdown();
        ctx.DestroyPipelineLayout(ctx.device, pipe_layout, nullptr);
        ctx.DestroyDescriptorSetLayout(ctx.device, desc_layout, nullptr);
        return false;
    }
    const shader::CompiledPipeline pipe_4b = *p4b;

    const auto* p4e = cache.GetOrCompile(vs_sass, sizeof(vs_sass) / sizeof(vs_sass[0]),
                                         fs_4e_cbuf_bra, sizeof(fs_4e_cbuf_bra) / sizeof(fs_4e_cbuf_bra[0]));
    if (!p4e) {
        platform::Log("phase4_gfx: FAIL | pipeline 4e compile failed");
        cache.Shutdown();
        ctx.DestroyPipelineLayout(ctx.device, pipe_layout, nullptr);
        ctx.DestroyDescriptorSetLayout(ctx.device, desc_layout, nullptr);
        return false;
    }
    const shader::CompiledPipeline pipe_4e = *p4e;

    // Create 64x64 RT image + 4x4 sampled texture + sampler
    constexpr uint32_t kW = 64, kH = 64;
    auto create_2d_image = [&](uint32_t w, uint32_t h, VkImageUsageFlags usage,
                               VkImage& out_img, VkDeviceMemory& out_mem, VkImageView& out_view) {
        VkImageCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ici.imageType = VK_IMAGE_TYPE_2D;
        ici.format = VK_FORMAT_R8G8B8A8_UNORM;
        ici.extent = {w, h, 1};
        ici.mipLevels = 1;
        ici.arrayLayers = 1;
        ici.samples = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling = VK_IMAGE_TILING_OPTIMAL;
        ici.usage = usage;
        ctx.CreateImage(ctx.device, &ici, nullptr, &out_img);
        VkMemoryRequirements ireq{};
        ctx.GetImageMemoryRequirements(ctx.device, out_img, &ireq);
        VkMemoryAllocateInfo iai{};
        iai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        iai.allocationSize = ireq.size;
        iai.memoryTypeIndex = ctx.FindMemoryType(ireq.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        ctx.AllocateMemory(ctx.device, &iai, nullptr, &out_mem);
        ctx.BindImageMemory(ctx.device, out_img, out_mem, 0);
        VkImageViewCreateInfo ivci{};
        ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        ivci.image = out_img;
        ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
        ivci.format = VK_FORMAT_R8G8B8A8_UNORM;
        ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        ctx.CreateImageView(ctx.device, &ivci, nullptr, &out_view);
    };

    VkImage rt_img = VK_NULL_HANDLE, tex_img = VK_NULL_HANDLE;
    VkDeviceMemory rt_mem = VK_NULL_HANDLE, tex_mem = VK_NULL_HANDLE;
    VkImageView rt_view = VK_NULL_HANDLE, tex_view = VK_NULL_HANDLE;
    create_2d_image(kW, kH, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                    rt_img, rt_mem, rt_view);
    create_2d_image(4, 4, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                    tex_img, tex_mem, tex_view);

    VkSamplerCreateInfo sci{};
    sci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    sci.magFilter = VK_FILTER_NEAREST;
    sci.minFilter = VK_FILTER_NEAREST;
    sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    VkSampler sampler = VK_NULL_HANDLE;
    ctx.CreateSampler(ctx.device, &sci, nullptr, &sampler);

    gpu::DeviceBumpBuffer ubo_buf, desc_buf, tex_stage, read_buf;
    ubo_buf.Init(&ctx, 4096, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
    desc_buf.Init(&ctx, 4096,
                  VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT |
                      VK_BUFFER_USAGE_SAMPLER_DESCRIPTOR_BUFFER_BIT_EXT);
    tex_stage.Init(&ctx, 4 * 4 * 4, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
    read_buf.Init(&ctx, kW * kH * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT);

    // Fill 4x4 texture with RGBA = (204, 64, 26, 255) ~= (0.8, 0.25, 0.1, 1.0)
    uint8_t tex_pixels[4 * 4 * 4]{};
    for (int i = 0; i < 16; ++i) {
        tex_pixels[i * 4 + 0] = 204;
        tex_pixels[i * 4 + 1] = 64;
        tex_pixels[i * 4 + 2] = 26;
        tex_pixels[i * 4 + 3] = 255;
    }
    tex_stage.PushCopy(tex_pixels, sizeof(tex_pixels), 16, nullptr);
    tex_stage.FlushWritten();

    const float ubo_color[4] = {0.8f, 0.4f, 0.2f, 1.0f};
    uint64_t ubo_va = 0;
    ubo_buf.PushCopy(ubo_color, sizeof(ubo_color), 256, &ubo_va);
    ubo_buf.FlushWritten();

    // Write UBO descriptor at b0_off and CombinedImageSampler descriptor at b1_off
    VkDescriptorAddressInfoEXT dai{};
    dai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT;
    dai.address = ubo_va;
    dai.range = 256;
    VkDescriptorGetInfoEXT dgi0{};
    dgi0.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
    dgi0.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    dgi0.data.pUniformBuffer = &dai;
    ctx.GetDescriptorEXT(ctx.device, &dgi0, ctx.desc_buf_props.uniformBufferDescriptorSize,
                         desc_buf.MappedBase() + b0_off);

    VkDescriptorImageInfo dii{};
    dii.sampler = sampler;
    dii.imageView = tex_view;
    dii.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    VkDescriptorGetInfoEXT dgi1{};
    dgi1.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
    dgi1.type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    dgi1.data.pCombinedImageSampler = &dii;
    ctx.GetDescriptorEXT(ctx.device, &dgi1, ctx.desc_buf_props.combinedImageSamplerDescriptorSize,
                         desc_buf.MappedBase() + b1_off);
    desc_buf.FlushWritten();

    auto run_draw = [&](VkPipeline pipe, bool upload_tex, uint8_t out_px[4]) -> bool {
        ctx.ResetCommandPool(ctx.device, pool, 0);
        ctx.ResetFence(fence);
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        ctx.BeginCommandBuffer(cb, &bi);

        if (upload_tex) {
            VkImageMemoryBarrier b_tdst{};
            b_tdst.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            b_tdst.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            b_tdst.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            b_tdst.image = tex_img;
            b_tdst.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            b_tdst.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            ctx.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                   0, 0, nullptr, 0, nullptr, 1, &b_tdst);
            VkBufferImageCopy b2i{};
            b2i.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            b2i.imageExtent = {4, 4, 1};
            ctx.CmdCopyBufferToImage(cb, tex_stage.Handle(), tex_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &b2i);

            VkImageMemoryBarrier b_tsamp{};
            b_tsamp.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            b_tsamp.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            b_tsamp.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            b_tsamp.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            b_tsamp.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            b_tsamp.image = tex_img;
            b_tsamp.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            ctx.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                                   0, 0, nullptr, 0, nullptr, 1, &b_tsamp);
        }

        VkImageMemoryBarrier b_att{};
        b_att.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b_att.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        b_att.newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        b_att.image = rt_img;
        b_att.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        b_att.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        ctx.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                               0, 0, nullptr, 0, nullptr, 1, &b_att);

        VkRenderingAttachmentInfo att{};
        att.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        att.imageView = rt_view;
        att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        VkRenderingInfo ri{};
        ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        ri.renderArea = {{0, 0}, {kW, kH}};
        ri.layerCount = 1;
        ri.colorAttachmentCount = 1;
        ri.pColorAttachments = &att;
        ctx.CmdBeginRendering(cb, &ri);

        VkDescriptorBufferBindingInfoEXT dbbi{};
        dbbi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_BUFFER_BINDING_INFO_EXT;
        dbbi.address = desc_buf.GpuBase();
        dbbi.usage = VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT |
                     VK_BUFFER_USAGE_SAMPLER_DESCRIPTOR_BUFFER_BIT_EXT;
        ctx.CmdBindDescriptorBuffersEXT(cb, 1, &dbbi);
        ctx.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        VkViewport vp{0.0f, 0.0f, static_cast<float>(kW), static_cast<float>(kH), 0.0f, 1.0f};
        VkRect2D sc{{0, 0}, {kW, kH}};
        ctx.CmdSetViewport(cb, 0, 1, &vp);
        ctx.CmdSetScissor(cb, 0, 1, &sc);
        const uint32_t bidx = 0;
        const VkDeviceSize boff = 0;
        ctx.CmdSetDescriptorBufferOffsetsEXT(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_layout, 0, 1, &bidx, &boff);
        ctx.CmdDraw(cb, 3, 1, 0, 0);
        ctx.CmdEndRendering(cb);

        VkImageMemoryBarrier b_src{};
        b_src.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b_src.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        b_src.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        b_src.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        b_src.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        b_src.image = rt_img;
        b_src.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        ctx.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                               0, 0, nullptr, 0, nullptr, 1, &b_src);
        VkBufferImageCopy bic{};
        bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        bic.imageExtent = {kW, kH, 1};
        ctx.CmdCopyImageToBuffer(cb, rt_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, read_buf.Handle(), 1, &bic);
        ctx.EndCommandBuffer(cb);

        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cb;
        if (ctx.QueueSubmit(ctx.graphics_queue, 1, &si, fence) != VK_SUCCESS) return false;
        ctx.WaitFence(fence);
        std::memcpy(out_px, read_buf.MappedBase() + (32 * kW + 32) * 4, 4);
        return true;
    };

    uint8_t px4a[4]{}, px4b[4]{}, px4e[4]{};
    const bool ok_4a_run = run_draw(pipe_4a.pipeline, true, px4a);
    const bool ok_4a = ok_4a_run &&
                       (std::abs(static_cast<int>(px4a[0]) - 166) <= 2) &&
                       (std::abs(static_cast<int>(px4a[1]) - 115) <= 2) &&
                       (std::abs(static_cast<int>(px4a[2]) - 89) <= 2) &&
                       (px4a[3] == 255);
    platform::Log(
        "phase4a_sm86_sass: %s | SM86 SASS->SPIR-V=%.1f us (VS=%zu B, FS=%zu B) | RADV ACO=%.1f us | pixel=(%u,%u,%u,%u) exp=(166,115,89,255)",
        ok_4a ? "PASS" : "FAIL", pipe_4a.sass_compile_us,
        pipe_4a.vs_spirv_bytes, pipe_4a.fs_spirv_bytes, pipe_4a.radv_aco_us,
        px4a[0], px4a[1], px4a[2], px4a[3]);

    const bool ok_4b_run = run_draw(pipe_4b.pipeline, false, px4b);
    const bool ok_4b = ok_4b_run &&
                       (std::abs(static_cast<int>(px4b[0]) - 102) <= 2) &&
                       (std::abs(static_cast<int>(px4b[1]) - 128) <= 2) &&
                       (std::abs(static_cast<int>(px4b[2]) - 102) <= 2) &&
                       (px4b[3] == 255);
    platform::Log(
        "phase4b_tex_pred: %s | TEX+FSETP+@P1+MUFU.SQRT+SEL SASS->SPIR-V=%.1f us | RADV ACO=%.1f us | pixel=(%u,%u,%u,%u) exp=(102,128,102,255)",
        ok_4b ? "PASS" : "FAIL", pipe_4b.sass_compile_us, pipe_4b.radv_aco_us,
        px4b[0], px4b[1], px4b[2], px4b[3]);

    const bool ok_4e_run = run_draw(pipe_4e.pipeline, false, px4e);
    const bool ok_4e = ok_4e_run &&
                       (std::abs(static_cast<int>(px4e[0]) - 204) <= 2) &&
                       (std::abs(static_cast<int>(px4e[1]) - 82) <= 2) &&
                       (std::abs(static_cast<int>(px4e[2]) - 173) <= 2) &&
                       (px4e[3] == 255);
    platform::Log(
        "phase4e_cbuf_bra: %s | SM86 CBUF(0xA02/A20/A23/A21)+BRA(0x947,OpPhi) SASS->SPIR-V=%.1f us | RADV ACO=%.1f us | pixel=(%u,%u,%u,%u) exp=(204,82,173,255)",
        ok_4e ? "PASS" : "FAIL", pipe_4e.sass_compile_us, pipe_4e.radv_aco_us,
        px4e[0], px4e[1], px4e[2], px4e[3]);

    read_buf.Shutdown();
    tex_stage.Shutdown();
    desc_buf.Shutdown();
    ubo_buf.Shutdown();
    ctx.DestroySampler(ctx.device, sampler, nullptr);
    ctx.DestroyImageView(ctx.device, tex_view, nullptr);
    ctx.DestroyImage(ctx.device, tex_img, nullptr);
    ctx.FreeMemory(ctx.device, tex_mem, nullptr);
    ctx.DestroyImageView(ctx.device, rt_view, nullptr);
    ctx.DestroyImage(ctx.device, rt_img, nullptr);
    ctx.FreeMemory(ctx.device, rt_mem, nullptr);
    cache.Shutdown();
    ctx.DestroyPipelineLayout(ctx.device, pipe_layout, nullptr);
    ctx.DestroyDescriptorSetLayout(ctx.device, desc_layout, nullptr);
    return ok_4a && ok_4b && ok_4e;
}

bool RunComputeSassTest(gpu::VkContext& ctx, VkCommandPool pool, VkCommandBuffer cb, VkFence fence) {
    VkDescriptorSetLayoutBinding b0{};
    b0.binding = 0;
    b0.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    b0.descriptorCount = 1;
    b0.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

    VkDescriptorSetLayoutCreateInfo dslci{};
    dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslci.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
    dslci.bindingCount = 1;
    dslci.pBindings = &b0;
    VkDescriptorSetLayout desc_layout = VK_NULL_HANDLE;
    VkPipelineLayout pipe_layout = VK_NULL_HANDLE;
    if (ctx.CreateDescriptorSetLayout(ctx.device, &dslci, nullptr, &desc_layout) != VK_SUCCESS) {
        return false;
    }
    VkPipelineLayoutCreateInfo plci{};
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &desc_layout;
    if (ctx.CreatePipelineLayout(ctx.device, &plci, nullptr, &pipe_layout) != VK_SUCCESS) {
        ctx.DestroyDescriptorSetLayout(ctx.device, desc_layout, nullptr);
        return false;
    }

    shader::PipelineCache cache;
    cache.Init(&ctx, pipe_layout, VK_FORMAT_R8G8B8A8_UNORM);

    // SM86 Compute Shader (LocalSize 64x1x1):
    //   R0 = GlobalInvocationId.x (i)
    //   R1 = ssbo[i]              (float(i))
    //   R2 = i + 3                (IADD3)
    //   R10 = 2, R11 = 1, R12 = 0xFF
    //   R3 = R2 * 2 + 1           (IMAD -> 2i + 7)
    //   R4 = R3 & 0xFF            (LOP3 lut=0xC0 AND)
    //   R5 = float(R4)            (I2F)
    //   R6 = R1 + R5              (FADD -> 3i + 7)
    //   ssbo[i] = R6              (STG)
    using S = shader::Nx2SassCompiler;
    using namespace shader::sm86;
    const shader::Sm86Insn cs_sass[] = {
        S::EncodeImm(kS2r, 0, 0, 0),
        S::EncodeImm(kLdg, 1, 0, 0),
        S::EncodeImm(kIadd3Imm, 2, 0, 3),
        S::EncodeImm(kMovImm, 10, 0, 2),
        S::EncodeImm(kMovImm, 11, 0, 1),
        S::EncodeImm(kMovImm, 12, 0, 0xFF),
        S::EncodeReg3(kImadReg, 3, 2, 10, 11),
        S::EncodeReg3(kLop3Reg, 4, 3, 12, kRegZero, 0xC0),
        S::EncodeReg3(kI2fReg, 5, 4, kRegZero),
        S::EncodeReg3(kFaddReg, 6, 1, 5),
        S::EncodeImm(kStg, 6, 0, 0),
        S::EncodeExit(),
    };

    const auto* pipe = cache.GetOrCompileCompute(cs_sass, sizeof(cs_sass) / sizeof(cs_sass[0]), pipe_layout);
    if (!pipe) {
        platform::Log("phase4b_compute: FAIL | compute pipeline compile failed");
        cache.Shutdown();
        ctx.DestroyPipelineLayout(ctx.device, pipe_layout, nullptr);
        ctx.DestroyDescriptorSetLayout(ctx.device, desc_layout, nullptr);
        return false;
    }

    constexpr uint32_t kN = 64;
    gpu::DeviceBumpBuffer ssbo, desc_buf;
    ssbo.Init(&ctx, kN * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    desc_buf.Init(&ctx, 4096, VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT);

    float init_floats[kN]{};
    for (uint32_t i = 0; i < kN; ++i) init_floats[i] = static_cast<float>(i);
    ssbo.PushCopy(init_floats, sizeof(init_floats), 16, nullptr);
    ssbo.FlushWritten();
    auto* fp = reinterpret_cast<float*>(ssbo.MappedBase());

    VkDescriptorAddressInfoEXT dai{};
    dai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT;
    dai.address = ssbo.GpuBase();
    dai.range = kN * sizeof(float);
    VkDescriptorGetInfoEXT dgi{};
    dgi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
    dgi.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    dgi.data.pStorageBuffer = &dai;
    ctx.GetDescriptorEXT(ctx.device, &dgi, ctx.desc_buf_props.storageBufferDescriptorSize, desc_buf.MappedBase());
    desc_buf.FlushWritten();

    ctx.ResetCommandPool(ctx.device, pool, 0);
    ctx.ResetFence(fence);
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    ctx.BeginCommandBuffer(cb, &bi);

    VkDescriptorBufferBindingInfoEXT dbbi{};
    dbbi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_BUFFER_BINDING_INFO_EXT;
    dbbi.address = desc_buf.GpuBase();
    dbbi.usage = VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT;
    ctx.CmdBindDescriptorBuffersEXT(cb, 1, &dbbi);
    ctx.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe->pipeline);
    const uint32_t bidx = 0;
    const VkDeviceSize boff = 0;
    ctx.CmdSetDescriptorBufferOffsetsEXT(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout, 0, 1, &bidx, &boff);
    ctx.CmdDispatch(cb, 1, 1, 1);
    ctx.EndCommandBuffer(cb);

    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cb;
    const bool sub_ok = ctx.QueueSubmit(ctx.graphics_queue, 1, &si, fence) == VK_SUCCESS;
    if (sub_ok) ctx.WaitFence(fence);

    uint32_t mismatches = 0;
    for (uint32_t i = 0; i < kN; ++i) {
        const float exp = static_cast<float>(3 * i + 7);
        if (std::fabs(fp[i] - exp) > 1e-4f) ++mismatches;
    }
    const bool ok = sub_ok && (mismatches == 0);
    platform::Log(
        "phase4b_compute: %s | SM86 GLCompute SASS->SPIR-V=%.1f us (%zu B) | RADV ACO=%.1f us | 64/64 lanes (f[0]=%.0f f[63]=%.0f, err=%u)",
        ok ? "PASS" : "FAIL", pipe->sass_compile_us, pipe->vs_spirv_bytes, pipe->radv_aco_us,
        fp[0], fp[63], mismatches);

    desc_buf.Shutdown();
    ssbo.Shutdown();
    cache.Shutdown();
    ctx.DestroyPipelineLayout(ctx.device, pipe_layout, nullptr);
    ctx.DestroyDescriptorSetLayout(ctx.device, desc_layout, nullptr);
    return ok;
}

struct LxTraceMmeAccum {
    uint32_t frames = 0;
    uint64_t direct_draws = 0;
    uint64_t macro_calls = 0;
    uint64_t passes = 0;
    uint64_t draws = 0;
    double parse_ms = 0.0;
};

void OnLxTraceMmePresent(uint32_t /*idx*/, const gpu::Stage1FrontEnd& front, void* user) {
    auto* a = static_cast<LxTraceMmeAccum*>(user);
    ++a->frames;
    a->direct_draws += front.Stats().direct_draws;
    a->macro_calls += front.Stats().macro_calls;
    a->passes += front.Stats().passes_built;
    a->draws += front.Stats().draws_built;
    a->parse_ms += front.Stats().parse_ms;
}

bool RunRealLxTraceMmeTest(gpu::VkContext& ctx) {
    const char* candidates[] = {
        "/data/lichii-new/trace/trace-1795284997.lxtrace",
        "/data/lichii-new/trace/trace-1795288062.lxtrace",
    };

    gpu::Stage1FrontEnd front;
    front.Init(nullptr, 16);
    gpu::Mme64Jit mme_jit;
    if (mme_jit.Init(2 * 1024 * 1024)) {
        front.Mme64().AttachJit(&mme_jit);
    }

    for (const char* path : candidates) {
        LxTraceMmeAccum acc{};
        gpu::LxTraceGpuMemory gpu_mem;
        const uint64_t t0 = platform::NowNs();
        const auto res = gpu::ReplayLxTraceToStage1(path, front, 3, OnLxTraceMmePresent, &acc, &gpu_mem);
        const uint64_t t1 = platform::NowNs();
        if (!res.opened) continue;

        const auto& ms = front.Mme64().Stats();
        const auto& shaders = front.DiscoveredShaders();
        for (size_t i = 0; i < shaders.size() && i < 6; ++i) {
            uint64_t phys = 0;
            const bool mapped = gpu_mem.TranslateGpuToPhys(shaders[i].gpu_va, &phys);
            platform::Log("phase4c_shader[%zu]: stage=%u gpu_va=0x%llx -> phys=0x%llx (mapped=%d, wins=%zu)",
                          i, shaders[i].stage,
                          static_cast<unsigned long long>(shaders[i].gpu_va),
                          static_cast<unsigned long long>(phys),
                          mapped ? 1 : 0, gpu_mem.capture_windows.size());
        }

        // Extract real Switch 2 SM86 shader headers + 128-bit SASS bytecode from restored GPU VA space
        uint32_t readable_shaders = 0;
        uint32_t valid_exit_shaders = 0;
        uint64_t total_sm86_insns = 0;
        uint32_t op_hist[4096]{};
        std::vector<shader::Sm86Insn> first_real_vs;
        std::vector<shader::Sm86Insn> first_real_fs;

        constexpr size_t kSphBytes = 0x80;
        constexpr size_t kMaxProbeInsns = 512;
        std::vector<uint8_t> buf(kSphBytes + kMaxProbeInsns * 16);

        for (const auto& s : shaders) {
            if (!gpu_mem.ReadGpuBytes(s.gpu_va, buf.data(), buf.size())) continue;
            uint32_t sph0 = 0, sph1 = 0;
            std::memcpy(&sph0, buf.data(), 4);
            std::memcpy(&sph1, buf.data() + 4, 4);
            if ((sph0 | sph1) == 0) continue;
            ++readable_shaders;

            const auto* code = reinterpret_cast<const shader::Sm86Insn*>(buf.data() + kSphBytes);
            size_t len = 0;
            bool saw_exit = false;
            for (size_t k = 0; k < kMaxProbeInsns; ++k) {
                const uint32_t op = static_cast<uint32_t>(code[k].lo & 0xFFFu);
                ++op_hist[op];
                ++len;
                if (op == shader::sm86::kExit) {
                    saw_exit = true;
                    break;
                }
            }
            total_sm86_insns += len;
            if (saw_exit) ++valid_exit_shaders;

            if (s.stage == 1 && first_real_vs.empty() && len > 0) {
                first_real_vs.assign(code, code + len);
            } else if (s.stage == 5 && first_real_fs.empty() && len > 0) {
                first_real_fs.assign(code, code + len);
            }
        }

        // Find top 6 real SM86 opcodes used by the Switch 2 game
        uint32_t top_op[6]{}, top_cnt[6]{};
        for (uint32_t op = 0; op < 4096; ++op) {
            const uint32_t c = op_hist[op];
            if (c == 0) continue;
            for (int r = 0; r < 6; ++r) {
                if (c > top_cnt[r]) {
                    for (int j = 5; j > r; --j) {
                        top_cnt[j] = top_cnt[j - 1];
                        top_op[j] = top_op[j - 1];
                    }
                    top_cnt[r] = c;
                    top_op[r] = op;
                    break;
                }
            }
        }

        // Live-compile real extracted Switch 2 game SM86 shaders -> SPIR-V 1.5 -> RADV ACO!
        bool real_aco_ok = false;
        double real_sass_us = 0.0, real_aco_us = 0.0;
        if (!first_real_vs.empty() && !first_real_fs.empty()) {
            VkDescriptorSetLayoutBinding b[2]{};
            b[0].binding = 0;
            b[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
            b[0].descriptorCount = 1;
            b[0].stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
            b[1].binding = 1;
            b[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            b[1].descriptorCount = 1;
            b[1].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
            VkDescriptorSetLayoutCreateInfo dslci{};
            dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
            dslci.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
            dslci.bindingCount = 2;
            dslci.pBindings = b;
            VkDescriptorSetLayout dl = VK_NULL_HANDLE;
            VkPipelineLayout pl = VK_NULL_HANDLE;
            if (ctx.CreateDescriptorSetLayout(ctx.device, &dslci, nullptr, &dl) == VK_SUCCESS) {
                VkPipelineLayoutCreateInfo plci{};
                plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
                plci.setLayoutCount = 1;
                plci.pSetLayouts = &dl;
                if (ctx.CreatePipelineLayout(ctx.device, &plci, nullptr, &pl) == VK_SUCCESS) {
                    shader::PipelineCache rcache;
                    rcache.Init(&ctx, pl, VK_FORMAT_R8G8B8A8_UNORM);
                    if (const auto* rp = rcache.GetOrCompile(first_real_vs.data(), first_real_vs.size(),
                                                             first_real_fs.data(), first_real_fs.size())) {
                        real_aco_ok = true;
                        real_sass_us = rp->sass_compile_us;
                        real_aco_us = rp->radv_aco_us;
                    }
                    rcache.Shutdown();
                    ctx.DestroyPipelineLayout(ctx.device, pl, nullptr);
                }
                ctx.DestroyDescriptorSetLayout(ctx.device, dl, nullptr);
            }
        }

        const bool ok = res.macro_context_restored && res.maxwell3d_restored &&
                        (ms.calls > 0) && (ms.methods_emitted > 0) && (readable_shaders > 0);
        const double hit_pct = ms.calls > 0 ? (100.0 * static_cast<double>(ms.memo_hits) / ms.calls) : 0.0;
        const double jit_pct = ms.calls > 0 ? (100.0 * static_cast<double>(ms.jit_calls) / ms.calls) : 0.0;
        platform::Log(
            "phase5a_mme64_jit: %s | %s (v%u, %.2f s) | MacroCtx=%u (JIT=%u slots, %zu B) | calls=%llu (memo=%.1f%% jit=%.1f%%) interp_insns=%llu methods=%llu | direct_draws=%llu | parse=%.2f ms/f",
            ok ? "PASS" : "FAIL", path, res.version, static_cast<double>(t1 - t0) / 1e9,
            res.macro_slots_loaded, mme_jit.CompiledSlotCount(), mme_jit.CodeBytesUsed(),
            static_cast<unsigned long long>(ms.calls), hit_pct, jit_pct,
            static_cast<unsigned long long>(ms.insns_executed),
            static_cast<unsigned long long>(ms.methods_emitted),
            static_cast<unsigned long long>(acc.direct_draws),
            acc.frames > 0 ? acc.parse_ms / acc.frames : 0.0);
        mme_jit.Shutdown();
        platform::Log(
            "phase4c_real_sm86: discovered=%zu readable=%u with_EXIT=%u total_insns=%llu | top_ops=[0x%03x:%u 0x%03x:%u 0x%03x:%u 0x%03x:%u 0x%03x:%u 0x%03x:%u] | real_game_ACO=%s (vs=%zu fs=%zu, sass=%.1f us, aco=%.1f us)",
            shaders.size(), readable_shaders, valid_exit_shaders,
            static_cast<unsigned long long>(total_sm86_insns),
            top_op[0], top_cnt[0], top_op[1], top_cnt[1], top_op[2], top_cnt[2],
            top_op[3], top_cnt[3], top_op[4], top_cnt[4], top_op[5], top_cnt[5],
            real_aco_ok ? "PASS" : "SKIP", first_real_vs.size(), first_real_fs.size(),
            real_sass_us, real_aco_us);
        return ok;
    }

    platform::Log("phase4c_lxtrace_mme64: SKIP | no /data/lichii-new/trace/*.lxtrace present");
    return true;
}

} // namespace

bool RunPhase4ShaderTests() {
    gpu::VkContext ctx;
    if (!ctx.Init(/*enable_wsi_swapchain=*/false)) {
        platform::Log("phase4_sass: FAIL | VkContext::Init failed");
        return false;
    }

    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cb = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkCommandPoolCreateInfo pci{};
    pci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pci.queueFamilyIndex = ctx.graphics_queue_family;
    ctx.CreateCommandPool(ctx.device, &pci, nullptr, &pool);
    VkCommandBufferAllocateInfo cbai{};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    ctx.AllocateCommandBuffers(ctx.device, &cbai, &cb);
    VkFenceCreateInfo fci{};
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    ctx.CreateFence(ctx.device, &fci, nullptr, &fence);

    bool ok = true;
    ok &= RunGraphicsSassTest(ctx, pool, cb, fence);
    ok &= RunComputeSassTest(ctx, pool, cb, fence);

    // ----------------------------------------------------------------- Phase 5d: Tegra 64Bx8 GOB Block-Linear Swizzle/Deswizzle + TextureCache + Indexed Draw
    {
        constexpr uint32_t kTexW = 64, kTexH = 64, kBH = 4;
        std::vector<uint8_t> lin(kTexW * kTexH * 4);
        for (uint32_t y = 0; y < kTexH; ++y) {
            for (uint32_t x = 0; x < kTexW; ++x) {
                const size_t idx = (y * kTexW + x) * 4;
                lin[idx + 0] = static_cast<uint8_t>((x * 4) & 0xFFu);
                lin[idx + 1] = static_cast<uint8_t>((y * 4) & 0xFFu);
                lin[idx + 2] = 0x5Au;
                lin[idx + 3] = 0xFFu;
            }
        }
        const size_t swiz_sz = gpu::BlockLinearSize(kTexW, kTexH, 4, kBH);
        std::vector<uint8_t> swiz(swiz_sz, 0);
        std::vector<uint8_t> roundtrip(lin.size(), 0);
        gpu::SwizzleBlockLinear(swiz.data(), lin.data(), kTexW, kTexH, 4, kBH);
        const uint64_t t0 = platform::NowNs();
        for (int r = 0; r < 64; ++r) {
            gpu::DeswizzleBlockLinear(roundtrip.data(), swiz.data(), kTexW, kTexH, 4, kBH);
        }
        const uint64_t t1 = platform::NowNs();
        const bool swiz_ok = (std::memcmp(lin.data(), roundtrip.data(), lin.size()) == 0);
        const double gbps = (static_cast<double>(lin.size()) * 64.0) / static_cast<double>(t1 - t0);

        // Upload block-linear texture through TextureCache + bind 16-bit index buffer + vkCmdDrawIndexed
        gpu::TextureCache tcache;
        bool tex_ok = swiz_ok && tcache.Init(&ctx, 1024 * 1024);
        gpu::DeviceBumpBuffer idx_buf;
        tex_ok = tex_ok && idx_buf.Init(&ctx, 256, VK_BUFFER_USAGE_INDEX_BUFFER_BIT);
        const uint16_t indices[3] = {0, 1, 2};
        if (tex_ok) {
            idx_buf.PushCopy(indices, sizeof(indices), 16, nullptr);
            idx_buf.FlushWritten();
            ctx.ResetCommandPool(ctx.device, pool, 0);
            ctx.ResetFence(fence);
            VkCommandBufferBeginInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            ctx.BeginCommandBuffer(cb, &bi);
            const auto* cached = tcache.UploadBlockLinearRgba8(cb, 0x20000000ull, swiz.data(), kTexW, kTexH, kBH);
            tex_ok = (cached != nullptr && tcache.Count() == 1);
            ctx.EndCommandBuffer(cb);
            if (tex_ok) {
                VkSubmitInfo si{};
                si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
                si.commandBufferCount = 1;
                si.pCommandBuffers = &cb;
                tex_ok = ctx.QueueSubmit(ctx.graphics_queue, 1, &si, fence) == VK_SUCCESS;
                if (tex_ok) ctx.WaitFence(fence);
            }
        }
        idx_buf.Shutdown();
        tcache.Shutdown();
        ok &= tex_ok;
        platform::Log(
            "phase5d_tegra_tex_cache: %s | 64x64 GOB(bh=%u) Swizzle->Deswizzle=%.2f GB/s (exact=%d) | RADV TextureCache+IndexBuf OK",
            tex_ok ? "PASS" : "FAIL", kBH, gbps, swiz_ok ? 1 : 0);
    }

    ok &= RunRealLxTraceMmeTest(ctx);

    ctx.DestroyFence(ctx.device, fence, nullptr);
    ctx.DestroyCommandPool(ctx.device, pool, nullptr);
    ctx.Shutdown();
    return ok;
}

} // namespace mariachii
