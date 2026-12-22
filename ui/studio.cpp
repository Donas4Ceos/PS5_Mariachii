// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "ui/studio.h"
#include "platform/ps5/log.h"
#include "ui/assets.h"
#include "ui/generated/studio_shaders.h"
#include "ui/generated/ui_shaders_spv.h"
#include "ui/ui_renderer.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <zstd.h>

namespace mariachii::ui {
namespace {
constexpr uint32_t kAtlas = UiRenderer::kMaxTextures - 1;
constexpr auto kStages = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
constexpr const char* kModels[]{"dual.m3d.zst", "joy.m3d.zst", "pro.m3d.zst"};
struct Rotation {
    float x = 0, y = 0, z = 0, w = 1;
    Rotation operator*(const Rotation& q) const {
        return {w * q.x + x * q.w + y * q.z - z * q.y, w * q.y - x * q.z + y * q.w + z * q.x,
                w * q.z + x * q.y - y * q.x + z * q.w, w * q.w - x * q.x - y * q.y - z * q.z};
    }
    static Rotation Axis(float a, float b, float c) {
        float angle = std::sqrt(a * a + b * b + c * c);
        if (angle < 1e-7f) return {};
        const float s = std::sin(angle * .5f) / angle;
        return {a * s, b * s, c * s, std::cos(angle * .5f)};
    }
    static Rotation View(const StudioView& v) {
        return Axis(0, v.yaw, 0) * Axis(v.pitch, 0, 0) * Axis(0, 0, v.roll);
    }
    template <class V> V Apply(V v) const {
        const Rotation r = (*this) * Rotation{v.x, v.y, v.z, 0} * Rotation{-x, -y, -z, w};
        return {r.x, r.y, r.z};
    }
};
struct Push {
    Rotation rotation;
    float offset[4], view[4], tables[4], tint[4], emission[4];
};
static_assert(sizeof(Push) == 96);
VkShaderModule Shader(gpu::VkContext& vk, const uint32_t* ptr, size_t n) {
    VkShaderModuleCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    ci.codeSize = n;
    ci.pCode = ptr;
    VkShaderModule module{};
    return vk.CreateShaderModule(vk.device, &ci, nullptr, &module) == VK_SUCCESS ? module : VK_NULL_HANDLE;
}
} // namespace

bool StudioRenderer::Load(UiRenderer& ui, uint32_t model) {
    if (model > 2) return false;
    std::vector<uint8_t> packed;
    if (!ReadAsset(kModels[model], packed)) return false;
    const auto unpacked = ZSTD_getFrameContentSize(packed.data(), packed.size());
    if (unpacked < sizeof(Header) || unpacked > 48ull * 1024 * 1024) return false;
    std::vector<uint8_t> raw(static_cast<size_t>(unpacked));
    if (ZSTD_decompress(raw.data(), raw.size(), packed.data(), packed.size()) != unpacked) return false;
    Header h{};
    std::memcpy(&h, raw.data(), sizeof(h));
    if (h.magic != 0x3444334Du || h.version != 4 || h.tile != 192 || !h.rows || h.rows > 3264 || h.rows % 192 ||
        !h.joints || h.joints > 32 || !h.parts || h.parts > 384 || !h.vertices || h.vertices > 800000 ||
        !h.indices || h.indices > 6000000 || !(h.height >= 80 && h.height <= 160 && h.fov >= 4 && h.fov <= 40))
        return false;
    const size_t meta = sizeof(h) + sizeof(Joint) * h.joints + sizeof(Part) * h.parts;
    const size_t vbytes = h.vertices * 20ull;
    const size_t geom = vbytes + h.indices * 4ull;
    if (meta + geom + 1920ull * h.rows * 4u != raw.size()) return false;
    std::vector<Joint> joints(h.joints);
    std::vector<Part> parts(h.parts);
    std::memcpy(joints.data(), raw.data() + sizeof(h), sizeof(Joint) * h.joints);
    std::memcpy(parts.data(), raw.data() + sizeof(h) + sizeof(Joint) * h.joints, sizeof(Part) * h.parts);
    for (const auto& j : joints) {
        if (j.index < -1 || j.index >= 32 || j.kind < 0 || j.kind > 3 || j.id[15] || j.name[23]) return false;
    }
    const auto tiles = static_cast<int32_t>(h.rows / h.tile * 10);
    for (const auto& p : parts) {
        if (p.first >= h.indices || p.count > h.indices - p.first || p.count % 3 || p.joint < -1 ||
            p.joint >= static_cast<int32_t>(h.joints) || p.map < -1 || p.map >= tiles || p.unlit > 1 ||
            (!p.unlit && (p.light < 0 || p.light >= tiles - 1)))
            return false;
    }
    for (uint32_t i = 0; i < h.indices; ++i) {
        uint32_t idx;
        std::memcpy(&idx, raw.data() + meta + vbytes + i * 4u, 4);
        if (idx >= h.vertices) return false;
    }
    ui.WaitIdle();
    active_ = -1;
    geometry_.Shutdown();
    if (!geometry_.Init(ui.ctx_, geom, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT))
        return false;
    uint64_t gpu = 0;
    if (!geometry_.PushCopy(raw.data() + meta, geom, 16, &gpu)) return false;
    geometry_.FlushWritten();
    if (!ui.UploadTexture(kAtlas, raw.data() + meta + geom, 1920, h.rows, VK_FORMAT_R8G8B8A8_UNORM))
        return false;
    header_ = h;
    joints_ = std::move(joints);
    parts_ = std::move(parts);
    active_ = static_cast<int32_t>(model);
    platform::Log("ui_3d: model=%u controls=%u triangles=%u samples=%u", model, h.joints, h.indices / 3,
                  static_cast<unsigned>(samples_));
    return true;
}

bool StudioRenderer::Image(gpu::VkContext& vk, Target& t, bool depth) {
    const VkFormat fmt = depth ? VK_FORMAT_D32_SFLOAT : vk.swapchain_format;
    VkImageCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ci.imageType = VK_IMAGE_TYPE_2D;
    ci.format = fmt;
    ci.extent = {vk.swapchain_extent.width, vk.swapchain_extent.height, 1};
    ci.mipLevels = ci.arrayLayers = 1;
    ci.samples = samples_;
    ci.tiling = VK_IMAGE_TILING_OPTIMAL;
    ci.usage = depth ? VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT : VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    if (vk.CreateImage(vk.device, &ci, nullptr, &t.image) != VK_SUCCESS) return false;
    VkMemoryRequirements req{};
    vk.GetImageMemoryRequirements(vk.device, t.image, &req);
    auto mt = vk.FindMemoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (mt == UINT32_MAX) mt = vk.FindMemoryType(req.memoryTypeBits, 0);
    if (mt == UINT32_MAX) return false;
    VkMemoryAllocateInfo alloc{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, req.size, mt};
    if (vk.AllocateMemory(vk.device, &alloc, nullptr, &t.mem) != VK_SUCCESS ||
        vk.BindImageMemory(vk.device, t.image, t.mem, 0) != VK_SUCCESS)
        return false;
    VkImageViewCreateInfo iv{};
    iv.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    iv.image = t.image;
    iv.viewType = VK_IMAGE_VIEW_TYPE_2D;
    iv.format = fmt;
    iv.subresourceRange = {depth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    return vk.CreateImageView(vk.device, &iv, nullptr, &t.view) == VK_SUCCESS;
}

void StudioRenderer::ResetTargets(gpu::VkContext& vk) {
    for (auto* array : {depth_, color_})
        for (uint32_t i = 0; i < kFrames; i++) {
            auto& t = array[i];
            if (t.view) vk.DestroyImageView(vk.device, t.view, nullptr);
            if (t.image) vk.DestroyImage(vk.device, t.image, nullptr);
            if (t.mem) vk.FreeMemory(vk.device, t.mem, nullptr);
            t = {};
        }
}

void StudioRenderer::Release(UiRenderer& ui) {
    if (!ui.ctx_) return;
    ui.WaitIdle();
    auto& vk = *ui.ctx_;
    geometry_.Shutdown();
    if (studio_) vk.DestroyPipeline(vk.device, studio_, nullptr);
    if (backdrop_) vk.DestroyPipeline(vk.device, backdrop_, nullptr);
    if (layout_) vk.DestroyPipelineLayout(vk.device, layout_, nullptr);
    layout_ = {};
    studio_ = {};
    backdrop_ = {};
    ResetTargets(vk);
    ui.ReleaseImage(kAtlas);
    joints_.clear();
    parts_.clear();
    active_ = -1;
}

bool StudioRenderer::Setup(UiRenderer& ui) {
    static_assert(kFrames == UiRenderer::kFrameSlots);
    auto& vk = *ui.ctx_;
    const auto& limits = vk.props.limits;
    const auto supported = limits.framebufferColorSampleCounts & limits.framebufferDepthSampleCounts;
    bool ready = false;
    for (auto n : {VK_SAMPLE_COUNT_4_BIT, VK_SAMPLE_COUNT_2_BIT, VK_SAMPLE_COUNT_1_BIT}) {
        if (!(supported & n)) continue;
        samples_ = n;
        ready = true;
        for (uint32_t i = 0; i < kFrames; ++i) {
            if (!Image(vk, depth_[i], true) || (n != VK_SAMPLE_COUNT_1_BIT && !Image(vk, color_[i], false))) {
                ready = false;
                break;
            }
        }
        if (ready) break;
        ResetTargets(vk);
    }
    if (!ready) return false;
    VkPushConstantRange range{kStages, 0, sizeof(Push)};
    VkPipelineLayoutCreateInfo lc{};
    lc.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    lc.setLayoutCount = 1;
    lc.pSetLayouts = &ui.dsl_;
    lc.pushConstantRangeCount = 1;
    lc.pPushConstantRanges = &range;
    if (vk.CreatePipelineLayout(vk.device, &lc, nullptr, &layout_) != VK_SUCCESS) return false;
    VkPipelineRenderingCreateInfo formats{};
    formats.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    formats.colorAttachmentCount = 1;
    formats.pColorAttachmentFormats = &vk.swapchain_format;
    formats.depthAttachmentFormat = VK_FORMAT_D32_SFLOAT;
    VkVertexInputBindingDescription stream{0, 20, VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription attrs[] = {{0, 0, VK_FORMAT_R16G16B16A16_SNORM, 0},
                                                 {1, 0, VK_FORMAT_R16G16B16A16_SNORM, 8},
                                                 {2, 0, VK_FORMAT_R16G16_SFLOAT, 16}};
    const VkDynamicState states[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dyn{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, nullptr, 0, 2,
                                         states};
    for (bool model : {false, true}) {
        const VkShaderModule vs = model ? Shader(vk, gen::kStudioVS, sizeof(gen::kStudioVS))
                                        : Shader(vk, gen::kUiBgVertSpv, sizeof(gen::kUiBgVertSpv));
        const VkShaderModule fs = model ? Shader(vk, gen::kStudioFS, sizeof(gen::kStudioFS))
                                        : Shader(vk, gen::kStudioBackFS, sizeof(gen::kStudioBackFS));
        VkPipelineShaderStageCreateInfo stage[2]{};
        for (int i = 0; i < 2; i++) {
            stage[i].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            stage[i].stage = i ? VK_SHADER_STAGE_FRAGMENT_BIT : VK_SHADER_STAGE_VERTEX_BIT;
            stage[i].module = i ? fs : vs;
            stage[i].pName = "main";
        }
        VkPipelineVertexInputStateCreateInfo vi{};
        vi.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
        if (model) {
            vi.vertexBindingDescriptionCount = 1;
            vi.pVertexBindingDescriptions = &stream;
            vi.vertexAttributeDescriptionCount = 3;
            vi.pVertexAttributeDescriptions = attrs;
        }
        VkPipelineInputAssemblyStateCreateInfo ia{};
        ia.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
        ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        VkPipelineViewportStateCreateInfo vp{};
        vp.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
        vp.viewportCount = vp.scissorCount = 1;
        VkPipelineRasterizationStateCreateInfo rs{};
        rs.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
        rs.lineWidth = 1.f;
        rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        rs.cullMode = model ? VK_CULL_MODE_BACK_BIT : VK_CULL_MODE_NONE;
        VkPipelineMultisampleStateCreateInfo ms{};
        ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
        ms.rasterizationSamples = samples_;
        VkPipelineDepthStencilStateCreateInfo ds{};
        ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
        ds.depthTestEnable = ds.depthWriteEnable = model;
        ds.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
        VkPipelineColorBlendAttachmentState blend{};
        blend.colorWriteMask = 15;
        blend.blendEnable = model;
        blend.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
        blend.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        blend.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        blend.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        VkPipelineColorBlendStateCreateInfo cb{};
        cb.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
        cb.attachmentCount = 1;
        cb.pAttachments = &blend;
        VkGraphicsPipelineCreateInfo gp{};
        gp.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        gp.pNext = &formats;
        gp.stageCount = 2;
        gp.pStages = stage;
        gp.pVertexInputState = &vi;
        gp.pInputAssemblyState = &ia;
        gp.pViewportState = &vp;
        gp.pRasterizationState = &rs;
        gp.pMultisampleState = &ms;
        gp.pDepthStencilState = &ds;
        gp.pColorBlendState = &cb;
        gp.pDynamicState = &dyn;
        gp.layout = layout_;
        const bool ok = vs && fs &&
                        vk.CreateGraphicsPipelines(vk.device, VK_NULL_HANDLE, 1, &gp, nullptr,
                                                   model ? &studio_ : &backdrop_) == VK_SUCCESS;
        if (vs) vk.DestroyShaderModule(vk.device, vs, nullptr);
        if (fs) vk.DestroyShaderModule(vk.device, fs, nullptr);
        if (!ok) return false;
    }
    return true;
}
bool StudioRenderer::Prepare(UiRenderer& ui, const StudioView& v) {
    if (!ui.ctx_ || v.model > 2) return false;
    if ((!studio_ && !Setup(ui)) || (active_ != static_cast<int>(v.model) && !Load(ui, v.model))) {
        platform::Log("ui_3d: could not load model %u", v.model);
        Release(ui);
        return false;
    }
    view_ = v;
    view_.finish = std::min(view_.finish, 7u);
    view_.zoom = std::clamp(view_.zoom, .52f, 2.7f);
    return true;
}

const char* StudioRenderer::ButtonName(uint32_t i) const {
    return i < joints_.size() ? joints_[i].name : "";
}
int32_t StudioRenderer::InputIndex(uint32_t i) const {
    return i < joints_.size() ? joints_[i].index : -1;
}
void StudioRenderer::Point(uint32_t i, float& x, float& y) const {
    x = view_.center_x;
    y = view_.center_y;
    if (i >= joints_.size()) return;
    const Vec p = Rotation::View(view_).Apply(joints_[i].point);
    const float scale = view_.height * view_.zoom / header_.height;
    const float inv = scale * std::tan(header_.fov * .00872664626f) / 540.f;
    x += p.x * scale / (1 - p.z * inv);
    y -= p.y * scale / (1 - p.z * inv);
}

void StudioRenderer::Record(UiRenderer& ui, VkCommandBuffer cb, uint32_t slot, VkImageView target) {
    auto& vk = *ui.ctx_;
    const auto size = vk.swapchain_extent;
    const bool msaa = samples_ != VK_SAMPLE_COUNT_1_BIT;
    VkImageMemoryBarrier barriers[2]{};
    for (int i = 0; i < (msaa ? 2 : 1); i++) {
        auto& b = barriers[i];
        b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b.dstAccessMask =
            i ? VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT
              : (VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT);
        b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        b.newLayout =
            i ? VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL : VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = i ? color_[slot].image : depth_[slot].image;
        b.subresourceRange = {i ? VK_IMAGE_ASPECT_COLOR_BIT : VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
    }
    vk.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                          VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                              VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT |
                              VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                          0, 0, nullptr, 0, nullptr, msaa ? 2 : 1, barriers);
    VkRenderingAttachmentInfo depth{}, color{};
    color.sType = depth.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    depth.imageView = depth_[slot].view;
    depth.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    depth.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    depth.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    depth.clearValue.depthStencil.depth = 1;
    color.imageView = msaa ? color_[slot].view : target;
    color.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    color.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    color.storeOp = msaa ? VK_ATTACHMENT_STORE_OP_DONT_CARE : VK_ATTACHMENT_STORE_OP_STORE;
    if (msaa) {
        color.resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
        color.resolveImageView = target;
        color.resolveImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    }
    VkRenderingInfo ri{};
    ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
    ri.renderArea = {{0, 0}, size};
    ri.layerCount = 1;
    ri.colorAttachmentCount = 1;
    ri.pColorAttachments = &color;
    ri.pDepthAttachment = &depth;
    vk.CmdBeginRendering(cb, &ri);
    VkViewport vp{0, 0, static_cast<float>(size.width), static_cast<float>(size.height), 0, 1};
    vk.CmdSetViewport(cb, 0, 1, &vp);
    vk.CmdSetScissor(cb, 0, 1, &ri.renderArea);
    const float scale = view_.height * view_.zoom / header_.height;
    const float ground[8] = {view_.center_x / 1920.f,
                             (view_.center_y + .544f * view_.height * view_.zoom) / 1080.f,
                             (view_.model == 1 ? 53.f : 75.f) * scale / 1920.f,
                             .052f,
                             view_.dark ? 1.f : 0.f,
                             0,
                             0,
                             0};
    vk.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, backdrop_);
    vk.CmdPushConstants(cb, layout_, kStages, 0, sizeof(ground), ground);
    vk.CmdDraw(cb, 3, 1, 0, 0);
    vk.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, studio_);
    const VkBuffer geom = geometry_.Handle();
    const VkDeviceSize off = 0;
    vk.CmdBindVertexBuffers(cb, 0, 1, &geom, &off);
    vk.CmdBindIndexBuffer(cb, geom, header_.vertices * 20ull, VK_INDEX_TYPE_UINT32);
    vk.CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, layout_, 0, 1, &ui.desc_sets_[slot][kAtlas],
                             0, nullptr);
    const Rotation camera = Rotation::View(view_);
    const uint32_t finish = view_.finish;
    const auto pressure = [&](int32_t i) {
        if (i < 0) return 0.f;
        auto n = view_.by_joint ? i : joints_[i].index;
        return n >= 0 && n < 32 ? std::clamp(view_.pressure[n], 0.f, 1.f) : 0.f;
    };
    float directions[4]{};
    bool rock_focus = false;
    for (uint32_t i = 0; i < joints_.size(); i++) {
        auto idx = joints_[i].index;
        if (idx >= 12 && idx < 16) {
            directions[idx - 12] = pressure(i);
            rock_focus |= static_cast<int32_t>(i) == view_.highlight;
        }
    }
    for (const auto& part : parts_) {
        // The mesh stores six factory paints. Apply earned finishes only to
        // parts that change color between paints, preserving labels and rubber.
        const auto swatch = finish < 6 ? finish : 0;
        Vec c = part.color[swatch], e = part.glow[swatch];
        float coating = 0;
        if (finish >= 6) {
            const Vec b = part.color[1], a = part.color[2];
            const float difference = std::abs(c.x - b.x) + std::abs(c.y - b.y) + std::abs(c.z - b.z)
                                   + std::abs(c.x - a.x) + std::abs(c.y - a.y) + std::abs(c.z - a.z);
            if (difference > .04f) {
                coating = finish == 6 ? 1.f : 2.f;
                const float l = std::clamp(std::max({c.x, c.y, c.z, a.x, a.y, a.z}), .16f, 1.f);
                c = {l, l, l};
            }
        }
        Push pc{camera,
                {0, 0, 0, 0},
                {view_.center_x, view_.center_y, scale, scale * std::tan(header_.fov * .00872664626f) / 540.f},
                {static_cast<float>(part.light), static_cast<float>(part.map), static_cast<float>(part.unlit),
                 part.grain},
                {c.x, c.y, c.z, part.alpha},
                {e.x, e.y, e.z, coating}};
        if (part.joint >= 0) {
            const auto& j = joints_[part.joint];
            float t = pressure(part.joint);
            bool focus = part.joint == view_.highlight;
            Rotation r;
            if (j.kind == 3) {
                const float p = (directions[1] - directions[0]) * .14f,
                            q = (directions[3] - directions[2]) * .14f;
                r = Rotation::Axis(p, q, 0);
                t = std::max(std::abs(p), std::abs(q)) / .14f;
                focus = rock_focus;
            } else {
                const unsigned s = j.index == 11 ? 2u : 0u;
                const float amt[3] = {j.kind == 1 ? view_.sticks[s + 1] : t, j.kind == 1 ? view_.sticks[s] : t,
                                      t};
                for (int k = 0; k < 3; k++) {
                    Vec a = j.axis[k];
                    r = r * Rotation::Axis(a.x * amt[k], a.y * amt[k], a.z * amt[k]);
                }
            }
            const Vec a = r.Apply(j.pivot);
            const auto delta =
                camera.Apply(Vec{j.pivot.x - a.x + j.travel.x * t, j.pivot.y - a.y + j.travel.y * t,
                                 j.pivot.z - a.z + j.travel.z * t});
            pc.rotation = camera * r;
            pc.offset[0] = delta.x;
            pc.offset[1] = delta.y;
            pc.offset[2] = delta.z;
            pc.offset[3] = t * .57f + (focus ? .26f : 0.f);
        }
        vk.CmdPushConstants(cb, layout_, kStages, 0, sizeof(pc), &pc);
        vk.CmdDrawIndexed(cb, part.count, 1, part.first, 0, 0);
    }
    vk.CmdEndRendering(cb);
    VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                            VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT};
    vk.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                          VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, 0, 1, &barrier, 0, nullptr, 0,
                          nullptr);
}
} // namespace mariachii::ui
