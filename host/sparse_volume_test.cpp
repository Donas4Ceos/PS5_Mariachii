// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only
#include "gpu/gmmu_table.h"
#include "gpu/parallel_recorder.h"
#include "gpu/tegra_swizzle.h"
#include "gpu/texture_cache.h"
#include "gpu/vk_context.h"

namespace mariachii::gpu {
struct TextureWorkspaceTest {
    static bool Recycle(TextureCache& cache) {
        const auto bytes = cache.astc_scratch_bytes_;
        const auto decoder = cache.astc_pipe_;
        const auto encoder = cache.bc3_pipe_;
        if (!decoder || !encoder || !bytes) return false;
        cache.ResetStagingForSlot(1);
        const auto start = cache.astc_desc_buf_.UsedBytes();
        if (!cache.ReleaseUnusedAstcWorkspace() || cache.ReleaseUnusedAstcWorkspace() ||
            cache.astc_scratch_mem_ || cache.bc3_scratch_mem_ || cache.astc_scratch_bytes_) return false;
        if (!cache.ClaimAstcWorkspace() || !cache.astc_scratch_view_ || !cache.bc3_scratch_va_ ||
            cache.astc_scratch_bytes_ != bytes || cache.astc_desc_buf_.UsedBytes() != start ||
            decoder != cache.astc_pipe_ || encoder != cache.bc3_pipe_) return false;
        cache.ResetStagingForSlot(0);
        return !cache.ReleaseUnusedAstcWorkspace() && cache.ClaimAstcWorkspace() &&
               cache.astc_scratch_bytes_ == bytes;
    }
};

bool ParallelRecorder::TransferTextureHistory(VkImage, const ImageHistory&, TextureHistoryTransfer,
                                              void*, bool, const uint8_t*) {
    return false;
}
} // namespace mariachii::gpu

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

namespace {

using namespace mariachii::gpu;

#define CHECK(cond, msg)                                                                  \
    do {                                                                                  \
        if (!(cond)) {                                                                    \
            std::fprintf(stderr, "sparse_volume_test FAIL (%s:%d): %s\n", __FILE__,       \
                         __LINE__, msg);                                                  \
            return 1;                                                                     \
        }                                                                                 \
    } while (0)

struct GuestMemFixture {
    std::vector<uint8_t> backing;
    GmmuTable gmmu;

    GuestMemFixture() : backing(32u << 20, 0u) {}

    static uint64_t TranslateSpan(uint64_t gpu_va, uint64_t* out_contig, void* user) {
        auto* self = static_cast<GuestMemFixture*>(user);
        return self->gmmu.TranslateSpan(gpu_va, out_contig);
    }
};

// Encodes a solid-color BC6H_UFLOAT Mode 3 (10-bit untransformed endpoints, 1 subset) 16-byte block.
void MakeBc6hSolidBlock(uint8_t out[16], uint32_t r10, uint32_t g10, uint32_t b10) {
    const uint64_t r = r10 & 0x3FFu;
    const uint64_t g = g10 & 0x3FFu;
    const uint64_t b = b10 & 0x3FFu;
    const uint64_t lo = 0x03ull | (r << 5) | (g << 15) | (b << 25) | (r << 35) | (g << 45) | ((b & 0x1FFull) << 55);
    const uint64_t hi = (b >> 9) & 1ull;
    std::memcpy(out, &lo, 8);
    std::memcpy(out + 8, &hi, 8);
}

// Encodes a solid-color BC1 (RGB565 c0 > c1, all selector bits 0) 8-byte block.
void MakeBc1SolidBlock(uint8_t out[8], uint16_t rgb565) {
    const uint16_t c0 = rgb565;
    const uint16_t c1 = 0x0000u;
    out[0] = static_cast<uint8_t>(c0 & 0xFFu);
    out[1] = static_cast<uint8_t>(c0 >> 8);
    out[2] = static_cast<uint8_t>(c1 & 0xFFu);
    out[3] = static_cast<uint8_t>(c1 >> 8);
    out[4] = out[5] = out[6] = out[7] = 0u;
}

inline uint32_t IntraGobSwitch2(uint32_t x, uint32_t y) {
    const uint32_t off = ((x & 32u) << 3) | ((y & 6u) << 5) | ((x & 16u) << 1) | ((y & 1u) << 4) | (x & 15u);
    const uint32_t diff = ((off >> 5) ^ (off >> 6)) & 1u;
    return off ^ (diff << 5) ^ (diff << 6);
}

// Swizzles a single block `(bx, by, z)` of size `bpb` (8 or 16) into a Switch 2 block-linear 3D brick
// starting at `(gx0, blk_y0, blk_z0)` where the brick holds `brick_gobs_x` contiguous GOB-blocks.
void WriteSwizzledBlockInBrick(uint8_t* brick, uint32_t brick_gobs_x, uint32_t gx0,
                               uint32_t blk_y0, uint32_t blk_z0,
                               const TegraMipLevelInfo& lvl, uint32_t bpb,
                               uint32_t bx, uint32_t by, uint32_t z, const uint8_t* block_bytes) {
    const uint32_t x_byte = bx * bpb;
    const uint32_t gx = x_byte / 64u;
    const uint32_t in_gob_x = x_byte & 63u;
    const uint32_t rows_per_blk = lvl.bh_gobs * 8u;
    const uint32_t blk_y = by / rows_per_blk;
    const uint32_t in_blk_y = by % rows_per_blk;
    const uint32_t gy = in_blk_y / 8u;
    const uint32_t in_gob_y = in_blk_y & 7u;
    const uint32_t blk_z = z / lvl.bd_gobs;
    const uint32_t lz = z % lvl.bd_gobs;
    if (gx < gx0 || gx >= gx0 + brick_gobs_x || blk_y != blk_y0 || blk_z != blk_z0) return;
    const size_t gob_block_bytes = static_cast<size_t>(lvl.bh_gobs) * lvl.bd_gobs * 512u;
    const size_t off = static_cast<size_t>(gx - gx0) * gob_block_bytes +
                       (static_cast<size_t>(lz) * lvl.bh_gobs + gy) * 512u +
                       IntraGobSwitch2(in_gob_x, in_gob_y);
    std::memcpy(brick + off, block_bytes, bpb);
}

// Builds a self-contained SPIR-V 1.3 compute shader:
//   layout(local_size_x = 1) in;
//   layout(set = 0, binding = 0) uniform sampler3D u_vol;
//   layout(set = 0, binding = 1) buffer Buf { vec4 coords[8]; vec4 results[8]; } buf;
//   void main() {
//       uint i = gl_GlobalInvocationID.x;
//       vec4 c = buf.coords[i];
//       buf.results[i] = textureLod(u_vol, c.xyz, c.w);
//   }
std::vector<uint32_t> BuildSample3DComputeSpv() {
    std::vector<uint32_t> spv;
    auto push = [&](uint16_t op, std::initializer_list<uint32_t> args) {
        spv.push_back((static_cast<uint32_t>(args.size() + 1u) << 16) | op);
        for (uint32_t a : args) spv.push_back(a);
    };

    // IDs
    enum : uint32_t {
        idVoid = 1,
        idFnType,
        idU32,
        idS32,
        idF32,
        idVec3,
        idVec4,
        idUVec3,
        idImg3D,
        idSampImg3D,
        idPtrUniformSampImg,
        idVarVol,
        idConst8,
        idArrVec4,
        idStructBuf,
        idPtrStorageStruct,
        idVarBuf,
        idPtrInputUVec3,
        idVarGid,
        idPtrStorageVec4,
        idPtrInputU32,
        idConstU0,
        idConstS0,
        idConstS1,
        idMain,
        idEntry,
        idGidXPtr,
        idIdx,
        idCoordPtr,
        idCoord,
        idUvw,
        idLod,
        idLoadedVol,
        idSampled,
        idOutPtr,
        idBound
    };

    spv.push_back(0x07230203u); // Magic
    spv.push_back(0x00010300u); // SPIR-V 1.3
    spv.push_back(0u);          // Generator
    spv.push_back(idBound);     // Bound
    spv.push_back(0u);          // Schema

    push(17, {1});                     // OpCapability Shader
    push(14, {0, 1});                  // OpMemoryModel Logical GLSL450
    push(15, {5, idMain, 0x6E69616Du, 0u, idVarGid}); // OpEntryPoint GLCompute %main "main" %gid
    push(16, {idMain, 17, 1, 1, 1});   // OpExecutionMode %main LocalSize 1 1 1

    // Decorations
    push(71, {idVarGid, 11, 28});      // BuiltIn GlobalInvocationId
    push(71, {idVarVol, 34, 0});       // DescriptorSet 0
    push(71, {idVarVol, 33, 0});       // Binding 0
    push(71, {idArrVec4, 6, 16});      // ArrayStride 16
    push(71, {idStructBuf, 2});        // Block
    push(72, {idStructBuf, 0, 35, 0});   // MemberOffset 0
    push(72, {idStructBuf, 1, 35, 128}); // MemberOffset 128
    push(71, {idVarBuf, 34, 0});       // DescriptorSet 0
    push(71, {idVarBuf, 33, 1});       // Binding 1

    // Types & constants
    push(19, {idVoid});
    push(33, {idFnType, idVoid});
    push(21, {idU32, 32, 0});
    push(21, {idS32, 32, 1});
    push(22, {idF32, 32});
    push(23, {idVec3, idF32, 3});
    push(23, {idVec4, idF32, 4});
    push(23, {idUVec3, idU32, 3});
    push(25, {idImg3D, idF32, 2, 0, 0, 0, 1, 0}); // Dim=3D(2), Sampled=1, Format=Unknown
    push(27, {idSampImg3D, idImg3D});
    push(32, {idPtrUniformSampImg, 0, idSampImg3D});
    push(59, {idPtrUniformSampImg, idVarVol, 0});
    push(43, {idU32, idConst8, 8});
    push(28, {idArrVec4, idVec4, idConst8});
    push(30, {idStructBuf, idArrVec4, idArrVec4});
    push(32, {idPtrStorageStruct, 12, idStructBuf});
    push(59, {idPtrStorageStruct, idVarBuf, 12});
    push(32, {idPtrInputUVec3, 1, idUVec3});
    push(59, {idPtrInputUVec3, idVarGid, 1});
    push(32, {idPtrStorageVec4, 12, idVec4});
    push(32, {idPtrInputU32, 1, idU32});
    push(43, {idU32, idConstU0, 0});
    push(43, {idS32, idConstS0, 0});
    push(43, {idS32, idConstS1, 1});

    // Function main
    push(54, {idVoid, idMain, 0, idFnType});
    push(248, {idEntry});
    push(65, {idPtrInputU32, idGidXPtr, idVarGid, idConstU0});
    push(61, {idU32, idIdx, idGidXPtr});
    push(65, {idPtrStorageVec4, idCoordPtr, idVarBuf, idConstS0, idIdx});
    push(61, {idVec4, idCoord, idCoordPtr});
    push(79, {idVec3, idUvw, idCoord, idCoord, 0, 1, 2}); // OpVectorShuffle xyz
    push(81, {idF32, idLod, idCoord, 3});                // OpCompositeExtract w
    push(61, {idSampImg3D, idLoadedVol, idVarVol});
    push(88, {idVec4, idSampled, idLoadedVol, idUvw, 2, idLod}); // OpImageSampleExplicitLod Lod=0x2
    push(65, {idPtrStorageVec4, idOutPtr, idVarBuf, idConstS1, idIdx});
    push(62, {idOutPtr, idSampled});
    push(253, {}); // OpReturn
    push(56, {});  // OpFunctionEnd
    return spv;
}

struct SampleIo {
    float coords[8][4];
    float results[8][4];
};

struct SamplerRunner {
    VkContext* ctx = nullptr;
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VkShaderModule sm = VK_NULL_HANDLE;
    VkPipeline pipe = VK_NULL_HANDLE;
    VkDescriptorPool dpool = VK_NULL_HANDLE;
    VkDescriptorSet dset = VK_NULL_HANDLE;
    VkSampler sampler = VK_NULL_HANDLE;
    VkBuffer io_buf = VK_NULL_HANDLE;
    VkDeviceMemory io_mem = VK_NULL_HANDLE;
    SampleIo* io_ptr = nullptr;
    VkCommandPool cpool = VK_NULL_HANDLE;
    VkCommandBuffer cb = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;

    bool Init(VkContext* c) {
        ctx = c;
        VkDescriptorSetLayoutBinding b[2]{};
        b[0] = {0u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[1] = {1u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0u, 2u, b};
        if (ctx->CreateDescriptorSetLayout(ctx->device, &dslci, nullptr, &dsl) != VK_SUCCESS) return false;

        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0u, 1u, &dsl, 0u, nullptr};
        if (ctx->CreatePipelineLayout(ctx->device, &plci, nullptr, &pl) != VK_SUCCESS) return false;

        const auto spv = BuildSample3DComputeSpv();
        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0u,
                                      spv.size() * sizeof(uint32_t), spv.data()};
        if (ctx->CreateShaderModule(ctx->device, &smci, nullptr, &sm) != VK_SUCCESS) return false;

        VkComputePipelineCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0u,
                      VK_SHADER_STAGE_COMPUTE_BIT, sm, "main", nullptr};
        cpci.layout = pl;
        if (ctx->CreateComputePipelines(ctx->device, VK_NULL_HANDLE, 1u, &cpci, nullptr, &pipe) != VK_SUCCESS) return false;

        VkDescriptorPoolSize ps[2]{
            {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u},
            {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u},
        };
        VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0u, 1u, 2u, ps};
        if (ctx->CreateDescriptorPool(ctx->device, &dpci, nullptr, &dpool) != VK_SUCCESS) return false;

        VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dpool, 1u, &dsl};
        if (ctx->AllocateDescriptorSets(ctx->device, &dsai, &dset) != VK_SUCCESS) return false;

        VkSamplerCreateInfo sci{};
        sci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        sci.magFilter = VK_FILTER_NEAREST;
        sci.minFilter = VK_FILTER_NEAREST;
        sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.maxLod = VK_LOD_CLAMP_NONE;
        if (ctx->CreateSampler(ctx->device, &sci, nullptr, &sampler) != VK_SUCCESS) return false;

        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0u, sizeof(SampleIo),
                               VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_SHARING_MODE_EXCLUSIVE, 0u, nullptr};
        if (ctx->CreateBuffer(ctx->device, &bci, nullptr, &io_buf) != VK_SUCCESS) return false;
        VkMemoryRequirements req{};
        ctx->GetBufferMemoryRequirements(ctx->device, io_buf, &req);
        const uint32_t mt = ctx->FindMemoryType(
            req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (mt == UINT32_MAX) return false;
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, req.size, mt};
        if (ctx->AllocateMemory(ctx->device, &mai, nullptr, &io_mem) != VK_SUCCESS) return false;
        if (ctx->BindBufferMemory(ctx->device, io_buf, io_mem, 0u) != VK_SUCCESS) return false;
        void* p = nullptr;
        if (ctx->MapMemory(ctx->device, io_mem, 0u, sizeof(SampleIo), 0u, &p) != VK_SUCCESS || !p) return false;
        io_ptr = static_cast<SampleIo*>(p);

        VkCommandPoolCreateInfo cp{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr,
                                   VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, ctx->graphics_queue_family};
        if (ctx->CreateCommandPool(ctx->device, &cp, nullptr, &cpool) != VK_SUCCESS) return false;
        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr,
                                         cpool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1u};
        if (ctx->AllocateCommandBuffers(ctx->device, &cbai, &cb) != VK_SUCCESS) return false;
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, 0u};
        if (ctx->CreateFence(ctx->device, &fci, nullptr, &fence) != VK_SUCCESS) return false;
        return true;
    }

    bool BeginUpload() {
        ctx->ResetCommandPool(ctx->device, cpool, 0u);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr,
                                    VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
        return ctx->BeginCommandBuffer(cb, &bi) == VK_SUCCESS;
    }

    bool SubmitAndWait() {
        if (ctx->EndCommandBuffer(cb) != VK_SUCCESS) return false;
        ctx->ResetFence(fence);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0u, nullptr, nullptr, 1u, &cb, 0u, nullptr};
        ctx->LockQueue();
        const VkResult sr = ctx->QueueSubmit(ctx->graphics_queue, 1u, &si, fence);
        ctx->UnlockQueue();
        if (sr != VK_SUCCESS) return false;
        ctx->WaitFence(fence);
        return true;
    }

    bool Sample(VkImageView view, uint32_t count) {
        VkDescriptorImageInfo ii{sampler, view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkDescriptorBufferInfo bi{io_buf, 0u, sizeof(SampleIo)};
        VkWriteDescriptorSet w[2]{};
        w[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dset, 0u, 0u, 1u,
                VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &ii, nullptr, nullptr};
        w[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dset, 1u, 0u, 1u,
                VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bi, nullptr};
        ctx->UpdateDescriptorSets(ctx->device, 2u, w, 0u, nullptr);

        for (uint32_t i = 0u; i < 8u; ++i) {
            io_ptr->results[i][0] = io_ptr->results[i][1] = io_ptr->results[i][2] = io_ptr->results[i][3] = -99.0f;
        }
        if (!BeginUpload()) return false;
        ctx->CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        ctx->CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0u, 1u, &dset, 0u, nullptr);
        ctx->CmdDispatch(cb, count, 1u, 1u);
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                           VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT};
        ctx->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                                0u, 1u, &mb, 0u, nullptr, 0u, nullptr);
        return SubmitAndWait();
    }

    void Shutdown() {
        if (!ctx || !ctx->device) return;
        ctx->WaitDevice();
        if (fence) ctx->DestroyFence(ctx->device, fence, nullptr);
        if (cpool) ctx->DestroyCommandPool(ctx->device, cpool, nullptr);
        if (io_mem) {
            if (io_ptr) ctx->UnmapMemory(ctx->device, io_mem);
            ctx->FreeMemory(ctx->device, io_mem, nullptr);
        }
        if (io_buf) ctx->DestroyBuffer(ctx->device, io_buf, nullptr);
        if (sampler) ctx->DestroySampler(ctx->device, sampler, nullptr);
        if (dpool) ctx->DestroyDescriptorPool(ctx->device, dpool, nullptr);
        if (pipe) ctx->DestroyPipeline(ctx->device, pipe, nullptr);
        if (sm) ctx->DestroyShaderModule(ctx->device, sm, nullptr);
        if (pl) ctx->DestroyPipelineLayout(ctx->device, pl, nullptr);
        if (dsl) ctx->DestroyDescriptorSetLayout(ctx->device, dsl, nullptr);
    }
};

} // namespace

int main() {
    VkContext ctx{};
    if (!ctx.Init(false)) {
        std::fprintf(stderr, "sparse_volume_test: VkContext::Init failed\n");
        return 77;
    }
    std::printf("sparse_volume_test: dev=%s sparse3d=%d aliased=%d max3d=%u\n",
                ctx.props.deviceName, ctx.has_sparse_image_3d ? 1 : 0,
                ctx.has_sparse_aliased ? 1 : 0, ctx.max_image_dim_3d);
    CHECK(ctx.max_image_dim_3d >= 528u, "max_image_dim_3d < 528");

    TextureCache cache{};
    CHECK(cache.Init(&ctx, 16u << 20), "TextureCache::Init failed");
    CHECK(TextureWorkspaceTest::Recycle(cache), "failed to rebind unused decoder workspace");
    SamplerRunner runner{};
    CHECK(runner.Init(&ctx), "SamplerRunner::Init failed");

    GuestMemFixture gm{};
    auto set_sample = [&](uint32_t idx, uint32_t x, uint32_t y, uint32_t z,
                          uint32_t w, uint32_t h, uint32_t d, float lod = 0.0f) {
        runner.io_ptr->coords[idx][0] = (static_cast<float>(x) + 0.5f) / static_cast<float>(w);
        runner.io_ptr->coords[idx][1] = (static_cast<float>(y) + 0.5f) / static_cast<float>(h);
        runner.io_ptr->coords[idx][2] = (static_cast<float>(z) + 0.5f) / static_cast<float>(d);
        runner.io_ptr->coords[idx][3] = lod;
    };
    auto approx = [](float a, float b, float eps = 0.05f) { return std::fabs(a - b) <= eps; };

    // -------------------------------------------------------------------------
    // Test 1: Large sparse 3D BC6H_U16 (384x192x528, bh=2, bd=16, tws=2)
    //   - Origin tile offset=0 is UNMAPPED
    //   - Interior brick (tx=2, ty=1, tz=10) mapped with BC6H red + swizzled green block at (140, 76, 165)
    //   - Dynamic map of brick (tx=4, ty=2, tz=25) via NotifySparseRangesMapped -> BC6H blue
    //   - Dynamic unmap of brick 1 + brick 2 via InvalidateRanges -> reclaimed to 0 chunks
    // -------------------------------------------------------------------------
    {
        constexpr uint32_t kW = 384u, kH = 192u, kD = 528u;
        constexpr uint32_t kBh = 2u, kBd = 16u, kTws = 2u;
        constexpr uint32_t kTicFmtBc6hU = 0x11u;
        constexpr uint64_t kVolGva = 0x100000000ull;

        TegraMipLevelInfo mips[16]{};
        size_t stride = 0u;
        ComputeTegraMipLayout(kW, kH, kD, 4u, 4u, 16u, kBh, kBd, kTws, 1u, true, mips, &stride);
        const auto& l0 = mips[0];
        const size_t gob_blk = static_cast<size_t>(l0.bh_gobs) * l0.bd_gobs * 512u; // 16 KiB
        const uint32_t tiles_y = (l0.blocks_h + l0.bh_gobs * 8u - 1u) / (l0.bh_gobs * 8u);
        const auto brick_offset = [&](uint32_t tx, uint32_t ty, uint32_t tz) -> uint64_t {
            return l0.src_offset +
                   (static_cast<uint64_t>(tz) * tiles_y + ty) * l0.gobs_x * gob_blk +
                   static_cast<uint64_t>(tx) * 4u * gob_blk;
        };

        uint8_t bc6_red[16]{}, bc6_green[16]{}, bc6_blue[16]{};
        MakeBc6hSolidBlock(bc6_red, 496u, 0u, 0u);   // ~1.0303, 0, 0
        MakeBc6hSolidBlock(bc6_green, 0u, 496u, 0u); // 0, ~1.0303, 0
        MakeBc6hSolidBlock(bc6_blue, 0u, 0u, 496u);  // 0, 0, ~1.0303

        // Backing slot 1 (64 KiB) at cpu_va = 0x200000 -> brick (2, 1, 10) = texels [128..192)x[64..128)x[160..176)
        constexpr uint64_t kCpuBrick1 = 0x200000ull;
        uint8_t* b1 = gm.backing.data() + kCpuBrick1;
        for (size_t off = 0u; off < 65536u; off += 16u) std::memcpy(b1 + off, bc6_red, 16u);
        // Place exact Switch-2 swizzled green 4x4 block at texel (140..143, 76..79, z=165) -> block (35, 19, 165)
        WriteSwizzledBlockInBrick(b1, 4u, 2u * 4u, 1u, 10u, l0, 16u, 140u / 4u, 76u / 4u, 165u, bc6_green);
        const uint64_t brick1_va = kVolGva + brick_offset(2u, 1u, 10u);
        gm.gmmu.AddMap({brick1_va, kCpuBrick1, 65536ull, 1u, 0u});

        // Origin tile at kVolGva + 0 is intentionally unmapped!
        uint64_t p0c = 0ull;
        CHECK(gm.gmmu.TranslateSpan(kVolGva, &p0c) == 0ull, "Origin tile should be unmapped");
        CHECK(TextureCache::ProbeGuestRangeMapped(kVolGva, l0.src_bytes, GuestMemFixture::TranslateSpan, &gm),
              "ProbeGuestRangeMapped failed to find interior brick");

        cache.SetFrame(1u);
        CHECK(runner.BeginUpload(), "BeginUpload failed");
        bool staging_full = false;
        const CachedTexture* tex = cache.UploadSparse3DFromTic(
            runner.cb, kVolGva, gm.backing.data(), GuestMemFixture::TranslateSpan, &gm,
            kW, kH, kD, kTicFmtBc6hU, false, true, kBh, kBd, 0u, 7u, 0u, 0u, kTws, 0u, &staging_full, false);
        CHECK(tex != nullptr && tex->view != VK_NULL_HANDLE, "UploadSparse3DFromTic(BC6H) failed");
        CHECK(runner.SubmitAndWait(), "SubmitAndWait(BC6H upload) failed");

        const auto st1 = cache.GetSparseVolumeStats(tex);
        std::printf("sparse_volume_test: BC6H 384x192x528 sparse_vol_idx=%d gran=%ux%ux%u tiles=%u/%u chunks=%u bound=%lluKiB\n",
                    tex->sparse_vol_idx, st1.tile_w, st1.tile_h, st1.tile_d,
                    st1.bound_tiles, st1.total_tiles, st1.chunk_count,
                    static_cast<unsigned long long>(st1.bound_bytes >> 10));
        if (ctx.has_sparse_image_3d && ctx.has_sparse_aliased && tex->sparse_vol_idx >= 0) {
            CHECK(st1.total_tiles >= 100u, "expected large 3D tile grid");
            CHECK(st1.bound_tiles >= 1u && st1.bound_tiles <= 4u, "only brick 1 overlapping tiles should be bound");
            CHECK(st1.chunk_count == 1u, "chunked 2 MiB pool should allocate exactly 1 chunk");
            CHECK(st1.bound_bytes <= 4ull * 1024ull * 1024ull, "sparse 3D must not allocate dense 39 MiB");
        }

        // Sample: 0=origin unmapped, 1=brick1 red, 2=brick1 swizzled green, 3=brick2 unmapped
        set_sample(0, 2, 2, 2, kW, kH, kD);
        set_sample(1, 130, 66, 162, kW, kH, kD);
        set_sample(2, 141, 77, 165, kW, kH, kD);
        set_sample(3, 260, 130, 402, kW, kH, kD);
        CHECK(runner.Sample(tex->view, 4u), "Sample(BC6H phase 1) failed");
        const auto& r1 = runner.io_ptr->results;
        std::printf("sparse_volume_test: phase1 origin=(%.2f,%.2f,%.2f) b1=(%.2f,%.2f,%.2f) swiz=(%.2f,%.2f,%.2f) b2=(%.2f,%.2f,%.2f)\n",
                    r1[0][0], r1[0][1], r1[0][2], r1[1][0], r1[1][1], r1[1][2],
                    r1[2][0], r1[2][1], r1[2][2], r1[3][0], r1[3][1], r1[3][2]);
        CHECK(approx(r1[0][0], 0.0f) && approx(r1[0][1], 0.0f) && approx(r1[0][2], 0.0f), "origin unmapped != (0,0,0)");
        CHECK(approx(r1[1][0], 1.03f) && approx(r1[1][1], 0.0f) && approx(r1[1][2], 0.0f), "brick1 red mismatch");
        CHECK(approx(r1[2][0], 0.0f) && approx(r1[2][1], 1.03f) && approx(r1[2][2], 0.0f), "brick1 swizzled green mismatch");
        CHECK(approx(r1[3][0], 0.0f) && approx(r1[3][1], 0.0f) && approx(r1[3][2], 0.0f), "brick2 unmapped != (0,0,0)");

        // Phase 2: Dynamically map brick (4, 2, 25) = texels [256..320)x[128..192)x[400..416) with BC6H blue!
        if (tex->sparse_vol_idx >= 0) {
            constexpr uint64_t kCpuBrick2 = 0x300000ull;
            uint8_t* b2 = gm.backing.data() + kCpuBrick2;
            for (size_t off = 0u; off < 65536u; off += 16u) std::memcpy(b2 + off, bc6_blue, 16u);
            const uint64_t brick2_va = kVolGva + brick_offset(4u, 2u, 25u);
            gm.gmmu.AddMap({brick2_va, kCpuBrick2, 65536ull, 2u, 0u});

            cache.SetFrame(2u);
            const std::pair<uint64_t, uint64_t> map_rng{brick2_va, 65536ull};
            cache.NotifySparseRangesMapped(&map_rng, 1u);
            CHECK(cache.NeedsSparseRefresh(tex), "NeedsSparseRefresh should be true after NotifySparseRangesMapped");

            CHECK(runner.BeginUpload(), "BeginUpload(phase 2) failed");
            auto get_cb = [](void* u) -> VkCommandBuffer { return static_cast<SamplerRunner*>(u)->cb; };
            cache.RefreshPendingSparseArrays(get_cb, &runner, gm.backing.data(), GuestMemFixture::TranslateSpan, &gm);
            CHECK(runner.SubmitAndWait(), "SubmitAndWait(phase 2) failed");

            CHECK(runner.Sample(tex->view, 4u), "Sample(BC6H phase 2) failed");
            const auto& r2 = runner.io_ptr->results;
            std::printf("sparse_volume_test: phase2 origin=(%.2f,%.2f,%.2f) b1=(%.2f,%.2f,%.2f) swiz=(%.2f,%.2f,%.2f) b2=(%.2f,%.2f,%.2f)\n",
                        r2[0][0], r2[0][1], r2[0][2], r2[1][0], r2[1][1], r2[1][2],
                        r2[2][0], r2[2][1], r2[2][2], r2[3][0], r2[3][1], r2[3][2]);
            CHECK(approx(r2[0][0], 0.0f) && approx(r2[0][1], 0.0f) && approx(r2[0][2], 0.0f), "phase2 origin != (0,0,0)");
            CHECK(approx(r2[1][0], 1.03f) && approx(r2[1][1], 0.0f) && approx(r2[1][2], 0.0f), "phase2 brick1 lost");
            CHECK(approx(r2[2][0], 0.0f) && approx(r2[2][1], 1.03f) && approx(r2[2][2], 0.0f), "phase2 swizzled green lost");
            CHECK(approx(r2[3][0], 0.0f) && approx(r2[3][1], 0.0f) && approx(r2[3][2], 1.03f), "phase2 brick2 blue mismatch");

            // Phase 3: Unmap brick 1 and verify it rebinds back to zero_mem while brick 2 remains blue;
            // then unmap brick 2 too and verify the 2 MiB backing chunk is completely reclaimed!
            gm.gmmu.AddMap({brick1_va, 0ull, 65536ull, 0u, 0u}); // explicit unmap hole
            cache.SetFrame(3u);
            const std::pair<uint64_t, uint64_t> unmap1{brick1_va, 65536ull};
            CHECK(cache.InvalidateRanges(&unmap1, 1u) == 0u, "sparse volume must update in-place, not evict");
            CHECK(cache.NeedsSparseRefresh(tex), "NeedsSparseRefresh should be true after InvalidateRanges");
            CHECK(runner.BeginUpload(), "BeginUpload(phase 3) failed");
            cache.RefreshPendingSparseArrays(get_cb, &runner, gm.backing.data(), GuestMemFixture::TranslateSpan, &gm);
            CHECK(runner.SubmitAndWait(), "SubmitAndWait(phase 3) failed");

            CHECK(runner.Sample(tex->view, 4u), "Sample(BC6H phase 3) failed");
            const auto& r3 = runner.io_ptr->results;
            CHECK(approx(r3[1][0], 0.0f) && approx(r3[1][1], 0.0f) && approx(r3[1][2], 0.0f), "unmapped brick1 != (0,0,0)");
            CHECK(approx(r3[3][0], 0.0f) && approx(r3[3][1], 0.0f) && approx(r3[3][2], 1.03f), "phase3 brick2 lost");

            gm.gmmu.AddMap({brick2_va, 0ull, 65536ull, 0u, 0u});
            cache.SetFrame(4u);
            const std::pair<uint64_t, uint64_t> unmap2{brick2_va, 65536ull};
            cache.InvalidateRanges(&unmap2, 1u);
            CHECK(runner.BeginUpload(), "BeginUpload(phase 3b) failed");
            cache.RefreshPendingSparseArrays(get_cb, &runner, gm.backing.data(), GuestMemFixture::TranslateSpan, &gm);
            CHECK(runner.SubmitAndWait(), "SubmitAndWait(phase 3b) failed");
            const auto st3 = cache.GetSparseVolumeStats(tex);
            std::printf("sparse_volume_test: after full unmap tiles=%u/%u chunks=%u bound=%lluKiB\n",
                        st3.bound_tiles, st3.total_tiles, st3.chunk_count,
                        static_cast<unsigned long long>(st3.bound_bytes >> 10));
            CHECK(st3.bound_tiles == 0u, "expected 0 bound tiles after full unmap");
            CHECK(st3.chunk_count == 0u, "expected 0 live chunks after full unmap reclamation");
            CHECK(st3.bound_bytes == 0ull, "expected 0 bound bytes after full unmap reclamation");
        }
    }

    // -------------------------------------------------------------------------
    // Test 2: Sparse 3D BC1 (256x128x64, bh=2, bd=16, tws=2, 3 mips with mip-tail)
    // -------------------------------------------------------------------------
    {
        constexpr uint32_t kW = 256u, kH = 128u, kD = 64u;
        constexpr uint32_t kBh = 2u, kBd = 16u, kTws = 2u;
        constexpr uint32_t kTicFmtBc1 = 0x24u;
        constexpr uint64_t kVol2Gva = 0x200000000ull;

        TegraMipLevelInfo mips[16]{};
        size_t stride = 0u;
        ComputeTegraMipLayout(kW, kH, kD, 4u, 4u, 8u, kBh, kBd, kTws, 3u, true, mips, &stride);
        const auto& l0 = mips[0];
        const size_t gob_blk = static_cast<size_t>(l0.bh_gobs) * l0.bd_gobs * 512u; // 16 KiB
        const uint32_t tiles_y = (l0.blocks_h + l0.bh_gobs * 8u - 1u) / (l0.bh_gobs * 8u);
        // BC1: 128 texels = 32 blocks = 256 bytes = 4 GOBs wide -> brick (tx=1, ty=1, tz=2) = [128..256)x[64..128)x[32..48)
        const uint64_t b_off = l0.src_offset +
                               (static_cast<uint64_t>(2u) * tiles_y + 1u) * l0.gobs_x * gob_blk +
                               4u * gob_blk;
        uint8_t bc1_green[8]{}, bc1_red[8]{};
        MakeBc1SolidBlock(bc1_green, 0x07E0u);
        MakeBc1SolidBlock(bc1_red, 0xF800u);

        constexpr uint64_t kCpuBc1M0 = 0x400000ull;
        for (size_t off = 0u; off < 65536u; off += 8u) std::memcpy(gm.backing.data() + kCpuBc1M0 + off, bc1_green, 8u);
        gm.gmmu.AddMap({kVol2Gva + b_off, kCpuBc1M0, 65536ull, 3u, 0u});

        // Also map mip 2 (64x32x16, inside mip tail on 128x64x16 granularity) with solid red!
        constexpr uint64_t kCpuBc1M2 = 0x500000ull;
        const size_t m2_sz = mips[2].src_bytes;
        for (size_t off = 0u; off < m2_sz; off += 8u) std::memcpy(gm.backing.data() + kCpuBc1M2 + off, bc1_red, 8u);
        gm.gmmu.AddMap({kVol2Gva + mips[2].src_offset, kCpuBc1M2, m2_sz, 4u, 0u});

        cache.SetFrame(5u);
        CHECK(runner.BeginUpload(), "BeginUpload(BC1) failed");
        bool staging_full = false;
        const CachedTexture* tex2 = cache.UploadSparse3DFromTic(
            runner.cb, kVol2Gva, gm.backing.data(), GuestMemFixture::TranslateSpan, &gm,
            kW, kH, kD, kTicFmtBc1, false, true, kBh, kBd, 0u, 2u, 2u, 0u, kTws, 2u, &staging_full, false);
        CHECK(tex2 != nullptr && tex2->view != VK_NULL_HANDLE, "UploadSparse3DFromTic(BC1) failed");
        CHECK(runner.SubmitAndWait(), "SubmitAndWait(BC1) failed");

        set_sample(0, 4, 4, 4, kW, kH, kD, 0.0f);     // mip 0 origin unmapped -> (0,0,0)
        set_sample(1, 140, 80, 40, kW, kH, kD, 0.0f); // mip 0 mapped brick -> (0,1,0)
        set_sample(2, 16, 8, 4, 64, 32, 16, 2.0f);    // mip 2 tail -> (1,0,0)
        CHECK(runner.Sample(tex2->view, 3u), "Sample(BC1) failed");
        const auto& rb = runner.io_ptr->results;
        std::printf("sparse_volume_test: BC1 mip0_unmap=(%.2f,%.2f,%.2f) mip0_map=(%.2f,%.2f,%.2f) mip2_tail=(%.2f,%.2f,%.2f)\n",
                    rb[0][0], rb[0][1], rb[0][2], rb[1][0], rb[1][1], rb[1][2], rb[2][0], rb[2][1], rb[2][2]);
        CHECK(approx(rb[0][0], 0.0f) && approx(rb[0][1], 0.0f) && approx(rb[0][2], 0.0f), "BC1 mip0 unmapped != (0,0,0)");
        CHECK(approx(rb[1][0], 0.0f) && approx(rb[1][1], 1.0f) && approx(rb[1][2], 0.0f), "BC1 mip0 mapped != green");
        CHECK(approx(rb[2][0], 1.0f) && approx(rb[2][1], 0.0f) && approx(rb[2][2], 0.0f), "BC1 mip2 tail != red");
    }

    // -------------------------------------------------------------------------
    // Test 3: Dense fallback UploadFromTic with src == nullptr (page 0 unmapped)
    //         and non-multiple-of-4 gobs_x padded by tile_width_spacing = 2!
    //         160x128x32 BC6H: blocks_w=40 -> row_bytes=640 -> raw gobs_x=10 -> aligned gobs_x=12!
    // -------------------------------------------------------------------------
    {
        constexpr uint32_t kW = 160u, kH = 128u, kD = 32u;
        constexpr uint32_t kBh = 2u, kBd = 16u, kTws = 2u;
        constexpr uint64_t kVol3Gva = 0x300000000ull;

        TegraMipLevelInfo mips[16]{};
        size_t stride = 0u;
        ComputeTegraMipLayout(kW, kH, kD, 4u, 4u, 16u, kBh, kBd, kTws, 1u, true, mips, &stride);
        const auto& l0 = mips[0];
        CHECK(l0.gobs_x == 12u, "expected tws=2 gobs_x padding from 10 to 12");
        const size_t gob_blk = static_cast<size_t>(l0.bh_gobs) * l0.bd_gobs * 512u;
        const uint32_t tiles_y = (l0.blocks_h + l0.bh_gobs * 8u - 1u) / (l0.bh_gobs * 8u);
        // Map brick (tx=1, ty=1, tz=1) = texels [64..128)x[64..128)x[16..32) — depends on gobs_x == 12!
        const uint64_t b_off = l0.src_offset +
                               (static_cast<uint64_t>(1u) * tiles_y + 1u) * l0.gobs_x * gob_blk +
                               4u * gob_blk;
        uint8_t bc6_blue[16]{};
        MakeBc6hSolidBlock(bc6_blue, 0u, 0u, 496u);
        constexpr uint64_t kCpuDense = 0x600000ull;
        for (size_t off = 0u; off < 65536u; off += 16u) std::memcpy(gm.backing.data() + kCpuDense + off, bc6_blue, 16u);
        gm.gmmu.AddMap({kVol3Gva + b_off, kCpuDense, 65536ull, 5u, 0u});

        cache.SetFrame(6u);
        CHECK(runner.BeginUpload(), "BeginUpload(dense null-src) failed");
        bool staging_full = false;
        const CachedTexture* tex3 = cache.UploadFromTic(
            runner.cb, kVol3Gva, nullptr, kW, kH, 0x11u, false, true, kBh, 0u, 0u, &staging_full,
            kD, kBd, 2u, 7u, 0u, 0u, kTws, 0u, 0u, false,
            {gm.backing.data(), GuestMemFixture::TranslateSpan, &gm, nullptr});
        CHECK(tex3 != nullptr && tex3->view != VK_NULL_HANDLE, "UploadFromTic(3D null-src tws=2) failed");
        CHECK(runner.SubmitAndWait(), "SubmitAndWait(dense null-src) failed");

        set_sample(0, 4, 4, 2, kW, kH, kD);     // origin unmapped -> (0,0,0)
        set_sample(1, 80, 80, 20, kW, kH, kD);  // brick (1,1,1) -> blue (only matches if tws=2 gobs_x=12!)
        CHECK(runner.Sample(tex3->view, 2u), "Sample(dense null-src) failed");
        const auto& rd = runner.io_ptr->results;
        std::printf("sparse_volume_test: dense_tws2 origin=(%.2f,%.2f,%.2f) b111=(%.2f,%.2f,%.2f)\n",
                    rd[0][0], rd[0][1], rd[0][2], rd[1][0], rd[1][1], rd[1][2]);
        CHECK(approx(rd[0][0], 0.0f) && approx(rd[0][1], 0.0f) && approx(rd[0][2], 0.0f), "dense origin != (0,0,0)");
        CHECK(approx(rd[1][0], 0.0f) && approx(rd[1][1], 0.0f) && approx(rd[1][2], 1.03f), "dense tws=2 brick != blue");
    }

    runner.Shutdown();
    cache.Shutdown();
    ctx.Shutdown();
    std::puts("sparse_volume_test PASS");
    return 0;
}
