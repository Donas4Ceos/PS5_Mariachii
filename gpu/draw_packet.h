// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <utility>
#include <vector>

namespace mariachii::gpu {

// Flat, 64-byte-aligned POD draw packet produced by Stage 1 (GPFIFO / Maxwell3D Front-End)
// and consumed lock-free by Stage 2 (4 CCX-1 Secondary-CB workers).
// Zero heap allocations, zero std::function, zero dynamic containers per draw.
struct alignas(64) DrawPacket {
    uint32_t pass_index = 0;
    uint32_t pipeline_id = 0;
    uint32_t vertex_count = 0;
    uint32_t instance_count = 1;
    uint32_t first_vertex = 0;
    uint32_t first_instance = 0;
    uint32_t descriptor_offset = 0; // byte offset into frame's VK_EXT_descriptor_buffer
    uint32_t ubo_size = 0;
    uint64_t ubo_gpu_va = 0;        // snapshot GPU VA inside UboBumpRing
    uint64_t vs_gpu_va = 0;         // Switch 2 VertexB shader GPU VA
    uint64_t fs_gpu_va = 0;         // Switch 2 Pixel/Fragment shader GPU VA
    uint32_t topology = 4;          // Maxwell3D primitive topology (4 = Triangles)
    uint32_t draw_flags = 0;        // bit 0 = indexed
};
static_assert(sizeof(DrawPacket) == 64);

// A render pass batch of contiguous DrawPackets that can be recorded in parallel across workers.
struct PassBatch {
    uint32_t pass_index = 0;
    uint32_t first_draw = 0;
    uint32_t draw_count = 0;
    uint32_t width = 1920;
    uint32_t height = 1080;
    uint32_t rt_layer_stride = 0; // Maxwell RT0 array pitch in bytes
    uint64_t rt_va = 0;
    uint64_t rt_vas[8]{};
    uint32_t rt_count = 1;
    uint16_t rt_depth = 1;
    uint16_t rt_base_layer = 0;
    bool rt_is_volume = false;
    uint8_t rt_linear_mask = 0;   // bit i = RT[i] uses Maxwell3D tile_mode.is_pitch_linear
    uint16_t rt_linear_pitch = 0; // pitch in bytes of first pitch-linear RT (0 if none / >65535)
    uint64_t zeta_va = 0;
    uint16_t zeta_width = 0;
    uint16_t zeta_height = 0;
    uint16_t zeta_layers = 1;
    uint16_t zeta_layer = 0;
    uint8_t zeta_mip = 0;
    uint8_t zeta_fmt = 0; // Maxwell3D DepthFormat (reg 0x3FA; 0x13 = Z16_UNORM, 0x19 = Z32_FLOAT_X24S8)
    uint8_t rt_tile_info = 0; // bits 0..2: RT0 log2(bh_gobs) (0..4), bit 3: valid, bit 4: maxwell_gob
    uint8_t rt_pad0_ = 0;
    float clear_color[4]{0.0f, 0.0f, 0.0f, 1.0f};
    float rt_clear_colors[8][4]{};
    float clear_depth = 1.0f;
    uint8_t rt_clear_mask = 0;
    uint8_t rt_srgb_mask = 0;
    uint8_t rt_unorm8_mask = 0;
    uint8_t rt0_fmt = 0;
    uint8_t rt_fmts[8]{};
    uint8_t clear_stencil = 0;
    bool clear_on_load = true;
    bool clear_depth_on_load = true;
    bool clear_stencil_on_load = false;
    bool self_sample_rt = false;
    bool self_sample_depth = false;
    bool has_mesh_draws = false;
    uint8_t self_sample_rt_mask = 0;
    uint16_t self_scratch_slot = 0;
    uint16_t self_scratch_slots[8]{};
    struct ClearRectOp {
        uint16_t x0 = 0;
        uint16_t y0 = 0;
        uint16_t x1 = 0;
        uint16_t y1 = 0;
        uint8_t aspect_mask = 0; // bit 0=color, bit 1=depth, bit 2=stencil
        uint8_t rt_index = 0;
        uint8_t stencil = 0;
        uint8_t base_layer = 0;
        float color[4]{0.0f, 0.0f, 0.0f, 1.0f};
        float depth = 1.0f;
    };
    uint8_t clear_rect_count = 0;
    ClearRectOp clear_rects[8]{};

    bool HasAnyColorRt() const {
        if (rt_va != 0ull) return true;
        const uint32_t cnt = (rt_count >= 1u && rt_count <= 8u) ? rt_count : 1u;
        for (uint32_t i = 0; i < cnt; ++i) {
            if (rt_vas[i] != 0ull) return true;
        }
        return false;
    }
};
static_assert(sizeof(PassBatch) == 576 && offsetof(PassBatch, rt_layer_stride) == 20 &&
              offsetof(PassBatch, rt_va) == 24 && offsetof(PassBatch, zeta_va) == 112);

// DrawResources::ib_format once the 8-bit guest indices have been widened for the host (Vulkan has no core
// 8-bit index type): still reads as "not u32" everywhere, and a capture keeps the guest truth.
static constexpr uint32_t kIbWidenedFromU8 = 0x101u;

// Max per-draw/compute shader resource bindings stored in DrawResources / ComputeDispatchPacket.
static constexpr uint32_t kMaxShaderBindings = 128u;

// Compact 16-byte resolved per-binding slot stored in a pre-reserved flat arena inside ParallelRecorder.
// Avoids allocating 128-slot arrays per draw (~1-2 MiB total vs ~22 MiB on PS5 flex RAM) and packs
// 4 bindings per 64-byte cache line for Stage 2 descriptor writes.
struct DrawBoundSlot {
    uint64_t a; // type==2: const CachedTexture* | type==1/4/5: host SSBO GPU VA
    uint64_t b; // type==2: VkSampler handle     | type==1/4/5: host SSBO byte size
};
static_assert(sizeof(DrawBoundSlot) == 16);

// Max Maxwell3D vertex buffer streams (16: regs 0x700..0x73F) and vertex attributes (32: regs 0x458..0x477).
static constexpr uint32_t kMaxVbStreams = 16u;
static constexpr uint32_t kMaxVtxAttribs = 32u;

// Immutable per-draw render/pipeline/dynamic state shared across contiguous draws.
// Changes on ~1.6% of draws (~240 unique entries per 15,000-draw frame = ~70 KiB total).
struct DrawRenderState {
    uint32_t vtx_attrib_regs[kMaxVtxAttribs]{}; // snapshot of Maxwell3D regs 0x458..0x477
    uint32_t vb_stride[kMaxVbStreams]{};
    uint32_t vb_divisor[kMaxVbStreams]{};       // Maxwell3D vertex stream frequency (instanced divisor; 1 when non-instanced)
    float vp_x = 0.0f;
    float vp_y = 0.0f;
    float vp_w = 0.0f;
    float vp_h = 0.0f;
    float vp_min_z = 0.0f;
    float vp_max_z = 1.0f;
    int32_t sc_x = 0;
    int32_t sc_y = 0;
    uint32_t sc_w = 0;
    uint32_t sc_h = 0;
    float blend_const[4]{};
    float depth_bias_const = 0.0f;
    float depth_bias_clamp = 0.0f;
    float depth_bias_slope = 0.0f;
    uint32_t color_mask_packed = 0xFFFFFFFFu; // 4-bit RGBA VkColorComponentFlags per RT0..RT7
    uint32_t rt_blend[8]{};          // exact per-RT packed blend state (enable, src/dst/op color+alpha)
    uint32_t stencil_state = 0u;     // exact packed stencil front/back ops+funcs + depth_clamp + alpha_to_cov
    float point_size = 1.0f;         // Maxwell3D point_size (0x546), fixed size for point-list draws
    uint8_t stencil_front_ref = 0u;
    uint8_t stencil_front_cmp_mask = 0xFFu;
    uint8_t stencil_front_write_mask = 0xFFu;
    uint8_t stencil_back_ref = 0u;
    uint8_t stencil_back_cmp_mask = 0xFFu;
    uint8_t stencil_back_write_mask = 0xFFu;
    uint16_t vb_instanced_mask = 0u; // bit s = stream s uses VK_VERTEX_INPUT_RATE_INSTANCE
    uint16_t vb_enabled_mask = 0u;   // bit s = stream s enabled with valid GPU VA (including stride == 0)
    bool has_viewport = false;
    bool has_scissor = false;
    uint8_t vp_transform_enabled = 1u; // Maxwell3D 0x64B bit 0 (ViewportScaleOffsetEnable)
    uint64_t vi_type_key = 0ull;     // precomputed PackVtxAttribTypeKey(vtx_attrib_regs)
    uint32_t vi_gen = 0u;            // monotonic generation for (vtx_attrib_regs, vb_stride, vb_divisor, vb_instanced_mask, vb_enabled_mask); 0=unknown
    uint32_t dyn_state_gen = 0u;     // monotonic generation for (viewport, scissor, blend_const, depth_bias); 0=unknown
};

// Optional per-draw Task/Mesh emulation metadata (null on 100% of standard VS/GS/FS draws).
struct DrawMeshInfo {
    uint64_t task_gpu_va = 0ull;
    uint64_t mesh_gpu_va = 0ull;
    uint64_t mesh_prim_hdr_va = 0ull;
    uint64_t mesh_args_gpu_va = 0ull; // host mesh_arena_ args offset for DrawIndirect (task+mesh)
    uint32_t mesh_regs[3]{};          // {MeshShaderA, MeshShaderB, MeshInitShader}
    uint32_t pad_ = 0u;
};

// Optional per-draw Maxwell3D Transform Feedback (Stream Out) metadata (null on non-XFB draws).
struct DrawXfbInfo {
    uint64_t buf_va[4]{};
    uint32_t buf_size[4]{};
    uint32_t buf_start_off[4]{};
    uint32_t buf_enable_mask = 0u;
    uint32_t raster_discard = 0u;
    uint32_t stream[4]{};
    uint32_t varying_count[4]{};
    uint32_t stride[4]{};
    uint32_t layout[4][32]{}; // Maxwell3D stream_out_layout (0x2800..0x29FF)
    uint64_t layout_hash = 0ull;
};

// Optional per-draw 5-stage Tegra tessellation metadata (null on non-tess draws).
// Holds TCS/TES program VAs, tessellator state, and bound/snapshotted constant buffers so
// DrawCbufBlock and non-tessellation draws pay zero memory or copy overhead.
struct DrawTessInfo {
    uint64_t tcs_gpu_va = 0ull;
    uint64_t tes_gpu_va = 0ull;
    uint32_t tess_params = 0u;     // Maxwell3D method 0x0C8 (byte 0x0320): Domain[1:0], Spacing[5:4], OutputPrim[9:8]
    uint32_t patch_vertices = 0u;  // Maxwell3D method 0x373 (byte 0x0DCC): input patch control points
    uint32_t cb_guest_mask[2]{};   // [0]=TCS (hw stage 4), [1]=TES (hw stage 3); bit s = guest_va valid
    uint32_t cb_valid_mask[2]{};   // bit s = host_va valid in ubo_ring_ (or GW-aliased SSBO)
    uint64_t cb_guest_va[2][18]{}; // guest GPU VA
    uint64_t cb_host_va[2][18]{};  // host ubo_ring_ (or GW-aliased SSBO) GPU VA
    uint32_t cb_size[2][18]{};     // byte size
};

// Compact 24-byte per-bound-slot constant buffer record stored contiguously after DrawCbufBlock.
struct DrawCbufEntry {
    uint64_t guest_va;
    uint64_t host_va;
    uint32_t size;
    uint8_t stage;
    uint8_t slot;
    uint8_t flags;
    uint8_t pad;
};
static_assert(sizeof(DrawCbufEntry) == 24);

// Variable-length compact constant-buffer table shared across adjacent draws with identical cbufs.
// Entries are stored in ascending (stage, slot) order matching present_mask[0..2] (immutable after creation),
// giving O(1) zero-branch slot lookup via hardware POPCNT.
struct DrawCbufBlock {
    uint32_t guest_mask[3];   // bit s = guest_va valid
    uint32_t valid_mask[3];   // bit s = host_va valid (may be set atomically by inline promotion)
    uint32_t present_mask[3]; // immutable union of slots materialized in Entries()
    uint32_t owner_draw;      // draw index that created this block (sole writer in CopyDeferredConstants)
    uint8_t stage_off[3];     // start index in Entries() for stage 0, 1, 2
    uint8_t count;            // total DrawCbufEntry count
    uint32_t block_index;     // index into DrawFrameArenas::cbuf_blocks

    DrawCbufEntry* Entries() { return reinterpret_cast<DrawCbufEntry*>(this + 1); }
    const DrawCbufEntry* Entries() const { return reinterpret_cast<const DrawCbufEntry*>(this + 1); }

    uint32_t SlotIndex(uint32_t st, uint32_t sl) const {
        return stage_off[st] +
               static_cast<uint32_t>(__builtin_popcount(present_mask[st] & ((1u << sl) - 1u)));
    }
    DrawCbufEntry& Entry(uint32_t st, uint32_t sl) { return Entries()[SlotIndex(st, sl)]; }
    const DrawCbufEntry& Entry(uint32_t st, uint32_t sl) const { return Entries()[SlotIndex(st, sl)]; }
};
static_assert(sizeof(DrawCbufBlock) == 48);

// Optional per-draw pre-snapshotted dynamic VB/IB byte slices (null on non-overlapped draws).
// Populated by Stage 1 when an in-frame I2M/DMA write overlaps a VB/IB already referenced by an
// earlier draw in the same frame; bytes live in DrawFrameArenas::vb_presnap_data.
struct DrawVbSnapshot {
    uint16_t vb_mask = 0u;              // bit s = stream s has pre-snapshotted bytes
    uint8_t ib_snap = 0u;               // 1 = index buffer has pre-snapshotted bytes
    uint8_t pad_ = 0u;
    uint32_t vb_epoch = 0u;             // Stage-1 write epoch at snapshot time
    uint32_t vb_off[kMaxVbStreams]{};   // byte offset into DrawFrameArenas::vb_presnap_data
    uint32_t vb_len[kMaxVbStreams]{};   // byte length captured for stream s
    uint32_t ib_off = 0u;               // byte offset into DrawFrameArenas::vb_presnap_data
    uint32_t ib_len = 0u;               // byte length captured for IB
};

// Compact per-draw bound Switch 2 resources (480B; trivially default-constructible).
// Stage 1 writes only active fields (zero per-draw memset!), and shares immutable
// DrawRenderState (~98.4% hit) and DrawCbufBlock (~43% hit) via pointer-stable arenas.
struct DrawResources {
    DrawResources() noexcept {}
    DrawCbufBlock* cbufs;            // compact bound constant buffers (may be nullptr if none)
    const DrawRenderState* state;    // immutable render/pipeline/dynamic state (nullptr -> default)
    const DrawMeshInfo* mesh;        // optional mesh/task info (nullptr for non-mesh draws)
    const DrawXfbInfo* xfb;          // optional transform feedback state (nullptr for non-XFB draws)
    DrawTessInfo* tess;              // optional tessellation state & TCS/TES cbufs (nullptr for non-tess draws)
    DrawVbSnapshot* vb_snap;         // optional pre-snapshotted VB/IB slices (nullptr if not overlapped)
    uint64_t tic_pool_va;
    uint64_t tsc_pool_va;
    uint64_t ib_gpu_va;
    uint64_t host_ib_off;
    uint64_t gs_gpu_va;              // Switch 2 Geometry Shader (stage 4) GPU VA (0 = disabled)
    uint64_t indirect_gpu_va;        // guest GPU VA of DrawElementsIndirect/DrawArraysIndirect args (0 = direct)
    uint64_t host_indirect_off;      // byte offset in ssbo_pool_ (if indirect_in_ssbo) or vtx_ring_
    uint64_t indirect_count_gpu_va;  // guest GPU VA of uint32_t drawCount for *IndirectCount (0 = single draw)
    uint64_t host_indirect_count_off;// byte offset in ssbo_pool_ (if indirect_count_in_ssbo) or vtx_ring_
    uint32_t indirect_max_draws;     // maxDrawCount for *IndirectCount (1 for single indirect)
    uint32_t indirect_stride;        // byte stride between indirect structs (0 = default 20 indexed / 16 non-indexed)
    uint32_t ib_format;              // 0=u8, 1=u16, 2=u32; kIbWidenedFromU8 = host copy is u16, guest data is u8
    uint32_t ib_first;
    int32_t base_vertex;
    int32_t vb_vertex_bias;          // host-only non-instanced VB prefix trim subtracted from base_vertex
    uint32_t ib_limit_bytes;         // Maxwell3D index_buffer limit size (for indirect draws)
    uint32_t hle_cb_bank;            // driver cbuf bank holding HLE BaseVertex/BaseInstance
    uint32_t hle_bv_off;             // cbuf byte offset -> BuiltIn::BaseVertex (UINT32_MAX = none)
    uint32_t hle_bi_off;             // cbuf byte offset -> BuiltIn::BaseInstance (UINT32_MAX = none)
    uint32_t quad_tri_count;         // 0 = normal; >0 = Quads/QuadStrip expanded triangle index count (UINT32_MAX = skip)
    uint16_t vb_valid_mask;          // bit s = stream s active (vb_gpu_va[s] != 0 && vb_stride[s] > 0)
    uint16_t vb_in_ssbo_mask;        // bit s = host_vb_off[s] is in ssbo_pool_
    uint8_t tex_cb_slot;             // Maxwell3D bindless_texture_const_buffer_slot (0x982)
    uint8_t f2i_nan_indefinite;
    bool indexed;
    bool is_mesh_draw;
    bool mesh_has_task;
    bool indirect_in_ssbo;           // true = host_indirect_off is in ssbo_pool_
    bool ib_in_ssbo;                 // true = host_ib_off is in ssbo_pool_
    bool has_vb_limits;              // true = vb_limit_bytes[0..15] populated
    bool is_maxwell_sass;            // true = Switch 1 Maxwell SM53 native 64-bit SASS
    uint8_t indirect_count_in_ssbo;  // non-zero = host_indirect_count_off is in ssbo_pool_
    uint64_t vb_gpu_va[kMaxVbStreams];    // guest GPU VA of vertex streams 0..15
    uint64_t host_vb_off[kMaxVbStreams];
    uint32_t vb_limit_bytes[kMaxVbStreams]; // Maxwell3D vertex_stream_limits[s] size (only written for indirect draws)

    static const DrawRenderState& DefaultState() {
        static const DrawRenderState kDef{};
        return kDef;
    }
    static const DrawMeshInfo& DefaultMesh() {
        static const DrawMeshInfo kDef{};
        return kDef;
    }
    const DrawRenderState& State() const { return state ? *state : DefaultState(); }
    const DrawMeshInfo& Mesh() const { return mesh ? *mesh : DefaultMesh(); }
    struct ResolvedCbufSlot {
        uint64_t host_va = 0ull;
        uint64_t guest_va = 0ull;
        uint32_t size = 0u;
        bool has_valid = false;
        bool has_guest = false;
    };
    ResolvedCbufSlot GetCbufSlot(uint32_t st, uint32_t sl) const {
        ResolvedCbufSlot r{};
        if (sl >= 18u) return r;
        const uint32_t bit = 1u << sl;
        if (st < 3u) {
            if (cbufs != nullptr && (cbufs->present_mask[st] & bit) != 0u) {
                const auto& ce = cbufs->Entry(st, sl);
                r.has_valid = (cbufs->valid_mask[st] & bit) != 0u;
                r.has_guest = (cbufs->guest_mask[st] & bit) != 0u;
                r.host_va = r.has_valid ? ce.host_va : 0ull;
                r.guest_va = r.has_guest ? ce.guest_va : 0ull;
                r.size = ce.size;
            }
        } else if (tess != nullptr && st < 5u) {
            const uint32_t ti = st - 3u;
            r.has_valid = (tess->cb_valid_mask[ti] & bit) != 0u;
            r.has_guest = (tess->cb_guest_mask[ti] & bit) != 0u;
            r.host_va = r.has_valid ? tess->cb_host_va[ti][sl] : 0ull;
            r.guest_va = r.has_guest ? tess->cb_guest_va[ti][sl] : 0ull;
            r.size = (r.has_valid || r.has_guest) ? tess->cb_size[ti][sl] : 0u;
        }
        return r;
    }
    uint32_t CbufValidMask(uint32_t st) const {
        if (st < 3u) return cbufs ? cbufs->valid_mask[st] : 0u;
        return (tess && st < 5u) ? tess->cb_valid_mask[st - 3u] : 0u;
    }
    uint32_t GuestCbufMask(uint32_t st) const {
        if (st < 3u) return cbufs ? cbufs->guest_mask[st] : 0u;
        return (tess && st < 5u) ? tess->cb_guest_mask[st - 3u] : 0u;
    }
    uint64_t CbufGpuVa(uint32_t st, uint32_t sl) const {
        if (st < 3u) return (cbufs && ((cbufs->valid_mask[st] & (1u << sl)) != 0u)) ? cbufs->Entry(st, sl).host_va : 0ull;
        return (tess && st < 5u && sl < 18u && ((tess->cb_valid_mask[st - 3u] & (1u << sl)) != 0u))
                   ? tess->cb_host_va[st - 3u][sl] : 0ull;
    }
    uint32_t CbufSize(uint32_t st, uint32_t sl) const {
        if (st < 3u) return (cbufs && ((cbufs->present_mask[st] & (1u << sl)) != 0u)) ? cbufs->Entry(st, sl).size : 0u;
        return (tess && st < 5u && sl < 18u && (((tess->cb_valid_mask[st - 3u] | tess->cb_guest_mask[st - 3u]) & (1u << sl)) != 0u))
                   ? tess->cb_size[st - 3u][sl] : 0u;
    }
    uint64_t GuestCbufVa(uint32_t st, uint32_t sl) const {
        if (st < 3u) return (cbufs && ((cbufs->guest_mask[st] & (1u << sl)) != 0u)) ? cbufs->Entry(st, sl).guest_va : 0ull;
        return (tess && st < 5u && sl < 18u && ((tess->cb_guest_mask[st - 3u] & (1u << sl)) != 0u))
                   ? tess->cb_guest_va[st - 3u][sl] : 0ull;
    }
};
static_assert(sizeof(DrawResources) == 504);

// Pointer-stable paged per-frame arena backing DrawResources::cbufs, ::state, ::mesh, and ::xfb.
// Chunks are retained across frames (zero steady-state heap allocations) and swapped atomically with FrameArena.
struct DrawFrameArenas {
    static constexpr size_t kCbufChunkBytes = 1024u * 1024u; // 1 MiB per slab
    static constexpr size_t kStateChunkCount = 1024u;
    static constexpr size_t kMeshChunkCount = 256u;
    static constexpr size_t kXfbChunkCount = 64u;
    static constexpr size_t kTessChunkCount = 64u;
    static constexpr size_t kVbSnapChunkCount = 64u;
    static constexpr size_t kMaxVbPresnapBytes = 16u * 1024u * 1024u;

    std::vector<std::unique_ptr<uint8_t[]>> cbuf_chunks;
    std::vector<DrawCbufBlock*> cbuf_blocks;
    size_t cbuf_chunk_idx = 0u;
    size_t cbuf_chunk_off = 0u;

    std::vector<std::unique_ptr<DrawRenderState[]>> state_chunks;
    size_t state_chunk_idx = 0u;
    size_t state_chunk_off = 0u;

    std::vector<std::unique_ptr<DrawMeshInfo[]>> mesh_chunks;
    size_t mesh_chunk_idx = 0u;
    size_t mesh_chunk_off = 0u;

    std::vector<std::unique_ptr<DrawXfbInfo[]>> xfb_chunks;
    size_t xfb_chunk_idx = 0u;
    size_t xfb_chunk_off = 0u;

    std::vector<std::unique_ptr<DrawTessInfo[]>> tess_chunks;
    size_t tess_chunk_idx = 0u;
    size_t tess_chunk_off = 0u;

    // Uninitialized POD byte buffer for per-frame VB/IB presnapshots (avoids std::vector::resize zero-fill).
    struct PresnapByteBuffer {
        std::unique_ptr<uint8_t[]> buf;
        size_t sz = 0u;
        size_t cap = 0u;

        uint8_t* data() noexcept { return buf.get(); }
        const uint8_t* data() const noexcept { return buf.get(); }
        size_t size() const noexcept { return sz; }
        bool empty() const noexcept { return sz == 0u; }
        void clear() noexcept { sz = 0u; }
        void truncate(size_t n) noexcept { if (n < sz) sz = n; }
        void resize_no_init(size_t n) {
            if (n > cap) {
                size_t ncap = (cap > 0u) ? cap : (256u * 1024u);
                while (ncap < n) ncap <<= 1;
                if (ncap > kMaxVbPresnapBytes && n <= kMaxVbPresnapBytes) ncap = kMaxVbPresnapBytes;
                auto nb = std::unique_ptr<uint8_t[]>(new uint8_t[ncap]);
                if (sz > 0u && buf) std::memcpy(nb.get(), buf.get(), sz);
                buf = std::move(nb);
                cap = ncap;
            }
            sz = n;
        }
        void swap(PresnapByteBuffer& o) noexcept {
            buf.swap(o.buf);
            std::swap(sz, o.sz);
            std::swap(cap, o.cap);
        }
    };

    std::vector<std::unique_ptr<DrawVbSnapshot[]>> vb_snap_chunks;
    size_t vb_snap_chunk_idx = 0u;
    size_t vb_snap_chunk_off = 0u;
    PresnapByteBuffer vb_presnap_data;

    void Reserve() {
        if (cbuf_chunks.empty()) {
            cbuf_chunks.reserve(16);
            cbuf_chunks.push_back(std::make_unique<uint8_t[]>(kCbufChunkBytes));
            cbuf_chunks.push_back(std::make_unique<uint8_t[]>(kCbufChunkBytes));
        }
        if (cbuf_blocks.capacity() < 16384u) cbuf_blocks.reserve(16384u);
        if (state_chunks.empty()) {
            state_chunks.reserve(8);
            state_chunks.push_back(std::make_unique<DrawRenderState[]>(kStateChunkCount));
        }
        if (mesh_chunks.empty()) {
            mesh_chunks.reserve(8);
            mesh_chunks.push_back(std::make_unique<DrawMeshInfo[]>(kMeshChunkCount));
        }
    }

    void ResetCbufs() {
        cbuf_blocks.clear();
        cbuf_chunk_idx = 0u;
        cbuf_chunk_off = 0u;
    }

    void Reset() {
        ResetCbufs();
        state_chunk_idx = 0u;
        state_chunk_off = 0u;
        mesh_chunk_idx = 0u;
        mesh_chunk_off = 0u;
        xfb_chunk_idx = 0u;
        xfb_chunk_off = 0u;
        tess_chunk_idx = 0u;
        tess_chunk_off = 0u;
        vb_snap_chunk_idx = 0u;
        vb_snap_chunk_off = 0u;
        vb_presnap_data.clear();
    }

    void Swap(DrawFrameArenas& o) noexcept {
        cbuf_chunks.swap(o.cbuf_chunks);
        cbuf_blocks.swap(o.cbuf_blocks);
        std::swap(cbuf_chunk_idx, o.cbuf_chunk_idx);
        std::swap(cbuf_chunk_off, o.cbuf_chunk_off);
        state_chunks.swap(o.state_chunks);
        std::swap(state_chunk_idx, o.state_chunk_idx);
        std::swap(state_chunk_off, o.state_chunk_off);
        mesh_chunks.swap(o.mesh_chunks);
        std::swap(mesh_chunk_idx, o.mesh_chunk_idx);
        std::swap(mesh_chunk_off, o.mesh_chunk_off);
        xfb_chunks.swap(o.xfb_chunks);
        std::swap(xfb_chunk_idx, o.xfb_chunk_idx);
        std::swap(xfb_chunk_off, o.xfb_chunk_off);
        tess_chunks.swap(o.tess_chunks);
        std::swap(tess_chunk_idx, o.tess_chunk_idx);
        std::swap(tess_chunk_off, o.tess_chunk_off);
        vb_snap_chunks.swap(o.vb_snap_chunks);
        std::swap(vb_snap_chunk_idx, o.vb_snap_chunk_idx);
        std::swap(vb_snap_chunk_off, o.vb_snap_chunk_off);
        vb_presnap_data.swap(o.vb_presnap_data);
    }

    DrawCbufBlock* AllocCbufBlock(uint32_t entry_count, uint32_t owner_draw) {
        const size_t bytes = sizeof(DrawCbufBlock) + static_cast<size_t>(entry_count) * sizeof(DrawCbufEntry);
        if (cbuf_chunks.empty()) {
            cbuf_chunks.push_back(std::make_unique<uint8_t[]>(kCbufChunkBytes));
            cbuf_chunk_idx = 0u;
            cbuf_chunk_off = 0u;
        }
        if (cbuf_chunk_off + bytes > kCbufChunkBytes) {
            ++cbuf_chunk_idx;
            cbuf_chunk_off = 0u;
            if (cbuf_chunk_idx >= cbuf_chunks.size()) {
                cbuf_chunks.push_back(std::make_unique<uint8_t[]>(kCbufChunkBytes));
            }
        }
        auto* blk = reinterpret_cast<DrawCbufBlock*>(cbuf_chunks[cbuf_chunk_idx].get() + cbuf_chunk_off);
        cbuf_chunk_off += bytes;
        blk->owner_draw = owner_draw;
        blk->count = static_cast<uint8_t>(entry_count);
        blk->block_index = static_cast<uint32_t>(cbuf_blocks.size());
        cbuf_blocks.push_back(blk);
        return blk;
    }

    DrawRenderState* AllocState() {
        if (state_chunks.empty()) {
            state_chunks.push_back(std::make_unique<DrawRenderState[]>(kStateChunkCount));
            state_chunk_idx = 0u;
            state_chunk_off = 0u;
        }
        if (state_chunk_off >= kStateChunkCount) {
            ++state_chunk_idx;
            state_chunk_off = 0u;
            if (state_chunk_idx >= state_chunks.size()) {
                state_chunks.push_back(std::make_unique<DrawRenderState[]>(kStateChunkCount));
            }
        }
        return &state_chunks[state_chunk_idx][state_chunk_off++];
    }

    DrawMeshInfo* AllocMesh() {
        if (mesh_chunks.empty()) {
            mesh_chunks.push_back(std::make_unique<DrawMeshInfo[]>(kMeshChunkCount));
            mesh_chunk_idx = 0u;
            mesh_chunk_off = 0u;
        }
        if (mesh_chunk_off >= kMeshChunkCount) {
            ++mesh_chunk_idx;
            mesh_chunk_off = 0u;
            if (mesh_chunk_idx >= mesh_chunks.size()) {
                mesh_chunks.push_back(std::make_unique<DrawMeshInfo[]>(kMeshChunkCount));
            }
        }
        return &mesh_chunks[mesh_chunk_idx][mesh_chunk_off++];
    }

    DrawXfbInfo* AllocXfb() {
        if (xfb_chunks.empty()) {
            xfb_chunks.push_back(std::make_unique<DrawXfbInfo[]>(kXfbChunkCount));
            xfb_chunk_idx = 0u;
            xfb_chunk_off = 0u;
        }
        if (xfb_chunk_off >= kXfbChunkCount) {
            ++xfb_chunk_idx;
            xfb_chunk_off = 0u;
            if (xfb_chunk_idx >= xfb_chunks.size()) {
                xfb_chunks.push_back(std::make_unique<DrawXfbInfo[]>(kXfbChunkCount));
            }
        }
        return &xfb_chunks[xfb_chunk_idx][xfb_chunk_off++];
    }

    DrawTessInfo* AllocTess() {
        if (tess_chunks.empty()) {
            tess_chunks.push_back(std::make_unique<DrawTessInfo[]>(kTessChunkCount));
            tess_chunk_idx = 0u;
            tess_chunk_off = 0u;
        }
        if (tess_chunk_off >= kTessChunkCount) {
            ++tess_chunk_idx;
            tess_chunk_off = 0u;
            if (tess_chunk_idx >= tess_chunks.size()) {
                tess_chunks.push_back(std::make_unique<DrawTessInfo[]>(kTessChunkCount));
            }
        }
        return &tess_chunks[tess_chunk_idx][tess_chunk_off++];
    }

    DrawVbSnapshot* AllocVbSnap() {
        if (vb_snap_chunks.empty()) {
            vb_snap_chunks.push_back(std::make_unique<DrawVbSnapshot[]>(kVbSnapChunkCount));
            vb_snap_chunk_idx = 0u;
            vb_snap_chunk_off = 0u;
        }
        if (vb_snap_chunk_off >= kVbSnapChunkCount) {
            ++vb_snap_chunk_idx;
            vb_snap_chunk_off = 0u;
            if (vb_snap_chunk_idx >= vb_snap_chunks.size()) {
                vb_snap_chunks.push_back(std::make_unique<DrawVbSnapshot[]>(kVbSnapChunkCount));
            }
        }
        DrawVbSnapshot* s = &vb_snap_chunks[vb_snap_chunk_idx][vb_snap_chunk_off++];
        *s = DrawVbSnapshot{};
        return s;
    }

    // Deep-copy DrawCbufBlocks (and optional DrawTessInfos) into dst_arenas and remap pointers (for --repeat replay).
    // DrawRenderState and DrawMeshInfo are immutable and remain valid in the source arena.
    void CloneCbufsInto(DrawFrameArenas& dst_arenas, const std::vector<DrawResources>& src_res,
                        std::vector<DrawResources>& dst_res) const {
        dst_arenas.ResetCbufs();
        dst_arenas.tess_chunk_idx = 0u;
        dst_arenas.tess_chunk_off = 0u;
        dst_res = src_res;
        const size_t nb = cbuf_blocks.size();
        if (nb > 0u) {
            std::vector<DrawCbufBlock*> remap(nb, nullptr);
            for (size_t i = 0; i < nb; ++i) {
                const DrawCbufBlock* src = cbuf_blocks[i];
                DrawCbufBlock* copy = dst_arenas.AllocCbufBlock(src->count, src->owner_draw);
                const size_t total = sizeof(DrawCbufBlock) + static_cast<size_t>(src->count) * sizeof(DrawCbufEntry);
                std::memcpy(copy, src, total);
                copy->block_index = static_cast<uint32_t>(i);
                remap[i] = copy;
            }
            for (auto& dr : dst_res) {
                if (dr.cbufs != nullptr && dr.cbufs->block_index < nb) {
                    dr.cbufs = remap[dr.cbufs->block_index];
                }
            }
        }
        if (!tess_chunks.empty()) {
            for (auto& dr : dst_res) {
                if (dr.tess != nullptr) {
                    DrawTessInfo* copy = dst_arenas.AllocTess();
                    *copy = *dr.tess;
                    dr.tess = copy;
                }
            }
        }
        // Immutable vb_presnap_data remains valid in the source arena alongside state/mesh.
    }
};

// ComputeDispatchPacket::barrier_flags bits (uses the 4-byte alignment padding at offset 44..47,
// preserving exact .mframe binary layout; legacy captures leave this 0 and use hazard overlap).
constexpr uint32_t kCsBarrierTracked = 1u << 0;
constexpr uint32_t kCsBarrierBefore  = 1u << 1;

// KeplerCompute QMD dispatch packet interleaved with graphics PassBatches.
struct ComputeDispatchPacket {
    uint64_t code_va = 0;
    uint32_t grid[3]{1, 1, 1};
    uint32_t block[3]{64, 1, 1};
    uint32_t shared_mem = 0xC000;
    uint32_t local_mem = 0;
    uint32_t cbuf_mask = 0;
    uint32_t barrier_flags = 0;     // kCsBarrierTracked | kCsBarrierBefore
    uint64_t cbuf_gpu_va[8]{};      // host ubo_ring_ snapshot GPU VA
    uint32_t cbuf_size[8]{};
    uint64_t guest_cbuf_va[8]{};    // guest GPU VA for TIC/SSBO lookup
    uint64_t tic_pool_va = 0;
    uint64_t tsc_pool_va = 0;
    uint32_t before_pass_index = 0; // execute before this graphics pass index
    uint32_t pipeline_id = 0;
    const void* bound_tex[kMaxShaderBindings]{};
    uint64_t bound_sampler[kMaxShaderBindings]{};
    int16_t bound_rt_slot[kMaxShaderBindings]{};    // -1 if not an rt_pool_ slot, else slot index
    int16_t bound_vol_slot[kMaxShaderBindings]{};   // -1 if not a vol_pool_ slot, else slot index
    uint64_t bound_ssbo_va[kMaxShaderBindings]{};
    uint32_t bound_ssbo_sz[kMaxShaderBindings]{};
    uint64_t indirect_gpu_va = 0; // GPU-written VkDispatchIndirectCommand {x,y,z} (e.g. 0xe74)
    int16_t hmma_blit_src_rt = -1;
    int16_t hmma_blit_dst_rt = -1;
    bool hmma_chain_skip = false;
    uint8_t qmd_major = 2u;
    bool is_maxwell_sass = false;
    uint8_t tex_cb_slot = 2u;
};
static_assert(offsetof(ComputeDispatchPacket, barrier_flags) == 44u &&
                  offsetof(ComputeDispatchPacket, cbuf_gpu_va) == 48u,
              "ComputeDispatchPacket::barrier_flags must occupy the 4B padding before cbuf_gpu_va");

// Ordered GPU-to-GPU blit/copy/clear packet emitted by Fermi2D (0x902D) and MaxwellDMA (0xB0B5/0xC0B5)
// so live VRAM render targets, volumes, depth maps, and GPU-written buffers stay 100% coherent on GPU!
enum class GpuCopyKind : uint8_t {
    Fermi2DBlit = 0,
    DmaImageCopy = 1,
    DmaBufferCopy = 2,
    DmaBufferClear = 3,
    InlineBufferWrite = 4,
    DmaImageToBuffer = 5,
};

struct GpuCopyPacket {
    uint32_t before_pass_index = 0;
    uint32_t before_compute_index = 0;
    GpuCopyKind kind = GpuCopyKind::Fermi2DBlit;
    uint8_t src_rt_fmt = 0;
    uint8_t dst_rt_fmt = 0;
    uint8_t filter_linear = 0;
    uint8_t dst_linear = 0;    // pitch-linear destination: guest buffer the CPU can read back
    uint8_t skip_cpu_copy = 0; // Stage1Front skipped fastmem memcpy (src was GPU-written)
    uint8_t dst_pitch_neg = 0; // 1 = negative signed destination pitch (-static_cast<int32_t>(dst_pitch))
    uint8_t reserved_ = 0;
    uint32_t dst_pitch = 0;
    uint16_t src_layer = 0;   // 2D-array / volume slice index (Fermi2D src.layer / DMA src_params.layer)
    uint16_t dst_layer = 0;   // destination slice index (Fermi2D dst.layer / DMA dst_params.layer)
    uint64_t src_va = 0;
    uint64_t dst_va = 0;
    uint32_t src_w = 0;
    uint32_t src_h = 0;
    uint32_t dst_w = 0;
    uint32_t dst_h = 0;
    int32_t sx0 = 0;
    int32_t sy0 = 0;
    int32_t sx1 = 0;
    int32_t sy1 = 0;
    int32_t dx0 = 0;
    int32_t dy0 = 0;
    int32_t dx1 = 0;
    int32_t dy1 = 0;
    uint32_t copy_bytes = 0;
    uint32_t clear_value = 0;
    uint32_t bpp = 4;

    int32_t SignedDstPitch() const {
        return dst_pitch_neg ? -static_cast<int32_t>(dst_pitch) : static_cast<int32_t>(dst_pitch);
    }
};
static_assert(sizeof(GpuCopyPacket) == 104 && offsetof(GpuCopyPacket, dst_pitch) == 16 &&
              offsetof(GpuCopyPacket, src_va) == 24);

// Strictly disjoint draw-index interval where Maxwell3D SET_ZPASS_PIXEL_COUNT (0x545) was active.
struct OccSpan {
    uint32_t first_draw = 0;
    uint32_t draw_count = 0;
};

// Hardware occlusion query report (kM3dSemReport op=2, rpt=21 ZPASS_PIXEL_CNT64 or rpt=2 ZPASS_PIXEL_CNT).
// Sums passed pixels across OccSpans [first_span .. first_span + span_count) and writes to guest_va on fence completion.
struct OcclusionQueryOp {
    uint32_t first_span = 0;
    uint32_t span_count = 0;
    uint64_t guest_va = 0;
    bool long_report = true;
};

struct OccQueryFrame {
    const std::vector<OccSpan>* spans = nullptr;
    const std::vector<OcclusionQueryOp>* queries = nullptr;
};

} // namespace mariachii::gpu
