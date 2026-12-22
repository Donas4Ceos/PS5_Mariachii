// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "gpu/draw_packet.h"
#include "gpu/gmmu_table.h"
#include "gpu/image_history.h"

#include <cstdint>
#include <unordered_map>
#include <vector>

namespace mariachii::gpu {

// Version 2 appends fenced buffer inputs and ordered copy/query data after guest pages.
// Version 4 wraps the core packets with checksummed prior images, textures and the corresponding output.
constexpr uint32_t kMframePageLimit = 1u;
constexpr uint32_t kMframeBufferLimit = 2u;
constexpr uint32_t kMframeGeometryLimit = 4u;
constexpr uint32_t kMframeDrawResourcesV2 = 1u << 28; // full 32 vertex attribs / 16 VB streams
constexpr uint32_t kMframeDeltaFrame = 1u << 26;      // delta frame inside an MSEQ01 multi-frame sequence
struct MframeHeader {
    char magic[8] = {'M', 'F', 'R', 'A', 'M', 'E', '0', '1'};
    uint32_t version = 2;
    uint32_t flags = 0;
    uint64_t frame_num = 0;
    uint64_t present_rt_va = 0;
    uint32_t shown_w = 1920;
    uint32_t shown_h = 1080;
    uint32_t flip_v = 0;
    uint32_t vertex_slices = 0; // v3 preserves offsets in the recorded vertex ring
    uint64_t orig_ubo_base = 0;
    uint64_t ubo_slot_start = 0;
    uint64_t ubo_slice_bytes = 0;
    uint32_t pass_count = 0;
    uint32_t draw_count = 0;
    uint32_t dres_count = 0;
    uint32_t comp_count = 0;
    uint32_t copy_count = 0;
    uint32_t gmmu_count = 0;
    uint32_t page_count = 0;
    uint32_t ssbo_patch_count = 0;
};

struct MframePageRecord {
    uint64_t cpu_va = 0; // 4 KiB aligned guest CPU VA
    // followed by 4096 raw bytes
};

struct MframeSsboPatch {
    uint64_t gpu_va = 0;
    uint32_t size = 0;
    uint32_t reserved = 0;
    // followed by `size` raw bytes (live GPU-written SSBO contents)
};

struct MframeTail {
    uint32_t inline_bytes = 0;
    uint32_t span_count = 0;
    uint32_t query_count = 0;
};

// Snapshot inputs are byte offsets in the live pools, independent of device addresses.
enum MframeStorageFlags : uint32_t {
    kStorageWritten = 1, kStorageCpuPatch = 2, kStorageProbed = 4,
};
struct MframeBufferInfo {
    uint64_t offset = 0, checksum = 0;
};
struct MframeBindingSlot {
    uint64_t gpu_va = 0, key = 0;  // texture view key or byte offset in the storage pool
    uint32_t index = 0, size = 0;
    uint16_t binding = 0;
    uint8_t type = 0, compute = 0;
    uint32_t fallback = 0;
};
struct MframeBinding : MframeBindingSlot {
    uint64_t source = 0; // logical shader lookup, zero in older captures
};
static_assert(sizeof(MframeBindingSlot) == 32 && sizeof(MframeBinding) == 40);
struct MframeProbe {
    uint64_t gpu_va = 0;
    uint32_t index = 0, binding = 0, format = 0, width = 0, height = 0, compute = 0;
    uint8_t samples[16][16]{};
};
struct MframeTexture {
    ImageHistory image{};
    uint64_t view_key = 0, guest_bytes = 0;
    uint32_t width = 0, height = 0, block_height = 0, view_type = 0, base_mip = 0, view_mips = 0;
    VkComponentMapping components{};
};
struct MframeTextureData {
    MframeTexture descriptor{};
    std::vector<uint8_t> resident;
    std::vector<ImageHistoryRecord> stripes;
};
struct MframePoolSnapDesc {
    uint64_t pool_va = 0ull;
    uint32_t offset = 0u;
    uint32_t entry_count = 0u;
};
static_assert(sizeof(MframePoolSnapDesc) == 16);

struct MframeTicTscSnapshots {
    std::vector<uint8_t> tic_bytes;
    std::vector<MframePoolSnapDesc> tic_snaps;
    std::vector<uint16_t> draw_tic_snap;
    std::vector<uint16_t> comp_tic_snap;

    std::vector<uint8_t> tsc_bytes;
    std::vector<MframePoolSnapDesc> tsc_snaps;
    std::vector<uint16_t> draw_tsc_snap;
    std::vector<uint16_t> comp_tsc_snap;

    bool Empty() const { return tic_snaps.size() <= 1u && tsc_snaps.size() <= 1u; }
};

struct MframeStage1Channel {
    static constexpr uint32_t kNumRegs = 0xE00u;
    static constexpr uint32_t kNumComputeRegs = 0x800u;
    static constexpr uint32_t kNumDataRamWords = 4096u;
    static constexpr uint32_t kNumFermi2dRegs = 0x258u;

    int32_t id = 0;
    uint32_t shadow_ram_mode = 1u;
    uint32_t shadow_dirty_cnt = 0u;
    uint32_t compute_tex_cb_index = 2u;
    uint32_t mme_write_offset = 0u;
    uint32_t mme_bind_ptr = 0u;
    uint32_t compute_mme_write_offset = 0u;
    uint32_t compute_mme_bind_ptr = 0u;
    uint32_t root_table_sel = 0u;
    uint32_t root_table_off = 0u;
    uint8_t root_tables_loaded = 0u;
    uint8_t compute_uploaded = 0u;
    uint8_t pad0_[2]{};
    uint32_t subch_class[8]{};
    uint64_t zeta_va = 0ull;
    uint64_t tic_pool_va = 0ull;
    uint64_t tsc_pool_va = 0ull;
    uint64_t program_region_va = 0ull;
    uint64_t bound_cbuf_va[5][18]{};
    uint32_t bound_cbuf_size[5][18]{};
    uint32_t cbuf_bound_mask[5]{};
    uint32_t root_tables[8][64]{};
    uint64_t dma_src_addr = 0ull;
    uint64_t dma_dst_addr = 0ull;
    uint32_t dma_pitch_in = 0u;
    uint32_t dma_pitch_out = 0u;
    uint32_t dma_line_len = 0u;
    uint32_t dma_line_count = 0u;
    uint32_t dma_remap[3]{};
    uint32_t dma_dst_params[6]{};
    uint32_t dma_src_params[6]{};
    uint32_t regs[kNumRegs]{};
    uint32_t shadow_regs[kNumRegs]{};
    uint8_t shadow_saved[kNumRegs]{};
    uint32_t compute_regs[kNumComputeRegs]{};
    uint32_t dram[kNumDataRamWords]{};
    uint32_t fermi2d_regs[kNumFermi2dRegs]{};
};

struct MframeStage1Sem {
    uint64_t addr = 0ull;
    uint32_t value = 0u;
    uint8_t flags = 0u;
    uint8_t pad_[3]{};
};

struct MframeStage1Msaa {
    uint64_t va = 0ull;
    uint8_t log2_x = 0u;
    uint8_t log2_y = 0u;
    uint8_t pad_[6]{};
};

struct MframeStage1RecentRt {
    uint64_t va = 0ull;
    uint64_t end_va = 0ull;
};

struct MframeStage1Snapshot {
    uint32_t version = 1u;
    uint32_t cur_channel = 0u;
    uint8_t seen_maxwell_class = 0u;
    uint8_t seen_ampere_class = 0u;
    uint8_t pad_[2]{};
    uint32_t mme_positions[256]{};
    uint32_t compute_mme_positions[256]{};
    std::vector<uint32_t> mme_code_ram;
    std::vector<uint32_t> compute_mme_code_ram;
    std::vector<MframeStage1Channel> channels;
    std::vector<MframeStage1Sem> sem_entries;
    std::vector<MframeStage1Msaa> msaa_surfaces;
    std::vector<MframeStage1RecentRt> recent_rts;
};

struct MframeRawPushbuf {
    int32_t channel_id = 0;
    uint32_t next_hdr = 0u;
    uint64_t base_gpu_va = 0ull;
    std::vector<uint32_t> words;
};

struct MframeStage1Data {
    MframeStage1Snapshot snapshot;
    std::vector<MframeRawPushbuf> pushbufs;
    std::vector<uint64_t> read_pages; // transient capture-time 4 KiB CPU page VAs read during Stage 1

    bool Empty() const { return snapshot.channels.empty() && pushbufs.empty(); }
    void Clear() {
        snapshot = {};
        pushbufs.clear();
        read_pages.clear();
    }
};

constexpr char kMseqMagic[8] = {'M', 'S', 'E', 'Q', '0', '1', '\0', '\0'};
constexpr uint32_t kMseqFooterMagic = 0x454E4453u; // "SDNE"
constexpr uint32_t kMseqFlagDeltaPages = 1u << 0;
constexpr uint32_t kMseqFlagTriggerPassDelta = 1u << 1;

struct MseqHeader {
    char magic[8] = {'M', 'S', 'E', 'Q', '0', '1', '\0', '\0'};
    uint32_t version = 1u;
    uint32_t frame_count = 0u;
    uint32_t flags = 0u;
    uint32_t reserved = 0u;
};
static_assert(sizeof(MseqHeader) == 24);

struct MseqFooter {
    uint32_t magic_end = kMseqFooterMagic;
    uint32_t frame_count = 0u;
    uint64_t frames_hash = 0ull;
};
static_assert(sizeof(MseqFooter) == 16);

struct MframeCaptureInput {
    struct Buffer {
        uint64_t gpu_va;
        uint32_t size;
        const uint8_t* data;
        uint64_t pool_offset = 0;
        uint32_t flags = 0;
    };
    bool extended = false;
    bool is_delta_frame = false;
    const class CaptureReads* reads = nullptr;
    const std::vector<uint64_t>* extra_pages = nullptr;
    std::unordered_map<uint64_t, uint64_t>* delta_page_hashes = nullptr;
    std::vector<MframeBinding> bindings;
    bool (*send_chunk)(void*, uint32_t, const uint8_t*, size_t) = nullptr;
    void* chunk_user = nullptr;
    uint32_t request = 0;
    std::vector<Buffer> buffers;
    std::vector<Buffer> vertex_slices;
    std::vector<std::pair<uint64_t, uint64_t>> texture_ranges;
    const std::vector<uint8_t>* inline_data = nullptr;
    OccQueryFrame occ{};
    const uint8_t* (*read_guest)(const uint8_t*, size_t, uint8_t*, void*) = nullptr;
    uint64_t frame_num = 0;
    uint64_t present_rt_va = 0;
    uint32_t shown_w = 1920;
    uint32_t shown_h = 1080;
    bool flip_v = false;
    const uint8_t* fastmem_base = nullptr;
    const std::vector<PassBatch>* passes = nullptr;
    const std::vector<DrawPacket>* draws = nullptr;
    const std::vector<DrawResources>* draw_res = nullptr;
    const std::vector<ComputeDispatchPacket>* computes = nullptr;
    const std::vector<GpuCopyPacket>* gpu_copies = nullptr;
    const GmmuTable::MapEntry* gmmu_maps = nullptr;
    size_t gmmu_count = 0;
    uint64_t orig_ubo_base = 0;
    const uint8_t* ubo_mapped = nullptr;
    size_t ubo_slot_start = 0;
    size_t ubo_slice_bytes = 0;
    uint64_t (*translate_span)(uint64_t gpu_va, uint64_t* out_contig, void* user) = nullptr;
    void* translate_user = nullptr;
    const MframeTicTscSnapshots* tic_tsc_snaps = nullptr;
};

struct MframeData {
    MframeHeader hdr{};
    std::vector<PassBatch> passes;
    std::vector<DrawPacket> draws;
    std::vector<DrawResources> draw_res;
    DrawFrameArenas arenas;
    std::vector<ComputeDispatchPacket> computes;
    std::vector<GpuCopyPacket> gpu_copies;
    std::vector<GmmuTable::MapEntry> gmmu_maps;
    std::vector<uint8_t> ubo_slice;
    struct Page {
        uint64_t cpu_va = 0;
        uint8_t data[4096]{};
    };
    std::vector<Page> pages;
    struct SsboPatch {
        uint64_t gpu_va = 0;
        MframeBufferInfo info{};
        uint32_t flags = 0;
        std::vector<uint8_t> data;
    };
    std::vector<SsboPatch> ssbo_patches;
    std::vector<SsboPatch> vertex_slices;
    std::vector<uint8_t> inline_data;
    std::vector<OccSpan> spans;
    std::vector<OcclusionQueryOp> queries;
    std::vector<ImageHistoryRecord> history;
    std::vector<MframeTextureData> textures;
    std::vector<MframeBinding> bindings;
    std::vector<MframeProbe> probes;
    std::vector<uint32_t> reference;
    VkFormat reference_format = VK_FORMAT_UNDEFINED;
    MframeTicTscSnapshots tic_tsc_snaps;
    MframeStage1Data stage1;
    bool is_delta_frame = false;
    uint64_t capture_ns = 0;
    double decompress_ms = 0;
};

struct MseqData {
    MseqHeader hdr{};
    std::vector<MframeData> frames;
    double decompress_ms = 0.0;
};

uint64_t MframeChecksum(const void* data, size_t size);
uint64_t MseqMixFrameHash(uint64_t running_hash, uint64_t frame_num, uint32_t pass_count, uint32_t draw_count);

// During a live capture the only retained output is one transport chunk.
class MframeStream {
public:
    MframeStream() = default;
    ~MframeStream();
    MframeStream(const MframeStream&) = delete;
    MframeStream& operator=(const MframeStream&) = delete;
    bool Begin(const MframeCaptureInput& input);
    static bool SaveHistory(void* user, const ImageHistory& h, const uint8_t* data, size_t size);
    static bool SaveStripe(void* user, const ImageHistory& h, uint8_t* data, size_t size);
    bool SaveTexture(const MframeTexture& texture, const uint8_t* resident);
    bool SaveCore(MframeCaptureInput& input);
    bool SaveOutput(const uint32_t* rgba, VkFormat format, const std::vector<MframeProbe>& probes);
    bool SaveStage1(const MframeStage1Data& stage1);
    bool Finish();
    std::vector<std::vector<uint8_t>> TakeChunks() { return std::move(chunks_); }
private:
    bool Put(const void* data, size_t size);
    bool Flush();
    bool Section(uint32_t type, const void* meta, size_t meta_size, const void* bytes, size_t size);
    uint64_t start_ = 0, total_ = 0, frame_ = 0, checksum_ = 0;
    size_t used_ = 0;
    uint32_t count_ = 0, request_ = 0;
    void* ctx_ = nullptr;
    void* user_ = nullptr;
    bool (*send_)(void*, uint32_t, const uint8_t*, size_t) = nullptr;
    std::vector<std::vector<uint8_t>> chunks_;
};

// Keep each compressed block independent in the heap while sending one zstd stream.
bool CaptureMframeChunks(const MframeCaptureInput& in, std::vector<std::vector<uint8_t>>* chunks,
                         size_t max_page_bytes);

// Serializes & Zstd-compresses a live frame into `out_zstd` (caps raw page payload at `max_page_bytes`).
bool CaptureMframeToBuffer(const MframeCaptureInput& in, std::vector<uint8_t>* out_zstd,
                           size_t max_page_bytes = 192ull * 1024 * 1024);

// Decompresses & parses a `.mframe` file or buffer for offline Linux Vulkan replay.
bool LoadMframeFromBuffer(const uint8_t* data, size_t size, MframeData* out);
bool LoadMframeFromFile(const char* path, MframeData* out);

// Multi-frame `.mseq` (`MSEQ01`) detection, streaming & loading.
bool IsMseqBuffer(const uint8_t* data, size_t size);
bool IsMseqFile(const char* path);
bool LoadMseqFromBuffer(const uint8_t* data, size_t size, MseqData* out);
bool LoadMseqFromFile(const char* path, MseqData* out);

} // namespace mariachii::gpu
