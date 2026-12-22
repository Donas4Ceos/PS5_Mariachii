// NVDEC layouts adapted for Mariachii on 2026-12-22 from PS5_Lichii e1965a8.
// SPDX-FileCopyrightText: Copyright 2020 yuzu Emulator Project
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
// Earlier yuzu contributions are GPL-2.0-or-later. See NOTICE.md.

#pragma once

#include "video/host1x_cdma.h"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <vector>

namespace mariachii::video {

enum class NvdecCodecId : uint64_t {
    None = 0x0,
    H264 = 0x3,
    VP8 = 0x5,
    H265 = 0x7,
    VP9 = 0x9,
    AV1 = 0xA,
};

// Exact Tegra NVDEC register word indices (verified against open-source Lichii nvdec_common.h).
struct NvdecRegIndex {
    static constexpr uint32_t kNumRegs = 0x178u;
    static constexpr uint32_t kSetCodecId = 0x80u;
    static constexpr uint32_t kExecute = 0xC0u;
    static constexpr uint32_t kControlParams = 0x100u;
    static constexpr uint32_t kPictureInfoOffset = 0x101u;
    static constexpr uint32_t kFrameBitstreamOffset = 0x102u;
    static constexpr uint32_t kFrameNumber = 0x103u;
    static constexpr uint32_t kH264SliceDataOffsets = 0x104u;
    static constexpr uint32_t kFrameStatsOffset = 0x109u;
    static constexpr uint32_t kH264LastSurfaceLumaOffset = 0x10Au;
    static constexpr uint32_t kH264LastSurfaceChromaOffset = 0x10Bu;
    static constexpr uint32_t kSurfaceLumaOffsetsBase = 0x10Cu;   // 17 entries: 0x10C..0x11C
    static constexpr uint32_t kSurfaceChromaOffsetsBase = 0x11Du; // 17 entries: 0x11D..0x12D
    static constexpr uint32_t kNumSurfaceOffsets = 17u;
    static constexpr uint32_t kVp8ProbDataOffset = 0x150u;
    static constexpr uint32_t kVp8HeaderPartitionBufOffset = 0x151u;
    static constexpr uint32_t kVp9ProbTabBufferOffset = 0x170u;
    static constexpr uint32_t kVp9CtxCounterBufferOffset = 0x171u;
    static constexpr uint32_t kVp9SegmentReadBufferOffset = 0x172u;
    static constexpr uint32_t kVp9SegmentWriteBufferOffset = 0x173u;
    static constexpr uint32_t kVp9ColMvWriteBufferOffset = 0x175u;
    static constexpr uint32_t kVp9ColMvReadBufferOffset = 0x176u;
};

// ---- Exact H.264 NVDEC parameter structures ----

struct NvdecOffset32 {
    uint32_t offset;
    constexpr uint64_t Address() const noexcept { return static_cast<uint64_t>(offset) << 8; }
};
static_assert(sizeof(NvdecOffset32) == 0x4u);

struct H264ParameterSet {
    int32_t log2_max_pic_order_cnt_lsb_minus4;  // 0x00
    int32_t delta_pic_order_always_zero_flag;   // 0x04
    int32_t frame_mbs_only_flag;                // 0x08
    uint32_t pic_width_in_mbs;                  // 0x0C
    uint32_t frame_height_in_mbs;               // 0x10
    uint32_t surface_format_bits;               // 0x14
    uint32_t entropy_coding_mode_flag;          // 0x18
    int32_t pic_order_present_flag;             // 0x1C
    int32_t num_refidx_l0_default_active;       // 0x20
    int32_t num_refidx_l1_default_active;       // 0x24
    int32_t deblocking_filter_control_present;  // 0x28
    int32_t redundant_pic_cnt_present_flag;     // 0x2C
    uint32_t transform_8x8_mode_flag;           // 0x30
    uint32_t pitch_luma;                        // 0x34
    uint32_t pitch_chroma;                      // 0x38
    NvdecOffset32 luma_top_offset;              // 0x3C
    NvdecOffset32 luma_bot_offset;              // 0x40
    NvdecOffset32 luma_frame_offset;            // 0x44
    NvdecOffset32 chroma_top_offset;            // 0x48
    NvdecOffset32 chroma_bot_offset;            // 0x4C
    NvdecOffset32 chroma_frame_offset;          // 0x50
    uint32_t hist_buffer_size;                  // 0x54
    // Split as 2x uint32_t so alignof(H264ParameterSet) == 4 (keeps H264DecoderContext == 0x2FC).
    uint32_t flags_lo;                          // 0x58
    uint32_t flags_hi;                          // 0x5C

    constexpr uint64_t FlagsRaw() const noexcept {
        return static_cast<uint64_t>(flags_lo) | (static_cast<uint64_t>(flags_hi) << 32);
    }
    constexpr bool MbaffFrame() const noexcept { return ExtractBits(FlagsRaw(), 0, 1) != 0; }
    constexpr bool Direct8x8Inference() const noexcept { return ExtractBits(FlagsRaw(), 1, 1) != 0; }
    constexpr bool WeightedPred() const noexcept { return ExtractBits(FlagsRaw(), 2, 1) != 0; }
    constexpr bool ConstrainedIntraPred() const noexcept { return ExtractBits(FlagsRaw(), 3, 1) != 0; }
    constexpr uint32_t Log2MaxFrameNumMinus4() const noexcept { return static_cast<uint32_t>(ExtractBits(FlagsRaw(), 8, 4)); }
    constexpr uint32_t ChromaFormatIdc() const noexcept { return static_cast<uint32_t>(ExtractBits(FlagsRaw(), 12, 2)); }
    constexpr uint32_t PicOrderCntType() const noexcept { return static_cast<uint32_t>(ExtractBits(FlagsRaw(), 14, 2)); }
    constexpr int32_t PicInitQpMinus26() const noexcept { return static_cast<int32_t>(ExtractSBits(FlagsRaw(), 16, 6)); }
    constexpr int32_t ChromaQpIndexOffset() const noexcept { return static_cast<int32_t>(ExtractSBits(FlagsRaw(), 22, 5)); }
    constexpr int32_t SecondChromaQpIndexOffset() const noexcept { return static_cast<int32_t>(ExtractSBits(FlagsRaw(), 27, 5)); }
    constexpr uint32_t WeightedBipredIdc() const noexcept { return static_cast<uint32_t>(ExtractBits(FlagsRaw(), 32, 2)); }
    constexpr uint32_t CurrPicIdx() const noexcept { return static_cast<uint32_t>(ExtractBits(FlagsRaw(), 34, 7)); }
    constexpr uint32_t FrameNumber() const noexcept { return static_cast<uint32_t>(ExtractBits(FlagsRaw(), 46, 16)); }
};
static_assert(sizeof(H264ParameterSet) == 0x60u);
static_assert(offsetof(H264ParameterSet, flags_lo) == 0x58u);

struct H264DpbEntry {
    uint32_t flags;
    uint32_t field_order_cnt[2];
    uint32_t frame_idx;
};
static_assert(sizeof(H264DpbEntry) == 0x10u);

struct H264DisplayParam {
    uint32_t flags;
    int32_t output_top[2];
    int32_t output_bottom[2];
    uint32_t hist0;
    uint32_t hist1;
};
static_assert(sizeof(H264DisplayParam) == 0x1Cu);

struct H264DecoderContext {
    uint32_t pad0[13];                     // 0x000
    uint8_t eos[16];                       // 0x034
    uint8_t explicit_eos_present_flag;     // 0x044
    uint8_t hint_dump_en;                  // 0x045
    uint8_t pad1[2];                       // 0x046
    uint32_t stream_len;                   // 0x048
    uint32_t slice_count;                  // 0x04C
    uint32_t mbhist_buffer_size;           // 0x050
    uint32_t gptimer_timeout_value;        // 0x054
    H264ParameterSet h264_parameter_set;   // 0x058
    int32_t curr_field_order_cnt[2];       // 0x0B8
    H264DpbEntry dpb[16];                  // 0x0C0
    uint8_t weight_scale_4x4[0x60];        // 0x1C0
    uint8_t weight_scale_8x8[0x80];        // 0x220
    uint8_t num_inter_view_refs[2];        // 0x2A0
    uint8_t reserved2[14];                 // 0x2A2
    int8_t inter_view_refidx[2][16];       // 0x2B0
    uint32_t extra_flags;                  // 0x2D0 (bit 1 = qpprime_y_zero_transform_bypass_flag)
    H264DisplayParam display_param;        // 0x2D4
    uint32_t reserved4[3];                 // 0x2F0

    constexpr bool QpPrimeYZeroTransformBypass() const noexcept {
        return (extra_flags & 2u) != 0u;
    }
};
static_assert(sizeof(H264DecoderContext) == 0x2FCu);
static_assert(offsetof(H264DecoderContext, stream_len) == 0x48u);
static_assert(offsetof(H264DecoderContext, h264_parameter_set) == 0x58u);
static_assert(offsetof(H264DecoderContext, dpb) == 0xC0u);
static_assert(offsetof(H264DecoderContext, weight_scale_4x4) == 0x1C0u);

// ---- Exact VP8 NVDEC parameter structure ----

struct Vp8PictureInfo {
    uint32_t pad0[14];                     // 0x00
    uint16_t frame_width;                  // 0x38
    uint16_t frame_height;                 // 0x3A
    uint8_t key_frame;                     // 0x3C
    uint8_t version;                       // 0x3D
    uint8_t surface_format_bits;           // 0x3E
    uint8_t error_conceal_on;              // 0x3F
    uint32_t first_part_size;              // 0x40
    uint32_t hist_buffer_size;             // 0x44
    uint32_t vld_buffer_size;              // 0x48
    uint32_t frame_stride[2];              // 0x4C
    uint32_t luma_top_offset;              // 0x54
    uint32_t luma_bot_offset;              // 0x58
    uint32_t luma_frame_offset;            // 0x5C
    uint32_t chroma_top_offset;            // 0x60
    uint32_t chroma_bot_offset;            // 0x64
    uint32_t chroma_frame_offset;          // 0x68
    uint8_t display_params[0x1C];          // 0x6C
    int8_t current_output_memory_layout;   // 0x88
    int8_t output_memory_layout[3];        // 0x89
    uint8_t segmentation_feature_update;   // 0x8C
    uint8_t pad1[3];                       // 0x8D
    uint32_t result_value;                 // 0x90
    uint32_t partition_offset[8];          // 0x94
    uint32_t pad2[3];                      // 0xB4
};
static_assert(sizeof(Vp8PictureInfo) == 0xC0u);

// ---- Exact VP9 NVDEC parameter structures ----

struct Vp9FrameDimensions {
    int16_t width = 0;
    int16_t height = 0;
    int16_t luma_pitch = 0;
    int16_t chroma_pitch = 0;
};
static_assert(sizeof(Vp9FrameDimensions) == 0x8u);

struct Vp9Segmentation {
    uint8_t enabled = 0;
    uint8_t update_map = 0;
    uint8_t temporal_update = 0;
    uint8_t abs_delta = 0;
    std::array<std::array<uint8_t, 4>, 8> feature_enabled{};
    std::array<std::array<int16_t, 4>, 8> feature_data{};

    bool operator==(const Vp9Segmentation& rhs) const noexcept = default;
};
static_assert(sizeof(Vp9Segmentation) == 0x64u);

struct Vp9LoopFilter {
    uint8_t mode_ref_delta_enabled = 0;
    std::array<int8_t, 4> ref_deltas{};
    std::array<int8_t, 2> mode_deltas{};
};
static_assert(sizeof(Vp9LoopFilter) == 0x7u);

struct Vp9EntropyProbs {
    std::array<uint8_t, 36> y_mode_prob{};
    std::array<uint8_t, 64> partition_prob{};
    std::array<uint8_t, 1728> coef_probs{};
    std::array<uint8_t, 8> switchable_interp_prob{};
    std::array<uint8_t, 28> inter_mode_prob{};
    std::array<uint8_t, 4> intra_inter_prob{};
    std::array<uint8_t, 5> comp_inter_prob{};
    std::array<uint8_t, 10> single_ref_prob{};
    std::array<uint8_t, 5> comp_ref_prob{};
    std::array<uint8_t, 6> tx_32x32_prob{};
    std::array<uint8_t, 4> tx_16x16_prob{};
    std::array<uint8_t, 2> tx_8x8_prob{};
    std::array<uint8_t, 3> skip_probs{};
    std::array<uint8_t, 3> joints{};
    std::array<uint8_t, 2> sign{};
    std::array<uint8_t, 20> classes{};
    std::array<uint8_t, 2> class_0{};
    std::array<uint8_t, 20> prob_bits{};
    std::array<uint8_t, 12> class_0_fr{};
    std::array<uint8_t, 6> fr{};
    std::array<uint8_t, 2> class_0_hp{};
    std::array<uint8_t, 2> high_precision{};
};
static_assert(sizeof(Vp9EntropyProbs) == 0x7B4u);

struct Vp9PictureInfoRaw {
    uint32_t pad0[12];                     // 0x00
    uint32_t bitstream_size;               // 0x30
    uint32_t pad1[5];                      // 0x34
    Vp9FrameDimensions last_frame_size;    // 0x48
    Vp9FrameDimensions golden_frame_size;  // 0x50
    Vp9FrameDimensions alt_frame_size;     // 0x58
    Vp9FrameDimensions current_frame_size; // 0x60
    uint32_t vp9_flags;                    // 0x68
    std::array<int8_t, 4> ref_frame_sign_bias; // 0x6C
    uint8_t first_level;                   // 0x70
    uint8_t sharpness_level;               // 0x71
    uint8_t base_q_index;                  // 0x72
    uint8_t y_dc_delta_q;                  // 0x73
    uint8_t uv_ac_delta_q;                 // 0x74
    uint8_t uv_dc_delta_q;                 // 0x75
    uint8_t lossless;                      // 0x76
    uint8_t tx_mode;                       // 0x77
    uint8_t allow_high_precision_mv;       // 0x78
    uint8_t interp_filter;                 // 0x79
    uint8_t reference_mode;                // 0x7A
    uint8_t pad2[3];                       // 0x7B
    uint8_t log2_tile_cols;                // 0x7E
    uint8_t log2_tile_rows;                // 0x7F
    Vp9Segmentation segmentation;          // 0x80
    Vp9LoopFilter loop_filter;             // 0xE4
    uint8_t pad3[21];                      // 0xEB
};
static_assert(sizeof(Vp9PictureInfoRaw) == 0x100u);
static_assert(offsetof(Vp9PictureInfoRaw, bitstream_size) == 0x30u);
static_assert(offsetof(Vp9PictureInfoRaw, last_frame_size) == 0x48u);
static_assert(offsetof(Vp9PictureInfoRaw, first_level) == 0x70u);
static_assert(offsetof(Vp9PictureInfoRaw, segmentation) == 0x80u);
static_assert(offsetof(Vp9PictureInfoRaw, loop_filter) == 0xE4u);

struct Vp9EntropyProbsRaw {
    std::array<uint8_t, 10 * 10 * 8> kf_bmode_prob;    // 0x000
    std::array<uint8_t, 10 * 10 * 1> kf_bmode_probB;   // 0x320
    std::array<uint8_t, 3> ref_pred_probs;             // 0x384
    std::array<uint8_t, 7> mb_segment_tree_probs;      // 0x387
    std::array<uint8_t, 3> segment_pred_probs;         // 0x38E
    std::array<uint8_t, 4> ref_scores;                 // 0x391
    std::array<uint8_t, 2> prob_comppred;              // 0x395
    uint8_t pad0[9];                                   // 0x397
    std::array<uint8_t, 10 * 8> kf_uv_mode_prob;       // 0x3A0
    std::array<uint8_t, 10 * 1> kf_uv_mode_probB;      // 0x3F0
    uint8_t pad1[6];                                   // 0x3FA
    std::array<uint8_t, 28> inter_mode_prob;           // 0x400
    std::array<uint8_t, 4> intra_inter_prob;           // 0x41C
    uint8_t pad2[80];                                  // 0x420
    std::array<uint8_t, 2> tx_8x8_prob;                // 0x470
    std::array<uint8_t, 4> tx_16x16_prob;              // 0x472
    std::array<uint8_t, 6> tx_32x32_prob;              // 0x476
    std::array<uint8_t, 4> y_mode_prob_e8;             // 0x47C
    std::array<std::array<uint8_t, 8>, 4> y_mode_prob_e0e7; // 0x480
    uint8_t pad3[64];                                  // 0x4A0
    std::array<uint8_t, 64> partition_prob;            // 0x4E0
    uint8_t pad4[10];                                  // 0x520
    std::array<uint8_t, 8> switchable_interp_prob;     // 0x52A
    std::array<uint8_t, 5> comp_inter_prob;            // 0x532
    std::array<uint8_t, 3> skip_probs;                 // 0x537
    uint8_t pad5[1];                                   // 0x53A
    std::array<uint8_t, 3> joints;                     // 0x53B
    std::array<uint8_t, 2> sign;                       // 0x53E
    std::array<uint8_t, 2> class_0;                    // 0x540
    std::array<uint8_t, 6> fr;                         // 0x542
    std::array<uint8_t, 2> class_0_hp;                 // 0x548
    std::array<uint8_t, 2> high_precision;             // 0x54A
    std::array<uint8_t, 20> classes;                   // 0x54C
    std::array<uint8_t, 12> class_0_fr;                // 0x560
    std::array<uint8_t, 20> pred_bits;                 // 0x56C
    std::array<uint8_t, 10> single_ref_prob;           // 0x580
    std::array<uint8_t, 5> comp_ref_prob;              // 0x58A
    uint8_t pad6[17];                                  // 0x58F
    std::array<uint8_t, 2304> coef_probs;              // 0x5A0
};
static_assert(sizeof(Vp9EntropyProbsRaw) == 0xEA0u);
static_assert(offsetof(Vp9EntropyProbsRaw, inter_mode_prob) == 0x400u);
static_assert(offsetof(Vp9EntropyProbsRaw, tx_8x8_prob) == 0x470u);
static_assert(offsetof(Vp9EntropyProbsRaw, partition_prob) == 0x4E0u);
static_assert(offsetof(Vp9EntropyProbsRaw, class_0) == 0x540u);
static_assert(offsetof(Vp9EntropyProbsRaw, class_0_fr) == 0x560u);
static_assert(offsetof(Vp9EntropyProbsRaw, coef_probs) == 0x5A0u);

// Standalone bit writers exposed for unit testing.
class H264BitWriter {
public:
    void WriteU(int32_t value, int32_t value_sz);
    void WriteSe(int32_t value);
    void WriteUe(uint32_t value);
    void WriteBit(bool state);
    void End();
    void WriteScalingList(const uint8_t* list, size_t start, size_t count);

    const std::vector<uint8_t>& Bytes() const noexcept { return byte_array_; }
    std::vector<uint8_t>& Bytes() noexcept { return byte_array_; }

private:
    void WriteBits(int32_t value, int32_t bit_count);
    void WriteExpGolombU(uint32_t value);
    void WriteExpGolombS(int32_t value);
    int32_t GetFreeBits();
    void Flush();

    int32_t buffer_ = 0;
    int32_t buffer_pos_ = 0;
    std::vector<uint8_t> byte_array_;
};

class VpxBitStreamWriter {
public:
    void WriteU(uint32_t value, uint32_t value_size);
    void WriteS(int32_t value, uint32_t value_size);
    void WriteDeltaQ(uint32_t value);
    void WriteBit(bool state);
    void Flush();

    const std::vector<uint8_t>& Bytes() const noexcept { return byte_array_; }
    std::vector<uint8_t>& Bytes() noexcept { return byte_array_; }

private:
    void WriteBits(uint32_t value, uint32_t bit_count);
    int32_t GetFreeBits();

    int32_t buffer_ = 0;
    int32_t buffer_pos_ = 0;
    std::vector<uint8_t> byte_array_;
};

class VpxRangeEncoder {
public:
    VpxRangeEncoder();
    void Write(int32_t value, int32_t value_size);
    void Write(bool bit);
    void Write(bool bit, int32_t probability);
    void End();

    const std::vector<uint8_t>& Bytes() const noexcept { return buffer_; }
    std::vector<uint8_t>& Bytes() noexcept { return buffer_; }

private:
    std::vector<uint8_t> buffer_;
    uint32_t low_value_ = 0u;
    uint32_t range_ = 0xFFu;
    int32_t count_ = -24;
};

// Host1x NVDEC software engine (H.264, VP8, VP9 via FFmpeg libavcodec).
class Host1xNvdec {
public:
    Host1xNvdec(uint32_t ch_id, const uint8_t* fastmem_base, const Host1xIovaTable* iova_table,
                Host1xFrameQueue* frame_queue, std::atomic<uint64_t>* decoded_counter);
    ~Host1xNvdec();

    Host1xNvdec(const Host1xNvdec&) = delete;
    Host1xNvdec& operator=(const Host1xNvdec&) = delete;

    void ProcessMethod(uint32_t method, uint32_t arg);

private:
    struct FrameOffsets {
        bool interlaced = false;
        bool hidden = false;
        uint64_t luma = 0;
        uint64_t luma_bottom = 0;
    };

    struct Vp9FrameInfo {
        uint32_t bitstream_size = 0;
        std::array<uint64_t, 4> frame_offsets{};
        std::array<int8_t, 4> ref_frame_sign_bias{};
        int32_t base_q_index = 0;
        int32_t y_dc_delta_q = 0;
        int32_t uv_dc_delta_q = 0;
        int32_t uv_ac_delta_q = 0;
        int32_t transform_mode = 0;
        int32_t interp_filter = 0;
        int32_t reference_mode = 0;
        int32_t log2_tile_cols = 0;
        int32_t log2_tile_rows = 0;
        std::array<int8_t, 4> ref_deltas{};
        std::array<int8_t, 2> mode_deltas{};
        Vp9EntropyProbs entropy{};
        Vp9FrameDimensions frame_size{};
        uint8_t first_level = 0;
        uint8_t sharpness_level = 0;
        bool is_key_frame = false;
        bool intra_only = false;
        bool last_frame_was_key = false;
        bool error_resilient_mode = false;
        bool last_frame_shown = false;
        bool show_frame = true;
        bool lossless = false;
        bool allow_high_precision_mv = false;
        bool segment_enabled = false;
        bool mode_ref_delta_enabled = false;
        Vp9Segmentation segmentation{};
        std::array<uint8_t, 7> seg_tree_probs{};
        std::array<uint8_t, 3> seg_pred_probs{};
    };

    struct Vp9FrameContainer {
        Vp9FrameInfo info{};
        std::vector<uint8_t> bit_stream;
    };

    uint64_t RegAddr(uint32_t reg_idx) const noexcept {
        return regs_[reg_idx] << 8;
    }

    void SelectCodec(NvdecCodecId codec);
    void CloseFfmpeg();
    void Execute();

    bool ComposeH264(std::vector<uint8_t>& out, FrameOffsets* out_offsets);
    bool ComposeVp8(std::vector<uint8_t>& out, FrameOffsets* out_offsets);
    bool ComposeVp9(std::vector<uint8_t>& out, FrameOffsets* out_offsets);

    Vp9FrameInfo ReadVp9PictureInfo();
    Vp9FrameContainer PopVp9CurrentFrame();
    VpxBitStreamWriter ComposeVp9UncompressedHeader();
    std::vector<uint8_t> ComposeVp9CompressedHeader();
    void WriteVp9Segmentation(VpxBitStreamWriter& writer);

    void DecodePacket(const uint8_t* data, size_t size, const FrameOffsets& offsets);

    uint32_t ch_id_ = 0;
    const uint8_t* fastmem_base_ = nullptr;
    const Host1xIovaTable* iova_table_ = nullptr;
    Host1xFrameQueue* frame_queue_ = nullptr;
    std::atomic<uint64_t>* decoded_counter_ = nullptr;

    std::array<uint64_t, NvdecRegIndex::kNumRegs> regs_{};
    NvdecCodecId active_codec_ = NvdecCodecId::None;

    // Codec state
    bool h264_first_frame_ = true;

    std::array<int8_t, 4> vp9_lf_ref_deltas_{};
    std::array<int8_t, 2> vp9_lf_mode_deltas_{};
    Vp9FrameContainer vp9_next_frame_{};
    std::array<Vp9EntropyProbs, 4> vp9_frame_ctxs_{};
    bool vp9_swap_ref_indices_ = false;
    Vp9Segmentation vp9_last_segmentation_{};
    Vp9FrameInfo vp9_curr_info_{};
    Vp9EntropyProbs vp9_prev_probs_{};

    std::vector<uint8_t> pkt_scratch_;
    std::deque<FrameOffsets> pending_offsets_;
    int64_t next_pts_ = 0;

    // Opaque FFmpeg handles (AVCodecContext* and AVPacket* when FFmpeg is enabled).
    void* av_ctx_ = nullptr;
    void* av_pkt_ = nullptr;
};

} // namespace mariachii::video
