// VIC definitions adapted for Mariachii on 2026-12-22 from PS5_Lichii e1965a8.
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
#include <memory>
#include <vector>

namespace mariachii::video {

// Exact Tegra VIC pixel format enum (verified against open-source Lichii vic.h).
enum class VicPixelFormat : uint32_t {
    A8 = 0,
    L8 = 1,
    R8 = 4,
    B8G8R8 = 29,
    R8G8B8 = 30,
    A8B8G8R8 = 31, // Little-endian memory bytes: [R, G, B, A]
    A8R8G8B8 = 32, // Little-endian memory bytes: [B, G, R, A]
    B8G8R8A8 = 33, // Little-endian memory bytes: [A, R, G, B]
    R8G8B8A8 = 34, // Little-endian memory bytes: [A, B, G, R]
    X8B8G8R8 = 35, // Little-endian memory bytes: [R, G, B, X]
    X8R8G8B8 = 36, // Little-endian memory bytes: [B, G, R, X]
    B8G8R8X8 = 37,
    R8G8B8X8 = 38,
    Y8__U8V8_N420 = 67, // NV21 (Y plane + interleaved V, U plane)
    Y8__V8U8_N420 = 68, // NV12 (Y plane + interleaved U, V plane)
    Y8__U8__V8_N420 = 72,
};

enum class VicBlkKind : uint32_t {
    Pitch = 0,
    Generic_16Bx2 = 1,
    BlNaive = 2,
    BlKeplerXbarRaw = 3,
    Vp2Tiled = 15,
};

struct VicOffset {
    uint32_t offset;
    constexpr uint64_t Address() const noexcept { return static_cast<uint64_t>(offset) << 8; }
};
static_assert(sizeof(VicOffset) == 0x4u);

struct VicPlaneOffsets {
    VicOffset luma;
    VicOffset chroma_u;
    VicOffset chroma_v;
};
static_assert(sizeof(VicPlaneOffsets) == 0xCu);

// ---- Exact VIC ConfigStruct layout (0x610 bytes, verified against Lichii vic.h) ----

struct VicPipeConfig {
    uint32_t downsample_word = 0;
    uint32_t reserved2 = 0;
    uint32_t reserved3 = 0;
    uint32_t reserved4 = 0;
};
static_assert(sizeof(VicPipeConfig) == 0x10u);

struct VicOutputConfig {
    uint64_t config_bits = 0;
    uint32_t target_rect_lr = 0; // [0..13] left, [16..29] right
    uint32_t target_rect_tb = 0; // [0..13] top,  [16..29] bottom

    constexpr uint32_t AlphaFillMode() const noexcept { return static_cast<uint32_t>(ExtractBits(config_bits, 0, 3)); }
    constexpr uint32_t BackgroundA() const noexcept { return static_cast<uint32_t>(ExtractBits(config_bits, 6, 10)); }
    constexpr uint32_t BackgroundR() const noexcept { return static_cast<uint32_t>(ExtractBits(config_bits, 16, 10)); }
    constexpr uint32_t BackgroundG() const noexcept { return static_cast<uint32_t>(ExtractBits(config_bits, 26, 10)); }
    constexpr uint32_t BackgroundB() const noexcept { return static_cast<uint32_t>(ExtractBits(config_bits, 36, 10)); }
    constexpr bool FlipX() const noexcept { return ExtractBits(config_bits, 48, 1) != 0; }
    constexpr bool FlipY() const noexcept { return ExtractBits(config_bits, 49, 1) != 0; }
    constexpr bool Transpose() const noexcept { return ExtractBits(config_bits, 50, 1) != 0; }
    constexpr uint32_t TargetRectLeft() const noexcept { return target_rect_lr & 0x3FFFu; }
    constexpr uint32_t TargetRectRight() const noexcept { return (target_rect_lr >> 16) & 0x3FFFu; }
    constexpr uint32_t TargetRectTop() const noexcept { return target_rect_tb & 0x3FFFu; }
    constexpr uint32_t TargetRectBottom() const noexcept { return (target_rect_tb >> 16) & 0x3FFFu; }
};
static_assert(sizeof(VicOutputConfig) == 0x10u);

struct VicOutputSurfaceConfig {
    uint32_t format_word = 0;  // [0..6] pixel_format, [11..14] blk_kind, [15..18] blk_height (log2 GOBs)
    uint32_t surface_dims = 0; // [0..13] width-1, [14..27] height-1
    uint32_t luma_dims = 0;    // [0..13] width-1, [14..27] height-1
    uint32_t chroma_dims = 0;  // [0..13] width-1, [14..27] height-1

    constexpr VicPixelFormat PixelFormat() const noexcept {
        return static_cast<VicPixelFormat>(format_word & 0x7Fu);
    }
    constexpr VicBlkKind BlockKind() const noexcept {
        return static_cast<VicBlkKind>((format_word >> 11) & 0xFu);
    }
    constexpr uint32_t BlockHeightLog2() const noexcept {
        return (format_word >> 15) & 0xFu;
    }
    constexpr uint32_t SurfaceWidth() const noexcept { return (surface_dims & 0x3FFFu) + 1u; }
    constexpr uint32_t SurfaceHeight() const noexcept { return ((surface_dims >> 14) & 0x3FFFu) + 1u; }
    constexpr uint32_t LumaWidth() const noexcept { return (luma_dims & 0x3FFFu) + 1u; }
    constexpr uint32_t LumaHeight() const noexcept { return ((luma_dims >> 14) & 0x3FFFu) + 1u; }
    constexpr uint32_t ChromaWidth() const noexcept { return (chroma_dims & 0x3FFFu) + 1u; }
    constexpr uint32_t ChromaHeight() const noexcept { return ((chroma_dims >> 14) & 0x3FFFu) + 1u; }

    // Helper for constructing config structs cleanly in tests.
    static constexpr VicOutputSurfaceConfig Pack(VicPixelFormat fmt, VicBlkKind blk_kind,
                                                 uint32_t blk_height_log2,
                                                 uint32_t surf_w, uint32_t surf_h,
                                                 uint32_t luma_w, uint32_t luma_h,
                                                 uint32_t chroma_w = 1u,
                                                 uint32_t chroma_h = 1u) noexcept {
        VicOutputSurfaceConfig c{};
        c.format_word = (static_cast<uint32_t>(fmt) & 0x7Fu) |
                        ((static_cast<uint32_t>(blk_kind) & 0xFu) << 11) |
                        ((blk_height_log2 & 0xFu) << 15);
        c.surface_dims = ((surf_w > 0u ? surf_w - 1u : 0u) & 0x3FFFu) |
                         (((surf_h > 0u ? surf_h - 1u : 0u) & 0x3FFFu) << 14);
        c.luma_dims = ((luma_w > 0u ? luma_w - 1u : 0u) & 0x3FFFu) |
                      (((luma_h > 0u ? luma_h - 1u : 0u) & 0x3FFFu) << 14);
        c.chroma_dims = ((chroma_w > 0u ? chroma_w - 1u : 0u) & 0x3FFFu) |
                        (((chroma_h > 0u ? chroma_h - 1u : 0u) & 0x3FFFu) << 14);
        return c;
    }
};
static_assert(sizeof(VicOutputSurfaceConfig) == 0x10u);

struct VicMatrixStruct {
    uint64_t q0 = 0;
    uint64_t q1 = 0;
    uint64_t q2 = 0;
    uint64_t q3 = 0;

    constexpr bool Enabled() const noexcept { return ExtractBits(q1, 63, 1) != 0; }
};
static_assert(sizeof(VicMatrixStruct) == 0x20u);

struct VicClearRectStruct {
    uint32_t rect0_lr = 0;
    uint32_t rect0_tb = 0;
    uint32_t rect1_lr = 0;
    uint32_t rect1_tb = 0;
};
static_assert(sizeof(VicClearRectStruct) == 0x10u);

struct VicSlotConfig {
    uint64_t q0 = 0; // bit 0: slot_enable, [16..19]: frame_format
    uint64_t q1 = 0;
    uint64_t q2 = 0; // [32..41]: planar_alpha
    uint64_t q3 = 0;
    uint64_t source_rect_lr = 0;
    uint64_t source_rect_tb = 0;
    uint64_t dest_rect = 0;
    uint32_t reserved22 = 0;
    uint32_t reserved23 = 0;

    constexpr bool SlotEnable() const noexcept { return (q0 & 1ull) != 0ull; }
    constexpr uint32_t FrameFormat() const noexcept { return static_cast<uint32_t>(ExtractBits(q0, 16, 4)); }
    constexpr uint32_t PlanarAlpha() const noexcept { return static_cast<uint32_t>(ExtractBits(q2, 32, 10)); }
};
static_assert(sizeof(VicSlotConfig) == 0x40u);

struct VicSlotSurfaceConfig {
    uint32_t format_word = 0;
    uint32_t surface_dims = 0;
    uint32_t luma_dims = 0;
    uint32_t chroma_dims = 0;

    constexpr VicPixelFormat PixelFormat() const noexcept {
        return static_cast<VicPixelFormat>(format_word & 0x7Fu);
    }
    constexpr uint32_t SurfaceWidth() const noexcept { return (surface_dims & 0x3FFFu) + 1u; }
    constexpr uint32_t SurfaceHeight() const noexcept { return ((surface_dims >> 14) & 0x3FFFu) + 1u; }
};
static_assert(sizeof(VicSlotSurfaceConfig) == 0x10u);

struct VicLumaKeyStruct {
    uint64_t q0 = 0;
    uint64_t q1 = 0;
};
static_assert(sizeof(VicLumaKeyStruct) == 0x10u);

struct VicBlendingSlotStruct {
    uint32_t w[4]{};
};
static_assert(sizeof(VicBlendingSlotStruct) == 0x10u);

struct VicSlotStruct {
    VicSlotConfig config;
    VicSlotSurfaceConfig surface_config;
    VicLumaKeyStruct luma_key;
    VicMatrixStruct color_matrix;
    VicMatrixStruct gamut_matrix;
    VicBlendingSlotStruct blending;
};
static_assert(sizeof(VicSlotStruct) == 0xB0u);

struct VicConfigStruct {
    VicPipeConfig pipe_config;
    VicOutputConfig output_config;
    VicOutputSurfaceConfig output_surface_config;
    VicMatrixStruct out_color_matrix;
    std::array<VicClearRectStruct, 4> clear_rects;
    std::array<VicSlotStruct, 8> slot_structs;
};
static_assert(offsetof(VicConfigStruct, pipe_config) == 0x00u);
static_assert(offsetof(VicConfigStruct, output_config) == 0x10u);
static_assert(offsetof(VicConfigStruct, output_surface_config) == 0x20u);
static_assert(offsetof(VicConfigStruct, out_color_matrix) == 0x30u);
static_assert(offsetof(VicConfigStruct, clear_rects) == 0x50u);
static_assert(offsetof(VicConfigStruct, slot_structs) == 0x90u);
static_assert(sizeof(VicConfigStruct) == 0x610u);

// Exact VIC register file (byte_offset / 4 = method index).
struct VicRegisters {
    static constexpr size_t kNumRegs = 0x446u;

    union {
        struct {
            uint32_t pad0[0xC0];
            uint32_t execute;                         // 0x0300 (method 0xC0)
            uint32_t pad1[0x3F];
            VicPlaneOffsets surfaces[8][8];           // 0x0400 (method 0x100..0x1BF)
            uint32_t picture_index;                   // 0x0700 (method 0x1C0)
            uint32_t control_params;                  // 0x0704 (method 0x1C1)
            VicOffset config_struct_offset;           // 0x0708 (method 0x1C2)
            VicOffset filter_struct_offset;           // 0x070C (method 0x1C3)
            VicOffset palette_offset;                 // 0x0710 (method 0x1C4)
            VicOffset hist_offset;                    // 0x0714 (method 0x1C5)
            uint32_t context_id;                      // 0x0718 (method 0x1C6)
            uint32_t fce_ucode_size;                  // 0x071C (method 0x1C7)
            VicPlaneOffsets output_surface;           // 0x0720 (method 0x1C8..0x1CA)
            VicOffset fce_ucode_offset;               // 0x072C (method 0x1CB)
            uint32_t pad2[0x4];
            uint32_t slot_context_ids[8];             // 0x0740
            VicOffset comp_tag_buffer_offsets[8];     // 0x0760
            VicOffset history_buffer_offset[8];       // 0x0780
            uint32_t pad3[0x25D];
            uint32_t pm_trigger_end;                  // 0x1114
        };
        std::array<uint32_t, kNumRegs> reg_array;
    };
};
static_assert(offsetof(VicRegisters, execute) == 0x300u);
static_assert(offsetof(VicRegisters, surfaces) == 0x400u);
static_assert(offsetof(VicRegisters, picture_index) == 0x700u);
static_assert(offsetof(VicRegisters, control_params) == 0x704u);
static_assert(offsetof(VicRegisters, config_struct_offset) == 0x708u);
static_assert(offsetof(VicRegisters, output_surface) == 0x720u);
static_assert(offsetof(VicRegisters, slot_context_ids) == 0x740u);
static_assert(offsetof(VicRegisters, history_buffer_offset) == 0x780u);
static_assert(offsetof(VicRegisters, pm_trigger_end) == 0x1114u);
static_assert(sizeof(VicRegisters) == 0x1118u);

struct VicMethodIndex {
    static constexpr uint32_t kExecute = static_cast<uint32_t>(offsetof(VicRegisters, execute) / 4u);
    static constexpr uint32_t kSurfacesBase = static_cast<uint32_t>(offsetof(VicRegisters, surfaces) / 4u);
    static constexpr uint32_t kConfigStructOffset = static_cast<uint32_t>(offsetof(VicRegisters, config_struct_offset) / 4u);
    static constexpr uint32_t kOutputLumaOffset = static_cast<uint32_t>(offsetof(VicRegisters, output_surface.luma) / 4u);
    static constexpr uint32_t kOutputChromaUOffset = static_cast<uint32_t>(offsetof(VicRegisters, output_surface.chroma_u) / 4u);
    static constexpr uint32_t kOutputChromaVOffset = static_cast<uint32_t>(offsetof(VicRegisters, output_surface.chroma_v) / 4u);
};

// Host1x VIC (Video Image Compositor) engine.
// Reads ConfigStruct via Host1xIovaTable, fetches decoded frames from Host1xFrameQueue,
// performs color-space conversion & scaling (libswscale on FFmpeg builds, built-in YUV->RGB/NV12
// fallback on host builds), writes Pitch or Generic_16Bx2 (exact bh = 1<<out_block_height,
// maxwell_gob = true) output to guest RAM, and notifies on_guest_write.
class Host1xVic {
public:
    Host1xVic(uint32_t ch_id, uint8_t* fastmem_base, const Host1xIovaTable* iova_table,
              Host1xFrameQueue* frame_queue, Host1xCallbacks callbacks,
              std::atomic<uint64_t>* written_counter);
    ~Host1xVic();

    Host1xVic(const Host1xVic&) = delete;
    Host1xVic& operator=(const Host1xVic&) = delete;

    void ProcessMethod(uint32_t method, uint32_t arg);

private:
    void Execute();
    void WriteRgbOutput(const VicConfigStruct& cfg, const Host1xFrame& frame, VicPixelFormat fmt);
    void WriteNv12Output(const VicConfigStruct& cfg, const Host1xFrame& frame, bool swap_uv);
    void ConvertFrameToRgb(const Host1xFrame& frame, VicPixelFormat fmt,
                           uint32_t dst_w, uint32_t dst_h, uint8_t* dst, uint32_t dst_stride);
    void ConvertFrameToNv12(const Host1xFrame& frame, bool swap_uv,
                            uint32_t dst_w, uint32_t dst_h,
                            uint8_t* dst_y, uint32_t y_stride,
                            uint8_t* dst_uv, uint32_t uv_stride);

    uint32_t ch_id_ = 0;
    uint32_t nvdec_ch_id_ = 0;
    uint8_t* fastmem_base_ = nullptr;
    const Host1xIovaTable* iova_table_ = nullptr;
    Host1xFrameQueue* frame_queue_ = nullptr;
    Host1xCallbacks callbacks_{};
    std::atomic<uint64_t>* written_counter_ = nullptr;

    VicRegisters regs_{};
    std::shared_ptr<Host1xFrame> last_frame_;

    void* sws_ctx_ = nullptr; // SwsContext* on FFmpeg builds
    std::vector<uint8_t> linear_scratch_;
    std::vector<uint8_t> chroma_scratch_;
    std::vector<uint8_t> swizzle_scratch_;
};

} // namespace mariachii::video
