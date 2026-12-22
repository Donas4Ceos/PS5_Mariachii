// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "video/host1x_vic.h"
#include "gpu/tegra_swizzle.h"
#include "platform/ps5/log.h"

#include <algorithm>
#include <cstring>

#if !defined(MARIACHII_HOST_BUILD) || defined(MARIACHII_HOST_FFMPEG)
#define MARIACHII_HOST1X_HAS_FFMPEG 1
extern "C" {
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wconversion"
#include <libavutil/frame.h>
#include <libavutil/pixfmt.h>
#include <libswscale/swscale.h>
#pragma GCC diagnostic pop
}
#else
#define MARIACHII_HOST1X_HAS_FFMPEG 0
#endif

namespace mariachii::video {

namespace {

inline uint8_t ClampU8(int32_t v) noexcept {
    if (v < 0) return 0u;
    if (v > 255) return 255u;
    return static_cast<uint8_t>(v);
}

inline void StoreRgbPixel(uint8_t* dst, VicPixelFormat fmt,
                          uint8_t r, uint8_t g, uint8_t b, uint8_t a) noexcept {
    switch (fmt) {
    case VicPixelFormat::A8R8G8B8:
    case VicPixelFormat::X8R8G8B8:
        dst[0] = b;
        dst[1] = g;
        dst[2] = r;
        dst[3] = a;
        break;
    case VicPixelFormat::B8G8R8A8:
    case VicPixelFormat::B8G8R8X8:
        dst[0] = a;
        dst[1] = r;
        dst[2] = g;
        dst[3] = b;
        break;
    case VicPixelFormat::R8G8B8A8:
    case VicPixelFormat::R8G8B8X8:
        dst[0] = a;
        dst[1] = b;
        dst[2] = g;
        dst[3] = r;
        break;
    case VicPixelFormat::A8B8G8R8:
    case VicPixelFormat::X8B8G8R8:
    default:
        dst[0] = r;
        dst[1] = g;
        dst[2] = b;
        dst[3] = a;
        break;
    }
}

void ApplyFlipRgb(uint8_t* buf, uint32_t w, uint32_t h, uint32_t stride,
                  bool flip_x, bool flip_y) {
    if (!flip_x && !flip_y) return;
    if (flip_y) {
        std::vector<uint8_t> tmp(w * 4u);
        for (uint32_t y = 0; y < h / 2u; ++y) {
            uint8_t* row_a = buf + static_cast<size_t>(y) * stride;
            uint8_t* row_b = buf + static_cast<size_t>(h - 1u - y) * stride;
            std::memcpy(tmp.data(), row_a, w * 4u);
            std::memcpy(row_a, row_b, w * 4u);
            std::memcpy(row_b, tmp.data(), w * 4u);
        }
    }
    if (flip_x) {
        for (uint32_t y = 0; y < h; ++y) {
            uint8_t* row = buf + static_cast<size_t>(y) * stride;
            for (uint32_t x = 0; x < w / 2u; ++x) {
                uint8_t* a = row + x * 4u;
                uint8_t* b = row + (w - 1u - x) * 4u;
                for (uint32_t c = 0; c < 4u; ++c) {
                    std::swap(a[c], b[c]);
                }
            }
        }
    }
}

#if MARIACHII_HOST1X_HAS_FFMPEG
AVPixelFormat VicFormatToAvRgb(VicPixelFormat fmt) noexcept {
    switch (fmt) {
    case VicPixelFormat::A8R8G8B8:
    case VicPixelFormat::X8R8G8B8:
        return AV_PIX_FMT_BGRA;
    case VicPixelFormat::B8G8R8A8:
    case VicPixelFormat::B8G8R8X8:
        return AV_PIX_FMT_ARGB;
    case VicPixelFormat::R8G8B8A8:
    case VicPixelFormat::R8G8B8X8:
        return AV_PIX_FMT_ABGR;
    case VicPixelFormat::A8B8G8R8:
    case VicPixelFormat::X8B8G8R8:
    default:
        return AV_PIX_FMT_RGBA;
    }
}
#endif

// Portable software YUV420P/NV12 -> RGB32 converter (used on host builds without FFmpeg,
// or if a synthetic software Host1xFrame is pushed into FrameQueue).
void SoftwareConvertYuvToRgb(const Host1xFrame& frame, VicPixelFormat fmt,
                             uint32_t dst_w, uint32_t dst_h,
                             uint8_t* dst, uint32_t dst_stride) {
    if (frame.width == 0u || frame.height == 0u || dst_w == 0u || dst_h == 0u) return;
    if (frame.plane[0] == nullptr || frame.plane[1] == nullptr) return;
    const bool is_planar = (frame.format == Host1xFrameFormat::Yuv420p);
    if (is_planar && frame.plane[2] == nullptr) return;

    const bool bt709 = (frame.colorspace == 1) ||
                       (frame.colorspace == 0 && frame.height >= 720u);
    // Fixed-point 16-bit fractional coefficients (ITU-R BT.709 vs BT.601).
    const int32_t cy = frame.full_range ? 65536 : 76284;
    const int32_t y_off = frame.full_range ? 0 : 16;
    const int32_t cr_v = bt709 ? (frame.full_range ? 103206 : 117504)
                               : (frame.full_range ? 91881 : 104597);
    const int32_t cg_u = bt709 ? (frame.full_range ? -12276 : -13954)
                               : (frame.full_range ? -22554 : -25675);
    const int32_t cg_v = bt709 ? (frame.full_range ? -30679 : -34903)
                               : (frame.full_range ? -46802 : -53279);
    const int32_t cb_u = bt709 ? (frame.full_range ? 121608 : 138453)
                               : (frame.full_range ? 116130 : 132201);

    const uint32_t src_w = frame.width;
    const uint32_t src_h = frame.height;
    const uint32_t src_cw = (src_w + 1u) / 2u;
    const uint32_t src_ch = (src_h + 1u) / 2u;

    for (uint32_t y = 0; y < dst_h; ++y) {
        const uint32_t sy = (src_h == dst_h) ? y : static_cast<uint32_t>((static_cast<uint64_t>(y) * src_h) / dst_h);
        const uint32_t scy = std::min(sy >> 1, src_ch > 0u ? src_ch - 1u : 0u);
        const uint8_t* y_row = frame.plane[0] + static_cast<size_t>(sy) * static_cast<size_t>(frame.stride[0]);
        const uint8_t* u_row = frame.plane[1] + static_cast<size_t>(scy) * static_cast<size_t>(frame.stride[1]);
        const uint8_t* v_row = is_planar
                                   ? (frame.plane[2] + static_cast<size_t>(scy) * static_cast<size_t>(frame.stride[2]))
                                   : nullptr;
        uint8_t* out_row = dst + static_cast<size_t>(y) * dst_stride;

        for (uint32_t x = 0; x < dst_w; ++x) {
            const uint32_t sx = (src_w == dst_w) ? x : static_cast<uint32_t>((static_cast<uint64_t>(x) * src_w) / dst_w);
            const uint32_t scx = std::min(sx >> 1, src_cw > 0u ? src_cw - 1u : 0u);
            const int32_t yv = static_cast<int32_t>(y_row[sx]) - y_off;
            int32_t uv = 0;
            int32_t vv = 0;
            if (is_planar) {
                uv = static_cast<int32_t>(u_row[scx]) - 128;
                vv = static_cast<int32_t>(v_row[scx]) - 128;
            } else {
                uv = static_cast<int32_t>(u_row[scx * 2u + 0u]) - 128;
                vv = static_cast<int32_t>(u_row[scx * 2u + 1u]) - 128;
            }
            const int32_t y_scaled = cy * yv + 32768;
            const uint8_t r = ClampU8((y_scaled + cr_v * vv) >> 16);
            const uint8_t g = ClampU8((y_scaled + cg_u * uv + cg_v * vv) >> 16);
            const uint8_t b = ClampU8((y_scaled + cb_u * uv) >> 16);
            StoreRgbPixel(out_row + x * 4u, fmt, r, g, b, 255u);
        }
    }
}

void SoftwareConvertYuvToNv12(const Host1xFrame& frame, bool swap_uv,
                              uint32_t dst_w, uint32_t dst_h,
                              uint8_t* dst_y, uint32_t y_stride,
                              uint8_t* dst_uv, uint32_t uv_stride) {
    if (frame.width == 0u || frame.height == 0u || dst_w == 0u || dst_h == 0u) return;
    if (frame.plane[0] == nullptr || frame.plane[1] == nullptr) return;
    const bool is_planar = (frame.format == Host1xFrameFormat::Yuv420p);
    if (is_planar && frame.plane[2] == nullptr) return;

    const uint32_t src_w = frame.width;
    const uint32_t src_h = frame.height;
    const uint32_t src_cw = (src_w + 1u) / 2u;
    const uint32_t src_ch = (src_h + 1u) / 2u;
    const uint32_t dst_cw = (dst_w + 1u) / 2u;
    const uint32_t dst_ch = (dst_h + 1u) / 2u;

    for (uint32_t y = 0; y < dst_h; ++y) {
        const uint32_t sy = (src_h == dst_h) ? y : static_cast<uint32_t>((static_cast<uint64_t>(y) * src_h) / dst_h);
        const uint8_t* y_row = frame.plane[0] + static_cast<size_t>(sy) * static_cast<size_t>(frame.stride[0]);
        uint8_t* out_y = dst_y + static_cast<size_t>(y) * y_stride;
        if (src_w == dst_w) {
            std::memcpy(out_y, y_row, dst_w);
        } else {
            for (uint32_t x = 0; x < dst_w; ++x) {
                const uint32_t sx = static_cast<uint32_t>((static_cast<uint64_t>(x) * src_w) / dst_w);
                out_y[x] = y_row[sx];
            }
        }
    }

    for (uint32_t cy = 0; cy < dst_ch; ++cy) {
        const uint32_t scy = (src_ch == dst_ch)
                                 ? cy
                                 : std::min(static_cast<uint32_t>((static_cast<uint64_t>(cy) * src_ch) / dst_ch),
                                            src_ch > 0u ? src_ch - 1u : 0u);
        const uint8_t* u_row = frame.plane[1] + static_cast<size_t>(scy) * static_cast<size_t>(frame.stride[1]);
        const uint8_t* v_row = is_planar
                                   ? (frame.plane[2] + static_cast<size_t>(scy) * static_cast<size_t>(frame.stride[2]))
                                   : nullptr;
        uint8_t* out_uv = dst_uv + static_cast<size_t>(cy) * uv_stride;
        for (uint32_t cx = 0; cx < dst_cw; ++cx) {
            const uint32_t scx = (src_cw == dst_cw)
                                     ? cx
                                     : std::min(static_cast<uint32_t>((static_cast<uint64_t>(cx) * src_cw) / dst_cw),
                                                src_cw > 0u ? src_cw - 1u : 0u);
            uint8_t u = 128u;
            uint8_t v = 128u;
            if (is_planar) {
                u = u_row[scx];
                v = v_row[scx];
            } else {
                u = u_row[scx * 2u + 0u];
                v = u_row[scx * 2u + 1u];
            }
            out_uv[cx * 2u + 0u] = swap_uv ? v : u;
            out_uv[cx * 2u + 1u] = swap_uv ? u : v;
        }
    }
}

} // namespace

Host1xVic::Host1xVic(uint32_t ch_id, uint8_t* fastmem_base, const Host1xIovaTable* iova_table,
                     Host1xFrameQueue* frame_queue, Host1xCallbacks callbacks,
                     std::atomic<uint64_t>* written_counter)
    : ch_id_(ch_id),
      fastmem_base_(fastmem_base),
      iova_table_(iova_table),
      frame_queue_(frame_queue),
      callbacks_(callbacks),
      written_counter_(written_counter) {}

Host1xVic::~Host1xVic() {
#if MARIACHII_HOST1X_HAS_FFMPEG
    if (sws_ctx_ != nullptr) {
        sws_freeContext(static_cast<SwsContext*>(sws_ctx_));
        sws_ctx_ = nullptr;
    }
#else
    sws_ctx_ = nullptr;
#endif
}

void Host1xVic::ProcessMethod(uint32_t method, uint32_t arg) {
    if (method < VicRegisters::kNumRegs) {
        regs_.reg_array[method] = arg;
    }
    if (method == VicMethodIndex::kExecute) {
        Execute();
    }
}

void Host1xVic::Execute() {
    if (iova_table_ == nullptr || fastmem_base_ == nullptr || frame_queue_ == nullptr) return;

    VicConfigStruct cfg{};
    if (!iova_table_->ReadGuest(fastmem_base_, regs_.config_struct_offset.Address(),
                                &cfg, sizeof(cfg))) {
        return;
    }

    std::shared_ptr<Host1xFrame> frame;
    for (size_t i = 0; i < cfg.slot_structs.size(); ++i) {
        if (!cfg.slot_structs[i].config.SlotEnable()) continue;
        const uint64_t luma_offset = regs_.surfaces[i][0].luma.Address();
        if (nvdec_ch_id_ == 0u || !frame_queue_->IsOpen(nvdec_ch_id_)) {
            nvdec_ch_id_ = frame_queue_->VicFindNvdecChannelFromOffset(luma_offset);
        }
        auto got = frame_queue_->GetFrame(nvdec_ch_id_, luma_offset);
        if (!got) {
            // Re-bind in case a new NVDEC channel took over while a prior channel is still open.
            const uint32_t rebound = frame_queue_->VicFindNvdecChannelFromOffset(luma_offset);
            if (rebound != 0u && rebound != nvdec_ch_id_) {
                nvdec_ch_id_ = rebound;
                got = frame_queue_->GetFrame(nvdec_ch_id_, luma_offset);
            }
        }
        if (got) {
            frame = std::move(got);
            break;
        }
    }

    if (frame) {
        last_frame_ = frame;
    } else if (last_frame_) {
        frame = last_frame_;
    } else {
        return;
    }

    const VicPixelFormat fmt = cfg.output_surface_config.PixelFormat();
    switch (fmt) {
    case VicPixelFormat::A8B8G8R8:
    case VicPixelFormat::X8B8G8R8:
    case VicPixelFormat::A8R8G8B8:
    case VicPixelFormat::X8R8G8B8:
    case VicPixelFormat::B8G8R8A8:
    case VicPixelFormat::B8G8R8X8:
    case VicPixelFormat::R8G8B8A8:
    case VicPixelFormat::R8G8B8X8:
        WriteRgbOutput(cfg, *frame, fmt);
        break;
    case VicPixelFormat::Y8__V8U8_N420:
        WriteNv12Output(cfg, *frame, false);
        break;
    case VicPixelFormat::Y8__U8V8_N420:
        WriteNv12Output(cfg, *frame, true);
        break;
    default:
        platform::Log("host1x-vic[%u]: unimplemented output pixel format=%u",
                      ch_id_, static_cast<unsigned>(fmt));
        return;
    }

    if (written_counter_ != nullptr) {
        written_counter_->fetch_add(1u, std::memory_order_relaxed);
    }
}

void Host1xVic::ConvertFrameToRgb(const Host1xFrame& frame, VicPixelFormat fmt,
                                  uint32_t dst_w, uint32_t dst_h,
                                  uint8_t* dst, uint32_t dst_stride) {
#if MARIACHII_HOST1X_HAS_FFMPEG
    if (frame.av_frame != nullptr) {
        const AVFrame* f = static_cast<const AVFrame*>(frame.av_frame);
        const AVPixelFormat dst_fmt = VicFormatToAvRgb(fmt);
        SwsContext* sws = static_cast<SwsContext*>(sws_ctx_);
        sws = sws_getCachedContext(sws, f->width, f->height, static_cast<AVPixelFormat>(f->format),
                                   static_cast<int>(dst_w), static_cast<int>(dst_h), dst_fmt,
                                   SWS_BILINEAR, nullptr, nullptr, nullptr);
        sws_ctx_ = sws;
        if (sws != nullptr) {
            int space = SWS_CS_ITU601;
            if (f->colorspace == AVCOL_SPC_BT709 ||
                (f->colorspace == AVCOL_SPC_UNSPECIFIED && f->height >= 720)) {
                space = SWS_CS_ITU709;
            } else if (f->colorspace == AVCOL_SPC_BT2020_NCL ||
                       f->colorspace == AVCOL_SPC_BT2020_CL) {
                space = SWS_CS_BT2020;
            }
            const int src_full = frame.full_range ? 1 : 0;
            const int* coeffs = sws_getCoefficients(space);
            sws_setColorspaceDetails(sws, coeffs, src_full, coeffs, 1, 0, 1 << 16, 1 << 16);
            uint8_t* planes[4]{dst, nullptr, nullptr, nullptr};
            int strides[4]{static_cast<int>(dst_stride), 0, 0, 0};
            sws_scale(sws, f->data, f->linesize, 0, f->height, planes, strides);
            return;
        }
    }
#endif
    SoftwareConvertYuvToRgb(frame, fmt, dst_w, dst_h, dst, dst_stride);
}

void Host1xVic::ConvertFrameToNv12(const Host1xFrame& frame, bool swap_uv,
                                   uint32_t dst_w, uint32_t dst_h,
                                   uint8_t* dst_y, uint32_t y_stride,
                                   uint8_t* dst_uv, uint32_t uv_stride) {
    // Fast direct copy when 8-bit YUV420P / NV12 matches target dimensions and limited range.
    if ((frame.format == Host1xFrameFormat::Yuv420p || frame.format == Host1xFrameFormat::Nv12) &&
        !frame.full_range && frame.width == dst_w && frame.height == dst_h &&
        frame.plane[0] != nullptr && frame.plane[1] != nullptr) {
        SoftwareConvertYuvToNv12(frame, swap_uv, dst_w, dst_h, dst_y, y_stride, dst_uv, uv_stride);
        return;
    }

#if MARIACHII_HOST1X_HAS_FFMPEG
    if (frame.av_frame != nullptr) {
        const AVFrame* f = static_cast<const AVFrame*>(frame.av_frame);
        const AVPixelFormat dst_fmt = swap_uv ? AV_PIX_FMT_NV21 : AV_PIX_FMT_NV12;
        SwsContext* sws = static_cast<SwsContext*>(sws_ctx_);
        sws = sws_getCachedContext(sws, f->width, f->height, static_cast<AVPixelFormat>(f->format),
                                   static_cast<int>(dst_w), static_cast<int>(dst_h), dst_fmt,
                                   SWS_BILINEAR, nullptr, nullptr, nullptr);
        sws_ctx_ = sws;
        if (sws != nullptr) {
            int space = SWS_CS_ITU601;
            if (f->colorspace == AVCOL_SPC_BT709 ||
                (f->colorspace == AVCOL_SPC_UNSPECIFIED && f->height >= 720)) {
                space = SWS_CS_ITU709;
            } else if (f->colorspace == AVCOL_SPC_BT2020_NCL ||
                       f->colorspace == AVCOL_SPC_BT2020_CL) {
                space = SWS_CS_BT2020;
            }
            const int src_full = frame.full_range ? 1 : 0;
            const int* coeffs = sws_getCoefficients(space);
            sws_setColorspaceDetails(sws, coeffs, src_full, coeffs, 0, 0, 1 << 16, 1 << 16);
            uint8_t* planes[4]{dst_y, dst_uv, nullptr, nullptr};
            int strides[4]{static_cast<int>(y_stride), static_cast<int>(uv_stride), 0, 0};
            sws_scale(sws, f->data, f->linesize, 0, f->height, planes, strides);
            return;
        }
    }
#endif
    SoftwareConvertYuvToNv12(frame, swap_uv, dst_w, dst_h, dst_y, y_stride, dst_uv, uv_stride);
}

void Host1xVic::WriteRgbOutput(const VicConfigStruct& cfg, const Host1xFrame& frame,
                               VicPixelFormat fmt) {
    constexpr uint32_t kBpp = 4u;
    const auto& osc = cfg.output_surface_config;
    const uint32_t surf_w = osc.SurfaceWidth();
    const uint32_t surf_h = osc.SurfaceHeight();
    const uint32_t out_luma_w = (osc.luma_dims == 0u && surf_w > 1u) ? surf_w : osc.LumaWidth();
    const uint32_t out_luma_h = (osc.luma_dims == 0u && surf_h > 1u) ? surf_h : osc.LumaHeight();
    if (out_luma_w == 0u || out_luma_h == 0u || out_luma_w > 8192u || out_luma_h > 8192u) return;

    const uint32_t dst_w = std::min(surf_w, out_luma_w);
    const uint32_t dst_h = std::min(surf_h, out_luma_h);
    const uint64_t dst_iova = regs_.output_surface.luma.Address();
    const bool flip_x = cfg.output_config.FlipX();
    const bool flip_y = cfg.output_config.FlipY();

    switch (osc.BlockKind()) {
    case VicBlkKind::Pitch: {
        const uint32_t stride = AlignUpU32(out_luma_w * kBpp, 0x10u);
        const size_t total_bytes = static_cast<size_t>(out_luma_h) * stride;
        linear_scratch_.resize(total_bytes);
        if (dst_w * kBpp < stride || dst_h < out_luma_h) {
            std::memset(linear_scratch_.data(), 0, total_bytes);
        }
        ConvertFrameToRgb(frame, fmt, dst_w, dst_h, linear_scratch_.data(), stride);
        ApplyFlipRgb(linear_scratch_.data(), dst_w, dst_h, stride, flip_x, flip_y);
        (void)iova_table_->WriteGuest(fastmem_base_, dst_iova, linear_scratch_.data(), total_bytes,
                                      callbacks_.on_guest_write, callbacks_.user);
        break;
    }
    case VicBlkKind::Generic_16Bx2: {
        const uint32_t bh_log2 = std::min<uint32_t>(osc.BlockHeightLog2(), 5u);
        const uint32_t bh_gobs = 1u << bh_log2;
        const uint32_t lin_stride = out_luma_w * kBpp;
        const size_t lin_bytes = static_cast<size_t>(out_luma_h) * lin_stride;
        linear_scratch_.resize(lin_bytes);
        if (dst_w < out_luma_w || dst_h < out_luma_h) {
            std::memset(linear_scratch_.data(), 0, lin_bytes);
        }
        ConvertFrameToRgb(frame, fmt, dst_w, dst_h, linear_scratch_.data(), lin_stride);
        ApplyFlipRgb(linear_scratch_.data(), dst_w, dst_h, lin_stride, flip_x, flip_y);

        const size_t swz_bytes = gpu::BlockLinearSize(out_luma_w, out_luma_h, kBpp, bh_gobs);
        swizzle_scratch_.assign(swz_bytes, 0u);
        gpu::SwizzleBlockLinear(swizzle_scratch_.data(), linear_scratch_.data(),
                                out_luma_w, out_luma_h, kBpp, bh_gobs, /*maxwell_gob=*/true);
        (void)iova_table_->WriteGuest(fastmem_base_, dst_iova, swizzle_scratch_.data(), swz_bytes,
                                      callbacks_.on_guest_write, callbacks_.user);
        break;
    }
    default:
        platform::Log("host1x-vic[%u]: unsupported output block kind=%u",
                      ch_id_, static_cast<unsigned>(osc.BlockKind()));
        break;
    }
}

void Host1xVic::WriteNv12Output(const VicConfigStruct& cfg, const Host1xFrame& frame, bool swap_uv) {
    const auto& osc = cfg.output_surface_config;
    const uint32_t surf_w = osc.SurfaceWidth();
    const uint32_t surf_h = osc.SurfaceHeight();
    const uint32_t out_luma_w = (osc.luma_dims == 0u && surf_w > 1u) ? surf_w : osc.LumaWidth();
    const uint32_t out_luma_h = (osc.luma_dims == 0u && surf_h > 1u) ? surf_h : osc.LumaHeight();
    const uint32_t out_chroma_w = (osc.chroma_dims == 0u && out_luma_w > 1u)
                                      ? ((out_luma_w + 1u) / 2u)
                                      : osc.ChromaWidth();
    const uint32_t out_chroma_h = (osc.chroma_dims == 0u && out_luma_h > 1u)
                                      ? ((out_luma_h + 1u) / 2u)
                                      : osc.ChromaHeight();
    if (out_luma_w == 0u || out_luma_h == 0u || out_luma_w > 8192u || out_luma_h > 8192u ||
        out_chroma_w == 0u || out_chroma_h == 0u) {
        return;
    }

    const uint32_t dst_w = std::min(surf_w, out_luma_w);
    const uint32_t dst_h = std::min(surf_h, out_luma_h);
    const uint64_t luma_iova = regs_.output_surface.luma.Address();
    const uint64_t chroma_iova = regs_.output_surface.chroma_u.Address();

    switch (osc.BlockKind()) {
    case VicBlkKind::Pitch: {
        const uint32_t y_stride = AlignUpU32(out_luma_w, 0x10u);
        const uint32_t uv_stride = AlignUpU32(out_chroma_w * 2u, 0x10u);
        const size_t y_bytes = static_cast<size_t>(out_luma_h) * y_stride;
        const size_t uv_bytes = static_cast<size_t>(out_chroma_h) * uv_stride;
        linear_scratch_.assign(y_bytes, 16u);
        chroma_scratch_.assign(uv_bytes, 128u);
        ConvertFrameToNv12(frame, swap_uv, dst_w, dst_h,
                           linear_scratch_.data(), y_stride,
                           chroma_scratch_.data(), uv_stride);
        // Write luma first, then chroma (matches Tegra driver overlap behavior in Pitch NV12).
        (void)iova_table_->WriteGuest(fastmem_base_, luma_iova, linear_scratch_.data(), y_bytes,
                                      callbacks_.on_guest_write, callbacks_.user);
        (void)iova_table_->WriteGuest(fastmem_base_, chroma_iova, chroma_scratch_.data(), uv_bytes,
                                      callbacks_.on_guest_write, callbacks_.user);
        break;
    }
    case VicBlkKind::Generic_16Bx2: {
        const uint32_t bh_log2 = std::min<uint32_t>(osc.BlockHeightLog2(), 5u);
        const uint32_t bh_gobs = 1u << bh_log2;
        const uint32_t y_stride = out_luma_w;
        const uint32_t uv_stride = out_chroma_w * 2u;
        const size_t y_lin_bytes = static_cast<size_t>(out_luma_h) * y_stride;
        const size_t uv_lin_bytes = static_cast<size_t>(out_chroma_h) * uv_stride;
        linear_scratch_.assign(y_lin_bytes, 16u);
        chroma_scratch_.assign(uv_lin_bytes, 128u);
        ConvertFrameToNv12(frame, swap_uv, dst_w, dst_h,
                           linear_scratch_.data(), y_stride,
                           chroma_scratch_.data(), uv_stride);

        const size_t y_swz_bytes = gpu::BlockLinearSize(out_luma_w, out_luma_h, 1u, bh_gobs);
        swizzle_scratch_.assign(y_swz_bytes, 0u);
        gpu::SwizzleBlockLinear(swizzle_scratch_.data(), linear_scratch_.data(),
                                out_luma_w, out_luma_h, 1u, bh_gobs, /*maxwell_gob=*/true);
        (void)iova_table_->WriteGuest(fastmem_base_, luma_iova, swizzle_scratch_.data(), y_swz_bytes,
                                      callbacks_.on_guest_write, callbacks_.user);

        const size_t uv_swz_bytes = gpu::BlockLinearSize(out_chroma_w, out_chroma_h, 2u, bh_gobs);
        swizzle_scratch_.assign(uv_swz_bytes, 0u);
        gpu::SwizzleBlockLinear(swizzle_scratch_.data(), chroma_scratch_.data(),
                                out_chroma_w, out_chroma_h, 2u, bh_gobs, /*maxwell_gob=*/true);
        (void)iova_table_->WriteGuest(fastmem_base_, chroma_iova, swizzle_scratch_.data(), uv_swz_bytes,
                                      callbacks_.on_guest_write, callbacks_.user);
        break;
    }
    default:
        platform::Log("host1x-vic[%u]: unsupported NV12 output block kind=%u",
                      ch_id_, static_cast<unsigned>(osc.BlockKind()));
        break;
    }
}

} // namespace mariachii::video
