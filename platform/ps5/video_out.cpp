// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "platform/ps5/video_out.h"
#include "platform/ps5/log.h"

#include <ps5platform/kernel.h>
#include <ps5platform/videoout.h>

#include <cstring>
#include <immintrin.h>

namespace mariachii::platform {

namespace {

constexpr size_t kAlign2MiB = 0x200000;
constexpr int kMemTypeWcGarlic = 3;
constexpr uint64_t kPixelFormatRgba8Srgb = UINT64_C(0x8000000022000000);

inline size_t TiledByteOffset1080p(uint32_t x, uint32_t y) {
    const uint32_t offset = ((y << 4) & 0x70u) ^ ((y << 5) & 0xf00u) ^ ((y << 9) & 0x1000u) ^
                            ((y << 8) & 0x4000u) ^ ((x << 2) & 0xcu) ^ ((x << 5) & 0x380u) ^
                            ((x << 4) & 0x400u) ^ ((x << 6) & 0x800u) ^ ((x << 9) & 0xa000u);
    constexpr uint32_t kBlocksPerRow = (VideoOut::kWidth + 127u) >> 7;
    const uint32_t block_index = (y >> 7) * kBlocksPerRow + (x >> 7);
    return (static_cast<size_t>(block_index) << 16) + offset;
}

} // namespace

bool VideoOut::Init() {
    if (initialized_) {
        return true;
    }

    handle_ = sceVideoOutOpen(PS5_VIDEO_OUT_USER_SYSTEM, 0, 0, nullptr);
    if (handle_ < 0) {
        Log("video_out: sceVideoOutOpen failed: 0x%x", handle_);
        return false;
    }

    const int64_t pool_size = sceKernelGetDirectMemorySize();
    const size_t total_bytes = kFrameBytes * kBufferCount;
    int32_t rc = sceKernelAllocateDirectMemory(0, pool_size, total_bytes, kAlign2MiB,
                                               kMemTypeWcGarlic, &direct_phys_);
    if (rc != 0) {
        Log("video_out: sceKernelAllocateDirectMemory failed: 0x%x", rc);
        Shutdown();
        return false;
    }

    void* va = nullptr;
    rc = sceKernelMapDirectMemory(&va, total_bytes,
                                  PS5_KERNEL_PROT_CPU_READ | PS5_KERNEL_PROT_CPU_WRITE |
                                      PS5_KERNEL_PROT_GPU_READ | PS5_KERNEL_PROT_GPU_WRITE,
                                  0, direct_phys_, kAlign2MiB);
    if (rc != 0 || va == nullptr) {
        Log("video_out: sceKernelMapDirectMemory failed: 0x%x", rc);
        Shutdown();
        return false;
    }
    mapped_ = static_cast<uint8_t*>(va);
    std::memset(mapped_, 0, total_bytes);
    _mm_sfence();

    ps5_video_out_buffer bufs[kBufferCount]{};
    for (uint32_t i = 0; i < kBufferCount; ++i) {
        bufs[i].data = mapped_ + i * kFrameBytes;
    }

    uint8_t attr[PS5_VIDEO_OUT_ATTRIBUTE_BYTES]{};
    sceVideoOutSetFlipRate(handle_, 0); // 60 Hz (every vblank)
    sceVideoOutSetBufferAttribute2(attr, kPixelFormatRgba8Srgb, PS5_VIDEO_OUT_TILING_64KB_R_X,
                                   kWidth, kHeight, 0, 0, 0);

    rc = sceVideoOutRegisterBuffers2(handle_, 0, 0, bufs, kBufferCount, attr, 0, nullptr);
    if (rc != 0) {
        Log("video_out: sceVideoOutRegisterBuffers2 failed: 0x%x", rc);
        Shutdown();
        return false;
    }

    back_index_ = 0;
    frames_presented_ = 0;
    initialized_ = true;
    Log("video_out: init OK | 1920x1080 60Hz double-buffered WC garlic @ %p", mapped_);
    return true;
}

void VideoOut::Shutdown() {
    if (handle_ >= 0) {
        if (initialized_) {
            (void)sceVideoOutUnregisterBuffers(handle_, 0);
        }
        (void)sceVideoOutClose(handle_);
        handle_ = -1;
    }
    if (mapped_ != nullptr) {
        sceKernelMunmap(mapped_, kFrameBytes * kBufferCount);
        mapped_ = nullptr;
    }
    if (direct_phys_ >= 0) {
        sceKernelReleaseDirectMemory(direct_phys_, kFrameBytes * kBufferCount);
        direct_phys_ = -1;
    }
    initialized_ = false;
}

bool VideoOut::PresentLinearRgba(const uint32_t* linear_rgba, uint32_t src_w, uint32_t src_h) {
    if (!initialized_ || !linear_rgba || src_w == 0 || src_h == 0) {
        return false;
    }

    uint8_t* dst = mapped_ + back_index_ * kFrameBytes;

    // Fast path for exact 3x scale (640x360 -> 1920x1080) or general fixed-point scale
    if (src_w == 640 && src_h == 360) {
        for (uint32_t sy = 0; sy < 360; ++sy) {
            const uint32_t* row = linear_rgba + sy * 640;
            const uint32_t dy0 = sy * 3;
            for (uint32_t sx = 0; sx < 640; ++sx) {
                const uint32_t px = row[sx];
                const uint32_t dx0 = sx * 3;
                for (uint32_t oy = 0; oy < 3; ++oy) {
                    const uint32_t dy = dy0 + oy;
                    *reinterpret_cast<uint32_t*>(dst + TiledByteOffset1080p(dx0 + 0, dy)) = px;
                    *reinterpret_cast<uint32_t*>(dst + TiledByteOffset1080p(dx0 + 1, dy)) = px;
                    *reinterpret_cast<uint32_t*>(dst + TiledByteOffset1080p(dx0 + 2, dy)) = px;
                }
            }
        }
    } else {
        const uint32_t x_step = (src_w << 16) / kWidth;
        const uint32_t y_step = (src_h << 16) / kHeight;
        uint32_t sy_fp = 0;
        for (uint32_t dy = 0; dy < kHeight; ++dy, sy_fp += y_step) {
            const uint32_t* row = linear_rgba + (sy_fp >> 16) * src_w;
            uint32_t sx_fp = 0;
            for (uint32_t dx = 0; dx < kWidth; ++dx, sx_fp += x_step) {
                *reinterpret_cast<uint32_t*>(dst + TiledByteOffset1080p(dx, dy)) = row[sx_fp >> 16];
            }
        }
    }

    _mm_sfence();
    ++frames_presented_;
    const int32_t rc = sceVideoOutSubmitFlip(handle_, static_cast<int32_t>(back_index_),
                                             PS5_VIDEO_OUT_FLIP_VSYNC,
                                             static_cast<int64_t>(frames_presented_));
    if (rc != 0) {
        return false;
    }
    (void)sceVideoOutWaitVblank(handle_);
    back_index_ ^= 1u;
    return true;
}

} // namespace mariachii::platform
