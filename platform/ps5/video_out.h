// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <cstddef>
#include <cstdint>

namespace mariachii::platform {

// PS5 1920x1080 60 Hz double-buffered VideoOut presenter (WC garlic direct memory,
// SW_64KB_R_X tiled RGBA8_SRGB). Used by Phase 2b vi:u HLE to display real guest NRO frames.
class VideoOut {
public:
    static constexpr uint32_t kWidth = 1920;
    static constexpr uint32_t kHeight = 1080;
    static constexpr size_t kFrameBytes = 0x1000000; // 16 MiB per tiled 1080p buffer
    static constexpr uint32_t kBufferCount = 2;

    VideoOut() = default;
    ~VideoOut() { Shutdown(); }

    bool Init();
    void Shutdown();

    // Swizzles and scales a linear RGBA8 guest framebuffer to 1920x1080, submits flip, waits vblank.
    bool PresentLinearRgba(const uint32_t* linear_rgba, uint32_t src_w, uint32_t src_h);

    uint64_t FramesPresented() const { return frames_presented_; }
    bool IsReady() const { return initialized_; }

private:
    int32_t handle_ = -1;
    int64_t direct_phys_ = -1;
    uint8_t* mapped_ = nullptr;
    uint32_t back_index_ = 0;
    uint64_t frames_presented_ = 0;
    bool initialized_ = false;
};

} // namespace mariachii::platform
