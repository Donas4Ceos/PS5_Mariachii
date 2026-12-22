// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "ui/config.h"
#include "ui/jardin_keyboard.h"
#include "ui/ui_renderer.h"

#include <atomic>
#include <cstdint>
#include <pthread.h>

namespace mariachii::ui {

void DrawOverlayThemes(UiRenderer& renderer, OverlayTheme selected, float right, float cy);

struct PerfFrameSample {
    float frame_dt_ms = 16.67f;
    float cpu_total_ms = 0.0f;
    float parse_ms = 0.0f;
    float vb_ms = 0.0f;
    float tex_ms = 0.0f;
    float rec_ms = 0.0f;
    float gpu_busy_ms = 0.0f;
    uint32_t draws = 0;
    uint32_t passes = 0;
    uint32_t tex_vram_mib = 0;
    uint32_t dm_free_mib = 0;
    uint32_t dm_packed_mib = 0;
    uint32_t shaders_compiling = 0;
    uint32_t shaders_compiled_frame = 0;
    uint32_t shaders_cached = 0;
    float shader_compile_ms = 0.0f;
    uint32_t render_width = 0;
    uint32_t render_height = 0;
};

// Live 60 FPS GPU-composited performance overlay rendered onto the WSI swapchain
// inside ParallelRecorder::RenderFrameParallel (< 0.08 ms GPU cost, zero heap allocs).
class PerfOverlay {
public:
    static constexpr uint32_t kHistoryLen = 120;

    PerfOverlay();
    ~PerfOverlay();
    PerfOverlay(const PerfOverlay&) = delete;
    PerfOverlay& operator=(const PerfOverlay&) = delete;

    void Configure(UiRenderer* renderer, const MariachiiConfig& cfg, const char* title_name);
    void PushFrameSample(const PerfFrameSample& s);
    void SetFrameGenStatus(FrameGenMode mode, float base_fps, float output_fps, uint32_t target_fps);

    // Cycle overlay mode live in-game (Off -> Minimal -> Compact -> Full)
    void CycleMode();
    void SetMode(OverlayMode m) { mode_.store(static_cast<uint32_t>(m), std::memory_order_release); }
    OverlayMode Mode() const { return static_cast<OverlayMode>(mode_.load(std::memory_order_acquire)); }
    void SetKeyboard(const KeyboardSource* source) { keyboard_ = source; }
    bool IsVisible() const {
        return renderer_ && renderer_->IsReady() && (Mode() != OverlayMode::Off || (keyboard_ && keyboard_->Visible()));
    }
    bool PresentKeyboard(const GameBackdrop& backdrop, std::vector<uint8_t>* capture, uint32_t scale);

    // Called from ParallelRecorder on primary_cb_ right after WSI blit.
    void Render(VkCommandBuffer cb, VkImageView target_view, uint32_t w, uint32_t h, uint32_t frame_slot);

private:
    void Build();
    void DrawCounters(OverlayMode m);
    const KeyboardSource* keyboard_ = nullptr;
    UiRenderer* renderer_ = nullptr;
    std::atomic<uint32_t> mode_{static_cast<uint32_t>(OverlayMode::Full)};
    OverlayPos pos_ = OverlayPos::TopLeft;
    OverlayTheme theme_ = OverlayTheme::Jardin;
    float opacity_ = 0.82f;
    float scale_ = MariachiiConfig::kMinOverlaySize * .01f;
    unsigned interface_language_ = 0;
    unsigned hotkey_ = 0;
    char title_buf_[64] = "Mariachii";

    float dt_history_[kHistoryLen]{};
    uint32_t hist_head_ = 0;
    uint32_t hist_count_ = 0;

    // Smoothed readouts (EMA + rolling avg) for calm, jitter-free numbers
    float ema_dt_ms_ = 16.67f;
    float ema_cpu_ms_ = 0.0f;
    float ema_gpu_ms_ = 0.0f;
    float ema_parse_ms_ = 0.0f;
    float ema_vb_ms_ = 0.0f;
    float ema_tex_ms_ = 0.0f;
    float ema_rec_ms_ = 0.0f;
    PerfFrameSample last_{};
    uint64_t sample_count_ = 0;
    uint64_t last_toast_ns_ = 0;
    uint64_t shader_active_until_ns_ = 0;
    uint32_t recent_shader_compiled_ = 0;
    float recent_shader_ms_ = 0.0f;
    std::atomic<uint32_t> fg_mode_{0u};
    std::atomic<uint32_t> fg_base_fps_x10_{0u};
    std::atomic<uint32_t> fg_output_fps_x10_{0u};
    std::atomic<uint32_t> fg_target_fps_{120u};
    pthread_mutex_t mtx_{};
};

} // namespace mariachii::ui
