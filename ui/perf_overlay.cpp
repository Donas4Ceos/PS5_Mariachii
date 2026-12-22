// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "ui/perf_overlay.h"
#include "ui/creator.h"
#include "platform/ps5/log.h"
#ifndef MARIACHII_PUBLIC_BUILD
#include "platform/hot_config.h"
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace mariachii::ui {

namespace {
struct ScopedPthreadLock {
    pthread_mutex_t* m;
    explicit ScopedPthreadLock(pthread_mutex_t* mu) : m(mu) { pthread_mutex_lock(m); }
    ~ScopedPthreadLock() { pthread_mutex_unlock(m); }
};
} // namespace

PerfOverlay::PerfOverlay() {
    pthread_mutexattr_t ma;
    pthread_mutexattr_init(&ma);
    pthread_mutexattr_setprotocol(&ma, PTHREAD_PRIO_INHERIT);
    pthread_mutex_init(&mtx_, &ma);
    pthread_mutexattr_destroy(&ma);
}

PerfOverlay::~PerfOverlay() {
    pthread_mutex_destroy(&mtx_);
}

void PerfOverlay::Configure(UiRenderer* renderer, const MariachiiConfig& cfg, const char* title_name) {
    ScopedPthreadLock lk(&mtx_);
    renderer_ = renderer;
    mode_.store(static_cast<uint32_t>(cfg.overlay_mode), std::memory_order_release);
    pos_ = cfg.overlay_pos;
    theme_ = cfg.overlay_theme;
    scale_ = std::clamp(static_cast<int>(cfg.overlay_size_pct), MariachiiConfig::kMinOverlaySize,
                        MariachiiConfig::kMaxOverlaySize) * .01f;
    interface_language_ = cfg.interface_language;
    hotkey_ = cfg.overlay_hotkey;
    opacity_ = std::clamp(static_cast<float>(cfg.overlay_opacity_pct) / 100.0f, 0.45f, 0.96f);
    std::snprintf(title_buf_, sizeof(title_buf_), "%s", (title_name && title_name[0]) ? title_name : "Mariachii");
    std::memset(dt_history_, 0, sizeof(dt_history_));
    hist_head_ = 0;
    hist_count_ = 0;
    ema_dt_ms_ = 16.67f;
    ema_cpu_ms_ = 0.0f;
    ema_gpu_ms_ = 0.0f;
    ema_parse_ms_ = ema_vb_ms_ = ema_tex_ms_ = ema_rec_ms_ = 0.0f;
    last_ = {};
    sample_count_ = 0;
    shader_active_until_ns_ = 0;
    recent_shader_compiled_ = 0;
    recent_shader_ms_ = 0.0f;
    fg_mode_.store(0u, std::memory_order_release);
    fg_base_fps_x10_.store(0u, std::memory_order_release);
    fg_output_fps_x10_.store(0u, std::memory_order_release);
    fg_target_fps_.store(cfg.frame_gen_target_fps, std::memory_order_release);
}

void PerfOverlay::SetFrameGenStatus(FrameGenMode mode, float base_fps, float output_fps,
                                    uint32_t target_fps) {
    fg_mode_.store(static_cast<uint32_t>(mode), std::memory_order_release);
    const uint32_t bx10 = static_cast<uint32_t>(std::clamp(base_fps, 0.0f, 999.9f) * 10.0f + 0.5f);
    const uint32_t ox10 = static_cast<uint32_t>(std::clamp(output_fps, 0.0f, 999.9f) * 10.0f + 0.5f);
    fg_base_fps_x10_.store(bx10, std::memory_order_release);
    fg_output_fps_x10_.store(ox10, std::memory_order_release);
    fg_target_fps_.store(target_fps, std::memory_order_release);
}

void PerfOverlay::CycleMode() {
    const uint32_t cur = mode_.load(std::memory_order_acquire);
    const uint32_t next = (cur + 1u) % static_cast<uint32_t>(OverlayMode::Count);
    mode_.store(next, std::memory_order_release);
    last_toast_ns_ = platform::NowNs();
}

void PerfOverlay::PushFrameSample(const PerfFrameSample& s) {
    ScopedPthreadLock lk(&mtx_);
    last_ = s;
    const float dt = std::clamp(s.frame_dt_ms, 1.0f, 100.0f);
    dt_history_[hist_head_] = dt;
    hist_head_ = (hist_head_ + 1u) % kHistoryLen;
    if (hist_count_ < kHistoryLen) ++hist_count_;

    const float a = (sample_count_ < 15u) ? 0.25f : 0.08f;
    ema_dt_ms_ = ema_dt_ms_ * (1.0f - a) + dt * a;
    ema_cpu_ms_ = ema_cpu_ms_ * (1.0f - a) + s.cpu_total_ms * a;
    ema_gpu_ms_ = ema_gpu_ms_ * (1.0f - a) + s.gpu_busy_ms * a;
    ema_parse_ms_ = ema_parse_ms_ * (1.0f - a) + s.parse_ms * a;
    ema_vb_ms_ = ema_vb_ms_ * (1.0f - a) + s.vb_ms * a;
    ema_tex_ms_ = ema_tex_ms_ * (1.0f - a) + s.tex_ms * a;
    ema_rec_ms_ = ema_rec_ms_ * (1.0f - a) + s.rec_ms * a;
    ++sample_count_;

    const uint64_t now_ns = platform::NowNs();
    if (s.shaders_compiling > 0u || s.shaders_compiled_frame > 0u || s.shader_compile_ms >= 0.5f) {
        if (now_ns > shader_active_until_ns_) {
            recent_shader_compiled_ = 0u;
            recent_shader_ms_ = 0.0f;
        }
        recent_shader_compiled_ += s.shaders_compiled_frame;
        recent_shader_ms_ += s.shader_compile_ms;
        shader_active_until_ns_ = now_ns + 750000000ull; // 750 ms readable hold window
    }
}

void PerfOverlay::Render(VkCommandBuffer cb, VkImageView target_view,
                         uint32_t w, uint32_t h, uint32_t frame_slot) {
    ScopedPthreadLock lk(&mtx_);
    if (!IsVisible()) return;
    Build();
    renderer_->RecordOverlayPass(cb, target_view, w, h, frame_slot);
}

bool PerfOverlay::PresentKeyboard(const GameBackdrop& backdrop, std::vector<uint8_t>* capture, uint32_t scale) {
    ScopedPthreadLock lk(&mtx_);
    if (!renderer_ || !renderer_->IsReady()) return false;
    Build();
    const bool ok = renderer_->PresentStandaloneFrame(nullptr, &backdrop, capture, scale);
    // Standalone slots share the primary overlay's instance buffers. Retire
    // this read of the game image before the next guest submission can start.
    renderer_->WaitIdle();
    return ok;
}

void PerfOverlay::Build() {
    renderer_->BeginBuild();
    const OverlayMode m = Mode();
    if (m != OverlayMode::Off) DrawCounters(m);
    if (keyboard_ && keyboard_->Visible()) {
        JardinKeyboard kb;
        if (keyboard_->Snapshot(kb)) DrawJardinKeyboard(*renderer_, kb, platform::NowNs(), interface_language_);
    }
}

namespace {
constexpr Color Ink(uint32_t rgb, float alpha = 1.f) { return Color::Hex(rgb, alpha); }
constexpr Color clear{0, 0, 0, 0};
constexpr auto left = TextAlign::Left, right = TextAlign::Right, center = TextAlign::Center;

// Pixel coordinates in ui/sources/overlay.svg. One permanent texture serves all modes.
struct Sprite {
    float u, v, w, h;
    void Draw(UiRenderer& r, float x, float y, float width, Color tint = {}, float angle = 0) const {
        r.DrawRegion(UiRenderer::kOverlayTexId, x, y, width, width * h / w, 0,
                     u / 640, v / 384, (u + w) / 640, (v + h) / 384, tint, angle);
    }
};
constexpr Sprite bird{4, 4, 233, 228}, butterfly{238, 4, 243, 228}, hat{510, 10, 100, 80};
constexpr Sprite bouquet{4, 232, 196, 152}, crown{214, 235, 126, 62}, sprig{355, 242, 84, 77};
constexpr Sprite leaf{490, 95, 142, 142}, divider{214, 338, 160, 16};
constexpr Sprite cpu{474, 255, 48, 48}, gpu_chip{530, 255, 48, 48}, memory{586, 255, 48, 48};
constexpr Sprite sparkle{474, 316, 48, 48}, pulse{530, 316, 48, 48}, arrow{586, 316, 48, 48};

struct Palette {
    Color paper, edge, text, muted, rim, gold, blue, good, warm, bad, graph, bar, amber, red;
};
constexpr Palette jardin{
    Ink(0x091631), Ink(0x113d49), Ink(0xfffbec), Ink(0xc0cede), Ink(0xfbb953), Ink(0xffd275),
    Ink(0x93c3ff), Ink(0x60efaa), Ink(0xffd06e), Ink(0xff6381), Ink(0x030e23, .70f),
    Ink(0x26e39c), Ink(0xffcc4d), Ink(0xff426d)};
constexpr Palette sol{
    Ink(0xfff4dc), Ink(0xffdbac), Ink(0x242139), Ink(0x625575), Ink(0xee8649), Ink(0xb43833),
    Ink(0x275fa1), Ink(0x007347), Ink(0x985200), Ink(0xba183b), Ink(0x311434, .065f),
    Ink(0x079860), Ink(0xe4910a), Ink(0xdc3156)};

// Fit each counter as a unit. Never truncate a time, count or shortcut.
void Text(UiRenderer& r, float x, float cy, const char* label, float size, Color color,
          bool bold = true, TextAlign align = left, float width = 0) {
    if (width > 0) {
        const float measured = r.MeasureText(label, size, bold);
        if (measured > width) size *= width / measured;
    }
    r.DrawText(x, cy - size * .704f, label, size, color, bold, align);
}

void Badge(UiRenderer& r, float x, float cy, float width, const char* name, Color tint) {
    r.DrawRect(x, cy - 12, width, 24, 7, tint.WithAlpha(.11f), tint.WithAlpha(.42f), 1.f);
    Text(r, x + width * .5f, cy, name, 13.5f, tint, true, center, width - 12);
}

void Panel(UiRenderer& r, float w, float h, float opacity, const Palette& p, bool full) {
    const float radius = full ? 26.f : 19.f;
    r.DrawShadow(0, 4, w, h, radius, Ink(0x04091a, .4f), 14);
    r.DrawGradientRect(0, 0, w, h, radius, p.paper.WithAlpha(opacity), p.edge.WithAlpha(opacity), 1.f);
    r.DrawRect(0, 0, w, h, radius, clear, p.rim.WithAlpha(.94f), 1.65f);
    r.DrawRect(5, 5, w - 10, h - 10, radius - 5, clear, p.gold.WithAlpha(.38f), .9f);
    const float vine = full ? 174.f : h - 7;
    leaf.Draw(r, w - vine - 5, 4, vine, p.gold.WithAlpha(.13f));
}

void Decorations(UiRenderer& r, OverlayMode mode, bool light, float w, float h, float motion) {
    const bool full = mode == OverlayMode::Full;
    if (mode != OverlayMode::Minimal) {
        crown.Draw(r, 6, full ? -18.f : -13.f, full ? 84.f : 63.f);
        bouquet.Draw(r, full ? -32.f : -26.f, h - (full ? 59.f : 33.f), full ? 108.f : 72.f);
        sprig.Draw(r, w - (full ? 49.f : 34.f), h - (full ? 49.f : 35.f), full ? 62.f : 46.f);
    }
    const auto& motif = light ? butterfly : bird;
    const float size = full ? (light ? 138.f : 147.f) : mode == OverlayMode::Compact ? 92.f : 77.f;
    motif.Draw(r, w - size + (light ? 23.f : 29.f), (full ? -32.f : -16.f) + motion, size, {}, motion * .014f);
}
} // namespace

void DrawOverlayThemes(UiRenderer& r, OverlayTheme selected, float end, float cy) {
    const auto swatch = [&](float x, const char* label, const Palette& p, Sprite motif, bool active) {
        r.DrawGradientRect(x, cy - 26, 170, 52, 14, p.paper, p.edge, 1);
        r.DrawRect(x, cy - 26, 170, 52, 14, clear, p.rim.WithAlpha(active ? 1.f : .4f), active ? 2.5f : 1.f);
        if (active) r.DrawIcon(UiIcon::Check, x + 21, cy, 21, p.paper, p.text);
        Text(r, x + 39, cy, label, 19, p.text);
        motif.Draw(r, x + 110, cy - 25, 53);
    };
    swatch(end - 353, "Jardín", jardin, bird, selected == OverlayTheme::Jardin);
    swatch(end - 170, "Sol", sol, butterfly, selected == OverlayTheme::Sol);
}

void PerfOverlay::DrawCounters(OverlayMode mode) {
    auto& r = *renderer_;
    const auto mark = r.Mark();
    const bool full = mode == OverlayMode::Full;
    const bool compact = mode == OverlayMode::Compact;
    const bool light = theme_ == OverlayTheme::Sol;
    const auto& p = light ? sol : jardin;
    const float fps = std::min(999.9f, 1000.f / std::max(ema_dt_ms_, 1.f));
    const auto fg = static_cast<FrameGenMode>(fg_mode_.load(std::memory_order_acquire));
    const bool generated = fg != FrameGenMode::Off;
    const float raw_base = fg_base_fps_x10_.load(std::memory_order_acquire) * .1f;
    const float raw_out = fg_output_fps_x10_.load(std::memory_order_acquire) * .1f;
    const float base = generated && raw_base > 1 ? raw_base : fps;
    const float output = raw_out > 1 ? raw_out : base;
    const auto target = fg_target_fps_.load(std::memory_order_acquire);
    const char* engine = MariachiiConfig::FrameGenModeName(fg);
    const auto fg_color = fg == FrameGenMode::Lsfg4 ? p.blue : p.good;
    const auto rate_color = base >= 58.f ? p.good : base >= 45.f ? p.warm : p.bad;

    const float w = full ? 496.f : compact ? (generated ? 492.f : 422.f) : (generated ? 377.f : 194.f);
    const float h = full ? (generated ? 400.f : 365.f) : compact ? 102.f : 64.f;
    float panel_w = w;
#ifndef MARIACHII_PUBLIC_BUILD
    const auto ballast = HOT_PARAM(sim_dm_ballast_mib);
    const auto gpu_scale = HOT_PARAM(sim_gpu_scale_pct);
    const bool simulated = ballast > 0 || gpu_scale > 100;
    const auto actual = ::mariachii::hot::GlobalHotConfig().TelemetrySnapshot().sim_dm_ballast_actual_mib;
    const bool extended = full && !generated && simulated;
    char hardware[48];
    std::snprintf(hardware, sizeof(hardware), "%s", simulated ? "PS5 FAT/SLIM" : "PS5 PRO");
    if (extended && actual && gpu_scale > 100) {
        if (actual % 1024 == 0)
            std::snprintf(hardware, sizeof(hardware), "PS5 FAT/SLIM -%uG %u%%", actual / 1024, gpu_scale);
        else
            std::snprintf(hardware, sizeof(hardware), "PS5 FAT/SLIM -%.1fG %u%%", actual / 1024.f, gpu_scale);
    } else if (extended && actual) {
        std::snprintf(hardware, sizeof(hardware), "PS5 FAT/SLIM -%uM", actual);
    } else if (extended && gpu_scale > 100) {
        std::snprintf(hardware, sizeof(hardware), "PS5 FAT/SLIM %u%%", gpu_scale);
    }
    const float hw_width = extended ? 135.f : simulated ? 110.f : 82.f;
    if (!full && !compact) panel_w += hw_width + 12;
#endif
    Panel(r, panel_w, h, opacity_, p, full);
    char buf[128];
    if (full) {
        hat.Draw(r, 19, 17, 37);
        Text(r, 61, 32, "Mariachii", 21, p.text, true, left, 101);
        Text(r, 171, 34, MARIACHII_DISPLAY_VERSION, 15.5f, p.gold, true, left, 68);
#ifdef MARIACHII_PUBLIC_BUILD
        constexpr Sprite flourish{388, 337, 76, 28};
        flourish.Draw(r, 251, 27, 35, p.gold);
#endif
    }
    const float cy = full ? 77.f : 32.f;
    r.DrawRect(21, cy - 5, 10, 10, 5, rate_color);
    if (generated) {
        // Show both rates even if the first output sample has not arrived yet.
        const float size = full ? 33.f : 25.f;
        const float step = full ? 119.f : 80.f;
        std::snprintf(buf, sizeof(buf), full ? "%.1f" : "%.0f", base);
        Text(r, 40, cy, buf, size, rate_color, true, left, step - 29);
        arrow.Draw(r, 40 + step - 25, cy - 10, 20, p.gold);
        std::snprintf(buf, sizeof(buf), full ? "%.1f" : "%.0f", output);
        Text(r, 40 + step, cy, buf, size, p.text, true, left, step - 23);
        Text(r, 40 + 2 * step - 18, cy + 4, "FPS", 15, p.gold);
    } else {
        std::snprintf(buf, sizeof(buf), "%.1f", fps);
        Text(r, 40, cy, buf, full ? 45.f : 31.f, rate_color, true, left, full ? 101.f : 70.f);
        Text(r, full ? 150 : 115, cy + (full ? 9 : 6), "FPS", full ? 17 : 14, p.gold);
    }
#ifndef MARIACHII_PUBLIC_BUILD
    const float hw_x = full ? 247.f : compact ? (generated ? 231.f : 151.f) : w - 50;
    Badge(r, hw_x, full ? 32.f : cy, hw_width, hardware, simulated ? p.warm : p.blue);
#endif
    if (full || compact) {
        const bool has_res = (last_.render_width > 0u && last_.render_height > 0u);
        const Color res_color = (last_.render_height < 540u) ? p.bad
                              : (last_.render_height < 720u) ? p.warm
                              : (last_.render_height >= 1080u) ? p.blue
                                                               : p.text;
        char res_buf[32];
        if (has_res) std::snprintf(res_buf, sizeof(res_buf), "%ux%u", last_.render_width, last_.render_height);
        std::snprintf(buf, sizeof(buf), "%.2f ms", ema_dt_ms_);
        if (full && !generated) {
            r.DrawRect(198, cy - 12, 1, 24, 0, p.muted.WithAlpha(.28f));
            pulse.Draw(r, 208, cy - 10, 20, p.gold);
            if (has_res) {
                Text(r, 232, cy, buf, 21.f, p.text, true, left, 80.f);
                r.DrawRect(317, cy - 10, 1, 20, 0, p.muted.WithAlpha(.24f));
                Text(r, 324, cy, res_buf, 15.5f, res_color, true, left, 84.f);
            } else {
                Text(r, 355, cy, buf, 23.f, p.text, true, right, 107.f);
            }
        } else {
            const float end = full ? 378.f : w - 66.f;
            const float max_w = end - (full ? 299.f : generated ? 348.f : 268.f);
            if (has_res) {
                Text(r, end, cy - 9.f, buf, full ? 16.5f : 15.5f, p.text, true, right, max_w);
                Text(r, end, cy + 9.5f, res_buf, full ? 13.5f : 13.f, res_color, true, right, max_w);
            } else {
                Text(r, end, cy, buf, 18.f, p.text, true, right, max_w);
            }
        }
    } else if (generated) {
        Badge(r, 222, cy, 94, engine, fg_color);
    }

    if (compact) {
        if (generated) {
            Badge(r, 20, 70, 97, engine, fg_color);
            std::snprintf(buf, sizeof(buf), "Tgt %u", target);
            Text(r, 127, 70, buf, 15, p.muted, true, left, 69);
        } else {
            cpu.Draw(r, 23, 61, 18, light ? Ink(0xbd4125) : Ink(0xff9c68));
            gpu_chip.Draw(r, 141, 61, 18, light ? Ink(0x006d69) : Ink(0x6be5c7));
            std::snprintf(buf, sizeof(buf), "%u draws", last_.draws);
            Text(r, 358, 70, buf, 15, p.gold, true, right, 98);
        }
        std::snprintf(buf, sizeof(buf), "CPU  %.1f ms", ema_cpu_ms_);
        Text(r, generated ? 207 : 46, 70, buf, 15, p.text, true, left, generated ? 100 : 88);
        std::snprintf(buf, sizeof(buf), "GPU  %.1f ms", ema_gpu_ms_);
        Text(r, generated ? 321 : 164, 70, buf, 15, p.text, true, left, generated ? 103 : 88);
    }

    if (full) {
        // Newest sample on the right. Keep the original scale, thresholds and 60 Hz guide.
        constexpr float inset = 21, gx = inset + 6, gy = 107, gh = 66;
        const float end = w - inset;
        const float step = (w - 2 * gx) / kHistoryLen;
        r.DrawRect(inset, gy, w - 2 * inset, gh, 10, p.graph);
        r.DrawRect(gx, gy + gh * .5f, w - 2 * gx, 1, 0, p.good.WithAlpha(.4f));
        const uint32_t oldest = (hist_head_ + kHistoryLen - hist_count_) % kHistoryLen;
        for (uint32_t i = 0; i < hist_count_; ++i) {
            const float ms = dt_history_[(oldest + i) % kHistoryLen];
            const float height = std::clamp(ms / 33.33f, .04f, 1.f) * (gh - 10);
            const float x = gx + (kHistoryLen - hist_count_ + i) * step;
            const auto bar = ms <= 17.5f ? p.bar : ms <= 24.f ? p.amber : p.red;
            r.DrawRect(x, gy + gh - 5 - height, step - .9f, height, .65f, bar);
        }
        Text(r, end - 10, 123, "16.7 ms", 13, p.good, true, right);

        const auto separator = p.muted.WithAlpha(.24f);
        const auto stage = [&](float y, const char* name, const char* value) {
            Text(r, 49, y, name, 15.5f, p.text);
            Text(r, 188, y, value, 16.5f, p.text, true, right, 83);
            r.DrawRect(204, y - 9, 1, 18, 0, separator);
        };
        cpu.Draw(r, inset, 185, 19, light ? Ink(0xbd4125) : Ink(0xff9c68));
        gpu_chip.Draw(r, inset, 216, 19, light ? Ink(0x006d69) : Ink(0x6be5c7));
        memory.Draw(r, inset, 247, 19, p.blue);
        sparkle.Draw(r, inset, 283, 19, light ? Ink(0xc92664) : Ink(0xff8bae));
        std::snprintf(buf, sizeof(buf), "%.1f ms", ema_cpu_ms_);
        stage(195, "CPU", buf);
        const auto phase = [&](float x, float room, const char* name, float ms) {
            std::snprintf(buf, sizeof(buf), "%s %.1f", name, ms);
            Text(r, x, 195, buf, 15.25f, p.muted, true, left, room);
        };
        phase(220, 52, "P", ema_parse_ms_);
        phase(279, 64, "VB", ema_vb_ms_);
        phase(351, 52, "T", ema_tex_ms_);
        phase(410, 65, "4W", ema_rec_ms_);

        std::snprintf(buf, sizeof(buf), "%.1f ms", ema_gpu_ms_);
        stage(226, "GPU", buf);
        std::snprintf(buf, sizeof(buf), "%u draws", last_.draws);
        Text(r, 220, 226, buf, 15.5f, p.warm, true, left, 133);
        std::snprintf(buf, sizeof(buf), "%u passes", last_.passes);
        Text(r, end, 226, buf, 15.5f, p.warm, true, right, 115);

        std::snprintf(buf, sizeof(buf), "%u MiB", last_.tex_vram_mib);
        stage(257, "VRAM", buf);
        std::snprintf(buf, sizeof(buf), "DM free  %u MiB", last_.dm_free_mib);
        Text(r, 220, 257, buf, 15.5f, p.muted, true, left, last_.dm_packed_mib ? 184 : 255);
        if (last_.dm_packed_mib) {
            std::snprintf(buf, sizeof(buf), "Z %u", last_.dm_packed_mib);
            Text(r, end, 257, buf, 15.5f, p.muted, true, right, 64);
        }

        // Keep the last batch's cost visible after the 750 ms activity indication expires.
        const uint64_t now = platform::NowNs();
        const bool busy = last_.shaders_compiling || now < shader_active_until_ns_;
        const auto color = busy ? p.warm : p.good;
        r.DrawRect(inset, 275, w - 2 * inset, 1, 0, separator);
        r.DrawRect(inset, 311, w - 2 * inset, 1, 0, separator);
        Text(r, 49, 293, "Shaders", 15.5f, p.text, true, left, 73);
        if (busy)
            r.DrawIcon(UiIcon::Spinner, 137, 293, 20, color, clear, (now % 1000000000ull) * -6.2831853e-9f);
        else
            r.DrawIcon(UiIcon::Check, 137, 293, 17, p.paper, color);
        Text(r, 152, 293, busy ? "Compiling" : "Ready", 15, color, true, left, 88);
        if (last_.shaders_compiling) {
            std::snprintf(buf, sizeof(buf), "%u queued  %.0f ms", last_.shaders_compiling, recent_shader_ms_);
        } else if (recent_shader_compiled_) {
            std::snprintf(buf, sizeof(buf), "Last %u in %.0f ms", recent_shader_compiled_, recent_shader_ms_);
        } else if (recent_shader_ms_ > 0) {
            std::snprintf(buf, sizeof(buf), "%.0f ms", recent_shader_ms_);
        } else {
            buf[0] = 0;
        }
        Text(r, 303, 293, buf, 14.5f, busy ? color : p.text, true, center, 119);
        std::snprintf(buf, sizeof(buf), "%u cached", last_.shaders_cached);
        Text(r, end, 293, buf, 14.5f, p.muted, true, right, 106);

        if (generated) {
            Badge(r, inset, 329, 106, engine, fg_color);
            std::snprintf(buf, sizeof(buf), "Base %.1f   >   FG %.1f FPS", base, output);
            Text(r, 149, 329, buf, 15.5f, fg_color, true, left, 218);
            std::snprintf(buf, sizeof(buf), "Tgt %u", target);
            Text(r, end, 329, buf, 15, p.text, true, right, 85);
            r.DrawRect(inset, 346, w - 2 * inset, 1, 0, separator);
        }

        const float foot = h - 28;
        DrawXCredit(r, 60, foot, 15.5f, p.text);
        if (hotkey_ < 2) {
            const float key_end = w - 57 - r.MeasureText("Mode", 14.5f, true);
            divider.Draw(r, 214, foot - 4, 88, p.gold);
            Text(r, w - 47, foot, "Mode", 14.5f, p.text, true, right);
            if (hotkey_) {
                Text(r, key_end, foot, "Touchpad", 14.5f, p.gold, true, right, 84);
            } else {
                for (int i = 0; i < 2; ++i) {
                    const float cx = key_end - 14 - i * 47;
                    r.DrawRect(cx - 13, foot - 13, 26, 26, 13, clear, p.gold, 1.25f);
                    Text(r, cx, foot, i ? "L3" : "R3", 12.5f, p.gold, true, center);
                }
                Text(r, key_end - 37.5f, foot, "+", 14, p.gold, true, center);
            }
        } else {
            divider.Draw(r, 301, foot - 6, 127, p.gold);
        }
    }

    constexpr unsigned period = 312;
    const float motion = std::sin((sample_count_ % period) * (6.2831853f / period));
    Decorations(r, mode, light, panel_w, h, motion);
    const bool east = pos_ == OverlayPos::TopRight || pos_ == OverlayPos::BottomRight;
    const bool south = pos_ == OverlayPos::BottomLeft || pos_ == OverlayPos::BottomRight;
    const float margin = 8 + 35 * scale_;
    const float x = east ? UiRenderer::kVirtualW - margin - panel_w * scale_ : margin;
    const float y = south ? UiRenderer::kVirtualH - margin - h * scale_ : margin;
    r.TransformFrom(mark, 1.f, std::round(x), std::round(y), scale_, 0, 0);
}

} // namespace mariachii::ui
