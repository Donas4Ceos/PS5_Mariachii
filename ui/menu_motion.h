// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "ui/ui_renderer.h"

#include <algorithm>
#include <array>
#include <string>

namespace mariachii::ui {

inline float Unit(float v) { return std::clamp(v, 0.f, 1.f); }
inline float Smooth(float v) {
    const float t = Unit(v);
    return t * t * (3.f - 2.f * t);
}
inline float Mix(float x, float y, float t) { return x + (y - x) * t; }
inline Color Blend(Color a, Color b, float t) {
    return {Mix(a.r, b.r, t), Mix(a.g, b.g, t), Mix(a.b, b.b, t), Mix(a.a, b.a, t)};
}

struct TileRect {
    float x = 0, y = 0, w = 0, h = 0;
    bool operator==(const TileRect&) const = default;
    TileRect Scale(float k) const {
        return {x + w * (1 - k) * .5f, y + h * (1 - k) * .5f, w * k, h * k};
    }
};

// Sample the in-progress pose before retargeting. Fast input never queues animations.
struct Glide {
    enum class Path { Direct, ToGrid, ToShelf };
    TileRect from{}, to{};
    Path path = Path::Direct;
    float began = 0, duration = .22f;
    TileRect At(float now, bool spring = false) const;
    TileRect Move(TileRect target, float now, float seconds, bool spring = false, Path route = Path::Direct);
};

struct MenuMotion {
    struct Tile {
        std::string key;
        Glide pose{};
        unsigned frame = 0;
        float appear = -100.f;
        bool grid = false;
    };
    struct Pose {
        TileRect box;
        float opacity;
    };
    static constexpr float kLayoutTime = .37f;
    std::array<Tile, 20> cards;
    unsigned frame = 0;
    Glide selection{}, underline{}, avatar_tab{};
    TileRect selected{};
    float change = -100.f, tab = -100.f, favorite = -100.f, panel = -100.f;
    float activity = 0, intro = -100.f, launch = -100.f, art = -100.f, wake = -100.f;
    Pose Position(const std::string& key, TileRect target, float now, bool active, bool grid);
};

// Shared by the cover transition and every subsequent loading stage.
void DrawLaunchPlate(UiRenderer& r, bool dark, int cover, int background, int wheel,
                     const char* title, const char* monogram, const float* a, const float* b,
                     float phase = 1.f, TileRect source = {});

struct Atmosphere {
    Color light{}, accent{};
    unsigned season = 0;
    static Atmosphere For(unsigned month, float hour, Color artwork, bool dark);
    void Paint(UiRenderer& r, float clock, bool full, float alpha = 1.f) const;
    void Landscape(UiRenderer& r, float x, float y, float w, float h, float clock, bool dark) const;
};

} // namespace mariachii::ui
