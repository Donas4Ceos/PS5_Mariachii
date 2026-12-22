// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "ui/menu_motion.h"

#include <cmath>

namespace mariachii::ui {
TileRect Glide::At(float now, bool spring) const {
    const float t = Unit((now - began) / duration);
    if (path != Path::Direct) {
        // Lift the first row clear of the shelf before the trailing tiles wrap.
        // Reverse the same path when returning to Home.
        const bool up = path == Path::ToGrid;
        const float progress = up ? t : 1 - t;
        const float lift = Smooth(progress / .66f);
        const float spread = Smooth((progress - .33f) / .67f);
        const auto& shelf = up ? from : to;
        const auto& grid = up ? to : from;
        return {Mix(shelf.x, grid.x, spread), Mix(shelf.y, grid.y, grid.y < 500 ? lift : spread),
                Mix(shelf.w, grid.w, spread), Mix(shelf.h, grid.h, spread)};
    }
    const float d = 1 - t;
    const float a = 1 - d * d * d + (spring ? 1.34f * t * d * d : 0.f);
    return {Mix(from.x, to.x, a), Mix(from.y, to.y, a), Mix(from.w, to.w, a), Mix(from.h, to.h, a)};
}

TileRect Glide::Move(TileRect target, float now, float seconds, bool spring, Path route) {
    if (!to.w) from = to = target;
    if (to != target) {
        from = At(now, spring);
        to = target;
        began = now;
        duration = seconds;
        path = route;
    }
    return At(now, spring);
}

MenuMotion::Pose MenuMotion::Position(const std::string& key, TileRect target, float now, bool active, bool grid) {
    Tile* slot = &cards.front();
    for (auto& candidate : cards) {
        if (candidate.key == key) {
            slot = &candidate;
            break;
        }
        if (candidate.frame < slot->frame) slot = &candidate;
    }
    const bool entering = slot->key != key || slot->frame + 1 < frame;
    if (entering) {
        slot->key = key;
        slot->pose = {};
        // Reveal each new card only once its destination is clear.
        const float delay = grid && target.y > 500.f ? .33f - .10f * Unit((target.x - 800.f) / 696.f) : .14f;
        slot->appear = now - tab < kLayoutTime ? tab + delay : -100.f;
    }
    const bool switch_layout = !entering && slot->grid != grid;
    const auto route = grid ? Glide::Path::ToGrid : Glide::Path::ToShelf;
    slot->frame = frame;
    slot->grid = grid;
    auto box = slot->pose.Move(target, now, switch_layout ? kLayoutTime : .184f, false,
                               switch_layout ? route : Glide::Path::Direct);
    const float alpha = active ? 1.f : Smooth((now - slot->appear) / .14f);
    if (alpha < 1.f) box = box.Scale(.86f + .14f * alpha);
    if (active) selected = box;
    return {box, alpha};
}

void DrawLaunchPlate(UiRenderer& r, bool dark, int cover, int background, int wheel,
                     const char* title, const char* monogram, const float* a, const float* b,
                     float phase, TileRect source) {
    const auto backdrop = r.Mark();
    const auto base = Color::Hex(dark ? 0x101b2d : 0xf4f8ff);
    const auto ink = Color::Hex(dark ? 0xf4f8ff : 0x132842);
    r.DrawRect(0, 0, 1920, 1080, 0, base);
    const float bg = r.Aspect(background), logo = r.Aspect(wheel);
    if (bg > 0) {
        if (bg < 1.4f) r.DrawCoverBackground(background, 1385);
        else {
            const float u = .5f * std::min(1.f, 1.92f / bg);
            const float v = .5f * std::min(1.f, bg / 1.92f);
            r.DrawRegion(background, 0, 0, 1920, 1000, 0, .5f-u, .5f-v, .5f+u, .5f+v);
        }
        r.DrawGradientRect(0, 0, 1150, 1000, 0, base, base.WithAlpha(0), 1);
        r.DrawGradientRect(0, 0, 862, 1000, 0, base.WithAlpha(.82f), base.WithAlpha(0), 1);
        r.DrawGradientRect(0, 415, 1920, 665, 0, base.WithAlpha(0), base, 0, 335.f / 665);
    } else {
        r.DrawGradientRect(0, 0, 1920, 1080, 0, {a[0], a[1], a[2], .15f}, {b[0], b[1], b[2], .04f}, 2);
    }
    if (phase < 1) r.TransformFrom(backdrop, Smooth(phase * 1.65f));
    if (logo > 0) {
        const auto badge = r.Mark();
        const float w = std::min(bg > 0 ? 738.f : 908.f, (bg > 0 ? 366.f : 405.f) * logo);
        r.DrawGameLogo(wheel, bg > 0 ? 112 : 960 - w * .5f, 351 - w / logo * .5f, w, w / logo, dark);
        const float reveal = Smooth((phase - .43f) / .53f);
        if (reveal < 1) r.TransformFrom(badge, reveal, 0, (1 - reveal) * 24.f);
    } else {
        // Without a clear logo, the tile itself becomes the loading image.
        // Animate that one image into its final position, including its crop.
        const float cx = bg > 0 ? 493 : 960;
        const float rise = Smooth(phase / .85f);
        const float side = Mix(source.w, 314, rise);
        const float x = Mix(source.x, cx - 157, rise);
        const float y = Mix(source.y, 204, rise);
        const float radius = Mix(23, 43, rise);
        r.DrawShadow(x, y + 20, side, side, radius, Color::Hex(0x07162b, .27f), 44);
        const int image = r.Aspect(cover) > 0 ? cover : background;
        if (const float aspect = r.Aspect(image); aspect > 0) {
            const float u = .5f * std::min(1.f, 1.f / aspect);
            const float v = .5f * std::min(1.f, aspect);
            r.DrawRegion(image, x, y, side, side, radius, .5f-u, .5f-v, .5f+u, .5f+v);
        } else {
            r.DrawGradientRect(x, y, side, side, radius, {a[0], a[1], a[2], 1}, {b[0], b[1], b[2], 1}, 2);
            r.DrawText(x + side * .5f, y + side * .31f, monogram, side * .26f, Color::Hex(0xffffff), true,
                       TextAlign::Center, side * .91f);
        }
        r.DrawText(cx, 567, title, 46, ink.WithAlpha(Smooth((phase - .5f) * 2)), true, TextAlign::Center,
                   bg > 0 ? 875 : 1510);
    }
}

Atmosphere Atmosphere::For(unsigned month, float hour, Color art, bool dark) {
    constexpr Color night = Color::Hex(0x8596e6), dawn = Color::Hex(0xffb56e);
    constexpr Color noon = Color::Hex(0x7bd9ff), dusk = Color::Hex(0xff9360);
    Color sky = Blend(night, dawn, Smooth((hour - 5.f) / 2.5f));
    sky = Blend(sky, noon, Smooth((hour - 8.f) / 3.f));
    sky = Blend(sky, dusk, Smooth((hour - 15.f) / 3.f));
    sky = Blend(sky, night, Smooth((hour - 18.f) / 3.5f));
    const unsigned season = (month % 12) / 3;
    constexpr Color colors[]{Color::Hex(0x649de2), Color::Hex(0xff8ca9),
                             Color::Hex(0x00afac), Color::Hex(0xf1833c)};
    Color accent = Blend(colors[season], art, art.a > 0 ? .82f : 0.f);
    accent = Blend(accent, dark ? Color::Hex(0xfff6e0) : Color::Hex(0x132b4b), dark ? .31f : .19f);
    return {Blend(sky, colors[season], .13f), accent, season};
}

void Atmosphere::Paint(UiRenderer& r, float clock, bool full, float alpha) const {
    if (alpha <= 0) return;
    const float strength = (full ? .068f : .12f) * alpha;
    r.DrawGradientRect(0, 0, 1920, full ? 470 : 266, 0, light.WithAlpha(strength), light.WithAlpha(0));
    const float height = full ? 1080.f : 739.f;
    // Three depth bands drift at different speeds, with deterministic offsets on re-entry.
    for (unsigned i = 0; i < 28; ++i) {
        const float depth = (i % 3) * .29f + .48f;
        const float phase = std::fmod(i * .618034f + clock * (.032f + depth * .027f), 1.f);
        const float a = alpha * Unit(std::min(phase, 1 - phase) * 7.f) * depth;
        const float x = 735 + std::fmod(i * 437.f, 1173.f) + 43 * std::sin(clock * .52f + i * 45.f) - 63 * phase;
        const float y = (season == 2 ? 1 - phase : phase) * height;
        const float size = 4 + depth * 7;
        if (season == 0) {
            const float d = size * .55f;
            r.DrawRect(x - d, y - d, d * 2, d * 2, d, Color::Hex(0xc3e3ff, a * .24f));
            r.DrawRect(x - d * .5f, y - d * .5f, d, d, d / 2, Color::Hex(0xffffff, a * .91f));
        } else if (season == 2) {
            const float blink = .52f + .42f * std::sin(clock * 2.1f + i);
            r.DrawShadow(x - 2, y - 2, 4, 4, 2, Color::Hex(0xffd860, a * blink), 8);
            r.DrawRect(x - 2, y - 2, 4, 4, 2, Color::Hex(0xfff3ad, a * blink));
        } else {
            const float angle = clock * .81f + i;
            const auto color = season == 1 ? Color::Hex(0xffbbd1) : (i % 2 ? Color::Hex(0xff8c38) : Color::Hex(0xf0552b));
            r.DrawPetal(x, y, size * (season == 1 ? 1.12f : 1.56f), angle, color.WithAlpha(a * .68f), season == 3);
        }
    }
}

void Atmosphere::Landscape(UiRenderer& r, float x, float y, float w, float h, float clock, bool dark) const {
    const Color sky = Blend(light, dark ? Color::Hex(0x20345c) : Color::Hex(0xf6fbff), .44f);
    r.DrawGradientRect(x, y, w, h, 26, sky, Blend(light, accent, .38f));
    const auto round = [&](float u, float v, float d, Color color) {
        r.DrawRect(x + u * w - d / 2, y + v * h - d / 2, d, d, d / 2, color);
    };
    round(.73f, .42f, 100, Color::Hex(0xfff6c2, .26f));
    round(.73f, .42f, 75, Color::Hex(0xfff6c2));
    for (int i = 0; i < 3; ++i) {
        const float u = .22f + .28f * i + .032f * std::sin(clock * .13f + i);
        const float v = .28f + .22f * (i % 2);
        const auto c = Color::Hex(0xfffdf3, .87f);
        round(u, v, 35.f, c);
        round(u - .037f, v + .025f, 24.f, c);
        r.DrawRect(x + w * u - 47, y + h * v + 4, 89, 14, 7, c);
    }
    // A small alpine postcard above the day's entries.
    const Color far = Blend(accent, Color::Hex(0x314965), .31f);
    r.DrawHills(x, y, w, h, far, Blend(far, Color::Hex(0x142839), .47f));
    for (int i = 0; i < 3; ++i) {
        float u = x + 58 + i * 37, v = y + h * .74f + 14 * std::sin(i * 4.f);
        for (int k = 0; k < 6; ++k) {
            const float ww = 6 + 5 * k;
            r.DrawRect(u - ww / 2, v + k * 6 - 26, ww, 9, 4, Color::Hex(0x15394e));
        }
    }
}
} // namespace mariachii::ui
