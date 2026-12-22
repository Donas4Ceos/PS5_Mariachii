// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "ui/jardin_keyboard.h"
#include "ui/pad_map.h"
#include "ui/theme.h"
#include "ui/ui_renderer.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>

namespace mariachii::ui {
namespace {
using K = JardinKeyboard;
constexpr auto garden = kPalettes[4];
constexpr auto H = [](uint32_t rgb, float alpha = 1) { return Color::Hex(rgb, alpha); };
constexpr auto ink = H(garden.ink), grass = H(garden.accent), rose = H(garden.primary), white = H(0xffffff);
constexpr auto gold = H(0xffca41);

float Age(uint64_t now, uint64_t when) {
    return now > when ? static_cast<float>(now - when) * 1e-9f : 0.f;
}
float Ease(float t) {
    const float f = 1 - std::clamp(t, 0.f, 1.f);
    return 1 - f * f * f * f;
}

void Center(UiRenderer& r, float x, float y, const char* label, float size, Color color, float width) {
    size = std::min(size, size * width / std::max(1.f, r.MeasureText(label, size, true)));
    r.DrawText(x, y - size * .70f, label, size, color, true, TextAlign::Center);
}

void Bloom(UiRenderer& r, float x, float y, float age) {
    const float t = age / .48f;
    if (t >= 1) return;
    const float scale = Ease(t * 3) * (1 - Ease((t - .72f) / .28f));
    for (int i = 0; i < 6; ++i) {
        const float a = i * 1.0472f + .6f * (t - 1);
        const float cx = x + std::cos(a) * 8.3f * scale, cy = y + std::sin(a) * 8.3f * scale;
        const float radius = 5.8f * scale;
        r.DrawRect(cx - radius, cy - radius, radius * 2, radius * 2, radius, H(garden.paper, scale));
    }
    r.DrawRect(x - 4 * scale, y - 4 * scale, 8 * scale, 8 * scale, 4 * scale, gold.WithAlpha(scale));
}

void Symbol(UiRenderer& r, const K& k, int key, float x, float y, Color fg, float width) {
    auto line = [&](float a, float b, float c, float d, float weight = 3.2f) {
        r.DrawLine(x + a, y + b, x + c, y + d, weight, fg);
    };
    if (key == K::SpaceKey) {
        line(-125, -6, -125, 5, 4);
        line(-125, 5, 125, 5, 4);
        line(125, -6, 125, 5, 4);
    } else if (key == K::PageKey) {
        constexpr const char* labels[]{"123", "àé", "АБВ", "abc"};
        Center(r, x, y, labels[k.page], 28, fg, width);
    } else if (key == K::DeleteKey) {
        line(-22, 0, -11, -13); line(-22, 0, -11, 13);
        line(-12, -13, 19, -13); line(-12, 13, 19, 13);
        line(19, -13, 21, -11); line(19, 13, 21, 11); line(21, -12, 21, 12);
        line(-2, -5.5f, 9, 5.5f); line(-2, 5.5f, 9, -5.5f);
    } else if (key == K::ShiftKey) {
        const bool locked = k.shift == K::Shift::Locked;
        const float bottom = locked ? 6 : 14;
        if (k.shift == K::Shift::Off) {
            line(-15, 0, 0, -15); line(0, -15, 15, 0);
            line(-16, 0, -6, 0); line(6, 0, 16, 0);
            line(-6, 0, -6, bottom); line(6, 0, 6, bottom); line(-7, bottom, 7, bottom);
        } else {
            for (int i = 0; i < 16; ++i) r.DrawRect(x - i - 1, y - 16 + i, i * 2 + 2, 2, 1, fg);
            r.DrawRect(x - 7, y - 1, 14, bottom + 1, 1.5f, fg);
            if (locked) line(-8, 13, 8, 13, 4);
        }
    } else if (key == K::DoneKey) {
        if (!k.submit_label.empty()) Center(r, x, y, KeyboardUtf8(k.submit_label).c_str(), 26, fg, width);
        else { line(-13, 0, -4, 9, 4.8f); line(-4, 9, 14, -10, 4.8f); }
    } else {
        const char16_t c = k.Character(key);
        Center(r, x, y, KeyboardUtf8({&c, 1}).c_str(), 34, fg, width);
    }
}

void Key(UiRenderer& r, const K& k, int key, float x, float y, float width, uint64_t now) {
    if (key < K::ShiftKey && !k.Character(key)) return;
    const bool focus = k.focus == key && k.prompt == K::Prompt::Editing;
    const float pressed = k.pressed == key ? 1 - Ease(Age(now, k.pressed_ns) / .18f) : 0;
    const float w = width + (focus ? 5.f : 0.f) - pressed * 8, h = (focus ? 62.f : 60.f) - pressed * 5;
    const float cx = x + width * .5f, cy = y + 30 - (focus ? 1.5f : 0) + pressed * 3;
    x = cx - w * .5f;
    y = cy - h * .5f;
    const bool fn = key >= K::ShiftKey;
    const bool enabled = k.Enabled(key);
    const bool active = (key == K::DoneKey && enabled) || (key == K::ShiftKey && k.shift != K::Shift::Off);
    Color top = fn ? H(0xf2fff8) : white, bottom = fn ? H(0xb7e5cb) : H(0xe0f2e9);
    Color edge = H(0x90bda9), base = H(0x97c9b0), fg = fn ? grass : ink;
    if (active) {
        top = H(0x50c589); bottom = H(0x0e8655); edge = H(0x188457); base = H(0x0b7148); fg = white;
    }
    if (focus) {
        top = H(0xe77296); bottom = H(0xc52f65); edge = H(0xbd3666); base = H(0xa22e57); fg = white;
    }
    r.DrawShadow(x, y + 4, w, h, 14, focus ? rose.WithAlpha(.46f) : H(0x073e2e, .12f), focus ? 17 : 6);
    r.DrawRect(x, y + 2.5f, w, h, 14, base);
    r.DrawRect(x - 1, y - 1, w + 2, h + 2, 15, edge);
    r.DrawRect(x, y, w, h, 14, white);
    const float rim = focus ? 2.2f : 1.35f;
    r.DrawGradientRect(x + rim, y + rim, w - rim * 2, h - rim * 2, 14 - rim, top, bottom);
    Symbol(r, k, key, cx, cy, enabled ? fg : fg.WithAlpha(focus ? .76f : .43f), w - 25);
    if (k.bloom == key) Bloom(r, x + w - 22, y + h - 20, Age(now, k.bloom_ns));
}

void Field(UiRenderer& r, const K& k, float y, uint64_t now, unsigned language) {
    const bool warning = k.warning_ns && Age(now, k.warning_ns) < .4f;
    const bool question = k.prompt == K::Prompt::Confirm, error = k.prompt == K::Prompt::Error;
    const float x = 165 + (warning ? 3 * std::sin(Age(now, k.warning_ns) * 46) : 0);
    if (question || error) {
        const float available = question ? 1210.f : 1380.f;
        auto msg = KeyboardUtf8(k.message);
        if (msg.empty()) msg = question ? KeyboardUtf8(k.text) + "?" : "!";
        const float size = std::clamp(29 * available / std::max(1.f, r.MeasureText(msg.c_str(), 29, true)), 22.f, 29.f);
        std::vector<std::string> lines;
        size_t start = 0;
        while (start < msg.size() && lines.size() < 16) {
            size_t end = start, word = start;
            float w = 0;
            while (end < msg.size() && msg[end] != '\n') {
                if (msg[end] == ' ') word = end;
                size_t next = end + 1;
                while (next < msg.size() && (msg[next] & 0xc0) == 0x80) ++next;
                w += r.MeasureText(msg.substr(end, next - end).c_str(), size, true);
                if (w > available) {
                    if (word > start) end = word;
                    break;
                }
                end = next;
            }
            lines.emplace_back(msg.substr(start, end - start));
            start = end;
            if (start < msg.size() && (msg[start] == '\n' || msg[start] == ' ')) ++start;
        }
        const float extra = (lines.size() - 1) * 31.f;
        r.DrawRect(x, y - extra, 1590, 60 + extra, 14, white, error ? rose : grass, 2);
        for (size_t i = 0; i < lines.size(); ++i)
            r.DrawText(x + 22, y - extra + 30 + i * 31.f - size * .7f,
                       lines[i].c_str(), size, ink, true, TextAlign::Left, available);
        auto choice = [&](float left, const char* label, bool selected) {
            r.DrawRect(left, y + 7, 147, 46, 11, selected ? grass : H(garden.soft));
            Center(r, left + 73.5f, y + 30, label, 23, selected ? white : grass, 131);
        };
        if (question) choice(x + 1270, Words(language).back, !k.confirm);
        choice(x + 1430, "OK", k.confirm);
        return;
    }
    r.DrawRect(x, y + 2, 1590, 60, 14, white);
    r.DrawRect(x, y, 1590, 60, 14, H(0xfbfffc), warning ? rose : H(0x429977), 2);
    const float left = x + 22;
    if (k.text.empty()) r.DrawText(left + 5, y + 8, KeyboardUtf8(k.hint).c_str(), 31,
                                    H(0x5d8376), true, TextAlign::Left, 1360);
    // Scroll the field, never the text buffer. Keep the caret in view even at
    // the back of a long name and never begin the viewport on a low surrogate.
    const std::u16string_view text(k.text);
    size_t first = 0, last = k.cursor;
    while (first < last) {
        const auto mid = (first + last) / 2;
        auto before = KeyboardUtf8(text.substr(mid, k.cursor - mid));
        if (r.MeasureText(before.c_str(), 35, true) > 1360) first = mid + 1;
        else last = mid;
    }
    if (first < k.cursor && (text[first] & 0xfc00) == 0xdc00) ++first;
    const auto visible = KeyboardUtf8(text.substr(first));
    r.DrawText(left, y + 5, visible.c_str(), 35, ink, true, TextAlign::Left, 1400);
    if (k.prompt == K::Prompt::Editing && std::fmod(Age(now, k.opened_ns), 1.f) < .62f) {
        const auto before = KeyboardUtf8(text.substr(first, k.cursor - first));
        r.DrawRect(left + r.MeasureText(before.c_str(), 35, true) + 1, y + 11, 3, 38, 1.5f, grass);
    }
    char count[40];
    std::snprintf(count, sizeof(count), "%zu / %zu", text.size(), k.maximum);
    r.DrawText(x + 1568, y + 13, k.prompt == K::Prompt::Checking ? "..." : count,
               24, warning ? H(0xab2e58) : H(garden.muted), true, TextAlign::Right);
}
// The bottom strip shares the panel's slide and never covers game content.
// Reserve the longest Shift caption so the other shortcuts stay still.
void Shortcuts(UiRenderer& r, const K& k, float cy, unsigned language) {
    if (k.prompt == K::Prompt::Checking) return;
    const auto& w = Words(language);
    using Button = K::Shortcut;
    // Widths follow the physical controller slots, then the right stick axis.
    constexpr float widths[]{28, 28, 28, 28, 38, 38, 43, 43, 75, 84, 36, 36, 32, 32, 32, 32, 50};
    struct Hint { Button button; const char* label; float text_width; };
    std::array<Hint, 9> hints{};
    size_t count = 0;
    constexpr float font = 22, gap = 34;
    float span = -gap;
    auto measure = [&](const char* s) { return r.MeasureText(s, font, true); };
    auto add = [&](Button button, const char* label) {
        float icon = widths[k.Source(button)];
        if (button == Button::Previous) icon += 6 + widths[k.Source(Button::Next)];
        float width = measure(label);
        if (button == Button::Shift)
            width = std::max({measure(w.keyboard_upper), measure(w.keyboard_lock), measure(w.keyboard_lower)});
        hints[count++] = {button, label, width};
        span += icon + 9 + width + gap;
    };
    if (k.prompt != K::Prompt::Editing) {
        add(Button::Select, k.prompt == K::Prompt::Confirm ? w.select : "OK");
        if (k.prompt == K::Prompt::Confirm) add(Button::Back, w.back);
    } else {
        if (k.Enabled(K::ShiftKey)) {
            add(Button::Shift, k.shift == K::Shift::Off ? w.keyboard_upper :
                               k.shift == K::Shift::Once ? w.keyboard_lock : w.keyboard_lower);
            add(Button::Previous, w.keyboard_pages);
        }
        add(Button::Cursor, w.keyboard_cursor);
        if (k.allow_return && !k.numeric && !(k.disabled & 0x80)) add(Button::NewLine, w.keyboard_newline);
        if (k.Enabled(K::SpaceKey)) add(Button::Space, w.space);
        if (k.allow_delete) add(Button::Delete, w.erase);
        add(Button::Select, w.select);
        if (k.allow_cancel) add(Button::Back, w.cancel);
        add(Button::Done, w.keyboard_done);
    }

    const float scale = std::min(1.f, 1490.f / span);
    const float half = span * scale * .5f;
    r.DrawRect(916 - half, cy - 21, half * 2 + 88, 42, 21, H(0xf7fff2, .91f), H(0x73b998, .7f), 1.25f);
    for (const float x : {937 - half, 983 + half}) {
        for (int i = 0; i < 5; ++i) {
            const float t = i * 1.256637f;
            r.DrawRect(x - 4.3f + 6.6f * std::sin(t), cy - 4.3f - 6.6f * std::cos(t),
                       8.6f, 8.6f, 4.3f, H(0xec7995));
        }
        r.DrawRect(x - 4, cy - 4, 8, 8, 4, gold);
    }
    // Hints follow the menu's reading order. The key grid, D-pad arrows and
    // controller bindings stay in physical order.
    const bool rtl = IsRtl(language);
    const float direction = rtl ? -1.f : 1.f;
    float edge = 960 - direction * half;
    for (size_t i = 0; i < count; ++i) {
        const auto& h = hints[i];
        auto shoulder = [&](float at, const char* name, float width, Color color, bool round = false) {
            const float w = width * scale, height = 26 * scale, radius = (round ? 13 : 8) * scale;
            r.DrawRect(at - w / 2, cy - height / 2 + 2, w, height, radius, ink);
            r.DrawRect(at - w / 2, cy - height / 2, w, height, radius, color);
            Center(r, at, cy - 1, name, 18 * scale, white, w - 5);
        };
        auto drawButton = [&](Button action) {
            const auto source = k.Source(action);
            const float width = widths[source];
            const float x = edge + direction * width * scale * .5f;
            edge += direction * width * scale;
            if (source < 4) {
                constexpr UiIcon icons[]{UiIcon::Cross, UiIcon::Circle, UiIcon::Square, UiIcon::Triangle};
                constexpr Color colors[]{H(0x2175a7), H(0xd73d5a), H(0xb43373), H(0x078962)};
                const auto tint = colors[source];
                r.DrawIcon(icons[source], x, cy, 38 * scale, tint, tint.WithAlpha(.10f));
            } else if (action == Button::Cursor) {
                shoulder(x, "R", 26, grass, true);
                for (int side : {-1, 1})
                    for (int up : {-1, 1})
                        r.DrawLine(x + side * 18 * scale, cy + up * 5 * scale, x + side * 23 * scale, cy, 2.8f, grass);
            } else if (source >= 12) {
                // Draw the physical D-pad direction without relying on arrow glyphs.
                shoulder(x, "", width, grass);
                const float sign = (source & 1) ? 1.f : -1.f;
                const float dx = source >= 14 ? sign * scale : 0;
                const float dy = source < 14 ? sign * scale : 0;
                for (int side : {-1, 1})
                    r.DrawLine(x - 3 * dx + side * 7 * dy, cy - 3 * dy + side * 7 * dx,
                               x + 5 * dx, cy + 5 * dy, 3 * scale, white);
            } else {
                Color tint = grass;
                if (action == Button::Shift && k.shift != K::Shift::Off) tint = rose;
                if (action == Button::Done && !k.CanSubmit()) tint = H(garden.muted);
                shoulder(x, source == 8 ? "Create" : PadMap::physical[source], width, tint, source >= 10);
            }
        };
        if (h.button == Button::Previous) {
            drawButton(rtl ? Button::Next : Button::Previous);
            edge += direction * 6 * scale;
            drawButton(rtl ? Button::Previous : Button::Next);
        } else drawButton(h.button);
        edge += direction * 9 * scale;
        r.DrawText(edge, cy - font * .704f * scale, h.label, font * scale, ink, true,
                   rtl ? TextAlign::Right : TextAlign::Left);
        edge += direction * (h.text_width + gap) * scale;
    }
}
} // namespace

void DrawJardinKeyboard(UiRenderer& r, const JardinKeyboard& k, uint64_t now, unsigned language) {
    const float t = Age(now, k.opened_ns);
    const float top = 600 + 490 * (1 - Ease(t / .42f));
    r.DrawShadow(0, top, 1920, 480, 0, H(0x08382a, .22f), 24);
    r.DrawGradientRect(0, top, 1920, 480, 0, H(garden.soft), H(0xb8e6cf), 2);
    r.DrawGradientRect(0, top, 1920, 480, 0, H(0xffffff, .32f), H(0xe6f8d6, .08f));
    r.DrawRect(0, top, 1920, 2, 0, H(0xffffff, .85f));
    r.DrawHills(0, top + 365, 1920, 115, H(0x80cba0, .56f), H(0x51b784, .6f));
    r.DrawGardenEdges(t, top + 48, 9, H(0x117350), rose, gold);
    Field(r, k, top + 18, now, language);
    const int cols = k.numeric ? 3 : 10;
    for (int row = 0; row < 5; ++row) {
        const float rise = 9 * (1 - Ease((t - .055f - row * .023f) / .33f));
        const float turn = k.page_ns ? 3 * (1 - Ease(Age(now, k.page_ns) / .18f)) : 0;
        const float y = top + 92 + 68 * row + rise + turn;
        if (row < 4) {
            const float pitch = k.numeric ? 270 : 160;
            const float origin = k.numeric ? 560 : 165;
            for (int i = 0; i < cols; ++i) Key(r, k, row * cols + i, origin + i * pitch, y, pitch - 10, now);
        } else if (k.numeric) {
            Key(r, k, K::DeleteKey, 560, y, 395, now);
            Key(r, k, K::DoneKey, 965, y, 395, now);
        } else {
            constexpr float starts[]{165, 405, 645, 1285, 1525};
            for (int i = 0; i < 5; ++i) Key(r, k, K::ShiftKey + i, starts[i], y, i == 2 ? 630 : 230, now);
        }
    }
    Shortcuts(r, k, top + 452, language);
}
} // namespace mariachii::ui
