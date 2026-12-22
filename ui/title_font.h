// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace mariachii::ui {

// The renderer consumes visual order. Keep menu strings and saved text in
// logical order, and borrow the original bytes for ordinary left-to-right runs.
struct VisualLine {
    std::string shaped;
    bool rtl = false;
    const char* Layout(const char* text);
};

// Supplement the built-in Latin atlas with glyphs used by the current library.
// All measurements below are in em units, independent of the UI text size.
struct TitleFont {
    struct Glyph {
        float x, y, width, height, advance;
        float u0, v0, u1, v1;
    };
    std::unordered_map<uint32_t, Glyph> glyphs;
    // Only static interface labels have permanent addresses. Titles and
    // user-supplied strings must use the caller's temporary line instead.
    std::unordered_map<const char*, VisualLine> labels;
    const char* Layout(const char* text, VisualLine& scratch) const;
    std::vector<uint32_t> codes;
    unsigned language = 0;
    uint32_t width = 0, height = 0;
    bool Bake(std::vector<uint8_t>& pixels);
};

} // namespace mariachii::ui
