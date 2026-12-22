// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "ui/title_font.h"
#include "ui/assets.h"

#include <ft2build.h>
#include FT_FREETYPE_H
#include <fribidi.h>
#include <zstd.h>
#include <algorithm>
#include <cstring>
#include <string_view>

namespace mariachii::ui {
namespace {
constexpr unsigned kCell = 64;
constexpr unsigned kEm = 52;

enum class Script { Latin, Cjk, Thai, Arabic };
Script Classify(uint32_t cp) {
    if ((cp >= 0x600 && cp <= 0x6ff) || (cp >= 0x750 && cp <= 0x77f) ||
        (cp >= 0x870 && cp <= 0x8ff) || (cp >= 0xfb50 && cp <= 0xfdff) ||
        (cp >= 0xfe70 && cp <= 0xfefc)) return Script::Arabic;
    if (cp >= 0x0e00 && cp <= 0x0e7f) return Script::Thai;
    if (cp >= 0x2e80 || (cp >= 0x1100 && cp < 0x1200) || (cp >= 0x25a0 && cp < 0x2600))
        return Script::Cjk;
    return Script::Latin;
}

bool FontBytes(const char* file, std::vector<uint8_t>& bytes) {
    std::vector<uint8_t> packed;
    if (!ReadAsset(file, packed)) return false;
    const auto size = ZSTD_getFrameContentSize(packed.data(), packed.size());
    if (!size || size > 24u << 20) return false;
    bytes.resize(size);
    return ZSTD_decompress(bytes.data(), bytes.size(), packed.data(), packed.size()) == size;
}

bool NeedsBidi(const char* text) {
    for (auto p = reinterpret_cast<const unsigned char*>(text); *p; ++p) {
        if (*p >= 0xd6 && *p <= 0xdf) return true; // Hebrew and Arabic
        if (*p == 0xe0 && p[1] < 0xa4) return true; // Extended Arabic
        if (*p == 0xe2 && p[1] == 0x80 &&
            ((p[2] >= 0x8e && p[2] <= 0x8f) || (p[2] >= 0xaa && p[2] <= 0xae))) return true;
        if (*p == 0xe2 && p[1] == 0x81 && p[2] >= 0xa6 && p[2] <= 0xa9) return true;
    }
    return false;
}
} // namespace

const char* VisualLine::Layout(const char* text) {
    rtl = false;
    if (!text) return "";
    if (!NeedsBidi(text)) return text;
    const std::string_view source(text);
    if (source.size() > 65536) return text;
    // A leading slash is direction-neutral. Keep it with an embedded path,
    // including a final directory separator, even inside an RTL sentence.
    std::string marked;
    size_t start = 0;
    for (size_t i = source.find(" /"); i != source.npos; i = source.find(" /", i + 2)) {
        constexpr auto path_chars = "/_-+.0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
        const size_t end = source.find_first_not_of(path_chars, i + 1);
        if (i + 2 >= source.size() || end == i + 2) continue;
        marked.append(source.substr(start, i + 1 - start));
        marked += "\u200e";
        start = end == source.npos ? source.size() : end;
        marked.append(source.substr(i + 1, start - i - 1));
        marked += "\u200e";
    }
    if (start) marked.append(source.substr(start));
    const std::string_view input = start ? std::string_view(marked) : source;
    std::vector<FriBidiChar> logical(input.size()), visual(input.size());
    auto len = fribidi_charset_to_unicode(FRIBIDI_CHAR_SET_UTF8, input.data(),
                                          static_cast<FriBidiStrIndex>(input.size()), logical.data());
    FriBidiParType base = FRIBIDI_PAR_ON;
    if (!len || !fribidi_log2vis(logical.data(), len, &base, visual.data(), nullptr, nullptr, nullptr))
        return text;
    rtl = FRIBIDI_IS_RTL(base);
    // log2vis joins Arabic letters, shapes ligatures and reorders mixed runs.
    // A consumed lam-alef and directional controls have no visible glyph.
    len = fribidi_remove_bidi_marks(visual.data(), len, nullptr, nullptr, nullptr);
    if (len < 0) return text;
    shaped.resize(4 * size_t(len) + 1);
    shaped.resize(fribidi_unicode_to_charset(FRIBIDI_CHAR_SET_UTF8, visual.data(), len, shaped.data()));
    return shaped.c_str();
}

const char* TitleFont::Layout(const char* text, VisualLine& scratch) const {
    if (!labels.empty()) {
        const auto found = labels.find(text);
        if (found != labels.end()) {
            scratch.rtl = found->second.rtl;
            return found->second.shaped.c_str();
        }
    }
    return scratch.Layout(text);
}

bool TitleFont::Bake(std::vector<uint8_t>& pixels) {
    if (codes.empty() || codes.size() > 4096) return false;
    FT_Library library = nullptr;
    if (FT_Init_FreeType(&library)) return false;
    const unsigned columns = codes.size() <= 256 ? 16 : codes.size() <= 1024 ? 32 : 64;
    width = columns * kCell;
    height = static_cast<uint32_t>((codes.size() + columns - 1) / columns) * kCell;
    pixels.assign(size_t(width) * height, 0);
    glyphs.clear();
    for (auto script : {Script::Latin, Script::Thai, Script::Arabic, Script::Cjk}) {
        if (std::none_of(codes.begin(), codes.end(), [=](auto cp) { return Classify(cp) == script; })) continue;
        const char* file = script == Script::Cjk ? "titles-cjk.zst" :
                           script == Script::Arabic ? "titles-arabic.zst" :
                           script == Script::Thai ? "titles-thai.zst" : "titles-latin.zst";
        // The collection has separate Japanese, Korean and Chinese glyph forms.
        const long face_index = script != Script::Cjk ? 0 : language == 12 ? 1 :
                                language == 14 ? 2 : language == 13 ? 3 : 0;
        std::vector<uint8_t> font;
        FT_Face face = nullptr;
        if (!FontBytes(file, font) ||
            FT_New_Memory_Face(library, font.data(), static_cast<FT_Long>(font.size()), face_index, &face))
            continue;
        // The widest joined Arabic forms span 1.42 em. Keep their whole
        // outlines in the same 64-pixel atlas cells at the same display size.
        const unsigned raster_em = script == Script::Arabic ? 42 : kEm;
        if (!FT_Set_Pixel_Sizes(face, 0, raster_em)) {
            for (const auto code : codes) {
                if (Classify(code) != script) continue;
                const auto index = FT_Get_Char_Index(face, code);
                if (!index || FT_Load_Glyph(face, index, FT_LOAD_RENDER | FT_LOAD_NO_HINTING)) continue;
                const auto& g = *face->glyph;
                const auto& b = g.bitmap;
                if (b.width > kCell - 2 || b.rows > kCell - 2 || b.pitch < 0 || b.pixel_mode != FT_PIXEL_MODE_GRAY)
                    continue;
                const auto pos = static_cast<unsigned>(glyphs.size());
                const unsigned x = pos % columns * kCell + 1, y = pos / columns * kCell + 1;
                for (unsigned j = 0; j < b.rows && b.width; ++j)
                    std::memcpy(pixels.data() + (y + j) * width + x, b.buffer + j * b.pitch, b.width);
                const float em = 1.f / raster_em;
                const float w = 1.f / width, h = 1.f / height;
                glyphs.emplace(code, Glyph{
                    g.bitmap_left * em, -g.bitmap_top * em, b.width * em, b.rows * em, g.advance.x / 64.f * em,
                    x * w, y * h, (x + b.width) * w, (y + b.rows) * h});
            }
        }
        FT_Done_Face(face);
    }
    FT_Done_FreeType(library);
    return !glyphs.empty();
}
} // namespace mariachii::ui
