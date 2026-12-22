// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <cstdint>
#include <string>
#include <string_view>

namespace mariachii::loader {

// Ranges in the original package, never paths supplied by the package.
struct DisplayImage {
    static constexpr uint64_t kMaxBytes = 16u << 20;
    uint64_t offset = 0;
    uint32_t stored = 0, size = 0;
    bool zstd = false;

    explicit operator bool() const { return size != 0; }
};

struct DisplayImages {
    DisplayImage logo, background;

    bool Complete() const { return logo && background; }

    static std::string Lowercase(std::string_view name) {
        std::string lower(name);
        for (char& c : lower)
            if (c >= 'A' && c <= 'Z') c += 'a' - 'A';
        return lower;
    }

    // Accept explicit display asset names only. A package may contain thousands
    // of unrelated textures, splash screens and publisher marks.
    void Offer(std::string_view name, uint64_t offset, uint64_t stored, uint64_t size, bool zstd = false) {
        if (name.size() > 40 || !size || !stored || (!zstd && stored != size) ||
            size > DisplayImage::kMaxBytes || stored > DisplayImage::kMaxBytes)
            return;
        const auto lower = Lowercase(name);
        const auto dot = lower.rfind('.');
        if (dot == std::string::npos) return;
        const auto ext = lower.substr(dot);
        if (ext != ".png" && ext != ".jpg" && ext != ".jpeg" && ext != ".tga" && ext != ".bmp") return;
        const auto stem = lower.substr(0, dot);
        const DisplayImage range{offset, static_cast<uint32_t>(stored), static_cast<uint32_t>(size), zstd};
        if (!logo && (stem == "logo" || stem == "wheel" || stem == "title_logo" || stem == "titlelogo"))
            logo = range;
        if (!background && (stem == "background" || stem == "hero" || stem == "banner" ||
                            stem == "title_background" || stem == "titlebackground"))
            background = range;
    }
};

} // namespace mariachii::loader
