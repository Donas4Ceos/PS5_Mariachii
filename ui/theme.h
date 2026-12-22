// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once
#include "ui/config.h"

namespace mariachii::ui {

struct ThemeColors {
    uint32_t ink, muted, base, paper, soft, accent, button, primary, secondary;
    const char* name;
};

// Persist the index. The original light and dark palettes keep their IDs.
inline constexpr ThemeColors kPalettes[]{
    {0x11263f,0x475f7d,0xf2f7fc,0xfcfdff,0xeef3fa,0x1a558f,0x142b47,0xff4c64,0xff9640,""},
    {0xf4f8ff,0xb8c8df,0x10192b,0x1e2c42,0x2d3c55,0x88c5ff,0xf3f7ff,0xff6584,0xffaf50,""},
    {0x50271e,0x89533b,0xffefd8,0xfffaf0,0xf9e6cc,0xa93c20,0x983018,0xe55b32,0xefab4c,"Horchata"},
    {0xfff6ce,0xc0cce6,0x06163e,0x11285d,0x1d3974,0xffcc64,0xffd174,0xffce55,0xff9135,"Noche Azul"},
    {0x123f35,0x386459,0xe3f5e7,0xf7fff2,0xd9f0df,0x146348,0x115843,0xd34d79,0x42ae74,"Jardín"},
    {0x3d193f,0x764765,0xffefe9,0xfffbef,0xffdfd9,0xa5215c,0xa91451,0xfb165d,0xff9122,"Festival"},
    {0xffffff,0xd1d1d6,0x000000,0x0c0c0e,0x1e1e21,0xdad9fe,0xf9f9ff,0xc3c1ff,0xffffff,"Obsidian"},
};
static_assert(std::size(kPalettes) == MariachiiConfig::kThemes);

inline const char* ThemeName(unsigned id, const InterfaceText& w) {
    return id == 0 ? w.light : id == 1 ? w.dark : kPalettes[id].name;
}

} // namespace mariachii::ui
