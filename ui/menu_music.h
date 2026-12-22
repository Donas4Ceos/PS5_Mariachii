// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <array>
#include <cstdint>

namespace mariachii::ui {

struct MenuSong {
    const char* title;
    const char* file;
};

inline constexpr std::array kMenuSongs{
    MenuSong{"Window Seat", "window-seat.ogg"},
    MenuSong{"Star Quilt", "star-quilt.ogg"},
    MenuSong{"Rainy Arcade", "rainy-arcade.ogg"},
    MenuSong{"Tiny Tram", "tiny-tram.ogg"},
};

constexpr uint32_t SongIndex(uint32_t index) {
    return index < kMenuSongs.size() ? index : 0;
}

} // namespace mariachii::ui
