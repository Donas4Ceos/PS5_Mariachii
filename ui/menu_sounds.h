// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once
#include <cstdint>
#include <vector>

namespace mariachii::ui {

enum class MenuSound : uint8_t {
    None,
    Move,
    TileLeft,
    TileRight,
    Tab,
    Open,
    Back,
    Confirm,
    Favorite,
    Enable,
    Disable,
    Adjust,
    Notice,
    Startup,
    Count
};

// Interleaved stereo at the menu mixer's native 48 kHz.
std::vector<int16_t> MakeMenuSound(MenuSound cue, float tonic = 440.f);
float NavigationPitch(unsigned song, unsigned step);

} // namespace mariachii::ui
