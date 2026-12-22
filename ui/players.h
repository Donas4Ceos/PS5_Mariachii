// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "ui/config.h"

namespace mariachii::ui {

struct PlayerCard {
    unsigned slot = 0;
    std::string name;
    uint32_t avatar = 0;
    unsigned collectible = 0;
};

class Players {
public:
    static bool Open(MariachiiConfig& cfg);
    static std::vector<PlayerCard> List(const MariachiiConfig& cfg);
    static unsigned FreeSlot(const MariachiiConfig& cfg);
    static bool Switch(MariachiiConfig& cfg, unsigned slot, const std::string& new_name = {});
    static bool SetOffline(MariachiiConfig& cfg, bool value);
};

} // namespace mariachii::ui
