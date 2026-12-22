// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "ui/library.h"
#include "ui/play_diary.h"
#include "ui/save_store.h"

namespace mariachii::ui {

std::string Duration(uint64_t seconds, const InterfaceText& w);
std::string MonthName(int month, const InterfaceText& w);
std::vector<std::string> Genres(const std::string& list);

struct Memories {
    static constexpr std::array<uint64_t, 6> kGoals{900, 3600, 10800, 36000, 90000, 216000};
    static unsigned Earned(uint64_t seconds);
    struct Game { std::string title; uint64_t seconds; };
    DiaryDate date{};
    bool annual = false;
    PlayDiary::Summary data;
    std::vector<Game> top;
    std::string genre, period;
    void Build(const PlayDiary& diary, const GameLibrary& games, const InterfaceText& w);
    std::string Card(const MariachiiConfig& cfg) const;
    static SaveStore::Result Export(const std::string& svg, const std::string& mounts);
};

} // namespace mariachii::ui
