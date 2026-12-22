// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "loader/title_language.h"
#include "ui/application_titles.h"

#include <span>

namespace mariachii::ui {

// A library entry keeps only its own records. The filename never enters
// this object. Changing language leaves the catalog key and save ID intact.
struct GameNames {
    std::string original, listed;
    loader::LocalizedTitles embedded, offline, supplemental;

    const std::string* Translation(unsigned lang) const;
    std::string CatalogName() const;
    std::string Display(unsigned language) const;
};

class GameDB {
public:
    bool LoadSeed();
    bool ParseSeed(std::span<const uint8_t> bytes);
    void ReadLocal(const std::string& dir);
    void Resolve(uint64_t id, GameNames& names) const;
    void MatchLabels(GameNames& names) const;
    size_t Size() const { return records_.size(); }

private:
    std::unordered_map<uint64_t, loader::LocalizedTitles> records_;
    std::unordered_map<uint64_t, loader::LocalizedTitles> works_;
    std::unordered_map<std::string, uint64_t> by_name_;
    ApplicationTitles applications_;
};

} // namespace mariachii::ui
