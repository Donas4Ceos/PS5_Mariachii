// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "ui/artwork_progress.h"
#include <atomic>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace mariachii::ui {

struct GameDetails {
    std::string studio, year, genre;
    std::string release{}, players{}, overview{};
    bool Empty() const {
        return studio.empty() && year.empty() && genre.empty() && release.empty() && players.empty() && overview.empty();
    }
    bool operator==(const GameDetails&) const = default;
};

struct ArtworkFiles {
    std::string logo, fanart;
    GameDetails details;
    std::vector<std::string> logos{}, backgrounds{};
};

// Only metadata and provider filenames are indexed. Images stay in the local cache.
class ArtworkCatalog {
public:
    bool Import(const std::string& zip, const std::atomic<bool>& cancel, ArtworkMeter* meter = nullptr);
    bool Save(const std::string& path) const;
    bool Load(const std::string& path);
    bool NeedsUpgrade() const { return needs_upgrade_; }
    const ArtworkFiles* Find(std::string_view title) const;
    size_t Size() const { return records_.size(); }

    static std::string Normalize(std::string_view title);
    static bool ValidFile(std::string_view name);

private:
    std::unordered_map<std::string, ArtworkFiles> records_;
    bool needs_upgrade_ = false;
};

} // namespace mariachii::ui
