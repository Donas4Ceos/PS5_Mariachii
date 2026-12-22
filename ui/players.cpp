// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "ui/players.h"
#include "platform/file_status.h"

#include <cerrno>
#include <cstdio>
#include <sys/stat.h>
#include <unistd.h>

namespace mariachii::ui {
namespace {
bool Directory(const std::string& path) {
    struct stat st{};
    return platform::StatNoFollow(path.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

bool Marker(const std::string& path, unsigned value) {
    const std::string tmp = path + ".tmp";
    auto* f = std::fopen(tmp.c_str(), "wb");
    if (!f) return false;
    const bool ok = std::fprintf(f, "%u\n", value) > 0 && std::fflush(f) == 0 && ::fsync(::fileno(f)) == 0;
    if (std::fclose(f) || !ok || ::rename(tmp.c_str(), path.c_str())) {
        ::unlink(tmp.c_str());
        return false;
    }
    return true;
}

bool Fetch(const MariachiiConfig& current, unsigned slot, MariachiiConfig& next) {
    if (slot >= MariachiiConfig::kPlayers) return false;
    next.data_root = current.data_root;
    next.profile = slot;
    next.offline = current.offline;
    if (slot && (!Directory(next.data_root + "/profiles") || !Directory(next.ProfileRoot()))) return false;
    struct stat s{};
    if (platform::StatNoFollow((next.ProfileRoot() + "/config.ini").c_str(), &s)) return !slot && errno == ENOENT;
    return S_ISREG(s.st_mode) && next.Load();
}
} // namespace

bool Players::Open(MariachiiConfig& cfg) {
    cfg.profile_ready = false;
    struct stat s{};
    cfg.offline = platform::StatNoFollow((cfg.data_root + "/offline.mode").c_str(), &s) == 0 || errno != ENOENT;
    const auto path = cfg.data_root + "/active-player";
    unsigned slot = 0;
    // A missing marker is the original player. Other errors must not silently
    // select that player's saves.
    if (platform::StatNoFollow(path.c_str(), &s) == 0) {
        if (!S_ISREG(s.st_mode)) return false;
        auto* fp = std::fopen(path.c_str(), "rb");
        if (!fp) return false;
        char extra;
        const bool ok = std::fscanf(fp, "%1u %c", &slot, &extra) == 1 && !std::ferror(fp);
        std::fclose(fp);
        if (!ok) return false;
    } else if (errno != ENOENT) return false;
    MariachiiConfig next;
    if (!Fetch(cfg, slot, next)) return false;
    cfg = std::move(next);
    return true;
}

std::vector<PlayerCard> Players::List(const MariachiiConfig& cfg) {
    std::vector<PlayerCard> cards;
    for (unsigned i = 0; i < MariachiiConfig::kPlayers; ++i) {
        MariachiiConfig item;
        if (cfg.profile_ready && i == cfg.profile) item = cfg;
        else if (!Fetch(cfg, i, item)) continue;
        cards.push_back({i, item.player, item.avatar, item.collectible});
    }
    return cards;
}

unsigned Players::FreeSlot(const MariachiiConfig& cfg) {
    // An unreadable or interrupted profile can still own a player's saves.
    // Do not reuse its slot just because it is missing from the picker.
    const auto root = cfg.data_root + "/profiles";
    struct stat st{};
    if (platform::StatNoFollow(root.c_str(), &st)) return errno == ENOENT ? 1u : 0u;
    if (!S_ISDIR(st.st_mode)) return 0;
    for (unsigned i = 1; i < MariachiiConfig::kPlayers; ++i) {
        if (i == cfg.profile && cfg.profile_ready) continue;
        if (platform::StatNoFollow((root + "/" + std::to_string(i)).c_str(), &st) && errno == ENOENT) return i;
    }
    return 0;
}

bool Players::Switch(MariachiiConfig& cfg, unsigned slot, const std::string& name) {
    if (slot >= MariachiiConfig::kPlayers || (cfg.profile_ready && (slot == cfg.profile || !cfg.Save()))) return false;
    MariachiiConfig next;
    if (name.empty()) {
        if (!Fetch(cfg, slot, next)) return false;
    } else {
        if (!slot || name.size() > 18 || name.find_first_not_of(' ') == std::string::npos ||
            name.find_first_of("\r\n") != std::string::npos) return false;
        next.data_root = cfg.data_root;
        next.offline = cfg.offline;
        next.interface_language = cfg.interface_language;
        next.game_language = cfg.game_language;
        next.profile = slot;
        next.player = name;
        next.avatar = slot;
        const auto dir = next.data_root + "/profiles";
        if ((::mkdir(dir.c_str(), 0755) && errno != EEXIST) || !Directory(dir) ||
            ::mkdir(next.ProfileRoot().c_str(), 0755)) return false;
        if (!next.Save()) {
            ::rmdir(next.ProfileRoot().c_str());
            return false;
        }
    }
    if (!Marker(cfg.data_root + "/active-player", slot)) return false;
    cfg = std::move(next);
    return true;
}

bool Players::SetOffline(MariachiiConfig& cfg, bool value) {
    const auto marker = cfg.data_root + "/offline.mode";
    if (value) {
        if (!Marker(marker, 1)) return false;
    } else if (::unlink(marker.c_str()) && errno != ENOENT) return false;
    cfg.offline = value;
    return true;
}

} // namespace mariachii::ui
