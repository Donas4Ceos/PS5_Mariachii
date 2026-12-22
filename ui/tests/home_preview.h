// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "loader/nup_archive.h"
#include "platform/file_status.h"
#include "platform/ps5/log.h"
#include "ui/menu.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <dirent.h>
#include <sys/stat.h>
#include <unistd.h>

namespace mariachii::ui::test {

// Only clean directories created by this preview. A pre-existing name always
// fails the test. Never follow a link into another player's data.
class PreviewFolder {
public:
    bool Create(const std::string& parent) {
        if (parent.empty() || !path.empty()) return false;
        const auto name = parent + "/.mariachii-preview";
        if (::mkdir(name.c_str(), 0700) != 0) return false;
        path = name;
        return true;
    }
    ~PreviewFolder() { Close(); }
    bool Close() {
        if (path.empty()) return true;
        bool done = Remove(path);
        path.clear();
        return done;
    }
    std::string path;

private:
    static bool Remove(const std::string& node) {
        struct stat st{};
        if (platform::StatNoFollow(node.c_str(), &st)) return false;
        if (S_ISREG(st.st_mode)) return ::unlink(node.c_str()) == 0;
        if (!S_ISDIR(st.st_mode)) return false;
        DIR* d = ::opendir(node.c_str());
        if (!d) return false;
        std::vector<std::string> children;
        while (auto* entry = ::readdir(d)) {
            const std::string name(entry->d_name);
            if (name != "." && name != "..") children.push_back(node + "/" + name);
        }
        bool ok = ::closedir(d) == 0;
        for (const auto& child : children) ok &= Remove(child);
        return ok && ::rmdir(node.c_str()) == 0;
    }
};

inline bool ExportedCard(const std::string& drive) {
    const auto dir = drive + "/mariachii/memories";
    auto* d = ::opendir(dir.c_str());
    if (!d) return false;
    bool valid = false;
    while (auto* e = ::readdir(d)) {
        if (!std::string_view(e->d_name).ends_with(".svg")) continue;
        if (FILE* f = std::fopen((dir + "/" + e->d_name).c_str(), "rb")) {
            char buf[4];
            valid = std::fread(buf, 1, 4, f) == 4 && std::memcmp(buf, "<svg", 4) == 0;
            std::fclose(f);
        }
    }
    ::closedir(d);
    return valid;
}

// Same menu, job queue, save store and controller events on Linux and PS5.
// Real game packages and artwork can be read. Player state and media writes
// stay confined to fresh folders, even on a console with personal saves.
template<class Present, class Automatic>
bool CheckPages(GameLibrary& lib, UiRenderer& renderer, const PreviewFolder& player,
                const PreviewFolder& removable, Present present, Automatic automatic) {
    using Result = SaveStore::Result;
    using Kind = SaveStore::Kind;
    const auto drive = removable.path + "/usb0";
    if (::mkdir(drive.c_str(), 0700)) return false;

    MariachiiConfig cfg;
    cfg.data_root = player.path;
    PlayDiary diary;
    if (!Players::Open(cfg) || cfg.profile || cfg.offline || !diary.Load(cfg.DiaryPath().c_str())) {
        platform::Log("ui_check: FAIL first run");
        return false;
    }
    cfg.player = "Sol";
    if (!cfg.Save() || !Players::Open(cfg) || cfg.player != "Sol") {
        platform::Log("ui_check: FAIL settings round trip");
        return false;
    }
    auto& games = lib.Entries();
    const auto found = std::find_if(games.begin(), games.end(), [](const auto& g) {
        return g.ready_to_launch && g.program_id;
    });
    if (found == games.end()) return false;
    const std::string key = found->Identity();
    const auto diary_key = PlayDiary::Key(found->program_id, found->id_key);
    auto program = found->save_program ? found->save_program : found->program_id;
    if (found->format_tag == "NUP") {
        loader::NupArchive archive;
        if (!archive.Open(found->exefs_dir.c_str())) return false;
        program = archive.Selected().program_id;
    }
    if (!program) return false;
    cfg.Remember(key);
    lib.ApplySort(cfg);
    SaveStore store(player.path, program, removable.path);
    if (::mkdir((player.path + "/save").c_str(), 0700) || ::mkdir(store.LivePath().c_str(), 0700)) return false;
    const auto slot = store.LivePath() + "/slot";
    auto put = [&](int value) {
        FILE* f = std::fopen(slot.c_str(), "wb");
        if (!f) return false;
        const bool ok = std::fputc(value, f) == value;
        return !std::fclose(f) && ok;
    };
    auto read = [&] {
        FILE* f = std::fopen(slot.c_str(), "rb");
        if (!f) return -1;
        const int value = std::fgetc(f);
        std::fclose(f);
        return value;
    };
    SaveStore::Timeline history;
    const bool saved = put(1) && automatic(cfg, program);
    const auto inspected = store.Inspect(history);
    if (!saved || inspected != Result::Ok || history.copies.size() != 1 ||
        history.copies.front().kind != Kind::Automatic) {
        platform::Log("ui_check: automatic save failed written=%u inspection=%d copies=%zu",
                      unsigned(saved), int(inspected), history.copies.size());
        return false;
    }
    cfg.downloads_explained = true; // Isolated preview profile with no network workers.
    Menu menu(lib, cfg, removable.path);
    menu.LoadImages(renderer);
    std::tm t{};
    t.tm_year = 126;
    t.tm_mon = 9;
    t.tm_mday = 20;
    t.tm_hour = 18;
    t.tm_isdst = -1;
    const auto clock = std::mktime(&t);
    menu.SetClock(clock);
    for (int i = 0; i < 10; ++i) menu.Diary().Session(diary_key, clock - i * 86400, 7 * 3600);
    bool ok = true;
    float now = 0.f;
    auto verify = [&](bool check, const char* label) {
        if (ok && !check) {
            platform::Log("ui_check: FAIL %s page=%d", label, int(menu.Current()));
            ok = false;
        }
    };
    auto frame = [&](int button, const char* name = nullptr, float dt = .05f) {
        if (!ok) return;
        MenuInput input;
        if (button >= 0) {
            input.held = input.pressed = PadMap::masks[button];
            input.directions = input.held & 0xf0u;
        }
        now += dt;
        const auto action = menu.Step(input, now);
        if (action == MenuAction::PlayerChanged) {
            menu.ReleaseImages(renderer);
            lib.ApplySort(cfg);
            menu.ResetProfile();
            menu.LoadImages(renderer);
        } else verify(action == MenuAction::None, "unintended action");
        if (!ok) return;
        menu.Draw(renderer, now);
        verify(present(name), "present");
    };
    auto idle = [&] {
        for (int i = 0; ok && menu.Busy() && i < 1800; ++i) {
            frame(-1, nullptr, .016f);
            if (menu.Busy()) ::usleep(1000);
        }
        verify(!menu.Busy(), "job timeout");
    };
    auto press = [&](std::initializer_list<int> keys) {
        for (int key : keys) {
            frame(key);
            idle();
        }
    };
    auto shot = [&](Page page, const char* name) {
        if (!ok) return;
        verify(menu.Current() == page, name);
        auto loading = [&] { return page == Page::Browse ? menu.PreparingArtwork() : menu.LoadingArtwork(); };
        for (int i = 0; ok && loading() && i < 600; ++i) {
            frame(-1, nullptr, .016f);
            ::usleep(1000);
        }
        verify(!loading(), "artwork timeout");
        frame(-1, nullptr, .5f);
        frame(-1, name, .45f);
        if (ok) platform::Log("ui_check: captured %s", name);
    };

    verify(menu.Selected() && menu.Selected()->Identity() == key, "selected game");
    constexpr const char* themes[]{"light", "dark", "horchata", "noche", "jardin", "festival", "obsidian"};
    for (unsigned i = 0; i < std::size(themes); ++i) {
        verify(cfg.Theme() == i, "theme order");
        shot(Page::Browse, themes[i]);
        press({9, 15, 1});
    }
    press({9, 0, 15, 15});
    shot(Page::Themes, "themes");
    press({1, 1});
    verify(cfg.Theme() == 0, "cancel theme");
    press({9, 0, 15, 15, 0, 1, 2, 3});
    shot(Page::Options, "details");
    verify(cfg.IsFavorite(key), "favorite");
    press({13, 0, 0, 0, 15, 0, 5});
    verify(store.Inspect(history) == Result::Ok && history.copies.size() == 2 &&
           history.copies[0].label == "AB" && put(2), "manual copy");
    press({13, 13, 13});
    shot(Page::Saves, "timeline");
    press({0});
    shot(Page::Decision, "restore");
    press({0});
    verify(menu.Current() == Page::Saves && read() == 2, "default cancel");
    press({0, 15, 0});
    verify(read() == 1 && store.Inspect(history) == Result::Ok &&
           !history.copies.empty() && history.copies.front().kind == Kind::Previous, "restore with safety copy");
    press({13, 13, 0, 15, 0});
    verify(read() == -1, "recycle");
    press({13, 13, 13});
    shot(Page::Saves, "bin");
    press({0, 15, 0});
    verify(read() == 1, "recover deleted save");

    press({13, 0});
    verify(store.Inspect(history) == Result::Ok && put(3), "change live after export");
    const auto portable = std::find_if(history.copies.begin(), history.copies.end(),
                                       [](const auto& s) { return s.usb == 0; });
    verify(portable != history.copies.end(), "portable copy");
    for (int i = 0; ok && i < 2 + int(portable - history.copies.begin()); ++i) press({13});
    shot(Page::Saves, "portable");
    press({0, 15, 0});
    verify(read() == 1, "import");
    if (ok) platform::Log("ui_check: automatic, named, cancel, restore, undo copy, bin, export and import passed");

    press({1, 13, 0, 0, 0, 5});
    verify(cfg.collections.size() == 1 && cfg.collections[0].Contains(key), "add to shelf");
    shot(Page::Shelves, "shelf");
    press({2, 15, 0, 5, 3});
    verify(menu.VisibleCount() == 1 && menu.Selected() && menu.Selected()->Identity() == key, "custom shelf");
    press({10, 4});
    shot(Page::Shelves, "smart");
    press({13, 13, 0});
    verify(menu.VisibleCount() == 1, "most played");
    press({1, 1, 2, 13, 13, 13, 0});
    shot(Page::Artwork, "artwork");
    press({12, 0, 1});
    verify(cfg.artwork.empty(), "automatic artwork");
    press({7, 2});
    shot(Page::Memories, "month");
    press({2});
    verify(ExportedCard(drive), "export postcard");
    press({0});
    shot(Page::Memories, "year");
    press({3, 15, 15, 15, 15, 15, 15, 0, 13, 15, 15, 15, 13, 15});
    verify(cfg.collectible == 6 && cfg.frame == 3 && cfg.hat == 1, "rewards");
    shot(Page::Rewards, "rewards");
    press({1, 1, 1});
    shot(Page::Browse, "personal");
    press({9, 13, 13, 13, 13, 0, 12});
    const auto preset = cfg.Preset();
    press({15});
    verify(preset != cfg.Preset() && cfg.Preset() < 4, "preset");
    shot(Page::Controls, "preset");
    press({13, 0, 14});
    shot(Page::Studio, "aurora");
    press({14});
    shot(Page::Studio, "oro");
    press({5, 14});
    shot(Page::Studio, "joy");
    press({5, 14, 14});
    shot(Page::Studio, "pro");
    verify(cfg.finishes[0] == 6 && cfg.finishes[1] == 7 && cfg.finishes[2] == 6, "finishes");
    press({5, 1, 1, 12, 0, 12, 12, 0});
    verify(cfg.offline, "offline enabled");
    shot(Page::Display, "offline");
    press({1, 1, 9, 12, 12, 12, 0, 0, 13, 0, 13, 0});
    verify(cfg.large_text && cfg.high_contrast && cfg.clear_hints, "accessibility");
    shot(Page::Access, "access");
    press({1, 1});
    shot(Page::Browse, "contrast");

    press({9, 12, 12, 0, 13, 0, 15, 0, 5});
    verify(cfg.profile == 1 && cfg.offline && cfg.favorites.empty() && cfg.collections.empty() &&
           !menu.Diary().Playtime() && ::access(SaveStore(cfg.ProfileRoot(), program).LivePath().c_str(), F_OK),
           "independent player");
    press({9, 12, 12, 0});
    shot(Page::Players, "players");
    press({12, 0});
    verify(cfg.profile == 0 && cfg.player == "Sol" && cfg.offline && cfg.Theme() == 2 &&
           cfg.collectible == 6 && cfg.finishes[0] == 6 && cfg.collections.size() == 1 &&
           cfg.IsFavorite(key) && menu.Diary().Playtime() == 70 * 3600 && read() == 1, "switch back");
    MariachiiConfig again;
    again.data_root = player.path;
    verify(Players::Open(again) && !again.profile && again.player == "Sol" &&
           again.offline && again.collections.size() == 1 && again.IsFavorite(key), "restart");
    if (ok) menu.MarkMissing();
    shot(Page::Options, "diagnostics");
    renderer.WaitIdle();
    menu.ReleaseImages(renderer);
    return ok;
}

template<class Present, class Automatic>
bool CheckHome(GameLibrary& lib, UiRenderer& renderer, const std::string& parent,
               const std::string& media, Present present, Automatic automatic) {
    PreviewFolder player, removable;
    if (!player.Create(parent)) return false;
    const bool external = !media.empty() && removable.Create(media);
    if (!external && !removable.Create(player.path)) return false;
    platform::Log("ui_check: private storage ready external=%u", unsigned(external));
    const bool ok = CheckPages(lib, renderer, player, removable, present, automatic);
    const bool media_clean = removable.Close();
    const bool clean = player.Close() && media_clean;
    platform::Log("ui_check: cleaned=%u", unsigned(clean));
    return ok && clean;
}

} // namespace mariachii::ui::test
