// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

void TestEventRules() {
    using namespace ui;
    static_assert(kArkSama == 120 && kPermanentGroups == 6 && kChristmasFirst == 144);
    constexpr auto guppy = std::find_if(kFriendsList.begin(), kFriendsList.end(), [](const auto& portrait) {
        return std::string_view(portrait.name) == "Guppy";
    });
    static_assert(guppy != kFriendsList.end() && guppy->pet_label == &InterfaceText::mihawks_cat);
    static_assert(!kFriendsList.front().pet_label);
    Require(std::string_view(Words(0).*guppy->pet_label) == "Mihawk’s cat", "Guppy's profile dedication");
    static_assert(SafeAvatar(119) == 119 && SafeAvatar(120) == 120 && SafeAvatar(121) == 121);
    constexpr auto last_friend = kFriendsFirst + kFriendsList.size() - 1;
    static_assert(SafeAvatar(last_friend) == last_friend && !SafeAvatar(last_friend + 1));
    static_assert(SafeAvatar(144) == 144 && SafeAvatar(167) == 167 && !SafeAvatar(168));
    const std::string prefix(EventService::kBase);
    const auto check = [&](const char* leaf) {
        Require(EventService::AllowedHost(prefix + leaf) && !ArtworkTransport::AllowedHost(prefix + leaf),
                "event URLs are isolated from game artwork");
    };
    check("manifest.txt");
    check("christmas.png");
    for (const auto& item : kFriendsList) check(item.file);
    for (const char* leaf : {"", "../arksama.png", "christmas.png?rev=2", "manifest.txt#other",
                             "arksama.png/extra", "bushigan.png?other", "%2fmanifest.txt", "setup.js"})
        Require(!EventService::AllowedHost(prefix + leaf), "fixed event paths only");
    Require(!EventService::AllowedHost("https://mihawk-99.github.io.evil.example/Mariachii-Events/v1/manifest.txt") &&
            !EventService::AllowedHost("http://mihawk-99.github.io/Mariachii-Events/v1/manifest.txt"),
            "no alternate domains or plaintext");
    const EventCalendar winter{1201, 105}, spring{401, 430};
    Require(!winter.Christmas({2026, 11, 30}) && winter.Christmas({2026, 12, 1}) &&
            winter.Christmas({2026, 12, 31}) && winter.Christmas({2027, 1, 1}) && winter.Christmas({2027, 1, 5}) &&
            !winter.Christmas({2027, 1, 6}) && !winter.Christmas({2027, 12, 32}) &&
            spring.Christmas({2026, 4, 30}) && !spring.Christmas({2026, 5, 1}) &&
            !EventCalendar{}.Christmas({2026, 12, 20}), "local calendar across the year boundary");
}

struct EventFiles final : ui::ArtworkTransport {
    std::string root, corrupt;
    std::vector<std::string> files;
    std::atomic<bool> hold{false}, entered{false};
    explicit EventFiles(std::string dir) : root(std::move(dir)) {}

    bool Fetch(const std::string& url, FILE* out, size_t limit, const std::atomic<bool>& stop,
               ui::ArtworkMeter*) override {
        Require(ui::EventService::AllowedHost(url), "worker used approved event URL");
        entered = true;
        while (hold && !stop) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        if (stop) return false;
        const std::string file = url.substr(ui::EventService::kBase.size());
        files.push_back(file);
        std::vector<uint8_t> bytes;
        Require(ui::ReadBytes((root + "/" + file).c_str(), bytes, limit), "read local feed");
        if (file == corrupt) bytes[bytes.size() - 2] ^= 1;
        return std::fwrite(bytes.data(), 1, bytes.size(), out) == bytes.size();
    }
};

void TestEventPack(Surface& surface, ui::UiRenderer& renderer, const char* feed) {
    using namespace ui;
    namespace fs = std::filesystem;
    char path[] = "/tmp/mariachii-events-test-XXXXXX";
    Require(::mkdtemp(path), "event scratch");
    MariachiiConfig cfg;
    cfg.data_root = path;
    cfg.download_artwork = false;
    EventFiles source(feed);
    const auto dir = fs::path(path) / "events";
    const auto index = dir / "manifest.txt";
    EventService service(&source);
    Require(!service.Load(path), "empty cache");
    const auto poll = [&](float time) {
        std::optional<EventPack> pack;
        for (int i = 0; i < 5000; ++i) {
            pack = service.Update(cfg, time);
            if (!service.Running()) return pack;
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        Require(false, "event refresh completed");
        return pack;
    };
    cfg.offline = true;
    Require(!poll(0) && !fs::exists(dir), "offline makes no requests or cache writes");
    cfg.offline = false;
    cfg.download_events = false;
    Require(!poll(0) && !fs::exists(dir), "event downloads may be disabled separately");
    cfg.download_events = true;
    source.hold = true;
    service.Update(cfg, 0);
    for (int i = 0; i < 2000 && !source.entered; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    Require(source.entered && service.Running(), "refresh runs off the menu thread");
    cfg.offline = true;
    service.Update(cfg, .1f);
    Require(!service.Running() && fs::is_empty(dir), "offline cancels a running transfer and removes staging");
    source.hold = false;
    cfg.offline = false;
    source.corrupt = "manifest.txt";
    Require(!poll(1) && source.files.size() == 1 && fs::is_empty(dir), "reject a modified signature before fetching images");
    Require(!poll(10) && source.files.size() == 1, "back off on a failed feed");
    source.corrupt = "bushigan.png";
    Require(!poll(400) && !fs::exists(index), "a modified tribute cannot install a partial release");
    source.corrupt = "christmas.png";
    Require(!poll(800) && !fs::exists(index), "a modified sheet cannot install a partial release");
    source.corrupt.clear();
    source.files.clear();
    GameLibrary library;
    cfg.downloads_explained = true; // This fixture starts after the Home notice.
    Menu menu(library, cfg, "/mnt", &source);
    menu.SetClock(LocalTime(2026, 11, 30, 23, 59));
    menu.LoadImages(renderer);
    float now = 0;
    auto key = [&](int i) {
        MenuInput in;
        if (i >= 0) {
            in.pressed = in.held = PadMap::masks[i];
            in.directions = in.pressed & 0xf0u;
        }
        menu.Step(in, now += .06f);
    };
    auto shot = [&](const char* label) {
        menu.Draw(renderer, now);
        menu.Draw(renderer, now += .45f);
        surface.Draw(renderer, label);
    };
    auto open = [&]() {
        Require(menu.Current() == Page::Browse, "start from Home");
        for (const int i : {9, 13, 13, 13, 13, 13, 0}) key(i);
        Require(menu.Current() == Page::Profile, "open the profile picker");
    };
    for (int i = 0; i < 5000 && !renderer.Aspect(UiRenderer::kChristmas); ++i) {
        menu.UpdateEvents(renderer);
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    for (int slot = UiRenderer::kFriends; slot < UiRenderer::kChristmas; ++slot)
        Require(renderer.Aspect(slot) == 1, "each friend has a separate square texture");
    Require(renderer.Aspect(UiRenderer::kChristmas) == 1.5f &&
            menu.AvatarTabs() == 6 && !cfg.christmas_gift && !menu.Diary().Playtime(),
            "public feed available without a game, a diary or an account");
    Require(source.files == std::vector<std::string>{"manifest.txt", "christmas.png"},
            "reuse verified portraits when repairing a download");
    open();
    key(14);
    key(4);
    key(12);
    Require(menu.AvatarCandidate() == kArkSama && !cfg.avatar, "clamp at the top of Friends");
    shot("friends");
    constexpr unsigned last_row = (kFriendsList.size() - 1) / kAvatarColumns;
    for (unsigned row = 1; row <= last_row; ++row) {
        key(13);
        Require(menu.AvatarCandidate() == kFriendsFirst + row * kAvatarColumns, "reach each populated Friends row");
    }
    key(13);
    Require(menu.AvatarCandidate() == kFriendsFirst + last_row * kAvatarColumns, "skip empty rows of Friends");
    for (unsigned row = last_row; row > 0; --row) {
        key(12);
        Require(menu.AvatarCandidate() == kFriendsFirst + (row - 1) * kAvatarColumns, "keep the column moving up");
    }
    key(15);
    Require(menu.AvatarCandidate() == kBushigan && !cfg.avatar, "preview Bushigan on the first visit");
    shot("bushigan");
    for (unsigned i = 2; i < kFriendsList.size(); ++i) {
        key(15);
        Require(menu.AvatarCandidate() == kFriendsFirst + i && !cfg.avatar, "browse each tribute without saving");
        shot(kFriendsList[i].name);
    }
    key(15);
    Require(menu.AvatarCandidate() == kArkSama, "wrap after the final friend");
    if constexpr (last_row > 0 && kFriendsList.size() % kAvatarColumns != 0) {
        key(14);
        key(12);
        key(15);
        key(13);
        Require(menu.AvatarCandidate() == kFriendsFirst + kFriendsList.size() - 1, "clamp at the last occupied cell");
        key(15);
    }
    key(15);
    key(4);
    Require(menu.AvatarCandidate() == 119, "preserve grid cell across Friends");
    key(5);
    Require(menu.AvatarCandidate() == kBushigan, "preserve Friends selection across grids");
    key(14);
    key(0);
    Require(cfg.avatar == kArkSama && cfg.Save(), "equip ArkSama on the first visit");
    key(1);
    menu.SetClock(LocalTime(2026, 12, 1, 0, 0));
    Require(menu.AvatarTabs() == 7 && cfg.christmas_gift && menu.Changed(), "midnight grants the Christmas sheet");
    shot("christmas-gift");
    now += 3;
    shot("christmas-home");
    open();
    shot("friends-equipped");
    key(15);
    key(0);
    Require(cfg.avatar == kBushigan && cfg.Save(), "equip Bushigan without playtime");
    key(1);
    now += 3;
    shot("bushigan-home");
    menu.ReleaseImages(renderer);
    cfg.avatar = 0;
    Require(cfg.Load() && cfg.avatar == kBushigan, "restore Bushigan from the profile");
    menu.LoadImages(renderer);
    open();
    Require(menu.AvatarCandidate() == cfg.avatar, "open Friends on the saved tribute");
    shot("bushigan-equipped");
    cfg.SetTheme(1);
    shot("bushigan-dark");
    cfg.SetTheme(0);
    key(13);
    Require(menu.AvatarCandidate() == kBushigan + kAvatarColumns && cfg.avatar == kBushigan,
            "move down to the same column without changing the equipped portrait");
    key(1);
    key(1);
    open();
    Require(menu.AvatarCandidate() == kBushigan, "cancel restores the saved friend");
    key(5);
    Require(menu.AvatarCandidate() == kChristmasFirst, "a tribute never shifts the grid position");
    shot("christmas");
    key(14);
    key(0);
    Require(cfg.avatar == 167 && cfg.Save(), "equip the last Christmas portrait");
    key(1);
    menu.SetClock(LocalTime(2027, 1, 6, 0, 0));
    Require(menu.AvatarTabs() == 7, "earned rewards survive the event");
    menu.ReleaseImages(renderer);
    for (int slot = UiRenderer::kFriends; slot <= UiRenderer::kChristmas; ++slot)
        Require(!renderer.Aspect(slot), "release all event textures before gameplay");

    cfg.offline = true;
    Require(cfg.Load() && cfg.christmas_gift && cfg.avatar == 167 && cfg.offline, "offline reward persistence");
    source.files.clear();
    menu.LoadImages(renderer);
    menu.UpdateEvents(renderer);
    open();
    Require(menu.AvatarCandidate() == 167 && menu.AvatarTabs() == 7, "restore after restart outside the season");
    shot("christmas-retained");
    key(4);
    cfg.SetTheme(1);
    shot("friends-dark");
    key(1);
    key(1);
    menu.ReleaseImages(renderer);
    Require(Players::Switch(cfg, 1, "Sol") && !cfg.christmas_gift && cfg.offline, "new profile gets no past gift");
    menu.ResetProfile();
    menu.LoadImages(renderer);
    Require(menu.AvatarTabs() == 6, "a cached atlas alone does not grant a seasonal reward");
    open();
    key(4);
    Require(menu.AvatarCandidate() == kArkSama, "Friends is always the sixth category, including offline");
    key(14);
    key(0);
    Require(cfg.avatar == kFriendsFirst + kFriendsList.size() - 1 && cfg.Save(), "equip last friend while offline");
    cfg.avatar = 0;
    Require(cfg.Load() && cfg.avatar == kFriendsFirst + kFriendsList.size() - 1, "persist last friend offline");
    key(1);
    menu.SetClock(LocalTime(2027, 12, 24, 17, 30));
    menu.UpdateEvents(renderer);
    Require(cfg.christmas_gift && menu.AvatarTabs() == 7 && source.files.empty(), "annual offline event");
    now += 3;
    shot("christmas-offline");
    menu.ReleaseImages(renderer);

    {
        const auto cached = service.Load(path);
        Require(cached && cached->christmas.w == 1536 && cached->christmas.h == 1024, "full Christmas sheet");
        for (const auto& image : cached->portraits)
            Require(image.w >= 128 && image.w <= 320 && image.w == image.h &&
                    image.rgba.size() == size_t(image.w) * image.h * 4, "bounded, square friend textures");
    }
    cfg.offline = false;
    Require(!poll(0) && source.files.empty(), "fresh manifest does not refetch");
    Require(!poll(90000) && source.files == std::vector<std::string>{"manifest.txt"},
            "unchanged catalog skips all images");
    source.corrupt = "manifest.txt";
    Require(!poll(180000) && service.Load(path).has_value(), "failed refresh preserves the previous release");
    for (const auto& entry : fs::directory_iterator(dir)) {
        Require(entry.path().extension() != ".part", "no stale download staging");
        if (entry.path().extension() == ".png") {
            std::ofstream file(entry.path(), std::ios::trunc);
            file << "damaged";
        }
    }
    source.corrupt.clear();
    Require(!service.Load(path), "tampered cached images are never loaded");
    Require(poll(0).has_value(), "repair damaged files even within the refresh period");
    fs::remove_all(path);
}
