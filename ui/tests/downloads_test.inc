// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only
void TestDownloads(Surface& surface, ui::UiRenderer& ren) {
    using namespace ui;
    namespace fs = std::filesystem;
    using namespace std::chrono_literals;
    char tmp[] = "/tmp/maria-downloads-XXXXXX";
    Require(::mkdtemp(tmp), "download test directory");
    const fs::path base(tmp), cache = base / "artwork";
    struct Stub : ArtworkTransport {
        std::atomic<int> calls{0};
        bool Fetch(const std::string&, FILE* out, size_t, const std::atomic<bool>& stop, ArtworkMeter*) override {
            std::fputs("partial", out);
            ++calls;
            while (!stop.load()) std::this_thread::sleep_for(1ms);
            return false;
        }
    } art, packs;
    MariachiiConfig cfg;
    cfg.data_root = tmp;
    GameLibrary lib;
    auto& title = lib.Entries().emplace_back();
    title.title = "Coastal Gardens";
    title.id_key = "garden";
    title.ready_to_launch = true;
    ArtworkService worker(cache.string(), &art);
    Menu menu(lib, cfg, "/mnt", &packs);
    menu.LoadImages(ren);
    float now = 1;
    auto press = [&](int k) {
        MenuInput input;
        if (k >= 0) {
            input.pressed = input.held = PadMap::masks[k];
            input.directions = input.pressed & 0xf0u;
        }
        return menu.Step(input, now += .05f);
    };
    auto frame = [&](const std::string& name) {
        menu.Draw(ren, now += .36f);
        if (!surface.output.empty() || name == "downloads_en") surface.Draw(ren, name);
    };
    Require(press(0) == MenuAction::None && !menu.StartLaunch(now) && cfg.NeedsDownloadNotice(),
            "held startup input cannot accept an unseen notice");
    for (unsigned i = 0; i < kInterfaceCount; ++i) {
        Require(i == cfg.interface_language && cfg.NeedsDownloadNotice(), "change language without going online");
        cfg.large_text = i != 0;
        cfg.SetTheme(i == InterfaceIndex("fr") ? 1 : 0);
        menu.UpdateDownloads(ren, worker);
        frame(std::string("downloads_") + kInterfaceLanguages[i].tag);
        const auto& w = Words(i);
        for (auto text : {w.home_gets, w.provider_data, w.image_privacy, w.share_cache, w.privacy,
                          w.clear_details, w.clear_resume})
            Require(ren.HasGlyphs(text) && ren.MeasureText(text, 16) < 1022, "complete disclosure text");
        Require(ren.MeasureText(w.clear_art, 16, true) <= 352 && ren.MeasureText(w.clear_details, 16) <= 870,
                "cache action and hint fit");
        press(5);
    }
    Require(art.calls == 0 && packs.calls == 0 && !worker.Busy(), "no worker requests before the first choice");
    press(1);
    Require(cfg.offline && !cfg.downloads_explained && fs::exists(base / "offline.mode"),
            "first-visit offline action pauses requests for every player");
    menu.UpdateDownloads(ren, worker);
    worker.Stop();
    Require(!art.calls && !packs.calls && Players::SetOffline(cfg, false), "offline starts without communication");
    Require(cfg.NeedsDownloadNotice(), "first online visit after offline startup");
    frame("downloads_large");
    Require(press(0) == MenuAction::None && cfg.downloads_explained && cfg.CanDownloadArt() && cfg.Save(),
            "continue keeps automatic downloads");
    MariachiiConfig reread;
    reread.data_root = tmp;
    Require(Players::Open(reread) && !reread.NeedsDownloadNotice(), "preference survives restart");
    cfg.download_events = false;
    menu.UpdateDownloads(ren, worker);
    for (unsigned n = 0; !art.calls && n < 2000; ++n) std::this_thread::sleep_for(1ms);
    Require(art.calls == 1 && worker.Busy() && !packs.calls, "automatic artwork starts using stored preferences");

    // Clearing has its own confirmation and only touches managed files.
    for (int key : {9, 13, 13, 13, 0, 12, 0}) press(key);
    Require(menu.Current() == Page::ClearArtwork && press(0) == MenuAction::None, "a repeated confirm cannot clear");
    frame("cache_confirm");
    press(1);
    Require(menu.Current() == Page::Display && worker.Busy(), "back cancels without touching ongoing downloads");
    frame("cache_setting");
    const char* generated[]{"applications.idx", "catalog.idx", "catalog.idx.part",
                            "app-0123456789abcdef-logo.png", "0123456789abcdef-fanart.jpg",
                            "app-1123456789abcdef-logo.part",
                            "option-r2_019aed21-1111-2222-3333-abcdef123456.jpeg.png"};
    const char* other[]{"logo.png", "applications.idx.backup", "app-0123456789abcde-logo.png",
                        "option-unknown.jpg.png", "custom.txt"};
    for (auto file : generated) std::ofstream(cache / file) << "old data";
    for (auto file : other) std::ofstream(cache / file) << "kept";
    fs::create_directories(cache / "custom");
    std::ofstream(cache / "custom/catalog.idx") << "keep";
    fs::create_directories(base / "save");
    std::ofstream(base / "save/catalog.idx") << "save";
    press(0);
    Require(press(3) == MenuAction::ClearArtwork, "confirm removal using a distinct button");
    menu.BeginArtworkClear(worker);
    Require(!worker.Busy() && menu.Busy(), "worker joined before removal");
    MenuAction result = MenuAction::None;
    for (unsigned n = 0; n < 2000 && result == MenuAction::None; ++n) {
        menu.UpdateDownloads(ren, worker);
        result = press(-1);
        std::this_thread::sleep_for(1ms);
    }
    Require(result == MenuAction::ArtCleared && !menu.Busy(), "clear worker completed");
    for (auto file : generated) Require(!fs::exists(cache / file), file);
    for (auto file : other) Require(fs::exists(cache / file), file);
    Require(fs::exists(cache / "custom/catalog.idx") && fs::exists(base / "save/catalog.idx") &&
            fs::exists(base / "config.ini") && !fs::exists(cache / "catalog.zip.part"), "unrelated data preserved");
    menu.Reload();
    menu.UpdateDownloads(ren, worker);
    Require(!worker.Busy() && cfg.download_artwork && art.calls == 1, "clear never immediately refills");
    menu.ReleaseImages(ren);
    fs::create_symlink(base / "save/catalog.idx", cache / "catalog.idx");
    fs::create_directory_symlink(base / "save", base / "linked");
    Require(!ArtworkService::ClearCache(cache.string()) && !ArtworkService::ClearCache((base / "linked").string()) &&
            fs::is_symlink(cache / "catalog.idx") && fs::exists(base / "save/catalog.idx"), "refuse linked caches");
    Require(ArtworkService::ClearCache((base / "absent").string()), "empty installation has nothing to erase");
    fs::remove_all(base);
}
