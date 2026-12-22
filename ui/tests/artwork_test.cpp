// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "ui/artwork.h"
#include "ui/application_titles.h"
#include "ui/artwork_catalog.h"
#include "ui/assets.h"

#include <minizip/zip.h>
#include <png.h>
#include <zlib.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <thread>

namespace {
using namespace mariachii::ui;
using namespace std::chrono_literals;
namespace fs = std::filesystem;

static_assert(ValidImageDimensions(5120, 2880) && ValidImageDimensions(4096, 4096));
static_assert(!ValidImageDimensions(8192, 2049) && !ValidImageDimensions(1, 8193));
static_assert(!ValidImageDimensions(0, 512) && !ValidImageDimensions(512, -1));

void Check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "artwork test failed: %s\n", what);
        std::exit(1);
    }
}
const std::string logo = "r2_22222222-2222-2222-2222-222222222222.png";
const std::string hero = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee.jpg";
const std::string other = "bbbbbbbb-bbbb-cccc-dddd-eeeeeeeeeeee.png";

void Zip(const std::string& path, const std::string& xml) {
    auto file = zipOpen(path.c_str(), APPEND_STATUS_CREATE);
    Check(file && zipOpenNewFileInZip(file, "Metadata.xml", nullptr, nullptr, 0, nullptr, 0, nullptr,
                                      Z_DEFLATED, 6) == ZIP_OK,
          "open archive");
    Check(zipWriteInFileInZip(file, xml.data(), static_cast<unsigned>(xml.size())) == ZIP_OK &&
              zipCloseFileInZip(file) == ZIP_OK && zipClose(file, nullptr) == ZIP_OK,
          "write archive");
}

std::string CatalogXml() {
    auto game = [](int id, const char* title, bool current = true) {
        return "<Game><Name>" + std::string(title) + "</Name><DatabaseID>" + std::to_string(id) +
               "</DatabaseID><Platform>Nintendo Switch" + (current ? " 2" : "") + "</Platform>" +
               (id == 1 || id == 7 ? "<Developer>Studio &amp; Co</Developer><ReleaseDate>2025-11-17</ReleaseDate><MaxPlayers>4</MaxPlayers><Overview>A route through clouds.</Overview>"
                                      "<Genres>Adventure; Platform</Genres>"
                : id == 6 || id == 8 ? "<Publisher>Maker</Publisher><ReleaseYear>2024</ReleaseYear>"
                                     : "") +
               "</Game>";
    };
    auto art = [](int id, const char* type, const std::string& file, const char* region = "World") {
        return "<GameImage><DatabaseID>" + std::to_string(id) + "</DatabaseID><Type>" + type +
               "</Type><FileName>" + file + "</FileName><Region>" + region + "</Region></GameImage>";
    };
    return "<LaunchBox>" + game(1, "Pèbble &amp; Sky: Nintendo Switch 2 Edition") +
           game(2, "Pebble and Sky", false) + game(3, "Same name") + game(4, "Same name") +
           game(5, "Green valley") + game(6, "River Day") +
           game(7, "Winter Kites 7: Nintendo Switch 2 Edition") + game(8, "Winter Kites 7", false) +
           game(9, "Copper Lawn") + game(10, "Copper Lawn", false) +
           game(11, "Tide Boats: Nintendo Switch 2 Edition") + game(12, "Tide Boats", false) +
           game(13, "Mirror Shore: Nintendo Switch 2 Edition") + game(14, "Mirror Shore", false) +
           game(15, "Mirror Shore", false) + game(16, "Conflicting names") +
           game(17, "Winter Kites 7: An Extra Chapter: Nintendo Switch 2 Edition") +
           game(18, "Winter Kites 8: Nintendo Switch 2 Edition") + game(19, "Grotte d'hiver") +
           game(20, "Winter Hollow", false) +
           "<GameAlternateName><DatabaseID>7</DatabaseID><AlternateName>Cerfs-volants 7</AlternateName></GameAlternateName>"
           "<GameAlternateName><DatabaseID>16</DatabaseID><AlternateName>Copper Lawn</AlternateName></GameAlternateName>"
           "<GameAlternateName><DatabaseID>16</DatabaseID><AlternateName>Tide Boats</AlternateName></GameAlternateName>"
           "<GameAlternateName><DatabaseID>20</DatabaseID><AlternateName>Grotte d'hiver</AlternateName></GameAlternateName>"
           "<GameAlternateName><DatabaseID>1</DatabaseID><AlternateName>Cloud "
           "Ride</AlternateName></GameAlternateName>" +
           "<Ignored>" + std::string(140000, 'x') + "</Ignored>" + art(1, "Clear Logo", other, "Japan") +
           art(1, "Clear Logo", logo) + art(1, "Fanart - Background", hero) + art(2, "Clear Logo", other) +
           art(3, "Clear Logo", logo) + art(4, "Clear Logo", other) + art(5, "Clear Logo", "../../bad.png") +
           art(5, "Banner", hero) + art(6, "Clear Logo", other) +
           art(8, "Clear Logo", logo) + art(8, "Fanart - Background", hero) +
           art(9, "Clear Logo", other) + art(10, "Clear Logo", logo) + art(10, "Fanart - Background", hero) +
           art(11, "Fanart - Background", other) + art(12, "Fanart - Background", hero) +
           art(12, "Clear Logo", logo) + art(13, "Clear Logo", logo) + art(14, "Fanart - Background", hero) +
           art(15, "Fanart - Background", other) + art(20, "Clear Logo", logo) + "</LaunchBox>";
}

struct Local final : ArtworkTransport {
    std::vector<uint8_t> zip, picture;
    std::atomic<bool> waiting{false};
    int archives = 0, logos = 0, backgrounds = 0, lists = 0;
    std::string list;
    bool stall = false, bad = false;
    bool Fetch(const std::string& url, FILE* out, size_t max, const std::atomic<bool>& stop,
               ArtworkMeter* meter) override {
        Check(AllowedHost(url), "worker requests only allowed HTTPS providers");
        const std::string base = "https://images.launchbox-app.com/";
        const auto* data = &picture;
        if (url == "https://switchbrew.org/w/index.php?title=Switch_2:_Title_list/Games&action=raw") {
            Check(meter && meter->load().stage == ArtStage::Titles, "application list meter");
            ++lists;
            return list.size() <= max && std::fwrite(list.data(), 1, list.size(), out) == list.size();
        }
        if (url == "https://gamesdb.launchbox-app.com/Metadata.zip") {
            Check(meter && meter->load().stage == ArtStage::Connecting, "catalog meter");
            ++archives;
            data = &zip;
        } else if (url == base + logo) ++logos;
        else if (url == base + hero) ++backgrounds;
        else Check(false, "only expected provider URLs");
        if (stall) {
            std::fputs("partial", out);
            waiting.store(true);
            while (!stop.load()) std::this_thread::sleep_for(1ms);
            return false;
        }
        if (bad) {
            std::fputs("HTML or truncated data", out);
            return true;
        }
        return data->size() <= max && std::fwrite(data->data(), 1, data->size(), out) == data->size();
    }
};

void Finish(ArtworkService& worker, GameLibrary& library, MariachiiConfig& cfg, bool changed) {
    auto& chosen = library.Entries().front();
    bool applied = worker.Update(library, cfg, &chosen);
    for (int i = 0; worker.Busy() && i < 5000; ++i) std::this_thread::sleep_for(1ms);
    Check(!worker.Busy(), "worker finished");
    applied |= worker.Update(library, cfg, &chosen);
    Check(applied == changed, "notify selected title exactly once");
    Check(!worker.Update(library, cfg, &chosen), "no repeated notification");
    worker.Stop();
}

void CheckEditions(const ArtworkCatalog& catalog) {
    for (const char* title : {"Winter Kites 7", "Winter Kites 7: Nintendo Switch 2 Edition", "Cerfs-volants 7"}) {
        const auto* edition = catalog.Find(title);
        Check(edition && edition->logo == logo && edition->fanart == hero &&
                  edition->details == GameDetails{"Studio & Co", "2025", "Adventure / Platform", "2025-11-17", "4", "A route through clouds."},
              "all names inherit missing art without changing edition metadata");
    }
    auto* a = catalog.Find("Copper Lawn");
    auto* b = catalog.Find("Tide Boats: Nintendo Switch 2 Edition");
    Check(a && a->logo == other && a->fanart == hero && b && b->logo == logo && b->fanart == other,
          "prefer each edition image independently");
    const auto* ambiguous = catalog.Find("Mirror Shore");
    Check(ambiguous && ambiguous->logo == logo && ambiguous->fanart.empty() && !catalog.Find("Conflicting names"),
          "ambiguous originals or conflicting aliases never supply artwork");
    Check(!catalog.Find("Winter Kites 8") && !catalog.Find("Winter Kites 7: An Extra Chapter"),
          "do not collapse sequels or expansions");
    const auto* localized = catalog.Find("Grotte d'hiver");
    const auto* absent = catalog.Find("Winter Hollow: Nintendo Switch 2 Edition");
    Check(localized && localized->logo == logo && absent && absent->logo == logo,
          "exact provider alias and edition with only an original record");
}

void CheckEditionProgram(const std::string& dir, const Local& source) {
    constexpr uint64_t program = 0x04ff123456780001ULL;
    Local transport;
    transport.zip = source.zip;
    transport.list =
        "{|\n! ApplicationId || Description || Region\n"
        "| 01ff123456780000 || Winter Kites 7: Nintendo Switch 2 Edition || USA\n"
        "| 01ff123456782000 || Parent || USA\n"
        "| 04ff123456782001 || Exact program || USA\n"
        "| 04ff123456782801 || Exact update || USA\n"
        "| 04ff123456784000 || Native parent || USA\n"
        "| 01ff123456786000 || First || USA\n"
        "| 04ff123456786000 || Another || USA\n|}\n";
    fs::create_directory(dir);
    // Exercise the wide artwork path with a small, synthetic strip.
    png_image strip{};
    strip.version = PNG_IMAGE_VERSION;
    strip.width = 5120;
    strip.height = 64;
    strip.format = PNG_FORMAT_GRAY;
    std::vector<uint8_t> pixels(PNG_IMAGE_SIZE(strip), 128);
    const auto image = dir + "/strip.png";
    Check(png_image_write_to_file(&strip, image.c_str(), 0, pixels.data(), 0, nullptr) &&
              ReadBytes(image.c_str(), transport.picture), "prepare wide artwork");
    std::ofstream(dir + "/public.txt") << transport.list;
    ApplicationTitles table;
    Check(table.Import(dir + "/public.txt") && table.Save(dir + "/applications.idx"),
          "prepare public application table");
    Check(!table.Find(program) && !table.Find(program + 0x800),
          "direct ID lookups must not substitute a different generation");
    GameDB db;
    db.ReadLocal(dir);
    auto resolve = [&](uint64_t id) {
        GameNames names;
        db.Resolve(id, names);
        return names.Display(0);
    };
    const std::string edition = "Winter Kites 7: Nintendo Switch 2 Edition";
    Check(resolve(program) == edition && resolve(program + 0x800) == edition,
          "edition program and update find the parent in the cached application list");
    Check(resolve(program + 0x2000) == "Exact program" && resolve(program + 0x2800) == "Exact update" &&
              resolve(program + 0x4000) == "Native parent", "prefer explicit program records");
    Check(resolve(program + 1).empty() && resolve(program + 0x1000).empty() &&
              resolve(program + 0x6000).empty() && resolve(0x01ff123456780001ULL).empty(),
          "do not guess for siblings, add-ons, conflicting parents or legacy programs");
    GameNames embedded;
    embedded.embedded.push_back({0, "Embedded title"});
    db.Resolve(program, embedded);
    Check(embedded.Display(0) == "Embedded title", "embedded language still wins");

    // First online lookup must resolve without a rescan or a filename match.
    fs::remove(dir + "/applications.idx");
    MariachiiConfig cfg;
    cfg.downloads_explained = true;
    GameLibrary library;
    auto& game = library.Entries().emplace_back();
    game.program_id = program;
    game.id_key = "River Day.nup";
    game.title = "River Day";
    game.title_from_path = true;
    ArtworkService worker(dir, &transport);
    Finish(worker, library, cfg, true);
    Check(game.program_id == program && !game.title_from_path && game.title == edition &&
              game.details.year == "2025" && transport.lists == 1 && transport.logos == 1 &&
              transport.backgrounds == 1 && !game.logo_path.empty() && !game.background_path.empty(),
          "resolve the edition and both wide images without changing the program ID");
    const auto logo_path = game.logo_path, background_path = game.background_path;
    game = {};
    game.program_id = program;
    game.id_key = "renamed.nup";
    game.title_from_path = true;
    ArtworkService::ResolveCached(game, dir);
    cfg.download_artwork = false;
    Finish(worker, library, cfg, true);
    Check(game.title == edition && game.details.year == "2025" && !logo_path.empty() && !background_path.empty() &&
              game.logo_path == logo_path && game.background_path == background_path && transport.lists == 1,
          "offline worker reuses cached names and both images under the original program ID");
}

void CheckCatalogUpgrade(const std::string& dir, const Local& source) {
    Local transport;
    transport.zip = source.zip;
    transport.picture = source.picture;
    fs::create_directory(dir);
    const auto index = dir + "/catalog.idx";
    std::string old = "MART02\nwinterkites7\t\t\tStudio & Co\t2025\tAdventure / Platform\n";
    const uint32_t sum = crc32(0, reinterpret_cast<const Bytef*>(old.data()), static_cast<uInt>(old.size()));
    old.append(reinterpret_cast<const char*>(&sum), sizeof(sum));
    std::ofstream(index, std::ios::binary) << old;
    ArtworkCatalog db;
    Check(db.Load(index) && db.NeedsUpgrade(), "accept legacy index as a backup");
    GameLibrary library;
    auto& game = library.Entries().emplace_back();
    game.title = "Winter Kites 7";
    game.id_key = "demo";
    ArtworkService worker(dir, &transport);
    MariachiiConfig cfg;
    cfg.downloads_explained = true;
    cfg.download_artwork = false;
    Finish(worker, library, cfg, false);
    Check(!transport.archives && game.details.year == "2025", "read previous index offline");
    cfg.download_artwork = true;
    transport.bad = true;
    Finish(worker, library, cfg, false);
    Check(transport.archives == 1 && db.Load(index) && db.NeedsUpgrade() && db.Find(game.title) &&
              !fs::exists(dir + "/catalog.zip.part"),
          "failed upgrade retains old index and clears staging file");
    transport.bad = false;
    Finish(worker, library, cfg, true);
    Check(transport.archives == 2 && db.Load(index) && !db.NeedsUpgrade() &&
              transport.logos == 1 && transport.backgrounds == 1 && game.details.year == "2025" &&
              fs::exists(game.logo_path) && fs::exists(game.background_path),
          "refresh even a recent legacy cache and obtain both images automatically");
    const auto saved_logo = game.logo_path, saved_bg = game.background_path;
    const auto saved_details = game.details;
    game.logo_path.clear();
    game.background_path.clear();
    ArtworkService::ResolveCached(game, dir);
    game.details = {};
    Finish(worker, library, cfg, false);
    Check(transport.archives == 2 && transport.logos == 1 && transport.backgrounds == 1 &&
              game.logo_path == saved_logo && game.background_path == saved_bg && game.details == saved_details,
          "warm restart uses both cached files and the upgraded index without network requests");
}
} // namespace

void TestArtworkService() {
    using namespace mariachii::ui;
    for (const char* host : {"switchbrew.org", "gamesdb.launchbox-app.com", "images.launchbox-app.com"}) {
        const auto* allowed = ArtworkTransport::AllowedHost(std::string("https://") + host + "/path");
        Check(allowed && std::string_view(allowed) == host, "preserve the exact HTTPS host for DNS");
    }
    for (const char* url : {"https://raw.githubusercontent.com/example/repository/master/FR.fr.json",
                            "https://raw.githubusercontent.com/anything",
                            "https://switchbrew.org.example.org/path",
                            "https://images.launchbox-app.com@other.example/path",
                            "http://gamesdb.launchbox-app.com/Metadata.zip"}) {
        Check(!ArtworkTransport::AllowedHost(url), "reject unauthorized artwork sources before DNS");
    }

    char temp[] = "/tmp/maria-automatic-art-XXXXXX";
    Check(mkdtemp(temp), "scratch directory");
    const std::string dir(temp), path = dir + "/test.zip", index = dir + "/catalog.idx";
    Zip(path, CatalogXml());
    Local source;
    Check(ReadBytes(path.c_str(), source.zip) && ReadAsset("glyphs.png", source.picture), "local fixtures");
    CheckCatalogUpgrade(dir + "/upgrade", source);
    CheckEditionProgram(dir + "/edition", source);
    ArtworkCatalog catalog;
    std::atomic<bool> cancel{false};
    ArtworkMeter meter{};
    Check(catalog.Import(path, cancel, &meter), "read metadata with split callbacks");
    CheckEditions(catalog);
    Check(meter.load().stage == ArtStage::Matching && meter.load().percent == 100, "parse progress");
    Check(ArtworkProgress::Bytes(ArtStage::Catalog, 1, 0).percent > 100 &&
              ArtworkProgress::Images(3, 10).percent == 30,
          "indeterminate and measured progress");
    const auto* files = catalog.Find("Pebble and Sky™");
    Check(files && files->logo == logo && files->fanart == hero, "platform, edition and region priority");
    const GameDetails details{"Studio & Co", "2025", "Adventure / Platform", "2025-11-17", "4", "A route through clouds."};
    Check(files && files->details == details && catalog.Find("River Day") &&
              catalog.Find("River Day")->details == GameDetails{"Maker", "2024", ""},
          "catalog details");
    Check(catalog.Find("cloud꞉ ride") && catalog.Find("cloudridegame") && catalog.Find("River Day") &&
              !catalog.Find("Cloud") && !catalog.Find("Pèbble & Sky 2") && !catalog.Find("same name") &&
              !catalog.Find("Green valley"),
          "aliases, title boundaries, no unsafe or ambiguous choices");
    Check(!ArtworkCatalog::ValidFile(logo + "?") && !ArtworkCatalog::ValidFile("../" + hero) &&
              !ArtworkCatalog::ValidFile("https://a.example/" + hero),
          "remote file whitelist");
    cancel.store(true);
    Check(!catalog.Import(path, cancel), "cancel before import");
    cancel.store(false);
    Zip(path, "<!DOCTYPE LaunchBox [<!ENTITY a 'unsafe'>]><LaunchBox>" + CatalogXml() + "</LaunchBox>");
    Check(!catalog.Import(path, cancel), "reject DTD");
    Zip(path, CatalogXml().substr(0, 300));
    Check(!catalog.Import(path, cancel) && catalog.Find("Cloud Ride"), "bad XML retains prior catalog");
    Check(catalog.Save(index), "write local index");
    ArtworkCatalog reloaded;
    Check(reloaded.Load(index) && reloaded.Find("Cloud Ride")->logo == logo, "load local index");
    CheckEditions(reloaded);
    std::ofstream(index, std::ios::binary | std::ios::app) << "bad";
    Check(!reloaded.Load(index) && reloaded.Find("Cloud Ride"), "corrupt index fails cleanly");
    GameLibrary library;
    auto& entry = library.Entries().emplace_back();
    entry.title = "Cloud Ride";
    entry.id_key = "../../entry";
    MariachiiConfig cfg;
    cfg.downloads_explained = true;
    ArtworkService worker(dir, &source);
    cfg.download_artwork = false;
    Finish(worker, library, cfg, false);
    Check(!source.archives, "downloads disabled");
    cfg.download_artwork = true;
    cfg.offline = true;
    Finish(worker, library, cfg, false);
    Check(!source.archives && !source.lists && !source.logos && !source.backgrounds,
          "offline mode blocks image, catalog and title requests");
    cfg.offline = false;
    {
        Local alternate;
        alternate.picture = source.picture;
        const std::atomic<bool> allow(false);
        const auto options = dir + "/artwork";
        fs::create_directories(options);
        Check(ArtworkService::Variant(options, logo, false, allow, &alternate).empty() && !alternate.logos,
              "no hidden request when previewing offline");
        const auto first = ArtworkService::Variant(options, logo, true, allow, &alternate);
        Check(!first.empty() && alternate.logos == 1 &&
              ArtworkService::Variant(options, logo, false, allow, &alternate) == first &&
              ArtworkService::Variant(options, logo, true, allow, &alternate) == first &&
              ArtworkService::Variant(options, "../" + logo, true, allow, &alternate).empty() &&
              alternate.logos == 1, "validated alternate cached once");
        MariachiiConfig profile;
        profile.data_root = dir;
        TitleEntry picked;
        picked.program_id = 57;
        picked.logo_path = "original";
        profile.ChooseArt({picked.Identity(), logo, {}});
        ArtworkService::ResolveChoice(picked, profile);
        Check(picked.Logo() == first, "profile artwork override");
        profile.ChooseArt({picked.Identity(), {}, {}});
        ArtworkService::ResolveChoice(picked, profile);
        Check(picked.Logo() == "original", "automatic artwork restored");
    }
    Finish(worker, library, cfg, true);
    Check(source.archives == 1 && source.logos == 1 && source.backgrounds == 1, "cold lookup once");
    Check(entry.details == details, "details published with artwork");
    const auto cached_logo = entry.logo_path, cached_bg = entry.background_path;
    Check(fs::path(cached_logo).parent_path() == dir && fs::path(cached_bg).parent_path() == dir &&
              fs::file_size(cached_logo) == source.picture.size() &&
              fs::file_size(cached_bg) == source.picture.size(),
          "safe local cache");
    entry.logo_path.clear();
    entry.background_path.clear();
    ArtworkService::ResolveCached(entry, dir);
    Check(entry.logo_path == cached_logo && entry.background_path == cached_bg, "offline rediscovery");
    Finish(worker, library, cfg, false);
    Check(source.archives == 1 && source.logos == 1 && source.backgrounds == 1, "warm cache makes no requests");
    entry.details = {};
    cfg.download_artwork = false;
    Finish(worker, library, cfg, false);
    Check(entry.details == details && source.archives == 1, "cached metadata while offline");
    cfg.download_artwork = true;
    entry.logo_path = "my-image";
    fs::remove(cached_bg);
    entry.background_path.clear();
    source.bad = true;
    Finish(worker, library, cfg, false);
    Check(entry.logo_path == "my-image" && entry.background_path.empty() && source.archives == 1 &&
              source.logos == 1 && source.backgrounds == 2 && !fs::exists(cached_bg),
          "bad response cannot replace local art");
    source.bad = false;
    source.stall = true;
    for (bool global : {false, true}) {
        source.waiting.store(false);
        worker.Update(library, cfg, &entry);
        for (int i = 0; !source.waiting.load() && i < 2500; ++i) std::this_thread::sleep_for(1ms);
        Check(source.waiting.load(), "simulated transfer in flight");
        Check(worker.Progress().stage == ArtStage::Images && worker.Progress().total == 1, "pending image count");
        if (global) cfg.offline = true;
        else cfg.download_artwork = false;
        worker.Update(library, cfg, &entry, global);
        Check(!worker.Busy() && !fs::exists(cached_bg), "cancel active download on either privacy switch");
        for (const auto& file : fs::directory_iterator(dir))
            Check(file.path().extension() != ".part", "no incomplete files left behind");
        const auto count = source.backgrounds;
        Finish(worker, library, cfg, false);
        Check(count == source.backgrounds && fs::exists(cached_logo), "no retry or cache deletion while offline");
        cfg.download_artwork = true;
        cfg.offline = false;
    }
    source.stall = false;
    Finish(worker, library, cfg, true);
    Check(entry.logo_path == "my-image" && entry.background_path == cached_bg && source.archives == 1,
          "fill missing slot from local catalog");
    // The filename is a different valid catalog entry. It must have no influence.
    const auto original_logos = source.logos, original_backgrounds = source.backgrounds;
    source.list =
        "{| class=\"wikitable\"\n! ApplicationId || Description || Region\n"
        "|-\n| 0000000012345000 || [[Example|Cloud Ride]] || USA\n"
        "|-\n| 0000000011110000 || Other || EUR\n"
        "|-\n| 0000000011110000 || Conflict || JPN\n"
        "|-\n| 0000000022220000 || <html> || EUR\n"
        "|-\n| 0000000033330000 || Café || EUR\n|}\n";
    entry = {};
    entry.id_key = "River Day.nup";
    entry.program_id = 0x12345000;
    entry.title = "CR";
    Finish(worker, library, cfg, true);
    const auto names = dir + "/applications.idx";
    Check(entry.title == "Cloud Ride" && entry.details == details && !entry.logo_path.empty() &&
              !entry.background_path.empty() && source.lists == 1 && source.archives == 1 &&
              source.logos == original_logos + 1 && source.backgrounds == original_backgrounds + 1,
          "short metadata title resolves through application ID, reusing the catalog");
    ApplicationTitles apps;
    Check(apps.Load(names) && apps.Size() == 2 && !apps.Find(0x11110000) && !apps.Find(0x22220000) &&
              apps.Find(0x33330000) && *apps.Find(0x33330000) == "Café" &&
              apps.Find(0x12345800) && *apps.Find(0x12345800) == entry.title,
          "public index rejects markup, ambiguous IDs and preserves locale text");
    const auto id_logo = entry.logo_path, id_bg = entry.background_path;
    entry = {};
    entry.id_key = "new-name.nup";
    entry.program_id = 0x12345000;
    entry.title = "New Name";
    entry.title_from_path = true;
    ArtworkService::ResolveCached(entry, dir);
    Check(entry.logo_path == id_logo && entry.background_path == id_bg,
          "renaming cannot invalidate ID-based image lookup");
    cfg.download_artwork = false;
    Finish(worker, library, cfg, true);
    Check(!entry.title_from_path && entry.title == "Cloud Ride" && entry.details == details &&
              source.lists == 1 && source.archives == 1,
          "offline ID lookup without any downloads");
    cfg.download_artwork = true;
    entry.names.original = entry.title = "Localized title";
    entry.details = {};
    Finish(worker, library, cfg, false);
    Check(entry.title == "Localized title" && entry.details == details && source.lists == 1,
          "localized metadata wins while the ID supplies the artwork match");
    fs::last_write_time(names, fs::file_time_type::clock::now() - std::chrono::hours(24 * 35));
    source.list = "{| class=\"wikitable\"\n! ApplicationId || Description\n| 0000000012345000 || Wrong || x\n";
    entry.names.original = entry.title = "CR";
    Finish(worker, library, cfg, true);
    Check(source.lists == 2 && entry.title == "Cloud Ride" && apps.Load(names) && apps.Size() == 2 &&
              !fs::exists(dir + "/applications.txt.part"),
          "incomplete refresh retains valid mappings");
    fs::last_write_time(names, fs::file_time_type::clock::now());
    cfg.interface_language = InterfaceIndex("fr");
    Check(!worker.Update(library, cfg, &entry, true) && !worker.Busy(),
          "browsing the language picker never queues downloads");
    entry.names.original = "Cloud Ride";
    entry.details = {};
    Finish(worker, library, cfg, false);
    Check(entry.title == "Cloud Ride" && entry.details == details,
          "missing translation keeps the catalog title without a language download");
    entry.names.offline = {{cfg.CatalogLanguage(), "La traversée"}};
    Finish(worker, library, cfg, true);
    Check(entry.title == "La traversée" && entry.logo_path == id_logo && entry.background_path == id_bg,
          "offline translation keeps the stable artwork match");
    entry.names.embedded = {{cfg.CatalogLanguage(), "Au-dessus des nuages"}};
    Finish(worker, library, cfg, true);
    Check(entry.title == "Au-dessus des nuages" && source.lists == 2 && source.archives == 1 &&
              source.logos == original_logos + 1 && source.backgrounds == original_backgrounds + 1,
          "package translation takes priority without any additional transfers");
    cfg.interface_language = 0;
    std::ofstream(names, std::ios::app) << "bad";
    Check(!apps.Load(names) && apps.Find(0x12345000), "detect corrupt title index");
    entry = {};
    entry.id_key = "Cloud Ride.nup";
    entry.title = "Cloud Ride";
    entry.title_from_path = true;
    ArtworkService::ResolveCached(entry, dir);
    Finish(worker, library, cfg, false);
    Check(entry.logo_path.empty() && entry.background_path.empty() && entry.details.Empty(),
          "display-only filename cannot match cached or remote artwork");
    entry.title = "Unlisted translation";
    entry.title_from_path = false;
    entry.alternate_titles = {"Cloud Ride"};
    cfg.download_artwork = false;
    Finish(worker, library, cfg, false);
    Check(entry.details == details && entry.title == "Unlisted translation",
          "localized metadata aliases are matched without replacing the display name");
    fs::remove_all(dir);
}
