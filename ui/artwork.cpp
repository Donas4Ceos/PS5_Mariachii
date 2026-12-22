// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "ui/artwork.h"
#include "ui/application_titles.h"
#include "ui/artwork_catalog.h"
#include "ui/assets.h"
#include "platform/ps5/log.h"
#include "platform/file_status.h"
#include <dirent.h>

#include <stb_image.h>
#include <algorithm>
#include <cerrno>
#include <cstring>
#include <ctime>
#include <sys/stat.h>

namespace mariachii::ui {
namespace {

constexpr const char* kNamesUrl = "https://switchbrew.org/w/index.php?title=Switch_2:_Title_list/Games&action=raw";
constexpr const char* kCatalogUrl = "https://gamesdb.launchbox-app.com/Metadata.zip";
constexpr const char* kImages = "https://images.launchbox-app.com/";
constexpr size_t kImageLimit = 16u << 20;
constexpr size_t kZipLimit = 192u << 20;
constexpr int kRefreshSeconds = 30 * 86400;

std::string Stem(const std::string& dir, const std::string& title, bool logo, uint64_t id = 0) {
    // Never interpret a library name or a remote file name as a local path.
    uint64_t hash = 14695981039346656037ull;
    if (id) {
        for (int i = 0; i < 8; ++i) hash = (hash ^ ((id >> (8 * i)) & 255u)) * 1099511628211ull;
    } else {
        for (unsigned char c : ArtworkCatalog::Normalize(title)) hash = (hash ^ c) * 1099511628211ull;
    }
    char file[40]{};
    std::snprintf(file, sizeof(file), "/%s%016llx-%s", id ? "app-" : "", static_cast<unsigned long long>(hash),
                  logo ? "logo" : "fanart");
    return dir + file;
}

bool IsPng(const uint8_t* bytes) {
    return std::memcmp(bytes, "\x89PNG\r\n\x1a\n", 8) == 0;
}
bool Complete(const uint8_t* head, const uint8_t* tail, bool png) {
    return png ? IsPng(head) && !std::memcmp(tail, "IEND\xae\x42\x60\x82", 8)
               : head[0] == 0xff && head[1] == 0xd8 && tail[6] == 0xff && tail[7] == 0xd9;
}

std::string Cached(const std::string& stem) {
    for (bool png : {true, false}) {
        auto path = stem + (png ? ".png" : ".jpg");
        auto* file = std::fopen(path.c_str(), "rb");
        if (!file) continue;
        uint8_t head[8], tail[8];
        const bool ok = std::fread(head, 1, 8, file) == 8 && !std::fseek(file, -8, SEEK_END) &&
                        std::ftell(file) <= static_cast<long>(kImageLimit - 8) &&
                        std::fread(tail, 1, 8, file) == 8 && Complete(head, tail, png);
        std::fclose(file);
        if (ok) return path;
    }
    return {};
}

bool FetchTo(ArtworkTransport& source, const std::string& url, const std::string& path, size_t limit,
             const std::atomic<bool>& stop, ArtworkMeter* meter = nullptr) {
    if (stop.load()) return false;
    FILE* out = std::fopen(path.c_str(), "wb");
    if (!out) {
        platform::Log("ui_art: cannot open cache file (%d)", errno);
        return false;
    }
    const bool ok = source.Fetch(url, out, limit, stop, meter);
    const long size = std::ftell(out);
    const bool written = !std::ferror(out) && size > 0 && static_cast<size_t>(size) <= limit;
    const bool complete = !std::fclose(out) && written;
    if (ok && !complete) platform::Log("ui_art: incomplete cache write (%ld bytes)", size);
    return complete && ok && !stop.load();
}

std::string CheckImage(const std::string& tmp) {
    std::vector<uint8_t> data;
    if (!ReadBytes(tmp.c_str(), data, kImageLimit) || data.size() < 32) return {};
    const bool png = IsPng(data.data());
    if (!Complete(data.data(), data.data() + data.size() - 8, png)) return {};
    const int size = static_cast<int>(data.size());
    int w = 0, h = 0, channels = 0;
    if (!stbi_info_from_memory(data.data(), size, &w, &h, &channels) || !ValidImageDimensions(w, h))
        return {};
    auto* pixels = stbi_load_from_memory(data.data(), size, &w, &h, &channels, 4);
    if (!pixels) return {};
    stbi_image_free(pixels);
    if (!ValidImageDimensions(w, h)) return {};
    return png ? ".png" : ".jpg";
}

bool Obtain(const std::string& file, const std::string& stem, ArtworkTransport& source,
            const std::atomic<bool>& stop, std::string& path) {
    if (!ArtworkCatalog::ValidFile(file) || stop.load()) return false;
    path = Cached(stem);
    if (!path.empty()) return true;
    const auto tmp = stem + ".part";
    if (FetchTo(source, kImages + file, tmp, kImageLimit, stop)) {
        const auto ext = CheckImage(tmp);
        if (!ext.empty() && !stop.load()) {
            const auto final = stem + ext;
            if (!std::rename(tmp.c_str(), final.c_str())) {
                path = final;
                return true;
            }
        } else if (!stop.load()) platform::Log("ui_art: skipped invalid or oversized image");
    }
    std::remove(tmp.c_str());
    return false;
}

// Keep the deletion format as narrow as the writers above. In particular, a
// user-supplied "logo.png" or a subdirectory must never be treated as a cache.
bool CacheName(std::string_view name) {
    if (name == "applications.idx" || name == "catalog.idx" ||
        name == "applications.idx.part" || name == "catalog.idx.part" ||
        name == "applications.txt.part" || name == "catalog.zip.part") return true;
    if (name.ends_with(".png") || name.ends_with(".jpg")) name.remove_suffix(4);
    else if (name.ends_with(".part")) name.remove_suffix(5);
    else return false;
    if (name.starts_with("option-")) return ArtworkCatalog::ValidFile(name.substr(7));
    if (name.starts_with("app-")) name.remove_prefix(4);
    if (name.size() < 16 || (name.substr(16) != "-logo" && name.substr(16) != "-fanart")) return false;
    return name.substr(0, 16).find_first_not_of("0123456789abcdef") == std::string_view::npos;
}

bool Fresh(const std::string& path) {
    struct stat st{};
    const auto now = std::time(nullptr);
    return !::stat(path.c_str(), &st) && now >= st.st_mtime && now - st.st_mtime < kRefreshSeconds;
}

void OpenTitles(const std::string& dir, ArtworkTransport* transport, const std::atomic<bool>& stop,
                ApplicationTitles& db, ArtworkMeter& meter) {
    const auto path = dir + "/applications.idx";
    const bool cached = db.Load(path);
    if (!transport || (cached && Fresh(path))) return;
    const auto tmp = dir + "/applications.txt.part";
    meter.store({ArtStage::Titles});
    ApplicationTitles next;
    if (FetchTo(*transport, kNamesUrl, tmp, ApplicationTitles::kDownloadLimit, stop, &meter) && !stop.load() &&
        next.Import(tmp) && next.Size() >= db.Size() * 3 / 4 && !stop.load()) {
        if (!next.Save(path)) platform::Log("ui_art: could not persist application names");
        db = std::move(next);
        platform::Log("ui_art: updated application names entries=%zu", db.Size());
    } else if (!stop.load()) {
        platform::Log("ui_art: application names %s entries=%zu", cached ? "retained" : "unavailable", db.Size());
    }
    std::remove(tmp.c_str());
    meter.store({});
}

bool OpenCatalog(const std::string& dir, ArtworkTransport& transport, const std::atomic<bool>& stop,
                 ArtworkCatalog& db, ArtworkMeter& meter) {
    auto index = dir + "/catalog.idx";
    const bool cached = db.Load(index);
    // A previous index is still usable offline, but lacks original-release
    // images for upgraded editions. Refresh once even if it was built today.
    if (cached && !db.NeedsUpgrade() && Fresh(index)) return true;
    const auto tmp = dir + "/catalog.zip.part";
    const auto t0 = platform::NowNs();
    meter.store({ArtStage::Connecting});
    platform::Log("ui_art: requesting LaunchBox catalog");
    bool ok = false;
    if (FetchTo(transport, kCatalogUrl, tmp, kZipLimit, stop, &meter)) {
        platform::Log("ui_art: downloaded catalog in %.2fs", (platform::NowNs() - t0) * 1e-9);
        ArtworkCatalog next;
        if (next.Import(tmp, stop, &meter) && next.Size() >= db.Size() * 3 / 4 && !stop.load()) {
            if (!next.Save(index)) platform::Log("ui_art: unable to persist catalog");
            db = std::move(next);
            ok = true;
        }
    }
    std::remove(tmp.c_str());
    platform::Log("ui_art: catalog %s names=%zu time=%.2fs",
                  ok       ? "updated"
                  : cached ? "retained"
                           : "unavailable",
                  db.Size(), (platform::NowNs() - t0) * 1e-9);
    return ok || cached;
}

} // namespace

ArtworkService::ArtworkService(std::string dir, ArtworkTransport* source)
    : dir_(std::move(dir)), source_(source) {
}
ArtworkService::~ArtworkService() {
    Stop();
}

bool ArtworkService::ClearCache(const std::string& dir) {
    struct stat root{};
    if (platform::StatNoFollow(dir.c_str(), &root) != 0) return errno == ENOENT;
    if (!S_ISDIR(root.st_mode)) return false;
    DIR* entries = ::opendir(dir.c_str());
    if (!entries) return false;
    bool ok = true;
    // Never modify the directory while enumerating it. Some file systems
    // otherwise skip the next group of entries after an unlink.
    std::vector<std::string> files;
    for (;;) {
        errno = 0;
        const auto* entry = ::readdir(entries);
        if (!entry) { ok = errno == 0; break; }
        if (CacheName(entry->d_name)) files.emplace_back(entry->d_name);
    }
    if (::closedir(entries) || !ok) return false;
    for (const auto& name : files) {
        struct stat current{}, file{};
        if (platform::StatNoFollow(dir.c_str(), &current) ||
            current.st_dev != root.st_dev || current.st_ino != root.st_ino) return false;
        const auto path = dir + "/" + name;
        if (platform::StatNoFollow(path.c_str(), &file) || !S_ISREG(file.st_mode) ||
            ::unlink(path.c_str()) != 0) ok = false;
    }
    return ok;
}

void ArtworkService::ResolveCached(TitleEntry& entry, const std::string& dir) {
    auto find = [&](bool logo) -> std::string {
        if (entry.program_id) {
            auto file = Cached(Stem(dir, {}, logo, entry.program_id));
            if (!file.empty()) return file;
        }
        // Continue reading the original title-keyed cache for real metadata.
        if (entry.title_from_path || ArtworkCatalog::Normalize(entry.title).size() < 4) return {};
        return Cached(Stem(dir, entry.title, logo));
    };
    if (!entry.embedded.logo && entry.logo_path.empty()) entry.logo_path = find(true);
    if (!entry.embedded.background && entry.background_path.empty()) entry.background_path = find(false);
}

std::string ArtworkService::Variant(const std::string& dir, const std::string& file, bool download,
                                    const std::atomic<bool>& stop, ArtworkTransport* source) {
    if (!ArtworkCatalog::ValidFile(file) || stop.load()) return {};
    const auto stem = dir + "/option-" + file;
    auto path = Cached(stem);
    if (!path.empty() || !download) return path;
    auto network = source ? nullptr : CreateArtworkTransport();
    if (!source) source = network.get();
    if (source) Obtain(file, stem, *source, stop, path);
    return path;
}

void ArtworkService::ResolveChoice(TitleEntry& entry, const MariachiiConfig& cfg) {
    entry.selected_logo.clear();
    entry.selected_background.clear();
    if (const auto* art = cfg.Choice(entry.Identity())) {
        const std::atomic<bool> stop(false);
        const auto dir = cfg.data_root + "/artwork";
        entry.selected_logo = Variant(dir, art->logo, false, stop);
        entry.selected_background = Variant(dir, art->background, false, stop);
    }
}

void ArtworkService::Stop() {
    if (started_) {
        stop_.store(true);
        pthread_join(thread_, nullptr);
        started_ = false;
    }
    mask_ = -1;
    requests_.clear();
    applied_ = 0;
    names_applied_ = false;
    names_ready_.store(false);
    meter_.store({});
    published_.store(0);
    done_.store(true);
}

void ArtworkService::Start(const GameLibrary& library, const TitleEntry* selected) {
    auto add = [&](const TitleEntry& e) {
        const bool logo = (mask_ & 1) && !e.embedded.logo && e.logo_path.empty();
        const bool bg = (mask_ & 2) && !e.embedded.background && e.background_path.empty();
        if (!logo && !bg && !e.details.Empty() && !e.program_id) return;
        auto names = e.names;
        if (names.original.empty() && names.listed.empty() && !e.title_from_path && names.offline.empty())
            names.original = e.title;
        const auto name = names.CatalogName();
        if (!e.program_id && ArtworkCatalog::Normalize(name).size() < 4 && e.alternate_titles.empty()) return;
        // Standalone homebrew identifiers are synthesized from module data.
        const bool can_localize = e.program_id && e.format_tag != "NRO";
        requests_.push_back({e.id_key, name, e.program_id, e.alternate_titles, logo, bg,
                             std::move(names), can_localize, {}, {}, {}});
    };
    if (selected) add(*selected);
    for (const auto& t : library.Entries())
        if (&t != selected) add(t);
    if (requests_.empty()) return;
    stop_.store(false);
    done_.store(false);
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, 2u << 20);
    started_ = !pthread_create(
        &thread_, &attr,
        [](void* p) -> void* {
            auto& self = *static_cast<ArtworkService*>(p);
            self.Run();
            self.done_.store(true, std::memory_order_release);
            return nullptr;
        },
        this);
    pthread_attr_destroy(&attr);
    if (!started_) {
        done_.store(true);
        platform::Log("ui_art: unable to start worker");
    }
}

bool ArtworkService::Update(GameLibrary& library, const MariachiiConfig& cfg, const TitleEntry* selected,
                            bool choosing_language) {
    const int mask = cfg.CanDownloadArt() ? 4 | int(cfg.show_logos) | (int(cfg.background_art) << 1) : 0;
    const auto language = cfg.CatalogLanguage();
    // A disabled switch cancels immediately. Defer new transfers until the
    // language picker closes, even if another switch changes while browsing it.
    if ((!mask && mask_ != mask) || (!choosing_language && (mask_ != mask || language_ != language))) {
        Stop();
        language_ = language;
        mask_ = mask;
        Start(library, selected);
    }
    bool changed = false;
    if (!names_applied_ && names_ready_.load(std::memory_order_acquire)) {
        names_applied_ = true;
        for (const auto& r : requests_) {
            if (!r.program_id) continue;
            for (auto& t : library.Entries()) {
                if (t.id_key != r.key || t.program_id != r.program_id) continue;
                t.names = r.names;
                if (t.SelectLanguage(language)) {
                    library.titles_changed = true;
                    changed = true;
                }
                break;
            }
        }
    }
    const auto end = published_.load(std::memory_order_acquire);
    while (applied_ < end) {
        const auto& request = requests_[applied_++];
        if (request.logo.empty() && request.fanart.empty() && request.details.Empty() &&
            request.logos.empty() && request.backgrounds.empty()) continue;
        for (auto& t : library.Entries()) {
            if (request.key != t.id_key || request.program_id != t.program_id) continue;
            t.logo_choices = request.logos;
            t.background_choices = request.backgrounds;
            if (!request.details.Empty() && t.details != request.details) {
                t.details = request.details;
                library.details_changed = true;
            }
            if (t.logo_path.empty() && !request.logo.empty()) {
                t.logo_path = request.logo;
                changed = true;
            }
            if (t.background_path.empty() && !request.fanart.empty()) {
                t.background_path = request.fanart;
                changed = true;
            }
            break;
        }
    }
    return changed;
}

void ArtworkService::Run() {
    if (mask_ && ::mkdir(dir_.c_str(), 0755) && errno != EEXIST) {
        platform::Log("ui_art: cache directory unavailable");
        return;
    }
    auto network = source_ || !mask_ ? nullptr : CreateArtworkTransport();
    ArtworkTransport* transport = source_ ? source_ : network.get();
    ApplicationTitles applications;
    if (std::any_of(requests_.begin(), requests_.end(), [](const Request& r) { return r.can_localize; }))
        OpenTitles(dir_, mask_ ? transport : nullptr, stop_, applications, meter_);
    bool searchable = false;
    // A new application list can supply the full title on the very first
    // visit. Resolve it immediately, without requiring a restart or rescan.
    std::unique_ptr<GameDB> updated;
    for (auto& r : requests_) {
        if (r.can_localize) {
            if (const auto* name = applications.FindApplication(r.program_id); name && *name != r.names.listed) {
                r.names.listed = *name;
                if (!updated) {
                    updated = std::make_unique<GameDB>();
                    updated->LoadSeed();
                }
                updated->MatchLabels(r.names);
            }
        }
        r.title = r.names.CatalogName();
        searchable |= !r.names.listed.empty() || !r.aliases.empty() ||
                      ArtworkCatalog::Normalize(r.title).size() >= 4;
    }
    names_ready_.store(true, std::memory_order_release);
    if (!searchable || stop_.load()) return;
    ArtworkCatalog db;
    if (!mask_ || !transport) {
        if (!db.Load(dir_ + "/catalog.idx")) return;
    } else if (!OpenCatalog(dir_, *transport, stop_, db, meter_)) {
        return;
    }

    std::vector<const ArtworkFiles*> matches;
    unsigned matched = 0, details = 0, total = 0, completed = 0, logos = 0, fanart = 0, failed = 0,
             consecutive = 0;
    for (const auto& r : requests_) {
        const auto* files = db.Find(r.title);
        for (const auto& other : r.aliases) {
            if (files) break;
            files = db.Find(other);
        }
        if (!files) files = db.Find(r.names.listed);
        if (!files) {
            for (const auto language : {0u, 1u, loader::kNeutralLanguage, language_}) {
                if (const auto* name = r.names.Translation(language)) files = db.Find(*name);
                if (files) break;
            }
        }
        matches.push_back(files);
        if (!files) continue;
        ++matched;
        total += r.want_logo && !files->logo.empty();
        total += r.want_fanart && !files->fanart.empty();
    }
    if (total) meter_.store(ArtworkProgress::Images(0, total));
    for (size_t i = 0; i < requests_.size() && !stop_.load(); ++i) {
        auto& r = requests_[i];
        const auto* files = matches[i];
        if (!files) continue;
        r.details = files->details;
        r.logos = files->logos;
        r.backgrounds = files->backgrounds;
        details += !r.details.Empty();
        auto image = [&](bool logo, const std::string& file, std::string& path) {
            if (!transport || file.empty() || stop_.load() || consecutive >= 3) return;
            if (Obtain(file, Stem(dir_, r.title, logo, r.program_id), *transport, stop_, path)) {
                ++(logo ? logos : fanart);
                consecutive = 0;
            } else if (!stop_.load()) {
                ++failed;
                ++consecutive;
            }
            meter_.store(ArtworkProgress::Images(++completed, total));
        };
        if (r.want_logo) image(true, files->logo, r.logo);
        if (r.want_fanart) image(false, files->fanart, r.fanart);
        published_.store(i + 1, std::memory_order_release);
    }
    platform::Log("ui_art: checked=%zu matched=%u details=%u logos=%u fanart=%u failed=%u cancelled=%u",
                  requests_.size(), matched, details, logos, fanart, failed, unsigned(stop_.load()));
}

} // namespace mariachii::ui
