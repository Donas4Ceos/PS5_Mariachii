// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "ui/library.h"
#include "ui/artwork_progress.h"

#include <atomic>
#include <cstdio>
#include <memory>
#include <pthread.h>
#include <string>
#include <string_view>
#include <vector>

namespace mariachii::ui {

// Fetch only into a private, size-limited staging file. Tests supply a local
// transport so exercising the real worker never requires external services.
class ArtworkTransport {
public:
    // Both the HTTP client and console DNS use this exact HTTPS allowlist.
    static const char* AllowedHost(std::string_view url);
    virtual ~ArtworkTransport() = default;
    virtual bool Fetch(const std::string& url, FILE* out, size_t limit, const std::atomic<bool>& stop,
                       ArtworkMeter* meter) = 0;
};
std::unique_ptr<ArtworkTransport> CreateArtworkTransport();
// Separate allowlist. The artwork providers never supply event URLs.
std::unique_ptr<ArtworkTransport> CreateEventTransport();

class ArtworkService {
public:
    explicit ArtworkService(std::string dir = "/data/mariachii/artwork", ArtworkTransport* source = nullptr);
    ~ArtworkService();
    ArtworkService(const ArtworkService&) = delete;
    ArtworkService& operator=(const ArtworkService&) = delete;

    // The frontend alone owns and changes the library. The worker sees copies.
    // Join the worker and any image readers first. Only managed cache files are removed.
    static bool ClearCache(const std::string& dir);
    static void ResolveCached(TitleEntry& entry, const std::string& dir);
    static void ResolveChoice(TitleEntry& entry, const MariachiiConfig& cfg);
    static std::string Variant(const std::string& dir, const std::string& file, bool download,
                               const std::atomic<bool>& stop, ArtworkTransport* source = nullptr);
    bool Update(GameLibrary& library, const MariachiiConfig& cfg, const TitleEntry* selected,
                bool choosing_language = false);
    bool Busy() const { return !done_.load(std::memory_order_acquire); }
    ArtworkProgress Progress() const {
        return Busy() ? meter_.load(std::memory_order_relaxed) : ArtworkProgress{};
    }
    void Stop();

private:
    struct Request {
        std::string key, title;
        uint64_t program_id;
        std::vector<std::string> aliases;
        bool want_logo, want_fanart;
        GameNames names;
        bool can_localize;
        std::string logo, fanart;
        GameDetails details;
        std::vector<std::string> logos{}, backgrounds{};
    };
    void Start(const GameLibrary& library, const TitleEntry* selected);
    void Run();
    std::string dir_;
    ArtworkTransport* source_;
    std::vector<Request> requests_;
    pthread_t thread_{};
    bool started_ = false;
    int mask_ = -1;
    unsigned language_ = 0;
    ArtworkMeter meter_{};
    std::atomic<bool> stop_{false}, done_{true};
    // Single producer. A request is immutable after the worker publishes it.
    std::atomic<size_t> published_{0};
    size_t applied_ = 0;
    std::atomic<bool> names_ready_{false};
    bool names_applied_ = false;
};

} // namespace mariachii::ui
