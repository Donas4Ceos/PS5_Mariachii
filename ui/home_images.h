// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "ui/library.h"
#include "ui/ui_renderer.h"

#include <array>
#include <atomic>
#include <pthread.h>
#include <span>

namespace mariachii::ui {

// Alpha-weighted, sRGB-aware minification for menu textures.
UiBitmap FitArtwork(std::span<const uint8_t> rgba, uint32_t w, uint32_t h, uint32_t max_w, uint32_t max_h);

// Decoders own only their in-flight bitmaps. The menu thread owns the window,
// residency and GPU uploads, and commits each logo and background together.
class HomeImages {
public:
    HomeImages();
    ~HomeImages();
    HomeImages(const HomeImages&) = delete;
    HomeImages& operator=(const HomeImages&) = delete;

    struct Pair {
        int logo = -1, background = -1;
    };
    void Select(const TitleEntry& title, const MariachiiConfig& cfg, int& logo, int& background,
                std::span<const TitleEntry* const> neighbors = {});
    void Pump(UiRenderer& renderer, int& logo, int& background);
    Pair Card(const TitleEntry& entry) const;
    void Protect(Pair active, Pair outgoing) { protected_ = {active, outgoing}; }
    bool Pending() const { return pending_; }
    bool Warming() const { return warming_; }
    void Stop();

private:
    struct Key {
        std::string entry, logo, background;
        bool show_logo = false, show_background = false;
        bool operator==(const Key&) const = default;
    };
    struct Job {
        Key key;
        std::string archive;
        loader::DisplayImages embedded;
        explicit operator bool() const { return key.show_logo || key.show_background; }
    };
    struct Slot {
        Key key;
        uint64_t used = 0;
        Pair images;
    };
    struct Worker {
        HomeImages* owner = nullptr;
        pthread_t thread{};
        Job job;
        UiBitmap logo, background;
        std::atomic<bool> ready{false};
    };

    bool Start();
    void Run(Worker& worker);
    void Dispatch();
    void Active(int& logo, int& background);
    Slot* Lookup(const Key& key);
    bool Wanted(const Key& key) const;
    bool Retained(const Slot& slot) const;
    static UiBitmap Decode(const Job& job, bool logo);
    std::array<Slot, UiRenderer::kArtPairs> cache_{};
    std::array<Pair, 2> protected_{};
    std::array<Worker, 2> workers_{};
    std::vector<Job> window_;
    Key selected_;
    uint64_t clock_ = 0;
    size_t running_ = 0;
    pthread_mutex_t mutex_{};
    pthread_cond_t wake_{};
    bool pending_ = false, warming_ = false, quit_ = false;
};
} // namespace mariachii::ui
