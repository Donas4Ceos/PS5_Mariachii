// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "ui/home_images.h"
#include "ui/assets.h"
#include "platform/ps5/log.h"

#include <algorithm>
#include <cmath>
#include <utility>
#include <stb_image.h>
#define STB_IMAGE_RESIZE_STATIC
#define STB_IMAGE_RESIZE_IMPLEMENTATION
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#include <stb_image_resize.h>
#pragma GCC diagnostic pop

namespace mariachii::ui {
HomeImages::HomeImages() {
    pthread_mutexattr_t attr;
    pthread_mutexattr_init(&attr);
    pthread_mutexattr_setprotocol(&attr, PTHREAD_PRIO_INHERIT);
    pthread_mutex_init(&mutex_, &attr);
    pthread_mutexattr_destroy(&attr);
    pthread_cond_init(&wake_, nullptr);
}

HomeImages::~HomeImages() {
    Stop();
    pthread_cond_destroy(&wake_);
    pthread_mutex_destroy(&mutex_);
}

bool HomeImages::Start() {
    if (running_) return true;
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, 2u << 20);
    for (auto& worker : workers_) {
        worker.owner = this;
        if (pthread_create(&worker.thread, &attr, [](void* p) -> void* {
                auto& w = *static_cast<Worker*>(p);
                w.owner->Run(w);
                return nullptr;
            }, &worker))
            break;
        ++running_;
    }
    pthread_attr_destroy(&attr);
    if (!running_) platform::Log("ui_art: could not start image decoder");
    return running_ != 0;
}

void HomeImages::Stop() {
    if (running_) {
        pthread_mutex_lock(&mutex_);
        quit_ = true;
        pthread_cond_broadcast(&wake_);
        pthread_mutex_unlock(&mutex_);
        for (size_t i = 0; i < running_; ++i) {
            auto& w = workers_[i];
            pthread_join(w.thread, nullptr);
            w.ready.store(false);
            w.job = {};
            w.logo = w.background = {};
        }
    }
    running_ = 0;
    quit_ = pending_ = warming_ = false;
    selected_ = {};
    cache_ = {};
    protected_ = {};
    window_.clear();
}

HomeImages::Slot* HomeImages::Lookup(const Key& key) {
    for (auto& slot : cache_)
        if (slot.used && slot.key == key) return &slot;
    return nullptr;
}

bool HomeImages::Wanted(const Key& key) const {
    return std::any_of(window_.begin(), window_.end(), [&](const Job& job) { return job.key == key; });
}

bool HomeImages::Retained(const Slot& slot) const {
    return std::any_of(protected_.begin(), protected_.end(), [&](const Pair& p) {
        return (p.logo >= 0 && p.logo == slot.images.logo) ||
               (p.background >= 0 && p.background == slot.images.background);
    });
}

HomeImages::Pair HomeImages::Card(const TitleEntry& entry) const {
    for (const auto& slot : cache_)
        if (slot.used && slot.key.entry == entry.id_key && Wanted(slot.key)) return slot.images;
    return {};
}

void HomeImages::Active(int& logo, int& background) {
    auto* slot = Lookup(selected_);
    pending_ = running_ && !slot && (selected_.show_logo || selected_.show_background);
    logo = slot ? slot->images.logo : -1;
    background = slot ? slot->images.background : -1;
}

void HomeImages::Select(const TitleEntry& title, const MariachiiConfig& cfg, int& logo, int& background,
                        std::span<const TitleEntry* const> neighbors) {
    window_.clear();
    auto add = [&](const TitleEntry& t) {
        const bool wheel = cfg.show_logos && (t.embedded.logo || !t.Logo().empty());
        const bool art = cfg.background_art && (t.embedded.background || !t.Background().empty());
        Key k{t.id_key, t.Logo(), t.Background(), wheel, art};
        if (&t == &title) selected_ = k;
        if ((!wheel && !art) || Wanted(k) || window_.size() == cache_.size()) return;
        if (auto* slot = Lookup(k)) slot->used = ++clock_;
        auto embedded = t.embedded;
        if (!t.selected_logo.empty()) embedded.logo = {};
        if (!t.selected_background.empty()) embedded.background = {};
        window_.push_back({std::move(k), t.image_archive, embedded});
    };
    add(title);
    for (const auto* entry : neighbors)
        if (entry && entry != &title) add(*entry);
    // A visible scene already in the new window costs no extra slot. Only
    // reserve space for pinned pairs outside it. Never evict a fading scene.
    if (window_.size() > UiRenderer::kArtWindow) {
        size_t pinned = 0;
        for (const auto& slot : cache_) if (Retained(slot) && !Wanted(slot.key)) ++pinned;
        while (window_.size() + pinned > cache_.size()) {
            auto* slot = Lookup(window_.back().key);
            if (slot && Retained(*slot)) ++pinned;
            window_.pop_back();
        }
    }
    Dispatch();
    Active(logo, background);
}

// Reordering the window never cancels an in-flight neighbor that just became
// selected. A decoder can have at most one outstanding result.
void HomeImages::Dispatch() {
    warming_ = false;
    if (window_.empty() || !Start()) return;
    pthread_mutex_lock(&mutex_);
    bool wake = false;
    for (const auto& job : window_) {
        if (Lookup(job.key)) continue;
        warming_ = true;
        Worker* free = nullptr;
        bool assigned = false;
        for (size_t i = 0; i < running_; ++i) {
            auto& w = workers_[i];
            if (!w.job) free = &w;
            else if (w.job.key == job.key) assigned = true;
        }
        if (!free) break;
        if (!assigned) {
            free->job = job;
            wake = true;
        }
    }
    if (wake) pthread_cond_broadcast(&wake_);
    pthread_mutex_unlock(&mutex_);
}

UiBitmap HomeImages::Decode(const Job& job, bool logo) {
    const auto& part = logo ? job.embedded.logo : job.embedded.background;
    const auto& path = logo ? job.key.logo : job.key.background;
    auto bytes = GameLibrary::ReadArtwork(job.archive, part, path);
    if (bytes.empty() || bytes.size() > (16u << 20)) return {};
    const int n = static_cast<int>(bytes.size());
    int w = 0, h = 0, c = 0;
    if (!stbi_info_from_memory(bytes.data(), n, &w, &h, &c) || !ValidImageDimensions(w, h))
        return {};
    auto* source = stbi_load_from_memory(bytes.data(), n, &w, &h, &c, 4);
    if (!source) return {};
    if (!ValidImageDimensions(w, h)) {
        stbi_image_free(source);
        return {};
    }
    auto result = FitArtwork({source, size_t(w) * h * 4}, w, h, logo ? 856 : 2048, logo ? 294 : 2048);
    stbi_image_free(source);
    return result;
}

UiBitmap FitArtwork(std::span<const uint8_t> rgba, uint32_t w, uint32_t h, uint32_t max_w, uint32_t max_h) {
    if (!ValidImageDimensions(w, h) || !max_w || !max_h || rgba.size() != size_t(w) * h * 4) return {};
    const float scale = std::min({1.f, float(max_w) / w, float(max_h) / h});
    UiBitmap result;
    result.w = std::max(1l, std::lround(w * scale));
    result.h = std::max(1l, std::lround(h * scale));
    const auto size = static_cast<size_t>(result.w) * result.h * 4;
    if (scale >= 1.f) result.rgba.assign(rgba.begin(), rgba.end());
    else {
        result.rgba.resize(size);
        if (!stbir_resize_uint8_generic(rgba.data(), w, h, 0, result.rgba.data(), result.w, result.h, 0, 4, 3, 0,
                                        STBIR_EDGE_CLAMP, STBIR_FILTER_MITCHELL, STBIR_COLORSPACE_SRGB,
                                        nullptr))
            result = {};
    }
    return result;
}

void HomeImages::Run(Worker& worker) {
    pthread_mutex_lock(&mutex_);
    for (;;) {
        while (!quit_ && (!worker.job || worker.ready.load(std::memory_order_relaxed)))
            pthread_cond_wait(&wake_, &mutex_);
        if (quit_) break;
        pthread_mutex_unlock(&mutex_);
        const auto& job = worker.job;
        if (job.key.show_logo) worker.logo = Decode(job, true);
        if (job.key.show_background) worker.background = Decode(job, false);
        pthread_mutex_lock(&mutex_);
        worker.ready.store(true, std::memory_order_release);
    }
    pthread_mutex_unlock(&mutex_);
}

void HomeImages::Pump(UiRenderer& renderer, int& logo, int& background) {
    if (!warming_) return;
    Worker* done = nullptr;
    for (size_t i = 0; i < running_; ++i) {
        auto& w = workers_[i];
        if (!w.ready.load(std::memory_order_acquire)) continue;
        if (!done || w.job.key == selected_) done = &w;
    }
    if (!done) return;

    pthread_mutex_lock(&mutex_);
    auto job = std::exchange(done->job, Job{});
    auto wheel = std::exchange(done->logo, UiBitmap{});
    auto art = std::exchange(done->background, UiBitmap{});
    done->ready.store(false, std::memory_order_relaxed);
    pthread_mutex_unlock(&mutex_);

    // Never evict a visible or soon-to-be-visible game to satisfy read-ahead.
    // Limit the upload to one pair per frame even if both workers just finished.
    if (Wanted(job.key)) {
        Slot* victim = nullptr;
        for (auto& slot : cache_) {
            if (!slot.used) {
                victim = &slot;
                break;
            }
            if (!Retained(slot) && !Wanted(slot.key) && (!victim || slot.used < victim->used)) victim = &slot;
        }
        if (victim) {
            const int offset = static_cast<int>(victim - cache_.data()) * 2;
            auto upload = [&](int id, const UiBitmap& image) { return renderer.UploadArtwork(id, image) ? id : -1; };
            Pair result{upload(UiRenderer::kWheel - offset, wheel), upload(UiRenderer::kHero - offset, art)};
            *victim = {std::move(job.key), ++clock_, result};
        }
    }
    Dispatch();
    Active(logo, background);
}
} // namespace mariachii::ui
