// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "ui/play_diary.h"
#include "ui/avatars.h"
#include "ui/ui_renderer.h"

#include <atomic>
#include <optional>
#include <pthread.h>
#include <string_view>

namespace mariachii::ui {
class ArtworkTransport;
struct MariachiiConfig;

struct EventCalendar {
    unsigned start = 0, end = 0;
    bool Christmas(DiaryDate date) const {
        const unsigned day = date.month * 100 + date.day;
        if (!start || !end || !date.Valid()) return false;
        return start <= end ? start <= day && day <= end : day >= start || day <= end;
    }
};

struct EventPack {
    EventCalendar calendar;
    std::array<UiBitmap, kFriendsList.size()> portraits;
    UiBitmap christmas;
};

// A signed manifest selects the immutable files. Only the menu thread can
// assign a texture or grant a reward to the current player.
class EventService {
public:
    static constexpr std::string_view kBase = "https://mihawk-99.github.io/Mariachii-Events/v1/";
    static const char* AllowedHost(std::string_view url);
    explicit EventService(ArtworkTransport* source = nullptr) : source_(source) {}
    ~EventService() { Stop(); }
    EventService(const EventService&) = delete;
    EventService& operator=(const EventService&) = delete;

    std::optional<EventPack> Load(const std::string& root);
    std::optional<EventPack> Update(const MariachiiConfig& cfg, float now);
    void Stop();
    bool Running() const { return started_; }

private:
    bool Refresh();
    ArtworkTransport* source_;
    std::string dir_;
    pthread_t worker_{};
    std::atomic<bool> cancel_{false}, done_{false};
    bool started_ = false, valid_ = false, success_ = false;
    float retry_at_ = 0;
    std::optional<EventPack> incoming_;
};
} // namespace mariachii::ui
