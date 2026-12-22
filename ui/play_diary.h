// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <array>
#include <cstdint>
#include <ctime>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace mariachii::ui {

// Local civil dates, independent of daylight-saving days with 23 or 25 hours.
struct DiaryDate {
    int year = 1970, month = 1, day = 1;
    static DiaryDate Local(std::time_t time = std::time(nullptr));
    static DiaryDate From(int number);
    int Number() const { return (year * 100 + month) * 100 + day; }
    int Days() const;
    int FirstColumn() const; // Monday first
    bool Valid() const;
    DiaryDate Move(int days, int months = 0) const;
    bool operator==(const DiaryDate&) const = default;
};

class PlayDiary {
public:
    struct Entry {
        uint64_t key = 0;
        unsigned seconds = 0;
        bool discovered = false;
        unsigned longest = 0;
    };
    using Day = std::vector<Entry>;
    static constexpr auto kPath = "/data/mariachii/play-diary.txt";
    static uint64_t Key(uint64_t application, std::string_view fallback);
    const Day& On(DiaryDate date) const;
    static unsigned Total(const Day& day);
    void Favorite(uint64_t key, DiaryDate date);
    void Session(uint64_t key, std::time_t finished, uint64_t elapsed_seconds);
    bool Load(const char* path = kPath);
    bool Save(const char* path = kPath);
    bool Changed() const { return dirty_; }
    struct Activity {
        uint64_t seconds = 0;
        int first = 0, last = 0;
    };
    Activity History(uint64_t key) const;
    uint64_t Playtime() const { return total_; }
    struct Summary {
        uint64_t seconds = 0;
        unsigned longest = 0, days = 0, discoveries = 0;
        std::vector<std::pair<uint64_t, uint64_t>> games;
    };
    Summary Recap(int year, int month = 0) const;
private:
    void Add(int day, uint64_t key, unsigned seconds, bool discovered, unsigned longest = 0);
    std::map<uint64_t, Activity> history_;
    uint64_t total_ = 0;
    std::map<int, Day> days_;
    bool dirty_ = false, writable_ = true;
};
} // namespace mariachii::ui
