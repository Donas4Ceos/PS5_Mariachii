// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "ui/play_diary.h"
#include "platform/file_status.h"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <sys/stat.h>

namespace mariachii::ui {
DiaryDate DiaryDate::Local(std::time_t t) {
    std::tm fields{};
    if (!localtime_r(&t, &fields)) return {};
    return {fields.tm_year + 1900, fields.tm_mon + 1, fields.tm_mday};
}

DiaryDate DiaryDate::From(int n) {
    return {n / 10000, n / 100 % 100, n % 100};
}

int DiaryDate::Days() const {
    static constexpr int lengths[]{31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
    if (month < 1 || month > 12) return 0;
    return lengths[month - 1] + (month == 2 && year % 4 == 0 && (year % 100 != 0 || year % 400 == 0));
}

bool DiaryDate::Valid() const {
    return year >= 1970 && year <= 9999 && day >= 1 && day <= Days();
}

int DiaryDate::FirstColumn() const {
    const int prior = year - 1;
    int count = prior * 365 + prior / 4 - prior / 100 + prior / 400;
    for (int m = 1; m < month; ++m) count += DiaryDate{year, m, 1}.Days();
    return count % 7;
}

DiaryDate DiaryDate::Move(int days, int months) const {
    int total = std::clamp(year * 12 + month - 1 + months, 1970 * 12, 10000 * 12 - 1);
    DiaryDate result{total / 12, total % 12 + 1, day};
    result.day = std::min(result.day, result.Days()) + days;
    while (result.day < 1) {
        if (--result.month == 0) { result.month = 12; --result.year; }
        result.day += result.Days();
    }
    while (result.day > result.Days()) {
        result.day -= result.Days();
        if (++result.month == 13) { result.month = 1; ++result.year; }
    }
    return result.Valid() ? result : *this;
}

uint64_t PlayDiary::Key(uint64_t app, std::string_view fallback) {
    // No file paths or translated game names in the activity log.
    uint64_t hash = 14695981039346656037ull;
    if (app) {
        for (int i = 0; i < 8; ++i) hash = (hash ^ ((app >> (8 * i)) & 255u)) * 1099511628211ull;
    } else {
        for (unsigned char c : fallback) hash = (hash ^ c) * 1099511628211ull;
    }
    return hash;
}

const PlayDiary::Day& PlayDiary::On(DiaryDate date) const {
    static const Day empty;
    const auto found = days_.find(date.Number());
    return found == days_.end() ? empty : found->second;
}

unsigned PlayDiary::Total(const Day& day) {
    unsigned sum = 0;
    for (const auto& game : day) sum += game.seconds;
    return sum;
}

void PlayDiary::Add(int day, uint64_t key, unsigned seconds, bool discovered, unsigned longest) {
    auto& items = days_[day];
    auto row = std::find_if(items.begin(), items.end(), [&](const Entry& e) { return e.key == key; });
    if (row == items.end()) {
        items.push_back({key});
        row = items.end() - 1;
    }
    if (seconds || (discovered && !row->discovered)) dirty_ = true;
    const unsigned delta = std::min(90000u - row->seconds, seconds);
    row->seconds += delta;
    row->discovered |= discovered;
    row->longest = std::max(row->longest, longest);
    if (delta) {
        auto& all = history_[key];
        all.seconds += delta;
        all.first = all.first ? std::min(all.first, day) : day;
        all.last = std::max(all.last, day);
        total_ += delta;
    }
}

PlayDiary::Activity PlayDiary::History(uint64_t key) const {
    const auto found = history_.find(key);
    return found == history_.end() ? Activity{} : found->second;
}

PlayDiary::Summary PlayDiary::Recap(int year, int month) const {
    Summary result;
    if (year < 1970 || year > 9999 || month < 0 || month > 12) return result;
    std::map<uint64_t, uint64_t> played;
    const auto first = year * 10000 + (month ? month : 1) * 100 + 1;
    const auto last = year * 10000 + (month ? month : 12) * 100 + 31;
    for (auto it = days_.lower_bound(first); it != days_.end() && it->first <= last; ++it) {
        bool active = false;
        for (const auto& item : it->second) {
            if (!item.seconds) continue;
            active = true;
            played[item.key] += item.seconds;
            result.seconds += item.seconds;
            result.longest = std::max(result.longest, item.longest);
            result.discoveries += History(item.key).first == it->first;
        }
        if (active) ++result.days;
    }
    result.games.assign(played.begin(), played.end());
    std::stable_sort(result.games.begin(), result.games.end(), [](auto a, auto b) { return a.second > b.second; });
    return result;
}

void PlayDiary::Favorite(uint64_t key, DiaryDate date) {
    if (date.Valid()) Add(date.Number(), key, 0, true);
}

void PlayDiary::Session(uint64_t key, std::time_t finished, uint64_t seconds) {
    // Split at local midnight. Use monotonic elapsed time for the total.
    if (!seconds || seconds > 366ull * 86400 || finished < static_cast<std::time_t>(seconds)) return;
    auto start = finished - static_cast<std::time_t>(seconds);
    // Charge the single-session record to its start date, even across midnight.
    unsigned longest = static_cast<unsigned>(seconds);
    while (start < finished) {
        const auto day = DiaryDate::Local(start);
        if (!day.Valid()) return;
        std::tm next{};
        next.tm_year = day.year - 1900;
        next.tm_mon = day.month - 1;
        next.tm_mday = day.day + 1;
        next.tm_isdst = -1;
        const auto end = std::min(std::mktime(&next), finished);
        if (end <= start) return;
        Add(day.Number(), key, static_cast<unsigned>(end - start), false, longest);
        longest = 0;
        start = end;
    }
}

bool PlayDiary::Load(const char* path) {
    days_.clear();
    history_.clear();
    total_ = 0;
    dirty_ = false;
    struct stat st{};
    if (platform::StatNoFollow(path, &st) != 0) return writable_ = errno == ENOENT;
    if (!S_ISREG(st.st_mode)) return writable_ = false;
    FILE* file = std::fopen(path, "rb");
    if (!file) return writable_ = false;
    char line[100]{};
    const bool header = std::fgets(line, sizeof(line), file) != nullptr;
    const bool legacy = header && !std::strcmp(line, "Mariachii Diary 1\n");
    writable_ = legacy || (header && !std::strcmp(line, "Mariachii Diary 2\n"));
    unsigned count = 0;
    while (writable_ && std::fgets(line, sizeof(line), file)) {
        int date = 0;
        unsigned seconds = 0, fav = 0;
        unsigned long long key = 0;
        char extra;
        unsigned longest = 0;
        const bool parsed = legacy
            ? std::sscanf(line, "%8d %16llx %5u %1u %c", &date, &key, &seconds, &fav, &extra) == 4
            : std::sscanf(line, "%8d %16llx %5u %1u %8u %c", &date, &key, &seconds, &fav, &longest, &extra) == 5;
        if (++count > 100000 || !parsed || longest > 366u * 86400 ||
            !DiaryDate::From(date).Valid() || seconds > 90000 || fav > 1 || (!fav && !seconds)) {
            writable_ = false;
            break;
        }
        Add(date, key, seconds, fav != 0, longest);
    }
    if (std::ferror(file)) writable_ = false;
    std::fclose(file);
    dirty_ = false;
    return writable_;
}

bool PlayDiary::Save(const char* path) {
    if (!writable_) return false;
    if (!dirty_) return true;
    const auto tmp = std::string(path) + ".new";
    FILE* file = std::fopen(tmp.c_str(), "wb");
    if (!file) return false;
    bool ok = std::fputs("Mariachii Diary 2\n", file) >= 0;
    for (const auto& [date, day] : days_) {
        for (const auto& item : day) {
            ok &= std::fprintf(file, "%08d %016llx %u %u %u\n", date, static_cast<unsigned long long>(item.key),
                              item.seconds, unsigned(item.discovered), item.longest) > 0;
        }
    }
    if (std::fclose(file) || !ok || std::rename(tmp.c_str(), path)) {
        std::remove(tmp.c_str());
        return false;
    }
    dirty_ = false;
    return true;
}
} // namespace mariachii::ui
