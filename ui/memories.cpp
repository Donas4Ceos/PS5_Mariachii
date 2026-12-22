// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "ui/memories.h"
#include "platform/file_status.h"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace mariachii::ui {
namespace {
std::string Xml(const std::string& text, size_t cap = 55) {
    std::string escaped;
    for (const unsigned char ch : text) {
        if ((ch & 0xc0) != 0x80 && !cap--) { escaped += "..."; break; }
        if (ch == '&') escaped += "&amp;";
        else if (ch == '<') escaped += "&lt;";
        else if (ch == '>') escaped += "&gt;";
        else if (ch >= 32) escaped += char(ch);
    }
    return escaped;
}
} // namespace

std::string Duration(uint64_t seconds, const InterfaceText& w) {
    if (!seconds) return std::string("0 ") + w.minutes;
    if (seconds < 60) return std::to_string(seconds) + " " + w.seconds;
    auto mins = std::to_string(seconds / 60 % 60) + " " + w.minutes;
    if (seconds < 3600) return mins;
    return std::to_string(seconds / 3600) + " " + w.hours + (seconds / 60 % 60 ? "  " + mins : "");
}

std::string MonthName(int month, const InterfaceText& w) {
    if (month < 1 || month > 12) return {};
    std::string_view names(w.months);
    while (month-- > 1) {
        const auto space = names.find(' ');
        if (space == std::string_view::npos) return {};
        names.remove_prefix(space + 1);
    }
    return std::string(names.substr(0, names.find(' ')));
}

std::vector<std::string> Genres(const std::string& list) {
    std::vector<std::string> genres;
    size_t start = 0;
    while (start < list.size()) {
        const auto split = list.find(" / ", start);
        genres.push_back(list.substr(start, split - start));
        if (split == std::string::npos) break;
        start = split + 3;
    }
    return genres;
}

unsigned Memories::Earned(uint64_t seconds) {
    return unsigned(std::upper_bound(kGoals.begin(), kGoals.end(), seconds) - kGoals.begin());
}

void Memories::Build(const PlayDiary& diary, const GameLibrary& games, const InterfaceText& w) {
    period = (annual ? "" : MonthName(date.month, w) + " ") + std::to_string(date.year);
    data = diary.Recap(date.year, annual ? 0 : date.month);
    std::map<uint64_t, const TitleEntry*> available;
    for (const auto& t : games.Entries()) available.emplace(PlayDiary::Key(t.program_id, t.id_key), &t);
    std::map<std::string, uint64_t> breakdown;
    top.clear();
    genre.clear();
    for (const auto& [id, time] : data.games) {
        const auto it = available.find(id);
        const auto* entry = it == available.end() ? nullptr : it->second;
        if (top.size() < 3) top.push_back({entry ? entry->title : w.diary_missing, time});
        if (entry) for (const auto& g : Genres(entry->details.genre)) breakdown[g] += time;
    }
    uint64_t most = 0;
    for (const auto& [name, time] : breakdown) if (time > most) { genre = name; most = time; }
}

// The exported card contains only these visible local statistics, with no ID, path,
// external image, font request or link. The USB copy is always an explicit action.
std::string Memories::Card(const MariachiiConfig& cfg) const {
    const auto& w = Words(cfg.interface_language);
    std::string svg = R"svg(<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1600 1000" width="1600" height="1000">
<defs>
<linearGradient id="sky" x2="0" y2="1"><stop stop-color="#102454"/><stop offset=".6" stop-color="#693c89"/><stop offset="1" stop-color="#f47467"/></linearGradient>
<g id="p"><path d="M-32 0H32V43Q26 55 16 46Q0 63 -16 46Q-26 55 -32 43Z"/>
<path d="M0 5L4 18L18 13L9 24L20 33L5 30L0 45L-5 30L-20 33L-9 24L-18 13L-4 18Z" fill="#172454"/></g>
<g id="flower" fill="#ffad33"><ellipse rx="18" ry="56"/><ellipse rx="18" ry="56" transform="rotate(45)"/><ellipse rx="18" ry="56" transform="rotate(90)"/><ellipse rx="18" ry="56" transform="rotate(135)"/><circle r="17" fill="#ef414f"/></g>
</defs>
<rect width="1600" height="1000" rx="48" fill="#fff6df"/>
<rect x="27" y="27" width="1546" height="946" rx="32" fill="url(#sky)"/>
<path d="M30 48Q800 166 1570 48" fill="none" stroke="#ffc862" stroke-width="3"/>
<path d="M28 800L185 728 397 827 591 753 845 835 993 761 1110 825 1383 695 1572 805V935Q1572 973 1534 973H66Q28 973 28 935Z" fill="#162853"/>
<rect x="176" y="437" width="1248" height="324" rx="40" fill="#fff6df"/>
<path d="M1006 485V716" stroke="#562e59" stroke-width="2" opacity=".19"/>
<path d="M63 770Q92 606 155 583M1458 787Q1445 631 1540 539" stroke="#4dbb9f" stroke-width="17" fill="none"/>
<use href="#flower" x="90" y="719"/><use href="#flower" x="129" y="606"/><use href="#flower" x="1457" y="683"/><use href="#flower" x="1510" y="604"/>
<path d="M1364 178a70 70 0 1 1-57 86A64 64 0 0 0 1364 178" fill="#ffca60"/>
<g font-family="system-ui, sans-serif" fill="#fff6df">)svg";
    for (int i = 0; i < 18; ++i) {
        const char* colors[]{"#fa4164","#ffb341","#15c4ba","#fb7c49"};
        const int x = 86 + i * 84;
        const int y = 107 - (x - 800) * (x - 800) / 10000;
        svg += "<use href=\"#p\" x=\"" + std::to_string(x) + "\" y=\"" + std::to_string(y) +
               "\" fill=\"" + colors[i % 4] + "\"/>";
    }
    auto text = [&](int x, int y, int size, const std::string& value, bool highlight = false,
                    const char* align = "start", size_t cap = 55) {
        // Bound a translated label by its available column. Wide glyphs take
        // more space than Latin letters even in the same nominal font size.
        const bool onPaper = y >= 437 && y <= 761;
        const char* color = onPaper ? (highlight ? "#73415c" : "#202247")
                                    : (highlight ? "#ffce65" : "#fff6df");
        const int room = x == 302 ? 447 : x == 951 ? 176 : x == 1057 ? 313 : x == 800 ? 1174 : 714;
        float cells = 0;
        size_t count = 0;
        for (const auto ch : value) {
            const auto b = static_cast<unsigned char>(ch);
            if ((b & 0xc0) == 0x80) continue;
            if (count++ >= cap) { cells += 1.4f; break; }
            cells += b >= 0xe0 ? 1.01f : b == ' ' ? .34f : .68f;
        }
        size = std::min(size, int(room / std::max(1.f, cells)));
        svg += "<text x=\"" + std::to_string(x) + "\" y=\"" + std::to_string(y) + "\" text-anchor=\"" +
               align + "\" font-weight=\"700\" font-size=\"" + std::to_string(size) +
               "\" fill=\"" + color + "\">" + Xml(value, cap) + "</text>";
    };
    text(800, 233, 31, "Mariachii   /   " + std::string(w.memories), true, "middle");
    text(800, 334, 78, period, false, "middle");
    text(800, 401, 36, cfg.player + "   ·   " + Duration(data.seconds, w), true, "middle");
    text(238, 495, 26, w.most_played, true);
    for (size_t i = 0; i < top.size(); ++i) {
        const int y = 559 + int(i) * 75;
        svg += "<circle cx=\"259\" cy=\"" + std::to_string(y - 10) + "\" r=\"24\" fill=\"#ffc555\"/>";
        text(259, y - 1, 24, std::to_string(i + 1), false, "middle");
        text(302, y, 30, top[i].title, false, "start", 25);
        text(951, y, 26, Duration(top[i].seconds, w), false, "end");
    }
    text(1057, 492, 23, w.discoveries, true);
    text(1057, 540, 38, std::to_string(data.discoveries));
    text(1057, 609, 23, w.longest, true);
    text(1057, 660, 34, data.longest ? Duration(data.longest, w) : "—");
    text(800, 865, 32, std::string(w.played_days) + "   " + std::to_string(data.days) +
         (genre.empty() ? "" : "      ·      " + std::string(w.genre) + "   " + genre), false, "middle");
    text(800, 925, 23, std::string(w.milestone) + "   " + std::to_string(Earned(data.seconds)) + " / 6",
         true, "middle");
    return svg + "</g></svg>\n";
}

SaveStore::Result Memories::Export(const std::string& svg, const std::string& mounts) {
    using Result = SaveStore::Result;
    const auto root = SaveStore::UsbRoot(mounts);
    if (root.empty()) return Result::NoUsb;
    const auto parent = root + "/mariachii", folder = parent + "/memories";
    for (const auto& path : {parent, folder}) {
        struct stat st{};
        if ((::mkdir(path.c_str(), 0755) && errno != EEXIST) || platform::StatNoFollow(path.c_str(), &st) ||
            !S_ISDIR(st.st_mode)) return Result::IoError;
    }
    const auto stem = folder + "/Mariachii-" + std::to_string(std::time(nullptr));
    for (int i = 0; i < 100; ++i) {
        const auto path = stem + "-" + std::to_string(i) + ".svg";
        const int fd = ::open(path.c_str(), O_CREAT | O_EXCL | O_WRONLY, 0644);
        if (fd < 0 && errno == EEXIST) continue;
        if (fd < 0) break;
        size_t pos = 0;
        while (pos < svg.size()) {
            const auto n = ::write(fd, svg.data() + pos, svg.size() - pos);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) break;
            pos += size_t(n);
        }
        const bool ok = pos == svg.size() && ::fsync(fd) == 0;
        if (::close(fd) == 0 && ok) return Result::Ok;
        ::unlink(path.c_str());
        break;
    }
    return Result::IoError;
}

} // namespace mariachii::ui
