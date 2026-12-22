// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "ui/application_titles.h"
#include "ui/assets.h"

#include <zlib.h>
#include <cstdio>
#include <charconv>
#include <cstring>
#include <string_view>
#include <vector>

namespace mariachii::ui {
namespace {
using View = std::string_view;
constexpr View kMagic = "MAPP01\n";
constexpr size_t kMaxEntries = 32000;

View Trim(View s) {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) s.remove_prefix(1);
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r')) s.remove_suffix(1);
    return s;
}

} // namespace

bool ApplicationTitles::ParseId(std::string_view s, uint64_t& id) {
    if (s.size() != 16) return false;
    const auto end = s.data() + s.size();
    const auto r = std::from_chars(s.data(), end, id, 16);
    return r.ec == std::errc{} && r.ptr == end && id;
}

bool ApplicationTitles::ValidName(std::string_view name) {
    if (name.empty() || name.size() > 512 || name.find_first_of("<>[]{}|") != View::npos) return false;
    for (size_t i = 0; i < name.size();) {
        const auto c = static_cast<uint8_t>(name[i++]);
        if (c < 32 || c == 127) return false;
        if (c < 128) continue;
        if (c < 0xc2 || c > 0xf4) return false;
        const unsigned left = c < 0xe0 ? 1 : c < 0xf0 ? 2 : 3;
        if (name.size() - i < left) return false;
        const auto lead = static_cast<uint8_t>(name[i]);
        if ((c == 0xe0 && lead < 0xa0) || (c == 0xed && lead >= 0xa0) ||
            (c == 0xf0 && lead < 0x90) || (c == 0xf4 && lead >= 0x90))
            return false;
        for (unsigned j = 0; j < left; ++j)
            if ((name[i++] & 0xc0) != 0x80) return false;
    }
    return true;
}

namespace {
View Line(View& src) {
    const auto end = src.find('\n');
    const auto line = src.substr(0, end);
    src.remove_prefix(end == View::npos ? src.size() : end + 1);
    return line;
}

uint32_t Checksum(View content) {
    return crc32(0, reinterpret_cast<const Bytef*>(content.data()), static_cast<uInt>(content.size()));
}
} // namespace

bool ApplicationTitles::Import(const std::string& path) {
    std::vector<uint8_t> data;
    if (!ReadBytes(path.c_str(), data, kDownloadLimit)) return false;
    View src(reinterpret_cast<const char*>(data.data()), data.size());
    decltype(names_) next;
    bool table = false, titles = false, closed = false;
    while (!src.empty()) {
        View line = Trim(Line(src));
        if (line.starts_with("{|")) {
            table = true;
            titles = false;
        } else if (line == "|}") {
            closed |= titles;
            table = titles = false;
        } else if (table && line.starts_with("!")) {
            titles = line.find("ApplicationId") != View::npos && line.find("Description") != View::npos;
        } else if (titles && line.starts_with("| ")) {
            line.remove_prefix(1);
            const auto first = line.find("||");
            uint64_t id = 0;
            if (first == View::npos || !ParseId(Trim(line.substr(0, first)), id)) continue;
            line.remove_prefix(first + 2);
            const auto end = line.find("||");
            if (end == View::npos) continue;
            auto name = Trim(line.substr(0, end));
            // A link can have a separate display label. Never follow links from the table.
            if (name.starts_with("[[") && name.ends_with("]]")) {
                name = name.substr(2, name.size() - 4);
                const auto bar = name.rfind('|');
                if (bar != View::npos) name.remove_prefix(bar + 1);
                name = Trim(name);
            }
            if (!ValidName(name) || name == "Unknown" || name == "TBD") continue;
            auto [it, added] = next.try_emplace(id, name);
            if (!added && it->second != name) it->second.clear();
            if (next.size() > kMaxEntries) return false;
        }
    }
    std::erase_if(next, [](const auto& pair) { return pair.second.empty(); });
    if (table || !closed || next.empty()) return false;
    names_.swap(next);
    return true;
}

bool ApplicationTitles::Save(const std::string& path) const {
    if (names_.empty()) return false;
    std::string data(kMagic);
    for (const auto& [id, name] : names_) {
        char key[18]{};
        std::snprintf(key, sizeof(key), "%016llx\t", static_cast<unsigned long long>(id));
        data += key;
        data += name;
        data += '\n';
    }
    const auto sum = Checksum(data);
    data.append(reinterpret_cast<const char*>(&sum), sizeof(sum));
    if (data.size() > kIndexLimit) return false;
    const auto temp = path + ".part";
    FILE* out = std::fopen(temp.c_str(), "wb");
    if (!out) return false;
    const bool written = std::fwrite(data.data(), 1, data.size(), out) == data.size();
    if (std::fclose(out) == 0 && written && !std::rename(temp.c_str(), path.c_str())) return true;
    std::remove(temp.c_str());
    return false;
}

bool ApplicationTitles::Load(const std::string& path) {
    std::vector<uint8_t> data;
    if (!ReadBytes(path.c_str(), data, kIndexLimit) || data.size() <= kMagic.size() + 4) return false;
    View src(reinterpret_cast<const char*>(data.data()), data.size() - 4);
    uint32_t expected = 0;
    std::memcpy(&expected, data.data() + src.size(), sizeof(expected));
    if (!src.starts_with(kMagic) || expected != Checksum(src)) return false;
    src.remove_prefix(kMagic.size());
    decltype(names_) next;
    while (!src.empty()) {
        const auto row = Line(src);
        uint64_t id = 0;
        if (next.size() == kMaxEntries || row.size() < 18 || row[16] != '\t' ||
            !ParseId(row.substr(0, 16), id) || !ValidName(row.substr(17)) ||
            !next.try_emplace(id, row.substr(17)).second)
            return false;
    }
    if (next.empty()) return false;
    names_.swap(next);
    return true;
}

const std::string* ApplicationTitles::Find(uint64_t id) const {
    if (!id) return nullptr;
    auto it = names_.find(id);
    if (it == names_.end() && (id & 0xfff) == 0x800) it = names_.find(id - 0x800);
    return it == names_.end() ? nullptr : &it->second;
}

const std::string* ApplicationTitles::FindApplication(uint64_t id) const {
    if (const auto* exact = Find(id)) return exact;

    // Invert the loader's edition mapping for display only. The public list
    // can use either parent's ID for program 1. Exclude the add-on range.
    const auto offset = id & 0x1fff;
    if ((id >> 56) != 0x04 || (offset != 1 && offset != 0x801)) return nullptr;
    if (offset == 0x801) {
        if (const auto* program = Find(id - 0x800)) return program;
    }
    const auto base = id - offset;
    const auto* native = Find(base);
    const auto* legacy = Find((base & 0x00ffffffffffffffULL) | 0x0100000000000000ULL);
    if (native && legacy && *native != *legacy) return nullptr;
    return native ? native : legacy;
}
} // namespace mariachii::ui
