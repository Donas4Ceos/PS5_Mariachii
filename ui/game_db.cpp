// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "ui/game_db.h"
#include "ui/artwork_catalog.h"
#include "ui/assets.h"

#include <charconv>
#include <cstring>
#include <zlib.h>

namespace mariachii::ui {
namespace {
bool InternalName(const std::string& title, const std::string& listed) {
    const auto key = ArtworkCatalog::Normalize(title);
    if (key.size() < 4 || key == "application" || key == "unknown") return true;
    if (title.find(' ') != std::string::npos || listed.empty()) return false;
    const auto name = ArtworkCatalog::Normalize(listed);
    return key == name + "game" || (key == name && listed.find(' ') != std::string::npos);
}
} // namespace

const std::string* GameNames::Translation(unsigned lang) const {
    // A tagged name can be a single character. Only untagged build labels
    // need the internal-name heuristic used for artwork matching.
    if (const auto* n = loader::NameIn(embedded, lang)) return n;
    if (const auto* n = loader::NameIn(offline, lang)) return n;
    // Never feed a name match back into the English catalog identity.
    if (lang > 1 && lang < loader::kLanguageCount) return loader::NameIn(supplemental, lang);
    return nullptr;
}

std::string GameNames::CatalogName() const {
    // Preserve usable package names. A generic build label can be replaced
    // by an exact ID match even if the file has a convincing display name.
    if (!InternalName(original, listed)) return original;
    if (!listed.empty()) return listed;
    for (unsigned lang : {0u, 1u, loader::kNeutralLanguage}) {
        if (const auto* name = Translation(lang)) return *name;
    }
    return original;
}

std::string GameNames::Display(unsigned language) const {
    const unsigned lang = loader::SafeLanguage(language);
    const auto base = CatalogName();
    for (unsigned choice : {lang, unsigned(loader::kTitleLanguages[lang].related)}) {
        // Untagged package names are the existing English Home default.
        if (!choice && embedded.empty() && !base.empty() && base == original &&
            !InternalName(original, listed)) return base;
        if (const auto* name = Translation(choice)) return *name;
    }
    if (!base.empty()) return base;
    if (!embedded.empty()) return embedded.front().name;
    if (!offline.empty()) return offline.front().name;
    return {};
}

bool GameDB::LoadSeed() {
    std::vector<uint8_t> data;
    return ReadAsset("gamedb.cc0", data) && ParseSeed(data);
}

bool GameDB::ParseSeed(std::span<const uint8_t> data) {
    constexpr size_t limit = 8u << 20;
    if (data.size() <= 12 || data.size() > limit || std::memcmp(data.data(), "MGDBCC02", 8)) return false;
    uint32_t size;
    std::memcpy(&size, data.data() + 8, sizeof(size));
    if (!size || size > limit) return false;
    std::string plain(size, '\0');
    uLongf actual = size;
    uLong consumed = data.size() - 12;
    if (uncompress2(reinterpret_cast<Bytef*>(plain.data()), &actual, data.data() + 12, &consumed) != Z_OK ||
        actual != size || consumed != data.size() - 12 || plain.back() != '\n') return false;
    std::string_view input = plain;
    decltype(records_) next, works;
    while (!input.empty()) {
        const auto end = input.find('\n');
        const auto line = input.substr(0, end);
        if (end == std::string_view::npos || line.size() < 21 || line[16] != '\t') return false;
        input.remove_prefix(end + 1);
        const auto split = line.find('\t', 17);
        uint64_t id = 0;
        if (split == std::string_view::npos) return false;
        const bool work = line.front() == 'Q';
        if (work) {
            const auto result = std::from_chars(line.data() + 1, line.data() + 16, id);
            if (!id || result.ec != std::errc{} || result.ptr != line.data() + 16) return false;
        } else if (!ApplicationTitles::ParseId(line.substr(0, 16), id)) return false;
        const auto tag = loader::LanguageTag(line.substr(17, split - 17));
        const auto name = line.substr(split + 1);
        if (tag == loader::kUnknownLanguage || !ApplicationTitles::ValidName(name)) return false;
        auto& labels = (work ? works : next)[id];
        if (next.size() + works.size() > 32000 || loader::NameIn(labels, tag)) return false;
        labels.push_back({tag, std::string(name)});
    }
    if (next.empty()) return false;
    decltype(by_name_) by_name;
    for (const auto& [key, labels] : works) {
        for (const unsigned language : {0u, 1u, loader::kNeutralLanguage}) {
            const auto* label = loader::NameIn(labels, language);
            if (!label) continue;
            auto name = ArtworkCatalog::Normalize(*label);
            if (name.size() < 5) continue;
            auto [it, added] = by_name.try_emplace(std::move(name), key);
            if (!added && it->second != key) it->second = 0;
        }
    }
    by_name_.swap(by_name);
    works_.swap(works);
    records_.swap(next);
    return true;
}

void GameDB::ReadLocal(const std::string& dir) {
    LoadSeed();
    applications_ = {};
    applications_.Load(dir + "/applications.idx");
}

void GameDB::Resolve(uint64_t id, GameNames& names) const {
    if (!id) return;
    auto it = records_.find(id);
    if (it == records_.end() && (id & 0xfff) == 0x800) it = records_.find(id - 0x800);
    if (it != records_.end()) names.offline = it->second;
    if (const auto* fallback = applications_.FindApplication(id)) names.listed = *fallback;
    MatchLabels(names);
}

void GameDB::MatchLabels(GameNames& names) const {
    // Use the entire title from the ID list or actual package metadata.
    // Never remove edition words, try substrings or use a path as a key.
    names.supplemental.clear();
    const auto& source = names.listed.empty() ? names.original : names.listed;
    const auto match = by_name_.find(ArtworkCatalog::Normalize(source));
    if (match == by_name_.end() || !match->second) return;
    const auto work = works_.find(match->second);
    if (work != works_.end()) names.supplemental = work->second;
}

} // namespace mariachii::ui
