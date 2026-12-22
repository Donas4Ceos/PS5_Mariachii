// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace mariachii::loader {

// Keep the control-data slot order. Use tags on disk so new slots never
// reinterpret the language saved in an existing configuration.
struct TitleLanguage {
    const char* control;
    const char* tag;
    uint8_t related;
    const char* game_code = nullptr; // Case-sensitive guest code for numbered control slots.
};
inline constexpr TitleLanguage kTitleLanguages[] = {
    {"AmericanEnglish", "en", 1, "en-US"},
    {"BritishEnglish", "en-gb", 0, "en-GB"},
    {"Japanese", "ja", 2, "ja"},
    {"French", "fr", 9, "fr"},
    {"German", "de", 4, "de"},
    {"LatinAmericanSpanish", "es-419", 6, "es-419"},
    {"Spanish", "es", 5, "es"},
    {"Italian", "it", 7, "it"},
    {"Dutch", "nl", 8, "nl"},
    {"CanadianFrench", "fr-ca", 3, "fr-CA"},
    {"Portuguese", "pt", 15, "pt"},
    {"Russian", "ru", 11, "ru"},
    {"Korean", "ko", 12, "ko"},
    {"TraditionalChinese", "zh-hant", 13, "zh-Hant"},
    {"SimplifiedChinese", "zh-hans", 14, "zh-Hans"},
    {"BrazilianPortuguese", "pt-br", 10, "pt-BR"},
    {"Polish", "pl", 16, "pl"},
    {"Thai", "th", 17, "th"},
    // The remaining tags are for named records, not numbered control slots.
    {"Turkish", "tr", 18},
    {"Ukrainian", "uk", 19},
    {"Czech", "cs", 20},
    {"Hungarian", "hu", 21},
    {"Swedish", "sv", 22},
};
inline constexpr unsigned kControlSlots = 18;
inline constexpr unsigned kLanguageCount = std::size(kTitleLanguages);
inline constexpr unsigned kNeutralLanguage = kLanguageCount;
inline constexpr unsigned kUnknownLanguage = 255;
inline constexpr unsigned SafeLanguage(unsigned index) { return index < kLanguageCount ? index : 0; }

inline constexpr unsigned SafeGameLanguage(unsigned slot) { return slot < kControlSlots ? slot : 0; }

inline constexpr unsigned GameLanguageIndex(std::string_view code) {
    for (unsigned i = 0; i < kControlSlots; ++i)
        if (code == kTitleLanguages[i].game_code || code == kTitleLanguages[i].tag) return i;
    return 0;
}

inline unsigned LanguageTag(std::string_view tag) {
    for (unsigned i = 0; i < kLanguageCount; ++i)
        if (tag == kTitleLanguages[i].tag) return i;
    return tag == "mul" ? kNeutralLanguage : kUnknownLanguage;
}

inline unsigned ControlLanguage(std::string_view name) {
    for (unsigned i = 0; i < kLanguageCount; ++i)
        if (name == kTitleLanguages[i].control) return i;
    return kUnknownLanguage;
}

struct LocalizedTitle {
    unsigned language;
    std::string name;
};
using LocalizedTitles = std::vector<LocalizedTitle>;

inline const std::string* NameIn(const LocalizedTitles& names, unsigned lang) {
    for (const auto& item : names)
        if (item.language == lang && !item.name.empty()) return &item.name;
    return nullptr;
}

} // namespace mariachii::loader
