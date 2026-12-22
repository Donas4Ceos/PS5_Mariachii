// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "loader/title_language.h"

#include <cstdint>
#include <iterator>
#include <string_view>

namespace mariachii::ui {

// Keep the first 20 slots stable. The tag, not the grid position, is saved.
struct InterfaceLanguage {
    const char* tag;
    const char* region;
    const char* native;
    const char* english;
};
inline constexpr InterfaceLanguage kInterfaceLanguages[]{
    {"en", "us", "English (US)", "United States"},
    {"zh-hans", "cn", "简体中文", "Simplified Chinese"},
    {"ru", "ru", "Русский", "Russian"},
    {"es", "es", "Español (España)", "Spanish (Spain)"},
    {"pt-br", "br", "Português (Brasil)", "Portuguese (Brazil)"},
    {"de", "de", "Deutsch", "German"},
    {"fr", "fr", "Français (France)", "French (France)"},
    {"ja", "jp", "日本語", "Japanese"},
    {"pl", "pl", "Polski", "Polish"},
    {"ko", "kr", "한국어", "Korean"},
    {"tr", "tr", "Türkçe", "Turkish"},
    {"zh-hant", "tw", "繁體中文", "Traditional Chinese"},
    {"es-419", "mx", "Español (Latinoamérica)", "Spanish (Latin America)"},
    {"th", "th", "ไทย", "Thai"},
    {"uk", "ua", "Українська", "Ukrainian"},
    {"it", "it", "Italiano", "Italian"},
    {"cs", "cz", "Čeština", "Czech"},
    {"hu", "hu", "Magyar", "Hungarian"},
    {"pt", "pt", "Português (Portugal)", "Portuguese (Portugal)"},
    {"sv", "se", "Svenska", "Swedish"},
    {"nl", "nl", "Nederlands", "Dutch"},
    {"da", "dk", "Dansk", "Danish"},
    {"vi", "vn", "Tiếng Việt", "Vietnamese"},
    {"id", "id", "Bahasa Indonesia", "Indonesian"},
    {"ar", "sa", "العربية", "Arabic"},
    {"fi", "fi", "Suomi", "Finnish"},
    {"ro", "ro", "Română", "Romanian"},
    {"no", "no", "Norsk bokmål", "Norwegian"},
    {"el", "gr", "Ελληνικά", "Greek"},
    {"bg", "bg", "Български", "Bulgarian"},
    {"en-gb", "gb", "English (UK)", "United Kingdom"},
    {"fr-ca", "ca", "Français (Canada)", "French (Canada)"},
};
inline constexpr unsigned kInterfaceColumns = 4;
inline constexpr unsigned kInterfaceRows = 8;
inline constexpr unsigned kInterfaceCount = std::size(kInterfaceLanguages);
static_assert(kInterfaceCount == kInterfaceColumns * kInterfaceRows);
inline constexpr unsigned SafeInterface(unsigned index) { return index < kInterfaceCount ? index : 0; }
inline constexpr unsigned InterfaceIndex(std::string_view tag) {
    for (unsigned i = 0; i < kInterfaceCount; ++i)
        if (kInterfaceLanguages[i].tag == tag) return i;
    return 0;
}

struct LanguageChoice {
    unsigned flag;
    const char* native;
    const char* english;
};

inline constexpr bool IsRtl(unsigned index) { return index == InterfaceIndex("ar"); }

inline constexpr LanguageChoice InterfaceChoice(unsigned index) {
    const auto& lang = kInterfaceLanguages[SafeInterface(index)];
    return {SafeInterface(index), lang.native, lang.english};
}

// Keep regional pairs together. Only the control slot is stored in a profile.
inline constexpr unsigned kGameGrid[] = {
    0,  1,  2,  // English (US and UK), Japanese
    3,  9,  4,  // French (France and Canada), German
    6,  5,  7,  // Spanish (Spain and Latin America), Italian
    10, 15, 8,  // Portuguese (Portugal and Brazil), Dutch
    14, 13, 12, // Chinese (Simplified and Traditional), Korean
    11, 16, 17, // Russian, Polish, Thai
};
inline constexpr unsigned kGameColumns = 3;
static_assert(std::size(kGameGrid) == loader::kControlSlots);

inline constexpr unsigned GameLanguageCell(unsigned slot) {
    for (unsigned i = 0; i < std::size(kGameGrid); ++i)
        if (kGameGrid[i] == slot) return i;
    return 0;
}

inline constexpr LanguageChoice GameChoice(unsigned slot) {
    const std::string_view tag(loader::kTitleLanguages[loader::SafeGameLanguage(slot)].tag);
    return InterfaceChoice(InterfaceIndex(tag));
}

struct InterfaceText {
#define LABEL(id, value) const char* id;
#include "ui/locales/en.inc"
#undef LABEL
};

const InterfaceText& Words(unsigned index);
// Used for fixed button names, notices and loading stages only. User content
// and the game catalog never go through this lookup.
const char* Translate(unsigned index, const char* label);

template<class Visit>
void EachLabel(unsigned index, Visit visit) {
    const auto& text = Words(index);
#define LABEL(id, value) visit(text.id);
#include "ui/locales/en.inc"
#undef LABEL
}
} // namespace mariachii::ui
