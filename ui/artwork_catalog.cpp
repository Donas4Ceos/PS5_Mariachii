// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "ui/artwork_catalog.h"
#include "ui/assets.h"

#include <expat.h>
#include <minizip/unzip.h>
#include <zlib.h>
#include <algorithm>
#include <array>
#include <charconv>
#include <cstring>
#include <utility>
#include <vector>

namespace mariachii::ui {
namespace {
using View = std::string_view;
constexpr size_t kMaxIndex = 48u << 20;
constexpr size_t kMaxNames = 80000;
constexpr size_t kMaxKey = 384;
constexpr View kMagic = "MART04\n";
constexpr View kOlderMagic = "MART03\n";
constexpr View kPreviousMagic = "MART02\n";
constexpr View kEdition = "nintendoswitch2edition";

struct Game {
    std::vector<std::string> names;
    ArtworkFiles files;
    int logo_rank = 0, fanart_rank = 0;
    bool current = false;
};

// The provider's edition label is the only suffix we remove. Preserve
// sequel numbers, subtitles, expansion names and other edition qualifiers.
View BaseName(View key) {
    if (key.ends_with(kEdition)) key.remove_suffix(kEdition.size());
    return key;
}

using Originals = std::unordered_map<View, const Game*>;

const Game* OriginalFor(const Game& edition, const Originals& originals) {
    const Game* result = nullptr;
    for (const auto& name : edition.names) {
        const auto it = originals.find(BaseName(name));
        if (it == originals.end()) continue;
        // Repeated aliases of one game are fine. Conflicting titles and
        // names shared by multiple originals cannot supply safe artwork.
        if (!it->second || (result && result != it->second)) return nullptr;
        result = it->second;
    }
    return result;
}

int Region(View value) {
    if (value == "World") return 5;
    if (value == "North America" || value == "United States") return 4;
    if (value.empty()) return 3;
    if (value == "Europe") return 2;
    return 1;
}

std::string Label(View value, bool genres = false) {
    std::string text;
    size_t parts = 0;
    while (!value.empty()) {
        auto end = value.find(';');
        auto part = value.substr(0, end);
        while (!part.empty() && static_cast<unsigned char>(part.front()) <= ' ') part.remove_prefix(1);
        while (!part.empty() && static_cast<unsigned char>(part.back()) <= ' ') part.remove_suffix(1);
        if (!part.empty() && part != "Unknown" && part != "N/A" && part != "TBD" && part.size() <= 160 &&
            part.find_first_of("\t\r\n") == View::npos) {
            if (!text.empty()) {
                if (text.size() + part.size() > 27) break;
                text += " / ";
            }
            text += part;
            if (!genres || ++parts >= 2) break;
        }
        if (end == View::npos) break;
        value.remove_prefix(end + 1);
    }
    return text;
}

std::string Year(View date) {
    if (date.size() < 4 || (date.size() > 4 && date[4] != '-')) return {};
    const auto year = date.substr(0, 4);
    if (year.find_first_not_of("0123456789") != View::npos || year < "1900" || year > "2199") return {};
    return std::string(year);
}

std::string Summary(View value) {
    std::string out;
    bool space = false;
    for (unsigned char ch : value) {
        if (ch <= 32 || ch == 127) { space = !out.empty(); continue; }
        if (space) out += ' ';
        space = false;
        out += char(ch);
    }
    if (out.size() > 900) {
        auto end = out.rfind(' ', 894);
        if (end == std::string::npos || end < 800) end = 894;
        while (end && (static_cast<unsigned char>(out[end]) & 0xc0) == 0x80) --end;
        out.resize(end);
        out += "...";
    }
    return out;
}

constexpr size_t kMaxVariants = 16;
std::string Join(const std::vector<std::string>& names) {
    std::string text;
    for (const auto& name : names) {
        if (!text.empty()) text += ',';
        text += name;
    }
    return text;
}
bool Split(View list, std::vector<std::string>& names) {
    while (!list.empty()) {
        const auto end = list.find(',');
        const auto name = list.substr(0, end);
        if (names.size() >= kMaxVariants || !ArtworkCatalog::ValidFile(name)) return false;
        names.emplace_back(name);
        if (end == View::npos) break;
        list.remove_prefix(end + 1);
    }
    return true;
}

// LaunchBox exports games first, followed by aliases and images. Limit data kept
// between callbacks to the fields used in our two platforms and reject DTDs.
struct Reader {
    XML_Parser xml = nullptr;
    std::unordered_map<uint32_t, Game> games;
    unsigned depth = 0;
    enum { Other, Title, Alias, Image } row = Other;
    enum Field {
        Id,
        Name,
        Platform,
        Type,
        File,
        Area,
        Developer,
        Publisher,
        Date,
        ReleaseYear,
        Genres,
        Overview,
        Players,
        None
    } field = None;
    std::string values[None];

    static void XMLCALL Begin(void* state, const char* tag, const char**) {
        auto& r = *static_cast<Reader*>(state);
        const View key(tag);
        if (++r.depth == 1) {
            if (key != "LaunchBox") XML_StopParser(r.xml, XML_FALSE);
        } else if (r.depth == 2) {
            r.row = key == "Game"                ? Title
                    : key == "GameAlternateName" ? Alias
                    : key == "GameImage"         ? Image
                                                 : Other;
            if (r.row != Other)
                for (auto& value : r.values) value.clear();
        } else if (r.depth == 3 && r.row != Other) {
            if (key == "DatabaseID") r.field = Id;
            else if (key == "Name" || key == "AlternateName") r.field = Name;
            else if (key == "Platform") r.field = Platform;
            else if (key == "Type") r.field = Type;
            else if (key == "FileName") r.field = File;
            else if (key == "Region") r.field = Area;
            else if (r.row == Title) {
                if (key == "Developer") r.field = Developer;
                else if (key == "Publisher") r.field = Publisher;
                else if (key == "ReleaseDate") r.field = Date;
                else if (key == "ReleaseYear") r.field = ReleaseYear;
                else if (key == "Genres") r.field = Genres;
                else if (key == "Overview") r.field = Overview;
                else if (key == "MaxPlayers") r.field = Players;
            }
        } else if (r.depth > 24) XML_StopParser(r.xml, XML_FALSE);
    }
    static void XMLCALL Text(void* state, const char* text, int n) {
        auto& r = *static_cast<Reader*>(state);
        if (r.depth != 3 || r.field == None) return;
        auto& value = r.values[r.field];
        if (r.field == Overview) {
            value.append(text, std::min<size_t>(n, 4096 - value.size()));
        } else if (value.size() + n > 2048) XML_StopParser(r.xml, XML_FALSE);
        else value.append(text, n);
    }
    static void XMLCALL End(void* state, const char*) {
        auto& r = *static_cast<Reader*>(state);
        if (r.depth == 3) r.field = None;
        if (r.depth == 2 && r.row != Other) r.Finish();
        --r.depth;
    }
    static void XMLCALL RejectDtd(void* state, const char*, const char*, const char*, int) {
        XML_StopParser(static_cast<Reader*>(state)->xml, XML_FALSE);
    }
    void Finish() {
        const bool current = values[Platform] == "Nintendo Switch 2";
        if (row == Title && !current && values[Platform] != "Nintendo Switch") return;
        const bool logo = values[Type] == "Clear Logo";
        if (row == Image && !logo && values[Type] != "Fanart - Background") return;
        uint32_t id = 0;
        const auto* last = values[Id].data() + values[Id].size();
        auto result = std::from_chars(values[Id].data(), last, id);
        if (!id || result.ec != std::errc{} || result.ptr != last) return;
        if (row == Title) {
            if (games.size() >= kMaxNames) {
                XML_StopParser(xml, XML_FALSE);
                return;
            }
            auto& game = games[id];
            game.current = current;
            auto& details = game.files.details;
            details.studio = Label(values[Developer]);
            if (details.studio.empty()) details.studio = Label(values[Publisher]);
            details.year = Year(values[Date]);
            if (details.year.empty()) details.year = Year(values[ReleaseYear]);
            details.genre = Label(values[Genres], true);
            const auto& release = values[Date];
            if (!details.year.empty() && release.size() >= 10 && release[4] == '-' && release[7] == '-' &&
                release.substr(0, 10).find_first_not_of("0123456789-") == View::npos)
                details.release = release.substr(0, 10);
            const auto& players = values[Players];
            if (!players.empty() && players.size() <= 5 && players[0] != '0' &&
                players.find_first_not_of("0123456789") == View::npos) details.players = players;
            details.overview = Summary(values[Overview]);
            game.names.push_back(ArtworkCatalog::Normalize(values[Name]));
            return;
        }
        const auto it = games.find(id);
        if (it == games.end()) return;
        Game& game = it->second;
        if (row == Alias) {
            if (game.names.size() < 24) game.names.push_back(ArtworkCatalog::Normalize(values[Name]));
            return;
        }
        if (!ArtworkCatalog::ValidFile(values[File])) return;
        const auto score = Region(values[Area]) * 2 + (logo && values[File].ends_with(".png"));
        auto& choices = logo ? game.files.logos : game.files.backgrounds;
        if (choices.size() < kMaxVariants && std::find(choices.begin(), choices.end(), values[File]) == choices.end())
            choices.push_back(values[File]);
        auto& best = logo ? game.logo_rank : game.fanart_rank;
        if (score > best) {
            best = score;
            (logo ? game.files.logo : game.files.fanart) = values[File];
        }
    }
};

bool ParseXml(unzFile archive, Reader& reader, const std::atomic<bool>& cancel, ArtworkMeter* meter,
              uint64_t size) {
    auto parser = reader.xml = XML_ParserCreate(nullptr);
    if (!parser) return false;
    XML_SetUserData(parser, &reader);
    XML_SetElementHandler(parser, Reader::Begin, Reader::End);
    XML_SetCharacterDataHandler(parser, Reader::Text);
    XML_SetStartDoctypeDeclHandler(parser, Reader::RejectDtd);
    bool ok = false;
    std::vector<char> buf(128 << 10);
    size_t total = 0;
    while (!cancel.load(std::memory_order_relaxed)) {
        const int n = unzReadCurrentFile(archive, buf.data(), static_cast<unsigned>(buf.size()));
        if (n < 0 || (total += n) > (1u << 30)) break;
        if (XML_Parse(parser, buf.data(), n, n == 0) == XML_STATUS_ERROR) break;
        if (meter)
            meter->store(ArtworkProgress::Bytes(ArtStage::Matching, total, size), std::memory_order_relaxed);
        if (!n) {
            ok = !reader.games.empty();
            break;
        }
    }
    XML_ParserFree(parser);
    return ok;
}

bool IsHex(char c) {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
}
} // namespace

bool ArtworkCatalog::ValidFile(View name) {
    if (name.starts_with("r2_")) name.remove_prefix(3);
    if (name.size() < 40) return false;
    const auto suffix = name.substr(36);
    if (suffix != ".png" && suffix != ".jpg" && suffix != ".jpeg") return false;
    for (unsigned i = 0; i < 36; ++i) {
        const bool dash = i == 8 || i == 13 || i == 18 || i == 23;
        if (dash ? name[i] != '-' : !IsHex(name[i])) return false;
    }
    return true;
}

// Keep non-Latin letters and all digits. Punctuation, spacing, common accents
// and trademark glyphs vary between application metadata and the catalog.
std::string ArtworkCatalog::Normalize(View s) {
    std::string key;
    for (size_t i = 0; i < s.size() && key.size() <= kMaxKey;) {
        const size_t first = i;
        uint32_t c = static_cast<unsigned char>(s[i++]);
        if (c >= 128) {
            const unsigned more = c >= 0xf0 ? 3 : c >= 0xe0 ? 2 : 1;
            if (c < 0xc2 || c > 0xf4 || i + more > s.size()) return {};
            c &= 0x7fu >> (more + 1);
            for (unsigned j = 0; j < more; ++j) {
                const auto next = static_cast<unsigned char>(s[i++]);
                if ((next & 0xc0) != 0x80) return {};
                c = (c << 6) | (next & 63);
            }
        }
        if (c >= 0xff01 && c <= 0xff5e) c -= 0xfee0;
        if (c >= 'A' && c <= 'Z') c += 32;
        if (c >= 0xc0 && c <= 0xff) {
            constexpr char latin[] = "aaaaaa c"
                                     "eeeeiiii"
                                     "dnooooo "
                                     "ouuuuy  "
                                     "aaaaaa c"
                                     "eeeeiiii"
                                     "dnooooo "
                                     "ouuuuy y";
            if (c == 0xdf) {
                key += "ss";
                continue;
            }
            if (c == 0xc6 || c == 0xe6) {
                key += "ae";
                continue;
            }
            if (latin[c - 0xc0] != ' ') c = latin[c - 0xc0];
        }
        if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')) key += char(c);
        else if (c == '&') key += "and";
        else if (c == '+') key += "plus";
        else if (c >= 0x100 && c != 0xa789 && c != 0x30fb && !(c >= 0x300 && c <= 0x36f) &&
                 !(c >= 0x2000 && c <= 0x214f) && !(c >= 0x3000 && c <= 0x303f))
            key.append(s.substr(first, i - first));
    }
    return key.size() > kMaxKey ? std::string{} : key;
}

bool ArtworkCatalog::Import(const std::string& zip, const std::atomic<bool>& cancel, ArtworkMeter* meter) {
    if (cancel.load()) return false;
    auto archive = unzOpen(zip.c_str());
    if (!archive) return false;
    Reader reader;
    bool ok = false;
    unz_file_info info{};
    if (unzLocateFile(archive, "Metadata.xml", 1) == UNZ_OK &&
        unzGetCurrentFileInfo(archive, &info, nullptr, 0, nullptr, 0, nullptr, 0) == UNZ_OK &&
        !(info.flag & 1) && info.uncompressed_size <= (1u << 30) && unzOpenCurrentFile(archive) == UNZ_OK) {
        ok = ParseXml(archive, reader, cancel, meter, info.uncompressed_size);
        if (unzCloseCurrentFile(archive) != UNZ_OK) ok = false;
    }
    unzClose(archive);
    if (!ok) return false;

    // Resolve images while both generations still exist. The compact index
    // stores only one record per key, so it cannot recover a discarded donor.
    Originals originals;
    for (const auto& [id, game] : reader.games) {
        if (cancel.load()) return false;
        if (game.current) continue;
        for (const auto& name : game.names) {
            if (name.size() < 4) continue;
            auto [it, inserted] = originals.emplace(name, &game);
            if (!inserted && it->second != &game) it->second = nullptr;
            if (originals.size() > kMaxNames) return false;
        }
    }

    struct Match {
        int rank;
        const Game* game;
    };
    std::unordered_map<std::string, Match> matches;
    auto offer = [&](const std::string& key, const Game& game, int rank) {
        if (key.size() < 4) return;
        auto& best = matches[key];
        if (rank > best.rank) best = {rank, &game};
        else if (rank == best.rank && best.game != &game) best.game = nullptr;
    };
    for (auto& [id, game] : reader.games) {
        if (cancel.load() || matches.size() > kMaxNames) return false;
        auto& files = game.files;
        if (game.current && (files.logo.empty() || files.fanart.empty())) {
            if (const auto* base = OriginalFor(game, originals)) {
                if (files.logo.empty()) {
                    files.logo = base->files.logo;
                    files.logos = base->files.logos;
                }
                if (files.fanart.empty()) {
                    files.fanart = base->files.fanart;
                    files.backgrounds = base->files.backgrounds;
                }
            }
        }
        for (size_t i = 0; i < game.names.size(); ++i) {
            const auto& key = game.names[i];
            offer(key, game, (game.current ? 4 : 1) + (i == 0));
            if (game.current && key.ends_with(kEdition))
                offer(std::string(BaseName(key)), game, 3);
        }
    }
    decltype(records_) records;
    for (const auto& [key, match] : matches) {
        if (match.game) records.emplace(key, match.game->files);
        else records.emplace(key, ArtworkFiles{});
    }
    if (records.empty()) return false;
    records_.swap(records);
    needs_upgrade_ = false;
    return true;
}

const ArtworkFiles* ArtworkCatalog::Find(View title) const {
    const auto key = Normalize(title);
    auto it = records_.find(key);
    // A package may expose one unspaced executable name ending in "Game".
    if (it == records_.end() && key.size() >= 12 && key.ends_with("game") &&
        title.find_first_of(" \t") == View::npos)
        it = records_.find(key.substr(0, key.size() - 4));
    if (it == records_.end() && key.ends_with(kEdition))
        it = records_.find(std::string(BaseName(key)));
    if (it == records_.end() ||
        (it->second.logo.empty() && it->second.fanart.empty() && it->second.details.Empty()))
        return nullptr;
    return &it->second;
}
// One small versioned index replaces the large provider archive. Only a
// complete file with a verified checksum can supersede a working cache.
bool ArtworkCatalog::Save(const std::string& path) const {
    if (records_.empty()) return false;
    std::string text(needs_upgrade_ ? kPreviousMagic : kMagic);
    for (const auto& [key, files] : records_) {
        const auto& d = files.details;
        text += key + '\t' + files.logo + '\t' + files.fanart + '\t' + d.studio + '\t' + d.year + '\t' +
                d.genre;
        if (!needs_upgrade_)
            text += '\t' + d.release + '\t' + d.players + '\t' + d.overview + '\t' + Join(files.logos) + '\t' +
                    Join(files.backgrounds);
        text += '\n';
        if (text.size() > kMaxIndex - 4) return false;
    }
    const uint32_t crc = crc32(0, reinterpret_cast<const Bytef*>(text.data()), static_cast<uInt>(text.size()));
    text.append(reinterpret_cast<const char*>(&crc), sizeof(crc));
    const auto tmp = path + ".part";
    FILE* f = std::fopen(tmp.c_str(), "wb");
    if (!f) return false;
    const bool ok = std::fwrite(text.data(), 1, text.size(), f) == text.size();
    if (std::fclose(f) == 0 && ok && !std::rename(tmp.c_str(), path.c_str())) return true;
    std::remove(tmp.c_str());
    return false;
}

bool ArtworkCatalog::Load(const std::string& path) {
    std::vector<uint8_t> data;
    if (!ReadBytes(path.c_str(), data, kMaxIndex) || data.size() < kMagic.size() + 4) return false;
    View text(reinterpret_cast<const char*>(data.data()), data.size() - 4);
    uint32_t expected = 0;
    std::memcpy(&expected, data.data() + text.size(), 4);
    const bool previous = text.starts_with(kPreviousMagic) || text.starts_with(kOlderMagic);
    if ((!previous && !text.starts_with(kMagic)) ||
        crc32(0, data.data(), static_cast<uInt>(text.size())) != expected)
        return false;
    text.remove_prefix(kMagic.size());
    decltype(records_) records;
    while (!text.empty()) {
        const auto end = text.find('\n');
        if (end == View::npos || end > kMaxKey + 3072 || records.size() >= kMaxNames) return false;
        const auto row = text.substr(0, end);
        text.remove_prefix(end + 1);
        std::array<View, 11> fields{};
        const unsigned last = previous ? 5 : 10;
        auto tail = row;
        for (size_t j = 0; j < last; ++j) {
            const auto cut = tail.find('\t');
            if (cut == View::npos) return false;
            fields[j] = tail.substr(0, cut);
            tail.remove_prefix(cut + 1);
        }
        fields[last] = tail;
        const auto [key, logo, bg, studio, year, genre, date, players, summary, logos, backgrounds] = fields;
        if (date.size() > 10 || players.size() > 5 || summary.size() > 900 || tail.find('\t') != View::npos) return false;
        if (key.size() < 4 || key.size() > kMaxKey || studio.size() > 160 || genre.size() > 160 ||
            genre.find('\t') != View::npos || row.find('\r') != View::npos ||
            (!year.empty() && Year(year) != year) || (!logo.empty() && !ValidFile(logo)) ||
            (!bg.empty() && !ValidFile(bg)))
            return false;
        ArtworkFiles item{
            std::string(logo), std::string(bg), {std::string(studio), std::string(year), std::string(genre)}};
        item.details.release = date;
        item.details.players = players;
        item.details.overview = summary;
        if (!Split(logos, item.logos) || !Split(backgrounds, item.backgrounds)) return false;
        if (!records.emplace(key, std::move(item)).second) return false;
    }
    if (records.empty()) return false;
    records_.swap(records);
    needs_upgrade_ = previous;
    return true;
}

} // namespace mariachii::ui
