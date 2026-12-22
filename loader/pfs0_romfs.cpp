// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "loader/pfs0_romfs.h"
#include "loader/display_images.h"

#include <algorithm>
#include <cstring>

namespace mariachii::loader {

namespace {

struct Pfs0HeaderRaw {
    char magic[4]; // "PFS0"
    uint32_t file_count;
    uint32_t string_table_size;
    uint32_t reserved;
};
static_assert(sizeof(Pfs0HeaderRaw) == 16);

struct Pfs0EntryRaw {
    uint64_t offset;
    uint64_t size;
    uint32_t string_offset;
    uint32_t reserved;
};
static_assert(sizeof(Pfs0EntryRaw) == 24);

struct RomFsHeaderRaw {
    uint64_t header_size;        // 0x50
    uint64_t dir_hash_off;
    uint64_t dir_hash_size;
    uint64_t dir_meta_off;
    uint64_t dir_meta_size;
    uint64_t file_hash_off;
    uint64_t file_hash_size;
    uint64_t file_meta_off;
    uint64_t file_meta_size;
    uint64_t file_data_off;
};
static_assert(sizeof(RomFsHeaderRaw) == 0x50);

struct RomFsFileMetaRaw {
    uint32_t parent;
    uint32_t sibling;
    uint64_t data_offset;
    uint64_t data_size;
    uint32_t hash_next;
    uint32_t name_size;
};
static_assert(sizeof(RomFsFileMetaRaw) == 32);

inline size_t AlignUp(size_t v, size_t a) {
    return (v + a - 1) & ~(a - 1);
}

} // namespace

bool Pfs0Archive::Parse(const uint8_t* data, size_t size) {
    files_.clear();
    data_ = data;
    size_ = size;
    if (!data || size < sizeof(Pfs0HeaderRaw)) return false;

    Pfs0HeaderRaw hdr{};
    std::memcpy(&hdr, data, sizeof(hdr));
    if (std::memcmp(hdr.magic, "PFS0", 4) != 0 || hdr.file_count > 4096) return false;

    const size_t entries_off = sizeof(Pfs0HeaderRaw);
    const size_t strtab_off = entries_off + static_cast<size_t>(hdr.file_count) * sizeof(Pfs0EntryRaw);
    data_offset_ = strtab_off + hdr.string_table_size;
    if (data_offset_ > size) return false;

    for (uint32_t i = 0; i < hdr.file_count; ++i) {
        Pfs0EntryRaw er{};
        std::memcpy(&er, data + entries_off + i * sizeof(Pfs0EntryRaw), sizeof(er));
        if (er.string_offset >= hdr.string_table_size) return false;
        if (data_offset_ + er.offset + er.size > size) return false;

        const char* s = reinterpret_cast<const char*>(data + strtab_off + er.string_offset);
        const size_t max_len = hdr.string_table_size - er.string_offset;
        size_t slen = 0;
        while (slen < max_len && s[slen] != '\0') ++slen;
        files_.push_back({std::string(s, slen), er.offset, er.size});
    }
    return true;
}

const Pfs0FileEntry* Pfs0Archive::Find(std::string_view name) const {
    for (const auto& f : files_) {
        if (f.name == name) return &f;
    }
    return nullptr;
}

std::vector<uint8_t> Pfs0Archive::Build(
    const std::vector<std::pair<std::string, std::vector<uint8_t>>>& entries) {
    std::string strtab;
    std::vector<Pfs0EntryRaw> raw_entries;
    uint64_t cur_off = 0;
    for (const auto& [name, bytes] : entries) {
        Pfs0EntryRaw er{};
        er.offset = cur_off;
        er.size = bytes.size();
        er.string_offset = static_cast<uint32_t>(strtab.size());
        raw_entries.push_back(er);
        strtab.append(name);
        strtab.push_back('\0');
        cur_off += bytes.size();
    }
    while ((strtab.size() & 0xFu) != 0) strtab.push_back('\0');

    Pfs0HeaderRaw hdr{};
    std::memcpy(hdr.magic, "PFS0", 4);
    hdr.file_count = static_cast<uint32_t>(entries.size());
    hdr.string_table_size = static_cast<uint32_t>(strtab.size());

    std::vector<uint8_t> out;
    out.reserve(sizeof(hdr) + raw_entries.size() * sizeof(Pfs0EntryRaw) + strtab.size() + cur_off);
    auto append = [&](const void* p, size_t n) {
        const auto* b = static_cast<const uint8_t*>(p);
        out.insert(out.end(), b, b + n);
    };
    append(&hdr, sizeof(hdr));
    if (!raw_entries.empty()) append(raw_entries.data(), raw_entries.size() * sizeof(Pfs0EntryRaw));
    if (!strtab.empty()) append(strtab.data(), strtab.size());
    for (const auto& [name, bytes] : entries) {
        if (!bytes.empty()) append(bytes.data(), bytes.size());
    }
    return out;
}

bool RomFsView::Parse(const uint8_t* data, size_t size) {
    files_.clear();
    data_ = data;
    size_ = size;
    if (!data || size < sizeof(RomFsHeaderRaw)) return false;

    RomFsHeaderRaw hdr{};
    std::memcpy(&hdr, data, sizeof(hdr));
    if (hdr.header_size != sizeof(RomFsHeaderRaw)) return false;
    if (hdr.file_meta_off + hdr.file_meta_size > size || hdr.file_data_off > size) return false;
    file_data_offset_ = hdr.file_data_off;

    size_t pos = 0;
    while (pos + sizeof(RomFsFileMetaRaw) <= hdr.file_meta_size) {
        RomFsFileMetaRaw fm{};
        std::memcpy(&fm, data + hdr.file_meta_off + pos, sizeof(fm));
        const size_t name_off = pos + sizeof(RomFsFileMetaRaw);
        if (name_off + fm.name_size > hdr.file_meta_size) break;
        if (file_data_offset_ + fm.data_offset + fm.data_size > size) break;

        std::string name(reinterpret_cast<const char*>(data + hdr.file_meta_off + name_off), fm.name_size);
        files_.push_back({std::move(name), fm.data_offset, fm.data_size});
        pos = AlignUp(name_off + fm.name_size, 4);
    }
    return !files_.empty();
}

// Inspect a bounded slice of the root file table. Leave image data in the
// package until that title is selected on Home.
void RomFsView::ProbeDisplayImages(FILE* file, uint64_t offset, uint64_t size, DisplayImages& out) {
    RomFsHeaderRaw header{};
    if (size < sizeof(header) || std::fseek(file, static_cast<long>(offset), SEEK_SET) != 0 ||
        std::fread(&header, sizeof(header), 1, file) != 1 || header.header_size != sizeof(header) ||
        header.file_meta_off < sizeof(header) || header.file_meta_off > size ||
        header.file_meta_size > size - header.file_meta_off || header.file_data_off > size)
        return;
    const auto count = static_cast<size_t>(std::min<uint64_t>(header.file_meta_size, 64u << 10));
    std::vector<uint8_t> names(count);
    if (!count || std::fseek(file, static_cast<long>(offset + header.file_meta_off), SEEK_SET) != 0 ||
        std::fread(names.data(), 1, count, file) != count) return;
    const uint64_t data_size = size - header.file_data_off;
    for (size_t pos = 0; !out.Complete() && pos + sizeof(RomFsFileMetaRaw) <= count;) {
        RomFsFileMetaRaw f{};
        std::memcpy(&f, names.data() + pos, sizeof(f));
        pos += sizeof(f);
        if (f.name_size > count - pos) break;
        if (f.parent == 0 && f.data_offset <= data_size && f.data_size <= data_size - f.data_offset) {
            std::string_view name(reinterpret_cast<const char*>(names.data() + pos), f.name_size);
            out.Offer(name, offset + header.file_data_off + f.data_offset, f.data_size, f.data_size);
        }
        pos = AlignUp(pos + f.name_size, 4);
    }
}

bool RomFsView::FindFile(std::string_view name, FileSpan* out) const {
    if (!name.empty() && name[0] == '/') name.remove_prefix(1);
    for (const auto& f : files_) {
        if (f.name == name) {
            if (out) {
                out->data = data_ + file_data_offset_ + f.offset;
                out->size = f.size;
            }
            return true;
        }
    }
    return false;
}

std::vector<uint8_t> RomFsView::BuildFlat(
    const std::vector<std::pair<std::string, std::vector<uint8_t>>>& entries) {
    std::vector<uint8_t> meta;
    std::vector<uint8_t> fdata;
    for (const auto& [name, bytes] : entries) {
        RomFsFileMetaRaw fm{};
        fm.parent = 0;
        fm.sibling = ~0u;
        fm.data_offset = fdata.size();
        fm.data_size = bytes.size();
        fm.hash_next = ~0u;
        fm.name_size = static_cast<uint32_t>(name.size());
        const auto* fp = reinterpret_cast<const uint8_t*>(&fm);
        meta.insert(meta.end(), fp, fp + sizeof(fm));
        meta.insert(meta.end(), name.begin(), name.end());
        while ((meta.size() & 3u) != 0) meta.push_back(0);
        fdata.insert(fdata.end(), bytes.begin(), bytes.end());
        while ((fdata.size() & 0xFu) != 0) fdata.push_back(0);
    }

    RomFsHeaderRaw hdr{};
    hdr.header_size = sizeof(RomFsHeaderRaw);
    hdr.file_meta_off = sizeof(RomFsHeaderRaw);
    hdr.file_meta_size = meta.size();
    hdr.file_data_off = AlignUp(hdr.file_meta_off + hdr.file_meta_size, 16);

    std::vector<uint8_t> out(hdr.file_data_off + fdata.size(), 0);
    std::memcpy(out.data(), &hdr, sizeof(hdr));
    if (!meta.empty()) std::memcpy(out.data() + hdr.file_meta_off, meta.data(), meta.size());
    if (!fdata.empty()) std::memcpy(out.data() + hdr.file_data_off, fdata.data(), fdata.size());
    return out;
}

} // namespace mariachii::loader
