// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <string_view>
#include <vector>

namespace mariachii::loader {

struct DisplayImages;

struct Pfs0FileEntry {
    std::string name;
    uint64_t offset = 0;
    uint64_t size = 0;
};

// Zero-dependency PFS0 (ExeFS / flat package) container parser & builder.
class Pfs0Archive {
public:
    bool Parse(const uint8_t* data, size_t size);
    const Pfs0FileEntry* Find(std::string_view name) const;
    const uint8_t* FileData(const Pfs0FileEntry& e) const { return data_ + data_offset_ + e.offset; }
    const std::vector<Pfs0FileEntry>& Files() const { return files_; }

    // Builds a valid PFS0 binary container in memory (for self-tests / packaging).
    static std::vector<uint8_t> Build(
        const std::vector<std::pair<std::string, std::vector<uint8_t>>>& entries);

private:
    const uint8_t* data_ = nullptr;
    size_t size_ = 0;
    size_t data_offset_ = 0;
    std::vector<Pfs0FileEntry> files_;
};

// Zero-dependency RomFS (level-3 read-only filesystem) parser & builder.
class RomFsView {
public:
    struct FileSpan {
        const uint8_t* data = nullptr;
        uint64_t size = 0;
    };

    bool Parse(const uint8_t* data, size_t size);
    bool FindFile(std::string_view name, FileSpan* out) const;
    static void ProbeDisplayImages(FILE* file, uint64_t offset, uint64_t size, DisplayImages& out);
    size_t FileCount() const { return files_.size(); }
    const uint8_t* RawData() const { return data_; }
    size_t RawSize() const { return size_; }

    // Builds a valid RomFS image containing flat root files.
    static std::vector<uint8_t> BuildFlat(
        const std::vector<std::pair<std::string, std::vector<uint8_t>>>& entries);

private:
    struct Entry {
        std::string name;
        uint64_t offset = 0;
        uint64_t size = 0;
    };
    const uint8_t* data_ = nullptr;
    size_t size_ = 0;
    uint64_t file_data_offset_ = 0;
    std::vector<Entry> files_;
};

} // namespace mariachii::loader
