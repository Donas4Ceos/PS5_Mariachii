// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <cstddef>
#include <cstdint>
#include <pthread.h>
#include <string>
#include <utility>
#include <vector>

namespace mariachii::loader {

class NupArchive;

// Virtual Switch RomFS image backed lazily by a host directory tree (e.g. /data/lichii/roms/<game>/romfs)
// or a native NUP v1 container (NupArchive).
// Builds the standard Horizon RomFS header + directory/file hash & entry tables in RAM and serves
// file payload reads on demand via pread() (or NupArchive::ReadFileRange) with zero full-ROM copy.
class VirtualRomFs {
public:
    VirtualRomFs();
    ~VirtualRomFs();

    // Scans `romfs_dir` recursively and constructs the RomFS metadata tables.
    bool MountDirectory(const char* romfs_dir);
    // Builds RomFS metadata tables directly from an open NupArchive's in-memory TOC.
    bool MountNup(const NupArchive* nup);
    bool MountNupLayers(const NupArchive* nup, const std::vector<uint32_t>& root_layers);
    // Builds an in-memory RomFS image from (relative_path, bytes) pairs; 0 files yields a valid empty RomFS.
    bool MountMemoryFiles(const std::vector<std::pair<std::string, std::vector<uint8_t>>>& files);
    void Unmount();

    bool IsMounted() const { return total_size_ > 0; }
    uint64_t TotalSize() const { return total_size_; }
    size_t FileCount() const { return spans_.size(); }
    size_t DirCount() const { return dir_count_; }

    // Reads `size` bytes at `offset` in the virtual RomFS image into `dst`.
    size_t Read(uint64_t offset, uint8_t* dst, size_t size) const;
    // Resolves [offset, offset + len) to a contiguous read-only backing (fd, file_off) when NUP-backed.
    bool LookupRawFileBacking(uint64_t offset, size_t len, int* out_fd, uint64_t* out_file_off,
                              uint64_t* out_generation = nullptr,
                              const char** out_path = nullptr) const;
    // Diagnostic helper: describes which file backs `offset` (name, codec, file_size, file_off).
    void DescribeOffset(uint64_t offset, char* out, size_t out_cap) const;

private:
    struct FileSpan {
        uint64_t romfs_offset = 0; // relative to file_partition_ofs_ (0x200)
        uint64_t size = 0;
        uint32_t nup_file_idx = UINT32_MAX;
        uint32_t host_path_idx = UINT32_MAX;
        uint32_t mem_file_idx = UINT32_MAX;
    };

    struct FdCacheSlot {
        size_t span_idx = SIZE_MAX;
        int fd = -1;
        uint64_t last_use = 0;
        uint32_t readers = 0;
    };

    static constexpr uint64_t kFilePartitionOfs = 0x200;
    static constexpr size_t kFdCacheSize = 16;

    int AcquireFd(size_t span_idx, size_t* lease) const;
    void ReleaseFd(int fd, size_t lease) const;

    uint8_t header_[0x50]{};
    std::vector<uint8_t> metadata_; // dir_hash + dir_table + file_hash + file_table
    uint64_t metadata_ofs_ = 0;
    uint64_t total_size_ = 0;
    size_t dir_count_ = 0;
    std::vector<FileSpan> spans_; // sorted by romfs_offset
    std::vector<std::string> host_paths_; // empty for NUP-backed RomFS (saves 24 B/file)
    std::vector<std::vector<uint8_t>> mem_files_;
    const NupArchive* nup_ = nullptr;

    mutable pthread_mutex_t fd_mtx_ = PTHREAD_MUTEX_INITIALIZER;
    mutable FdCacheSlot fd_cache_[kFdCacheSize]{};
    mutable uint64_t fd_use_clock_ = 0;

    mutable pthread_mutex_t ra_mtx_ = PTHREAD_MUTEX_INITIALIZER;
    mutable std::vector<uint8_t> ra_buf_;
    mutable uint64_t ra_file_idx_ = UINT64_MAX;
    mutable uint64_t ra_file_off_ = 0;
    mutable size_t ra_len_ = 0;
};

} // namespace mariachii::loader
