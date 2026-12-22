// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "loader/virtual_romfs.h"

#include "loader/nup_archive.h"
#include "memory/guest_memory.h"
#include "platform/hot_config.h"
#include "platform/ps5/clock.h"
#include "platform/ps5/log.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <map>
#include <sys/stat.h>
#include <tuple>
#include <unistd.h>
#include <zstd.h>

namespace mariachii::loader {

namespace {

constexpr uint32_t kRomFsEmpty = 0xFFFFFFFFu;

struct RomFsHeader {
    uint64_t header_size;
    uint64_t dir_hash_table_ofs;
    uint64_t dir_hash_table_size;
    uint64_t dir_table_ofs;
    uint64_t dir_table_size;
    uint64_t file_hash_table_ofs;
    uint64_t file_hash_table_size;
    uint64_t file_table_ofs;
    uint64_t file_table_size;
    uint64_t file_partition_ofs;
};
static_assert(sizeof(RomFsHeader) == 0x50);

struct RomFsDirEntry {
    uint32_t parent;
    uint32_t sibling;
    uint32_t child;
    uint32_t file;
    uint32_t hash;
    uint32_t name_size;
};
static_assert(sizeof(RomFsDirEntry) == 0x18);

struct RomFsFileEntry {
    uint32_t parent;
    uint32_t sibling;
    uint64_t offset;
    uint64_t size;
    uint32_t hash;
    uint32_t name_size;
};
static_assert(sizeof(RomFsFileEntry) == 0x20);

uint32_t CalcPathHash(uint32_t parent_ofs, const std::string& name) {
    uint32_t hash = parent_ofs ^ 123456789u;
    for (unsigned char c : name) {
        hash = (hash >> 5) | (hash << 27);
        hash ^= c;
    }
    return hash;
}

uint32_t HashTableCount(size_t num_entries) {
    if (num_entries < 3) return 3;
    if (num_entries < 19) return static_cast<uint32_t>(num_entries | 1u);
    size_t c = num_entries;
    while (c % 2 == 0 || c % 3 == 0 || c % 5 == 0 || c % 7 == 0 ||
           c % 11 == 0 || c % 13 == 0 || c % 17 == 0) {
        ++c;
    }
    return static_cast<uint32_t>(c);
}

uint64_t AlignUp(uint64_t v, uint64_t a) {
    return (v + a - 1) & ~(a - 1);
}

struct DirNode {
    std::string name;
    uint32_t parent_idx = 0;
    uint32_t first_child = kRomFsEmpty;
    uint32_t next_sibling = kRomFsEmpty;
    uint32_t first_file = kRomFsEmpty;
    uint32_t entry_ofs = 0;
};

struct FileNode {
    std::string name;
    std::string host_path;
    uint32_t parent_idx = 0;
    uint32_t next_sibling = kRomFsEmpty;
    uint32_t entry_ofs = 0;
    uint64_t data_ofs = 0;
    uint64_t size = 0;
    uint32_t nup_file_idx = UINT32_MAX;
};

void ScanRecursive(const std::string& host_dir, uint32_t dir_idx,
                   std::vector<DirNode>& dirs, std::vector<FileNode>& files) {
    DIR* d = opendir(host_dir.c_str());
    if (!d) return;

    std::vector<std::string> subdirs;
    std::vector<std::pair<std::string, uint64_t>> regfiles;

    struct dirent* ent = nullptr;
    while ((ent = readdir(d)) != nullptr) {
        if (ent->d_name[0] == '.' &&
            (ent->d_name[1] == '\0' || (ent->d_name[1] == '.' && ent->d_name[2] == '\0'))) {
            continue;
        }
        std::string child_path = host_dir + "/" + ent->d_name;
        struct stat st {};
        if (stat(child_path.c_str(), &st) != 0) continue;
        if (S_ISDIR(st.st_mode)) {
            subdirs.emplace_back(ent->d_name);
        } else if (S_ISREG(st.st_mode)) {
            regfiles.emplace_back(ent->d_name, static_cast<uint64_t>(st.st_size));
        }
    }
    closedir(d);

    std::sort(subdirs.begin(), subdirs.end());
    std::sort(regfiles.begin(), regfiles.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });

    uint32_t prev_file = kRomFsEmpty;
    for (const auto& rf : regfiles) {
        const uint32_t fidx = static_cast<uint32_t>(files.size());
        FileNode fn;
        fn.name = rf.first;
        fn.host_path = host_dir + "/" + rf.first;
        fn.parent_idx = dir_idx;
        fn.size = rf.second;
        files.push_back(std::move(fn));
        if (prev_file == kRomFsEmpty) dirs[dir_idx].first_file = fidx;
        else files[prev_file].next_sibling = fidx;
        prev_file = fidx;
    }

    uint32_t prev_dir = kRomFsEmpty;
    std::vector<std::pair<uint32_t, std::string>> to_recurse;
    to_recurse.reserve(subdirs.size());
    for (const auto& sd : subdirs) {
        const uint32_t cidx = static_cast<uint32_t>(dirs.size());
        DirNode dn;
        dn.name = sd;
        dn.parent_idx = dir_idx;
        dirs.push_back(std::move(dn));
        if (prev_dir == kRomFsEmpty) dirs[dir_idx].first_child = cidx;
        else dirs[prev_dir].next_sibling = cidx;
        prev_dir = cidx;
        to_recurse.emplace_back(cidx, host_dir + "/" + sd);
    }

    for (const auto& item : to_recurse) {
        ScanRecursive(item.second, item.first, dirs, files);
    }
}

void InitPiMutex(pthread_mutex_t* mtx) {
    pthread_mutexattr_t attr;
    pthread_mutexattr_init(&attr);
    pthread_mutexattr_setprotocol(&attr, PTHREAD_PRIO_INHERIT);
    if (pthread_mutex_init(mtx, &attr) != 0) {
        pthread_mutex_init(mtx, nullptr);
    }
    pthread_mutexattr_destroy(&attr);
}

} // namespace

VirtualRomFs::VirtualRomFs() {
    InitPiMutex(&fd_mtx_);
    InitPiMutex(&ra_mtx_);
}

VirtualRomFs::~VirtualRomFs() {
    Unmount();
    pthread_mutex_destroy(&ra_mtx_);
    pthread_mutex_destroy(&fd_mtx_);
}

void VirtualRomFs::Unmount() {
    pthread_mutex_lock(&fd_mtx_);
    for (auto& slot : fd_cache_) {
        if (slot.fd >= 0) {
            close(slot.fd);
            slot.fd = -1;
            slot.span_idx = SIZE_MAX;
        }
    }
    pthread_mutex_unlock(&fd_mtx_);
    pthread_mutex_lock(&ra_mtx_);
    std::vector<uint8_t>().swap(ra_buf_);
    ra_file_idx_ = UINT64_MAX;
    ra_file_off_ = 0;
    ra_len_ = 0;
    pthread_mutex_unlock(&ra_mtx_);
    metadata_.clear();
    spans_.clear();
    host_paths_.clear();
    mem_files_.clear();
    nup_ = nullptr;
    total_size_ = 0;
    metadata_ofs_ = 0;
    dir_count_ = 0;
}

bool VirtualRomFs::MountDirectory(const char* romfs_dir) {
    Unmount();
    if (!romfs_dir || romfs_dir[0] == '\0') return false;

    const uint64_t t0 = platform::NowNs();

    // Fast path: load cached RomFS index from PS5 SSD (/data/mariachii/romfs_cache_<dirhash>.idx)
    constexpr uint32_t kCacheMagic = 0x58444952u; // "RIDX"
    // One index per RomFS directory so switching titles does not rebuild/overwrite another title's index.
    uint64_t dir_hash = 0xcbf29ce484222325ull; // FNV-1a
    for (const char* c = romfs_dir; *c; ++c) dir_hash = (dir_hash ^ static_cast<uint8_t>(*c)) * 0x100000001b3ull;
    char cache_path[64];
    std::snprintf(cache_path, sizeof(cache_path), "/data/mariachii/romfs_cache_%016llx.idx",
                  static_cast<unsigned long long>(dir_hash));
    {
        const int cfd = open(cache_path, O_RDONLY);
        if (cfd >= 0) {
            struct stat st {};
            if (fstat(cfd, &st) == 0 && st.st_size > 128) {
                std::vector<uint8_t> buf(static_cast<size_t>(st.st_size));
                size_t got = 0;
                while (got < buf.size()) {
                    const ssize_t r = read(cfd, buf.data() + got, buf.size() - got);
                    if (r <= 0) break;
                    got += static_cast<size_t>(r);
                }
                close(cfd);
                if (got == buf.size()) {
                    const uint8_t* p = buf.data();
                    const uint8_t* end = p + buf.size();
                    uint32_t magic = 0, dir_len = 0;
                    std::memcpy(&magic, p, 4); p += 4;
                    std::memcpy(&dir_len, p, 4); p += 4;
                    if (magic == kCacheMagic && p + dir_len <= end &&
                        dir_len == std::strlen(romfs_dir) && std::memcmp(p, romfs_dir, dir_len) == 0) {
                        p += dir_len;
                        uint64_t m_ofs = 0, t_sz = 0, d_cnt = 0, m_sz = 0, s_cnt = 0;
                        if (p + 0x50 + 40 <= end) {
                            std::memcpy(header_, p, 0x50); p += 0x50;
                            std::memcpy(&m_ofs, p, 8); p += 8;
                            std::memcpy(&t_sz, p, 8); p += 8;
                            std::memcpy(&d_cnt, p, 8); p += 8;
                            std::memcpy(&m_sz, p, 8); p += 8;
                            std::memcpy(&s_cnt, p, 8); p += 8;
                            if (p + m_sz <= end) {
                                metadata_.assign(p, p + m_sz);
                                p += m_sz;
                                spans_.reserve(static_cast<size_t>(s_cnt));
                                host_paths_.reserve(static_cast<size_t>(s_cnt));
                                bool ok = true;
                                for (uint64_t i = 0; i < s_cnt; ++i) {
                                    if (p + 20 > end) { ok = false; break; }
                                    FileSpan sp{};
                                    uint32_t plen = 0;
                                    std::memcpy(&sp.romfs_offset, p, 8); p += 8;
                                    std::memcpy(&sp.size, p, 8); p += 8;
                                    std::memcpy(&plen, p, 4); p += 4;
                                    if (p + plen > end) { ok = false; break; }
                                    sp.host_path_idx = static_cast<uint32_t>(host_paths_.size());
                                    host_paths_.emplace_back(reinterpret_cast<const char*>(p), plen);
                                    p += plen;
                                    spans_.push_back(sp);
                                }
                                if (ok) {
                                    metadata_ofs_ = m_ofs;
                                    total_size_ = t_sz;
                                    dir_count_ = static_cast<size_t>(d_cnt);
                                    const double ms = static_cast<double>(platform::NowNs() - t0) / 1e6;
                                    platform::Log("romfs: loaded cached index in %.1f ms | dirs=%zu files=%zu total=%.2f GiB",
                                                  ms, dir_count_, spans_.size(),
                                                  static_cast<double>(total_size_) / (1024.0 * 1024.0 * 1024.0));
                                    return true;
                                }
                            }
                        }
                    }
                    Unmount();
                }
            } else {
                close(cfd);
            }
        }
    }

    std::vector<DirNode> dirs;
    std::vector<FileNode> files;
    dirs.reserve(1024);
    files.reserve(16384);

    // Root directory (index 0, empty name)
    DirNode root;
    root.parent_idx = 0;
    dirs.push_back(std::move(root));

    ScanRecursive(romfs_dir, 0, dirs, files);
    dir_count_ = dirs.size();

    // Assign directory entry offsets
    uint32_t dir_table_size = 0;
    for (auto& dn : dirs) {
        dn.entry_ofs = dir_table_size;
        dir_table_size += static_cast<uint32_t>(sizeof(RomFsDirEntry) + AlignUp(dn.name.size(), 4));
    }

    // Assign file entry offsets & 16-byte-aligned virtual data offsets
    uint32_t file_table_size = 0;
    uint64_t cur_data_ofs = 0;
    spans_.reserve(files.size());
    host_paths_.reserve(files.size());
    for (auto& fn : files) {
        fn.entry_ofs = file_table_size;
        file_table_size += static_cast<uint32_t>(sizeof(RomFsFileEntry) + AlignUp(fn.name.size(), 4));
        cur_data_ofs = AlignUp(cur_data_ofs, 16);
        fn.data_ofs = cur_data_ofs;
        const uint32_t hp_idx = static_cast<uint32_t>(host_paths_.size());
        host_paths_.push_back(std::move(fn.host_path));
        spans_.push_back({fn.data_ofs, fn.size, UINT32_MAX, hp_idx});
        cur_data_ofs += fn.size;
    }

    const uint32_t dir_hash_count = HashTableCount(dirs.size());
    const uint32_t file_hash_count = HashTableCount(files.size());
    const uint32_t dir_hash_bytes = dir_hash_count * sizeof(uint32_t);
    const uint32_t file_hash_bytes = file_hash_count * sizeof(uint32_t);

    std::vector<uint32_t> dir_hash_tbl(dir_hash_count, kRomFsEmpty);
    std::vector<uint32_t> file_hash_tbl(file_hash_count, kRomFsEmpty);
    std::vector<uint8_t> dir_tbl(dir_table_size, 0);
    std::vector<uint8_t> file_tbl(file_table_size, 0);

    for (size_t i = 0; i < dirs.size(); ++i) {
        const auto& dn = dirs[i];
        const uint32_t parent_ofs = dirs[dn.parent_idx].entry_ofs;
        const uint32_t bucket = CalcPathHash(parent_ofs, dn.name) % dir_hash_count;

        RomFsDirEntry ent{};
        ent.parent = parent_ofs;
        ent.sibling = (dn.next_sibling == kRomFsEmpty) ? kRomFsEmpty : dirs[dn.next_sibling].entry_ofs;
        ent.child = (dn.first_child == kRomFsEmpty) ? kRomFsEmpty : dirs[dn.first_child].entry_ofs;
        ent.file = (dn.first_file == kRomFsEmpty) ? kRomFsEmpty : files[dn.first_file].entry_ofs;
        ent.hash = dir_hash_tbl[bucket];
        ent.name_size = static_cast<uint32_t>(dn.name.size());
        dir_hash_tbl[bucket] = dn.entry_ofs;

        std::memcpy(dir_tbl.data() + dn.entry_ofs, &ent, sizeof(ent));
        if (!dn.name.empty()) {
            std::memcpy(dir_tbl.data() + dn.entry_ofs + sizeof(ent), dn.name.data(), dn.name.size());
        }
    }

    for (size_t i = 0; i < files.size(); ++i) {
        const auto& fn = files[i];
        const uint32_t parent_ofs = dirs[fn.parent_idx].entry_ofs;
        const uint32_t bucket = CalcPathHash(parent_ofs, fn.name) % file_hash_count;

        RomFsFileEntry ent{};
        ent.parent = parent_ofs;
        ent.sibling = (fn.next_sibling == kRomFsEmpty) ? kRomFsEmpty : files[fn.next_sibling].entry_ofs;
        ent.offset = fn.data_ofs;
        ent.size = fn.size;
        ent.hash = file_hash_tbl[bucket];
        ent.name_size = static_cast<uint32_t>(fn.name.size());
        file_hash_tbl[bucket] = fn.entry_ofs;

        std::memcpy(file_tbl.data() + fn.entry_ofs, &ent, sizeof(ent));
        if (!fn.name.empty()) {
            std::memcpy(file_tbl.data() + fn.entry_ofs + sizeof(ent), fn.name.data(), fn.name.size());
        }
    }

    // Standard Switch RomFS layout:
    //   [0x00 .. 0x50)            RomFsHeader
    //   [0x200 .. meta_ofs)       File data partition (served via pread from PS5 SSD)
    //   [meta_ofs .. total_size)  dir_hash | dir_table | file_hash | file_table (in RAM)
    metadata_ofs_ = AlignUp(kFilePartitionOfs + cur_data_ofs, 16);
    const uint64_t dh_ofs = metadata_ofs_;
    const uint64_t dt_ofs = dh_ofs + dir_hash_bytes;
    const uint64_t fh_ofs = dt_ofs + dir_table_size;
    const uint64_t ft_ofs = fh_ofs + file_hash_bytes;
    const size_t meta_total = static_cast<size_t>((ft_ofs + file_table_size) - metadata_ofs_);

    metadata_.resize(meta_total);
    std::memcpy(metadata_.data() + (dh_ofs - metadata_ofs_), dir_hash_tbl.data(), dir_hash_bytes);
    std::memcpy(metadata_.data() + (dt_ofs - metadata_ofs_), dir_tbl.data(), dir_table_size);
    std::memcpy(metadata_.data() + (fh_ofs - metadata_ofs_), file_hash_tbl.data(), file_hash_bytes);
    std::memcpy(metadata_.data() + (ft_ofs - metadata_ofs_), file_tbl.data(), file_table_size);

    RomFsHeader hdr{};
    hdr.header_size = sizeof(RomFsHeader);
    hdr.dir_hash_table_ofs = dh_ofs;
    hdr.dir_hash_table_size = dir_hash_bytes;
    hdr.dir_table_ofs = dt_ofs;
    hdr.dir_table_size = dir_table_size;
    hdr.file_hash_table_ofs = fh_ofs;
    hdr.file_hash_table_size = file_hash_bytes;
    hdr.file_table_ofs = ft_ofs;
    hdr.file_table_size = file_table_size;
    hdr.file_partition_ofs = kFilePartitionOfs;
    std::memcpy(header_, &hdr, sizeof(hdr));

    total_size_ = metadata_ofs_ + meta_total;

    const double ms = static_cast<double>(platform::NowNs() - t0) / 1e6;
    platform::Log("romfs: mounted %s in %.1f ms | dirs=%zu files=%zu data=%.2f GiB meta=%.2f MiB",
                  romfs_dir, ms, dir_count_, spans_.size(),
                  static_cast<double>(cur_data_ofs) / (1024.0 * 1024.0 * 1024.0),
                  static_cast<double>(meta_total) / (1024.0 * 1024.0));

    // Persist index cache to /data/mariachii/romfs_cache_<dirhash>.idx for instant subsequent boots
    mkdir("/data/mariachii", 0777);
    const int ofd = open(cache_path, O_WRONLY | O_CREAT | O_TRUNC, 0666);
    if (ofd >= 0) {
        std::vector<uint8_t> out;
        out.reserve(metadata_.size() + spans_.size() * 64 + 256);
        auto append = [&](const void* src, size_t n) {
            const auto* b = static_cast<const uint8_t*>(src);
            out.insert(out.end(), b, b + n);
        };
        const uint32_t dlen = static_cast<uint32_t>(std::strlen(romfs_dir));
        const uint64_t d_cnt = dir_count_;
        const uint64_t m_sz = metadata_.size();
        const uint64_t s_cnt = spans_.size();
        append(&kCacheMagic, 4);
        append(&dlen, 4);
        append(romfs_dir, dlen);
        append(header_, 0x50);
        append(&metadata_ofs_, 8);
        append(&total_size_, 8);
        append(&d_cnt, 8);
        append(&m_sz, 8);
        append(&s_cnt, 8);
        append(metadata_.data(), metadata_.size());
        for (const auto& sp : spans_) {
            const std::string& hp = (sp.host_path_idx < host_paths_.size()) ? host_paths_[sp.host_path_idx] : std::string{};
            const uint32_t plen = static_cast<uint32_t>(hp.size());
            append(&sp.romfs_offset, 8);
            append(&sp.size, 8);
            append(&plen, 4);
            append(hp.data(), plen);
        }
        size_t sent = 0;
        while (sent < out.size()) {
            const ssize_t w = write(ofd, out.data() + sent, out.size() - sent);
            if (w <= 0) break;
            sent += static_cast<size_t>(w);
        }
        close(ofd);
        platform::Log("romfs: saved index cache (%zu MiB) to %s", out.size() / (1024 * 1024), cache_path);
    }
    return true;
}

bool VirtualRomFs::MountNup(const NupArchive* nup) {
    if (!nup || !nup->IsOpen()) return false;
    return MountNupLayers(nup, nup->Selected().romfs_layers);
}

bool VirtualRomFs::MountNupLayers(const NupArchive* nup, const std::vector<uint32_t>& root_layers) {
    Unmount();
    if (!nup || !nup->IsOpen() || root_layers.empty()) return false;
    std::vector<uint32_t> valid_roots;
    valid_roots.reserve(root_layers.size());
    for (uint32_t r : root_layers) {
        if (r != NupArchive::kNoDir && r < nup->Dirs().size()) valid_roots.push_back(r);
    }
    if (valid_roots.empty()) return false;

    const uint64_t t0 = platform::NowNs();
    const auto& ndirs = nup->Dirs();
    const auto& nfiles = nup->Files();
    const auto& nkids = nup->Children();
    const uint32_t ndir_cnt = static_cast<uint32_t>(ndirs.size());

    std::vector<DirNode> dirs;
    std::vector<FileNode> files;
    dirs.reserve(ndirs.size() + 1u);
    files.reserve(nfiles.size());

    DirNode root{};
    root.parent_idx = 0;
    dirs.push_back(std::move(root));

    // Recursively build sorted directory tree from NUP (supporting optional base+overlay merge
    // and Lichii-compatible damaged-.zs stand-in substitution).
    ZSTD_DCtx* probe_dctx = ZSTD_createDCtx();
    size_t standin_count = 0;
    auto ends_with = [](std::string_view s, const char* suf, size_t suf_len) -> bool {
        return s.size() >= suf_len && std::memcmp(s.data() + (s.size() - suf_len), suf, suf_len) == 0;
    };
    auto build_merged = [&](auto&& self, uint32_t out_dir_idx, const std::vector<uint32_t>& layer_dirs) -> void {
        std::map<std::string_view, uint32_t> file_map;
        std::map<std::string_view, std::vector<uint32_t>> sub_map;

        for (uint32_t d : layer_dirs) {
            if (d == NupArchive::kNoDir || d >= ndir_cnt) continue;
            const auto& dn = ndirs[d];
            for (uint32_t i = 0; i < dn.child_count; ++i) {
                const uint32_t c = nkids[dn.first_child + i];
                if (c >= ndir_cnt) {
                    const uint32_t fidx = c - ndir_cnt;
                    file_map[nup->FileName(nfiles[fidx])] = fidx;
                } else {
                    sub_map[nup->DirName(ndirs[c])].push_back(c);
                }
            }
        }

        // Detect damaged (zeroed) .zs members compressed with kCodecZstd and substitute the closest
        // healthy sibling in the same directory with the same last "_"-delimited token.
        std::vector<uint32_t> siblings;
        for (auto& [name, fidx] : file_map) {
            const auto& nf = nfiles[fidx];
            if (nf.codec == NupArchive::kCodecZstd && ends_with(name, ".zs", 3u) &&
                nup->HasZstdMagic(fidx, probe_dctx) == 0) {
                if (siblings.empty()) {
                    siblings.reserve(file_map.size());
                    for (const auto& kv : file_map) siblings.push_back(kv.second);
                }
                const size_t sep = name.rfind('_');
                uint32_t best_idx = UINT32_MAX;
                if (sep != std::string_view::npos) {
                    const char* suf_ptr = name.data() + sep + 1;
                    const size_t suf_len = name.size() - (sep + 1);
                    size_t best_pref = 0;
                    uint64_t best_gap = UINT64_MAX;
                    for (const uint32_t cand : siblings) {
                        if (cand == fidx) continue;
                        const std::string_view other = nup->FileName(nfiles[cand]);
                        if (other.size() <= suf_len ||
                            other[other.size() - suf_len - 1] != '_' ||
                            std::memcmp(other.data() + (other.size() - suf_len), suf_ptr, suf_len) != 0) {
                            continue;
                        }
                        size_t pref = 0;
                        const size_t lim = std::min(name.size(), other.size());
                        while (pref < lim && name[pref] == other[pref]) ++pref;
                        const uint64_t sz = nfiles[cand].size;
                        const uint64_t gap = (sz > nf.size) ? (sz - nf.size) : (nf.size - sz);
                        if (best_idx != UINT32_MAX &&
                            (pref < best_pref || (pref == best_pref && gap >= best_gap))) {
                            continue;
                        }
                        if (nup->HasZstdMagic(cand, probe_dctx) != 1) continue;
                        best_idx = cand;
                        best_pref = pref;
                        best_gap = gap;
                    }
                }
                if (best_idx != UINT32_MAX) {
                    ++standin_count;
                    if (standin_count <= 8) {
                        platform::Log("nup: damaged .zs %.*s -> stand-in %.*s",
                                      static_cast<int>(name.size()), name.data(),
                                      static_cast<int>(nup->FileName(nfiles[best_idx]).size()),
                                      nup->FileName(nfiles[best_idx]).data());
                    }
                    fidx = best_idx;
                } else {
                    platform::Log("nup: WARN damaged .zs %.*s has no stand-in",
                                  static_cast<int>(name.size()), name.data());
                }
            }
        }

        uint32_t prev_file = kRomFsEmpty;
        for (const auto& [name, fidx] : file_map) {
            const uint32_t idx = static_cast<uint32_t>(files.size());
            FileNode fn{};
            fn.name.assign(name.data(), name.size());
            fn.parent_idx = out_dir_idx;
            fn.size = nfiles[fidx].size;
            fn.nup_file_idx = fidx;
            files.push_back(std::move(fn));
            if (prev_file == kRomFsEmpty) dirs[out_dir_idx].first_file = idx;
            else files[prev_file].next_sibling = idx;
            prev_file = idx;
        }

        uint32_t prev_dir = kRomFsEmpty;
        std::vector<std::pair<uint32_t, std::vector<uint32_t>>> to_recurse;
        to_recurse.reserve(sub_map.size());
        for (auto& [name, cdirs] : sub_map) {
            const uint32_t cidx = static_cast<uint32_t>(dirs.size());
            DirNode dn{};
            dn.name.assign(name.data(), name.size());
            dn.parent_idx = out_dir_idx;
            dirs.push_back(std::move(dn));
            if (prev_dir == kRomFsEmpty) dirs[out_dir_idx].first_child = cidx;
            else dirs[prev_dir].next_sibling = cidx;
            prev_dir = cidx;
            to_recurse.emplace_back(cidx, std::move(cdirs));
        }

        for (const auto& [cidx, cdirs] : to_recurse) {
            self(self, cidx, cdirs);
        }
    };

    build_merged(build_merged, 0, valid_roots);
    if (probe_dctx) ZSTD_freeDCtx(probe_dctx);
    if (standin_count > 0) {
        platform::Log("nup: substituted %zu damaged .zs members with directory stand-ins", standin_count);
    }
    dir_count_ = dirs.size();

    uint32_t dir_table_size = 0;
    for (auto& dn : dirs) {
        dn.entry_ofs = dir_table_size;
        dir_table_size += static_cast<uint32_t>(sizeof(RomFsDirEntry) + AlignUp(dn.name.size(), 4));
    }

    uint32_t file_table_size = 0;
    uint64_t cur_data_ofs = 0;
    spans_.reserve(files.size());
    for (auto& fn : files) {
        fn.entry_ofs = file_table_size;
        file_table_size += static_cast<uint32_t>(sizeof(RomFsFileEntry) + AlignUp(fn.name.size(), 4));
        cur_data_ofs = AlignUp(cur_data_ofs, 16);
        fn.data_ofs = cur_data_ofs;
        spans_.push_back({fn.data_ofs, fn.size, fn.nup_file_idx, UINT32_MAX});
        cur_data_ofs += fn.size;
    }

    const uint32_t dir_hash_count = HashTableCount(dirs.size());
    const uint32_t file_hash_count = HashTableCount(files.size());
    const uint32_t dir_hash_bytes = dir_hash_count * sizeof(uint32_t);
    const uint32_t file_hash_bytes = file_hash_count * sizeof(uint32_t);

    std::vector<uint32_t> dir_hash_tbl(dir_hash_count, kRomFsEmpty);
    std::vector<uint32_t> file_hash_tbl(file_hash_count, kRomFsEmpty);
    std::vector<uint8_t> dir_tbl(dir_table_size, 0);
    std::vector<uint8_t> file_tbl(file_table_size, 0);

    for (size_t i = 0; i < dirs.size(); ++i) {
        const auto& dn = dirs[i];
        const uint32_t parent_ofs = dirs[dn.parent_idx].entry_ofs;
        const uint32_t bucket = CalcPathHash(parent_ofs, dn.name) % dir_hash_count;

        RomFsDirEntry ent{};
        ent.parent = parent_ofs;
        ent.sibling = (dn.next_sibling == kRomFsEmpty) ? kRomFsEmpty : dirs[dn.next_sibling].entry_ofs;
        ent.child = (dn.first_child == kRomFsEmpty) ? kRomFsEmpty : dirs[dn.first_child].entry_ofs;
        ent.file = (dn.first_file == kRomFsEmpty) ? kRomFsEmpty : files[dn.first_file].entry_ofs;
        ent.hash = dir_hash_tbl[bucket];
        ent.name_size = static_cast<uint32_t>(dn.name.size());
        dir_hash_tbl[bucket] = dn.entry_ofs;

        std::memcpy(dir_tbl.data() + dn.entry_ofs, &ent, sizeof(ent));
        if (!dn.name.empty()) {
            std::memcpy(dir_tbl.data() + dn.entry_ofs + sizeof(ent), dn.name.data(), dn.name.size());
        }
    }

    for (size_t i = 0; i < files.size(); ++i) {
        const auto& fn = files[i];
        const uint32_t parent_ofs = dirs[fn.parent_idx].entry_ofs;
        const uint32_t bucket = CalcPathHash(parent_ofs, fn.name) % file_hash_count;

        RomFsFileEntry ent{};
        ent.parent = parent_ofs;
        ent.sibling = (fn.next_sibling == kRomFsEmpty) ? kRomFsEmpty : files[fn.next_sibling].entry_ofs;
        ent.offset = fn.data_ofs;
        ent.size = fn.size;
        ent.hash = file_hash_tbl[bucket];
        ent.name_size = static_cast<uint32_t>(fn.name.size());
        file_hash_tbl[bucket] = fn.entry_ofs;

        std::memcpy(file_tbl.data() + fn.entry_ofs, &ent, sizeof(ent));
        if (!fn.name.empty()) {
            std::memcpy(file_tbl.data() + fn.entry_ofs + sizeof(ent), fn.name.data(), fn.name.size());
        }
    }

    metadata_ofs_ = AlignUp(kFilePartitionOfs + cur_data_ofs, 16);
    const uint64_t dh_ofs = metadata_ofs_;
    const uint64_t dt_ofs = dh_ofs + dir_hash_bytes;
    const uint64_t fh_ofs = dt_ofs + dir_table_size;
    const uint64_t ft_ofs = fh_ofs + file_hash_bytes;
    const size_t meta_total = static_cast<size_t>((ft_ofs + file_table_size) - metadata_ofs_);

    metadata_.resize(meta_total);
    std::memcpy(metadata_.data() + (dh_ofs - metadata_ofs_), dir_hash_tbl.data(), dir_hash_bytes);
    std::memcpy(metadata_.data() + (dt_ofs - metadata_ofs_), dir_tbl.data(), dir_table_size);
    std::memcpy(metadata_.data() + (fh_ofs - metadata_ofs_), file_hash_tbl.data(), file_hash_bytes);
    std::memcpy(metadata_.data() + (ft_ofs - metadata_ofs_), file_tbl.data(), file_table_size);

    RomFsHeader hdr{};
    hdr.header_size = sizeof(RomFsHeader);
    hdr.dir_hash_table_ofs = dh_ofs;
    hdr.dir_hash_table_size = dir_hash_bytes;
    hdr.dir_table_ofs = dt_ofs;
    hdr.dir_table_size = dir_table_size;
    hdr.file_hash_table_ofs = fh_ofs;
    hdr.file_hash_table_size = file_hash_bytes;
    hdr.file_table_ofs = ft_ofs;
    hdr.file_table_size = file_table_size;
    hdr.file_partition_ofs = kFilePartitionOfs;
    std::memcpy(header_, &hdr, sizeof(hdr));

    total_size_ = metadata_ofs_ + meta_total;
    nup_ = nup;

    const double ms = static_cast<double>(platform::NowNs() - t0) / 1e6;
    platform::Log("romfs(nup): mounted in %.1f ms | dirs=%zu files=%zu data=%.2f GiB meta=%.2f MiB",
                  ms, dir_count_, spans_.size(),
                  static_cast<double>(cur_data_ofs) / (1024.0 * 1024.0 * 1024.0),
                  static_cast<double>(meta_total) / (1024.0 * 1024.0));
    return true;
}

bool VirtualRomFs::MountMemoryFiles(const std::vector<std::pair<std::string, std::vector<uint8_t>>>& files) {
    Unmount();

    struct MemDir {
        std::string name;
        uint32_t parent_idx = 0;
        uint32_t first_child = kRomFsEmpty;
        uint32_t next_sibling = kRomFsEmpty;
        uint32_t first_file = kRomFsEmpty;
        uint32_t entry_ofs = 0;
        std::map<std::string, uint32_t> child_map;
        std::map<std::string, uint32_t> file_map;
    };
    struct MemFile {
        std::string name;
        uint32_t parent_idx = 0;
        uint32_t next_sibling = kRomFsEmpty;
        uint32_t entry_ofs = 0;
        uint64_t data_ofs = 0;
        uint64_t size = 0;
        uint32_t mem_file_idx = UINT32_MAX;
    };

    std::vector<MemDir> dirs;
    std::vector<MemFile> mfiles;
    dirs.emplace_back();
    dirs[0].parent_idx = 0;
    mem_files_.reserve(files.size());
    mfiles.reserve(files.size());

    for (const auto& [raw_path, bytes] : files) {
        size_t pos = 0;
        while (pos < raw_path.size() && raw_path[pos] == '/') ++pos;
        if (pos >= raw_path.size()) continue;

        uint32_t cur_dir = 0;
        std::string leaf;
        while (pos < raw_path.size()) {
            const size_t slash = raw_path.find('/', pos);
            const std::string part = (slash == std::string::npos)
                                         ? raw_path.substr(pos)
                                         : raw_path.substr(pos, slash - pos);
            if (slash == std::string::npos) {
                leaf = part;
                break;
            }
            if (!part.empty() && part != ".") {
                auto it = dirs[cur_dir].child_map.find(part);
                if (it == dirs[cur_dir].child_map.end()) {
                    const uint32_t new_idx = static_cast<uint32_t>(dirs.size());
                    MemDir dn{};
                    dn.name = part;
                    dn.parent_idx = cur_dir;
                    dirs[cur_dir].child_map.emplace(part, new_idx);
                    dirs.push_back(std::move(dn));
                    cur_dir = new_idx;
                } else {
                    cur_dir = it->second;
                }
            }
            pos = slash + 1u;
            while (pos < raw_path.size() && raw_path[pos] == '/') ++pos;
        }
        if (leaf.empty()) continue;

        const uint32_t mf_idx = static_cast<uint32_t>(mem_files_.size());
        mem_files_.push_back(bytes);
        auto existing = dirs[cur_dir].file_map.find(leaf);
        if (existing != dirs[cur_dir].file_map.end()) {
            auto& ef = mfiles[existing->second];
            ef.mem_file_idx = mf_idx;
            ef.size = bytes.size();
        } else {
            const uint32_t fidx = static_cast<uint32_t>(mfiles.size());
            MemFile fn{};
            fn.name = std::move(leaf);
            fn.parent_idx = cur_dir;
            fn.size = bytes.size();
            fn.mem_file_idx = mf_idx;
            dirs[cur_dir].file_map.emplace(fn.name, fidx);
            mfiles.push_back(std::move(fn));
        }
    }

    // Wire sorted sibling/child/file linked lists matching Horizon RomFS conventions.
    for (auto& dn : dirs) {
        uint32_t prev_child = kRomFsEmpty;
        for (const auto& entry : dn.child_map) {
            const uint32_t cidx = entry.second;
            if (prev_child == kRomFsEmpty) dn.first_child = cidx;
            else dirs[prev_child].next_sibling = cidx;
            prev_child = cidx;
        }
        uint32_t prev_file = kRomFsEmpty;
        for (const auto& entry : dn.file_map) {
            const uint32_t fidx = entry.second;
            if (prev_file == kRomFsEmpty) dn.first_file = fidx;
            else mfiles[prev_file].next_sibling = fidx;
            prev_file = fidx;
        }
    }

    dir_count_ = dirs.size();

    uint32_t dir_table_size = 0;
    for (auto& dn : dirs) {
        dn.entry_ofs = dir_table_size;
        dir_table_size += static_cast<uint32_t>(sizeof(RomFsDirEntry) + AlignUp(dn.name.size(), 4));
    }

    uint32_t file_table_size = 0;
    uint64_t cur_data_ofs = 0;
    spans_.reserve(mfiles.size());
    for (auto& fn : mfiles) {
        fn.entry_ofs = file_table_size;
        file_table_size += static_cast<uint32_t>(sizeof(RomFsFileEntry) + AlignUp(fn.name.size(), 4));
        cur_data_ofs = AlignUp(cur_data_ofs, 16);
        fn.data_ofs = cur_data_ofs;
        spans_.push_back({fn.data_ofs, fn.size, UINT32_MAX, UINT32_MAX, fn.mem_file_idx});
        cur_data_ofs += fn.size;
    }

    const uint32_t dir_hash_count = HashTableCount(dirs.size());
    const uint32_t file_hash_count = HashTableCount(mfiles.size());
    const uint32_t dir_hash_bytes = dir_hash_count * sizeof(uint32_t);
    const uint32_t file_hash_bytes = file_hash_count * sizeof(uint32_t);

    std::vector<uint32_t> dir_hash_tbl(dir_hash_count, kRomFsEmpty);
    std::vector<uint32_t> file_hash_tbl(file_hash_count, kRomFsEmpty);
    std::vector<uint8_t> dir_tbl(dir_table_size, 0);
    std::vector<uint8_t> file_tbl(file_table_size, 0);

    for (const auto& dn : dirs) {
        const uint32_t parent_ofs = dirs[dn.parent_idx].entry_ofs;
        const uint32_t bucket = CalcPathHash(parent_ofs, dn.name) % dir_hash_count;

        RomFsDirEntry ent{};
        ent.parent = parent_ofs;
        ent.sibling = (dn.next_sibling == kRomFsEmpty) ? kRomFsEmpty : dirs[dn.next_sibling].entry_ofs;
        ent.child = (dn.first_child == kRomFsEmpty) ? kRomFsEmpty : dirs[dn.first_child].entry_ofs;
        ent.file = (dn.first_file == kRomFsEmpty) ? kRomFsEmpty : mfiles[dn.first_file].entry_ofs;
        ent.hash = dir_hash_tbl[bucket];
        ent.name_size = static_cast<uint32_t>(dn.name.size());
        dir_hash_tbl[bucket] = dn.entry_ofs;

        std::memcpy(dir_tbl.data() + dn.entry_ofs, &ent, sizeof(ent));
        if (!dn.name.empty()) {
            std::memcpy(dir_tbl.data() + dn.entry_ofs + sizeof(ent), dn.name.data(), dn.name.size());
        }
    }

    for (const auto& fn : mfiles) {
        const uint32_t parent_ofs = dirs[fn.parent_idx].entry_ofs;
        const uint32_t bucket = CalcPathHash(parent_ofs, fn.name) % file_hash_count;

        RomFsFileEntry ent{};
        ent.parent = parent_ofs;
        ent.sibling = (fn.next_sibling == kRomFsEmpty) ? kRomFsEmpty : mfiles[fn.next_sibling].entry_ofs;
        ent.offset = fn.data_ofs;
        ent.size = fn.size;
        ent.hash = file_hash_tbl[bucket];
        ent.name_size = static_cast<uint32_t>(fn.name.size());
        file_hash_tbl[bucket] = fn.entry_ofs;

        std::memcpy(file_tbl.data() + fn.entry_ofs, &ent, sizeof(ent));
        if (!fn.name.empty()) {
            std::memcpy(file_tbl.data() + fn.entry_ofs + sizeof(ent), fn.name.data(), fn.name.size());
        }
    }

    metadata_ofs_ = AlignUp(kFilePartitionOfs + cur_data_ofs, 16);
    const uint64_t dh_ofs = metadata_ofs_;
    const uint64_t dt_ofs = dh_ofs + dir_hash_bytes;
    const uint64_t fh_ofs = dt_ofs + dir_table_size;
    const uint64_t ft_ofs = fh_ofs + file_hash_bytes;
    const size_t meta_total = static_cast<size_t>((ft_ofs + file_table_size) - metadata_ofs_);

    metadata_.resize(meta_total);
    std::memcpy(metadata_.data() + (dh_ofs - metadata_ofs_), dir_hash_tbl.data(), dir_hash_bytes);
    std::memcpy(metadata_.data() + (dt_ofs - metadata_ofs_), dir_tbl.data(), dir_table_size);
    std::memcpy(metadata_.data() + (fh_ofs - metadata_ofs_), file_hash_tbl.data(), file_hash_bytes);
    if (file_table_size > 0u) {
        std::memcpy(metadata_.data() + (ft_ofs - metadata_ofs_), file_tbl.data(), file_table_size);
    }

    RomFsHeader hdr{};
    hdr.header_size = sizeof(RomFsHeader);
    hdr.dir_hash_table_ofs = dh_ofs;
    hdr.dir_hash_table_size = dir_hash_bytes;
    hdr.dir_table_ofs = dt_ofs;
    hdr.dir_table_size = dir_table_size;
    hdr.file_hash_table_ofs = fh_ofs;
    hdr.file_hash_table_size = file_hash_bytes;
    hdr.file_table_ofs = ft_ofs;
    hdr.file_table_size = file_table_size;
    hdr.file_partition_ofs = kFilePartitionOfs;
    std::memcpy(header_, &hdr, sizeof(hdr));

    total_size_ = metadata_ofs_ + meta_total;
    return true;
}

int VirtualRomFs::AcquireFd(size_t span_idx, size_t* lease) const {
    pthread_mutex_lock(&fd_mtx_);
    ++fd_use_clock_;
    size_t victim = kFdCacheSize;
    uint64_t oldest = UINT64_MAX;
    for (size_t i = 0; i < kFdCacheSize; ++i) {
        if (fd_cache_[i].span_idx == span_idx && fd_cache_[i].fd >= 0) {
            fd_cache_[i].last_use = fd_use_clock_;
            ++fd_cache_[i].readers;
            *lease = i;
            const int fd = fd_cache_[i].fd;
            pthread_mutex_unlock(&fd_mtx_);
            return fd;
        }
        if (fd_cache_[i].readers) continue;
        if (fd_cache_[i].fd < 0) {
            victim = i;
            oldest = 0;
        } else if (fd_cache_[i].last_use < oldest) {
            oldest = fd_cache_[i].last_use;
            victim = i;
        }
    }
    *lease = victim;
    const uint32_t hp_idx = spans_[span_idx].host_path_idx;
    const char* hp_cstr = (hp_idx < host_paths_.size()) ? host_paths_[hp_idx].c_str() : "";
    if (victim == kFdCacheSize) {
        pthread_mutex_unlock(&fd_mtx_);
        return hp_cstr[0] ? open(hp_cstr, O_RDONLY) : -1;
    }
    if (fd_cache_[victim].fd >= 0) {
        close(fd_cache_[victim].fd);
        fd_cache_[victim].fd = -1;
        fd_cache_[victim].span_idx = SIZE_MAX;
    }
    const int fd = hp_cstr[0] ? open(hp_cstr, O_RDONLY) : -1;
    if (fd >= 0) {
        fd_cache_[victim].span_idx = span_idx;
        fd_cache_[victim].fd = fd;
        fd_cache_[victim].last_use = fd_use_clock_;
        fd_cache_[victim].readers = 1;
    }
    pthread_mutex_unlock(&fd_mtx_);
    return fd;
}

void VirtualRomFs::ReleaseFd(int fd, size_t lease) const {
    if (lease == kFdCacheSize) {
        close(fd);
        return;
    }
    pthread_mutex_lock(&fd_mtx_);
    --fd_cache_[lease].readers;
    pthread_mutex_unlock(&fd_mtx_);
}

size_t VirtualRomFs::Read(uint64_t offset, uint8_t* dst, size_t size) const {
    if (!dst || size == 0 || offset >= total_size_) return 0;
    const size_t avail = static_cast<size_t>(std::min<uint64_t>(size, total_size_ - offset));
    // Only actual RomFS padding reads as zero. A failed backing read leaves its suffix untouched.

    size_t done = 0;
    while (done < avail) {
        const uint64_t pos = offset + done;
        const size_t rem = avail - done;

        // 1. Header [0x00 .. 0x50)
        if (pos < sizeof(header_)) {
            const size_t n = std::min<size_t>(rem, sizeof(header_) - static_cast<size_t>(pos));
            std::memcpy(dst + done, header_ + pos, n);
            done += n;
            continue;
        }

        // 2. Padding [0x50 .. 0x200)
        if (pos < kFilePartitionOfs) {
            const size_t n = std::min<size_t>(rem, static_cast<size_t>(kFilePartitionOfs - pos));
            std::memset(dst + done, 0, n);
            done += n;
            continue;
        }

        // 3. Metadata [metadata_ofs_ .. total_size_)
        if (pos >= metadata_ofs_) {
            const size_t moff = static_cast<size_t>(pos - metadata_ofs_);
            const size_t n = std::min<size_t>(rem, metadata_.size() - moff);
            std::memcpy(dst + done, metadata_.data() + moff, n);
            done += n;
            continue;
        }

        // 4. File data partition [0x200 .. metadata_ofs_)
        const uint64_t rel = pos - kFilePartitionOfs;
        auto it = std::upper_bound(
            spans_.begin(), spans_.end(), rel,
            [](uint64_t r, const FileSpan& s) { return r < s.romfs_offset; });
        if (it == spans_.begin()) {
            const uint64_t gap = (it != spans_.end()) ? (it->romfs_offset - rel) : (metadata_ofs_ - pos);
            const size_t n = static_cast<size_t>(std::min<uint64_t>(rem, gap));
            std::memset(dst + done, 0, n);
            done += n;
            continue;
        }
        --it;
        const uint64_t span_end = it->romfs_offset + it->size;
        if (rel >= span_end) {
            auto next = it + 1;
            const uint64_t next_ofs = (next != spans_.end()) ? next->romfs_offset : (metadata_ofs_ - kFilePartitionOfs);
            const size_t n = static_cast<size_t>(std::min<uint64_t>(rem, next_ofs - rel));
            std::memset(dst + done, 0, n);
            done += n;
            continue;
        }
        const uint64_t file_off = rel - it->romfs_offset;
        const size_t take = static_cast<size_t>(std::min<uint64_t>(rem, span_end - rel));
        const size_t ra_bytes = static_cast<size_t>(HOT_PARAM(hle_fs_readahead_kb)) * 1024u;
        if (ra_bytes > 0u && take < ra_bytes) {
            const uint64_t span_idx = static_cast<uint64_t>(it - spans_.begin());
            pthread_mutex_lock(&ra_mtx_);
            if (ra_file_idx_ == span_idx &&
                file_off >= ra_file_off_ &&
                file_off + take <= ra_file_off_ + ra_len_) {
                std::memcpy(dst + done, ra_buf_.data() + static_cast<size_t>(file_off - ra_file_off_), take);
                pthread_mutex_unlock(&ra_mtx_);
                hot::GlobalHotConfig().RecordFsReadahead(true);
                done += take;
                continue;
            }
            const size_t fetch = static_cast<size_t>(std::min<uint64_t>(ra_bytes, span_end - rel));
            if (ra_buf_.size() < fetch) {
                ra_buf_.resize(fetch);
            }
            size_t got_ra = 0;
            if (it->mem_file_idx != UINT32_MAX && it->mem_file_idx < mem_files_.size()) {
                const auto& mf = mem_files_[it->mem_file_idx];
                if (file_off < mf.size()) {
                    got_ra = std::min<size_t>(fetch, mf.size() - static_cast<size_t>(file_off));
                    std::memcpy(ra_buf_.data(), mf.data() + static_cast<size_t>(file_off), got_ra);
                }
            } else if (nup_ != nullptr && it->nup_file_idx != UINT32_MAX) {
                got_ra = nup_->ReadFileRange(it->nup_file_idx, file_off, ra_buf_.data(), fetch);
            } else {
                size_t lease;
                const int fd = AcquireFd(static_cast<size_t>(span_idx), &lease);
                if (fd >= 0) {
                    while (got_ra < fetch) {
                        const ssize_t r = pread(fd, ra_buf_.data() + got_ra, fetch - got_ra,
                                                static_cast<off_t>(file_off + got_ra));
                        if (r > 0) {
                            got_ra += static_cast<size_t>(r);
                        } else if (r < 0 && errno == EINTR) {
                            continue;
                        } else {
                            break;
                        }
                    }
                    ReleaseFd(fd, lease);
                }
            }
            ra_file_idx_ = span_idx;
            ra_file_off_ = file_off;
            ra_len_ = got_ra;
            const size_t copy_n = std::min(take, got_ra);
            if (copy_n > 0u) {
                std::memcpy(dst + done, ra_buf_.data(), copy_n);
            }
            pthread_mutex_unlock(&ra_mtx_);
            hot::GlobalHotConfig().RecordFsReadahead(false);
            if (copy_n != take) return done + copy_n;
            done += take;
            continue;
        }
        if (it->mem_file_idx != UINT32_MAX && it->mem_file_idx < mem_files_.size()) {
            const auto& mf = mem_files_[it->mem_file_idx];
            if (file_off >= mf.size()) return done;
            const size_t got = std::min<size_t>(take, mf.size() - static_cast<size_t>(file_off));
            std::memcpy(dst + done, mf.data() + static_cast<size_t>(file_off), got);
            if (got != take) return done + got;
        } else if (nup_ != nullptr && it->nup_file_idx != UINT32_MAX) {
            const size_t got = nup_->ReadFileRange(it->nup_file_idx, file_off, dst + done, take);
            if (got != take) return done + got;
        } else {
            const size_t idx = static_cast<size_t>(it - spans_.begin());
            size_t lease;
            const int fd = AcquireFd(idx, &lease);
            if (fd >= 0) {
                size_t got = 0;
                while (got < take) {
                    const ssize_t r = pread(fd, dst + done + got, take - got, static_cast<off_t>(file_off + got));
                    if (r > 0) {
                        got += static_cast<size_t>(r);
                    } else if (r < 0 && errno == EINTR) {
                        continue;
                    } else {
                        break;
                    }
                }
                ReleaseFd(fd, lease);
                if (got != take) return done + got;
            } else {
                return done;
            }
        }
        done += take;
    }
    return avail;
}

bool VirtualRomFs::LookupRawFileBacking(uint64_t offset, size_t len, int* out_fd, uint64_t* out_file_off,
                                        uint64_t* out_generation, const char** out_path) const {
    if (!nup_ || !out_fd || !out_file_off || len == 0u ||
        offset < kFilePartitionOfs || offset >= metadata_ofs_ || len > metadata_ofs_ - offset) {
        return false;
    }
    const uint64_t rel = offset - kFilePartitionOfs;
    auto it = std::upper_bound(
        spans_.begin(), spans_.end(), rel,
        [](uint64_t r, const FileSpan& s) { return r < s.romfs_offset; });
    if (it == spans_.begin()) return false;
    --it;
    if (rel < it->romfs_offset || it->nup_file_idx == UINT32_MAX) return false;
    const uint64_t foff = rel - it->romfs_offset;
    if (foff > it->size || len > it->size - foff) return false;
    if (it->mem_file_idx != UINT32_MAX ||
        !nup_->LookupRawFileBacking(it->nup_file_idx, foff, len, out_fd, out_file_off, out_path)) return false;
    if (out_generation) *out_generation = nup_->BackingGeneration();
    return true;
}

void VirtualRomFs::DescribeOffset(uint64_t offset, char* out, size_t out_cap) const {
    if (!out || out_cap == 0) return;
    if (offset < kFilePartitionOfs) {
        std::snprintf(out, out_cap, "<header+0x%llx>", static_cast<unsigned long long>(offset));
        return;
    }
    if (offset >= metadata_ofs_) {
        std::snprintf(out, out_cap, "<meta+0x%llx>", static_cast<unsigned long long>(offset - metadata_ofs_));
        return;
    }
    const uint64_t rel = offset - kFilePartitionOfs;
    auto it = std::upper_bound(
        spans_.begin(), spans_.end(), rel,
        [](uint64_t r, const FileSpan& s) { return r < s.romfs_offset; });
    if (it == spans_.begin()) {
        std::snprintf(out, out_cap, "<gap>");
        return;
    }
    --it;
    const uint64_t foff = rel - it->romfs_offset;
    if (it->mem_file_idx != UINT32_MAX) {
        std::snprintf(out, out_cap, "<mem:%u>(fsz=0x%llx foff=0x%llx)",
                      it->mem_file_idx, static_cast<unsigned long long>(it->size),
                      static_cast<unsigned long long>(foff));
    } else if (nup_ != nullptr && it->nup_file_idx != UINT32_MAX) {
        const auto& nf = nup_->Files()[it->nup_file_idx];
        const auto fn_sv = nup_->FileName(nf);
        std::snprintf(out, out_cap, "%.*s(idx=%u codec=%u fsz=0x%llx foff=0x%llx)",
                      static_cast<int>(fn_sv.size()), fn_sv.data(),
                      it->nup_file_idx, static_cast<unsigned>(nf.codec),
                      static_cast<unsigned long long>(nf.size), static_cast<unsigned long long>(foff));
    } else {
        const char* hp = (it->host_path_idx < host_paths_.size()) ? host_paths_[it->host_path_idx].c_str() : "";
        std::snprintf(out, out_cap, "%s(fsz=0x%llx foff=0x%llx)",
                      hp, static_cast<unsigned long long>(it->size),
                      static_cast<unsigned long long>(foff));
    }
}

} // namespace mariachii::loader
