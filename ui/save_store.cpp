// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "ui/save_store.h"
#include "platform/file_status.h"

#include <minizip/unzip.h>
#include <minizip/zip.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <memory>
#include <sys/stat.h>
#include <unistd.h>

namespace mariachii::ui {
namespace {

using Result = SaveStore::Result;
using Kind = SaveStore::Kind;
using Snapshot = SaveStore::Snapshot;
using Timeline = SaveStore::Timeline;

constexpr uint64_t kMaxBytes = 8ull << 30;
constexpr unsigned kMaxEntries = 60000;
constexpr unsigned kMaxDepth = 24;
constexpr size_t kMaxPath = 420;
constexpr size_t kBlock = 128 * 1024;

std::string Id(uint64_t program) {
    char id[17]{};
    std::snprintf(id, sizeof(id), "%016llX", static_cast<unsigned long long>(program));
    return id;
}

bool Absent(const std::string& path) {
    struct stat s{};
    return platform::StatNoFollow(path.c_str(), &s) != 0 && errno == ENOENT;
}

bool Directory(const std::string& path) {
    struct stat s{};
    return platform::StatNoFollow(path.c_str(), &s) == 0 && S_ISDIR(s.st_mode);
}

bool Make(const std::string& path) {
    return ::mkdir(path.c_str(), 0755) == 0 || (errno == EEXIST && Directory(path));
}

bool SafeName(const std::string& name) {
    if (name.empty() || name == "." || name == ".." || name.size() > 255) return false;
    return std::none_of(name.begin(), name.end(), [](unsigned char ch) {
        return ch < 32 || ch == 127 || ch == '/' || ch == '\\' || ch == ':';
    });
}

bool SafeLabel(const std::string& s) {
    return s.size() <= 36 && (s.empty() || SafeName(s));
}

bool ValidZipName(const std::string& file) {
    return file.size() == 24 && file.starts_with("m-") && file.ends_with(".zip") &&
           file.find_first_not_of("0123456789", 2) == 20;
}

bool Move(const std::string& from, const std::string& to) {
    return ::rename(from.c_str(), to.c_str()) == 0;
}

bool Flush(const std::string& file) {
    const int fd = ::open(file.c_str(), O_RDWR | O_NOFOLLOW);
    if (fd < 0) return false;
    const bool ok = ::fsync(fd) == 0;
    return ::close(fd) == 0 && ok;
}

struct Item {
    std::string relative;
    uint64_t size;
    bool folder;
};

struct Tree {
    std::vector<Item> entries;
    uint64_t bytes = 0;
    unsigned files = 0;
    std::time_t modified = 0;
};

// Record empty directories too. Refuse devices, links and unverifiable subtrees.
bool Walk(const std::string& root, const std::string& prefix, unsigned depth, Tree& tree) {
    if (depth > kMaxDepth) return false;
    DIR* dir = ::opendir((root + prefix).c_str());
    if (!dir) return false;
    bool ok = true;
    while (ok) {
        errno = 0;
        auto* d = ::readdir(dir);
        if (!d) {
            ok = errno == 0;
            break;
        }
        const std::string part(d->d_name);
        if (part == "." || part == "..") continue;
        const auto rel = prefix + part;
        struct stat s{};
        if (!SafeName(part) || rel.size() > kMaxPath || tree.entries.size() >= kMaxEntries ||
            platform::StatNoFollow((root + rel).c_str(), &s) != 0) {
            ok = false;
        } else if (S_ISDIR(s.st_mode)) {
            tree.entries.push_back({rel + "/", 0, true});
            ok = Walk(root, rel + "/", depth + 1, tree);
        } else if (S_ISREG(s.st_mode) && s.st_size >= 0 && uint64_t(s.st_size) <= kMaxBytes - tree.bytes) {
            tree.entries.push_back({rel, uint64_t(s.st_size), false});
            tree.bytes += s.st_size;
            ++tree.files;
            tree.modified = std::max(tree.modified, s.st_mtime);
        } else {
            ok = false;
        }
    }
    return ::closedir(dir) == 0 && ok;
}

// Only used for the store's private staging and rollback directories.
bool RemoveTemp(const std::string& path) {
    if (Absent(path)) return true;
    Tree tree;
    if (!Directory(path) || !Walk(path + "/", "", 0, tree)) return false;
    for (auto it = tree.entries.rbegin(); it != tree.entries.rend(); ++it) {
        const std::string file = path + "/" + it->relative;
        if ((it->folder ? ::rmdir(file.c_str()) : ::unlink(file.c_str())) != 0) return false;
    }
    return ::rmdir(path.c_str()) == 0;
}

bool ZipEntry(zipFile zip, const std::string& name, uint64_t size) {
    return zipOpenNewFileInZip64(zip, name.c_str(), nullptr, nullptr, 0, nullptr, 0, nullptr,
                                 Z_DEFLATED, Z_BEST_SPEED, size >= 0xffffffffull) == ZIP_OK;
}

bool Pack(zipFile archive, const std::string& root, const Tree& tree, const Snapshot& info, uint64_t program) {
    const std::string record = "Mariachii 1 " + Id(program) + " " + std::to_string(int(info.kind)) + " " +
        std::to_string(info.created) + " " + std::to_string(tree.entries.size()) + " " +
        std::to_string(tree.bytes) + "\n" + info.label + "\n";
    if (!ZipEntry(archive, "Mariachii.txt", record.size())) return false;
    const bool wrote = zipWriteInFileInZip(archive, record.data(), unsigned(record.size())) == ZIP_OK;
    if (zipCloseFileInZip(archive) != ZIP_OK || !wrote) return false;
    std::vector<unsigned char> buf(kBlock);
    for (const auto& item : tree.entries) {
        if (!ZipEntry(archive, "save/" + item.relative, item.size)) return false;
        bool ok = true;
        if (!item.folder) {
            const int fd = ::open((root + "/" + item.relative).c_str(), O_RDONLY | O_NOFOLLOW);
            uint64_t left = item.size;
            ok = fd >= 0;
            while (ok && left) {
                const auto count = ::read(fd, buf.data(), std::min<uint64_t>(buf.size(), left));
                if (count < 0 && errno == EINTR) continue;
                ok = count > 0 && zipWriteInFileInZip(archive, buf.data(), unsigned(count)) == ZIP_OK;
                if (ok) left -= count;
            }
            if (ok) ok = ::read(fd, buf.data(), 1) == 0;
            if (fd >= 0 && ::close(fd) != 0) ok = false;
        }
        if (zipCloseFileInZip(archive) != ZIP_OK || !ok) return false;
    }
    return true;
}

bool Member(unzFile file, unz_file_info64& info, std::string& name) {
    char raw[kMaxPath + 8]{};
    if (unzGetCurrentFileInfo64(file, &info, raw, sizeof(raw), nullptr, 0, nullptr, 0) != UNZ_OK ||
        !info.size_filename || info.size_filename >= sizeof(raw) || std::strlen(raw) != info.size_filename ||
        (info.flag & 1) || (info.compression_method != 0 && info.compression_method != Z_DEFLATED)) return false;
    const unsigned type = (info.external_fa >> 16) & S_IFMT;
    if (type && type != S_IFDIR && type != S_IFREG) return false;
    name = raw;
    return true;
}

bool ReadHeader(unzFile file, uint64_t program, Snapshot& copy, unsigned& count, uint64_t& bytes) {
    unz_global_info64 global{};
    unz_file_info64 info{};
    std::string name;
    if (unzGetGlobalInfo64(file, &global) != UNZ_OK || global.number_entry < 2 ||
        global.number_entry > kMaxEntries + 1 || unzGoToFirstFile(file) != UNZ_OK ||
        !Member(file, info, name) || name != "Mariachii.txt" || info.uncompressed_size > 240 ||
        unzOpenCurrentFile(file) != UNZ_OK) return false;
    char raw[256]{};
    const int n = unzReadCurrentFile(file, raw, sizeof(raw));
    if (unzCloseCurrentFile(file) != UNZ_OK || n <= 0 || unsigned(n) != info.uncompressed_size ||
        std::strlen(raw) != size_t(n) || raw[n - 1] != '\n') return false;
    unsigned long long game = 0, stamp = 0, size = 0;
    unsigned kind = 0;
    int end = 0;
    if (std::sscanf(raw, "Mariachii 1 %16llx %1u %12llu %5u %11llu%n", &game, &kind, &stamp, &count, &size,
                    &end) != 5 || end >= n - 1 || raw[end] != '\n' || game != program ||
        kind > unsigned(Kind::Portable) || count + 1 != global.number_entry || size > kMaxBytes) return false;
    copy.created = static_cast<std::time_t>(stamp);
    copy.kind = Kind(kind);
    copy.label.assign(raw + end + 1, size_t(n - end - 2));
    bytes = size;
    return SafeLabel(copy.label);
}

bool Allowed(const std::string& rel) {
    if (rel.empty() || rel.size() > kMaxPath + 1) return false;
    size_t depth = 0;
    for (size_t from = 0; from < rel.size();) {
        const size_t slash = rel.find('/', from);
        if (!SafeName(rel.substr(from, slash - from))) return false;
        if (slash == std::string::npos) break;
        if (++depth > kMaxDepth) return false;
        from = slash + 1;
    }
    return true;
}

// A null destination verifies all streams and CRCs without creating files.
bool ReadZip(const std::string& path, uint64_t program, Snapshot& copy, bool header_only,
             const std::string* dest = nullptr) {
    struct stat st{};
    if (platform::StatNoFollow(path.c_str(), &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0) return false;
    auto file = unzOpen64(path.c_str());
    if (!file) return false;
    copy.size = uint64_t(st.st_size);
    unsigned count = 0, regular = 0;
    uint64_t left = 0;
    bool ok = ReadHeader(file, program, copy, count, left);
    if (!header_only && ok) {
        std::vector<unsigned char> buf(kBlock);
        for (unsigned i = 0; ok && i < count; ++i) {
            unz_file_info64 info{};
            std::string name;
            if (unzGoToNextFile(file) != UNZ_OK || !Member(file, info, name) || !name.starts_with("save/") ||
                !Allowed(name.substr(5)) || info.uncompressed_size > left) {
                ok = false;
                break;
            }
            const bool folder = name.ends_with('/');
            if (folder && info.uncompressed_size) {
                ok = false;
                break;
            }
            if (unzOpenCurrentFile(file) != UNZ_OK) {
                ok = false;
                break;
            }
            int fd = -1;
            if (dest) {
                const auto target = *dest + "/" + name.substr(5);
                if (folder) ok = ::mkdir(target.c_str(), 0755) == 0;
                else {
                    fd = ::open(target.c_str(), O_CREAT | O_WRONLY | O_EXCL | O_NOFOLLOW, 0644);
                    ok = fd >= 0;
                }
            }
            if (!folder) ++regular;
            uint64_t remaining = info.uncompressed_size;
            while (ok) {
                const int n = unzReadCurrentFile(file, buf.data(), unsigned(buf.size()));
                if (!n) break;
                if (n < 0 || unsigned(n) > remaining) {
                    ok = false;
                    break;
                }
                for (int pos = 0; fd >= 0 && pos < n;) {
                    const auto wrote = ::write(fd, buf.data() + pos, n - pos);
                    if (wrote < 0 && errno == EINTR) continue;
                    if (wrote <= 0) { ok = false; break; }
                    pos += int(wrote);
                }
                remaining -= n;
            }
            if (fd >= 0) {
                if (::fsync(fd) != 0) ok = false;
                if (::close(fd) != 0) ok = false;
            }
            if (unzCloseCurrentFile(file) != UNZ_OK || remaining) ok = false;
            left -= info.uncompressed_size;
        }
        if (left || !regular) ok = false;
    }
    return unzClose(file) == UNZ_OK && ok;
}

} // namespace

SaveStore::SaveStore(std::string profile, uint64_t program, std::string mounts)
    : profile_(std::move(profile)), mounts_(std::move(mounts)), key_(Id(program)),
      local_(profile_ + "/backups/" + key_), live_(profile_ + "/save/" + key_),
      stage_(live_ + ".incoming"), previous_(live_ + ".previous"), discarded_(live_ + ".recycled"),
      program_(program) {}

bool SaveStore::MakeLocal() const {
    return program_ && Directory(profile_) && Make(profile_ + "/save") && Make(profile_ + "/backups") &&
           Make(local_);
}

std::string SaveStore::UsbRoot(const std::string& mounts) {
    for (int i = 0; i < 8; ++i) {
        const auto drive = mounts + "/usb" + std::to_string(i);
        if (Directory(drive)) return drive;
    }
    return {};
}

std::string SaveStore::UsbDir(int n) const {
    if (n < 0 || n >= 8) return {};
    const auto drive = mounts_ + "/usb" + std::to_string(n);
    const auto base = drive + "/mariachii";
    const auto dir = base + "/saves/" + key_;
    if (!Directory(drive) || !Directory(base) || !Directory(base + "/saves") || !Directory(dir)) return {};
    return dir;
}

Result SaveStore::Recover() const {
    if (!program_) return Result::Invalid;
    if (!Directory(profile_)) return Result::IoError;
    if (Absent(profile_ + "/save")) return Result::Ok;
    if (!Directory(profile_ + "/save") || (!Absent(live_) && !Directory(live_))) return Result::IoError;
    bool restored = false;
    // The first rename parked the original. A crash before the second must put it back.
    if (!Absent(previous_)) {
        if (!Directory(previous_)) return Result::IoError;
        if (Absent(live_)) {
            if (!Move(previous_, live_)) return Result::IoError;
            restored = true;
        } else if (!RemoveTemp(previous_)) return Result::IoError;
    }
    if (!RemoveTemp(stage_) || !RemoveTemp(discarded_)) return Result::IoError;
    return restored ? Result::Recovered : Result::Ok;
}

bool SaveStore::List(const std::string& path, int usb, Timeline& result) const {
    if (path.empty() || Absent(path)) return true;
    if (!Directory(path)) return false;
    DIR* dir = ::opendir(path.c_str());
    if (!dir) return false;
    bool ok = true;
    for (;;) {
        errno = 0;
        auto* d = ::readdir(dir);
        if (!d) { ok = errno == 0; break; }
        std::string file(d->d_name);
        if (!ValidZipName(file)) continue;
        Snapshot entry;
        if (!ReadZip(path + "/" + file, program_, entry, true)) continue;
        entry.file = std::move(file);
        entry.usb = usb;
        result.copies.push_back(std::move(entry));
    }
    return ::closedir(dir) == 0 && ok;
}

// Expire only this player's recycled archives. Opening the history also
// performs cleanup for titles that have not been played again since deletion.
static void PruneBin(const std::string& local, SaveStore::Timeline& history) {
    const auto cutoff = std::time(nullptr) - SaveStore::kRecycleDays * 86400;
    std::erase_if(history.copies, [&](const Snapshot& copy) {
        if (copy.usb >= 0 || copy.kind != Kind::Recycled || copy.created >= cutoff) return false;
        char prefix[24]{};
        std::snprintf(prefix, sizeof(prefix), "m-%012lld", static_cast<long long>(copy.created));
        return copy.file.starts_with(prefix) && ::unlink((local + "/" + copy.file).c_str()) == 0;
    });
}

Result SaveStore::Inspect(Timeline& result) const {
    result = {};
    auto status = Recover();
    if (status != Result::Ok && status != Result::Recovered) return status;
    if (Directory(live_)) {
        Tree tree;
        if (!Walk(live_ + "/", "", 0, tree)) return Result::IoError;
        result.modified = tree.modified;
        result.files = tree.files;
        result.bytes = tree.bytes;
    }
    if (!Absent(profile_ + "/backups") && !Directory(profile_ + "/backups")) return Result::IoError;
    if (!List(local_, -1, result)) return Result::IoError;
    PruneBin(local_, result);
    result.usb = !UsbRoot(mounts_).empty();
    for (int drive = 0; drive < 8; ++drive) {
        if (!List(UsbDir(drive), drive, result)) return Result::IoError;
    }
    std::sort(result.copies.begin(), result.copies.end(), [](const auto& a, const auto& b) {
        if (a.created != b.created) return a.created > b.created;
        if (a.file != b.file) return a.file > b.file;
        return a.usb < b.usb;
    });
    return status;
}

Result SaveStore::Write(const std::string& dir, Kind kind, const std::string& label) const {
    if (!SafeLabel(label) || !program_) return Result::Invalid;
    if (Absent(live_)) return Result::Empty;
    Tree tree;
    if (!Directory(live_) || !Walk(live_ + "/", "", 0, tree)) return Result::IoError;
    if (!tree.files) return Result::Empty;
    Snapshot info;
    info.created = std::time(nullptr);
    info.label = label;
    info.kind = kind;
    if (info.created < 0) return Result::IoError;
    // Do not fill gaps left by rotation. New snapshots in the same second must sort last.
    char prefix[24]{};
    std::snprintf(prefix, sizeof(prefix), "m-%012lld", static_cast<long long>(info.created));
    unsigned next = 0;
    DIR* d = ::opendir(dir.c_str());
    if (!d) return Result::IoError;
    while (auto* ent = ::readdir(d)) {
        const std::string file = ent->d_name;
        if (file.starts_with(prefix) && (ValidZipName(file) ||
            (file.ends_with(".part") && ValidZipName(file.substr(0, file.size() - 5))))) {
            unsigned serial = 0;
            if (std::sscanf(file.c_str() + 14, "%6u", &serial) == 1) next = std::max(next, serial + 1);
        }
    }
    if (::closedir(d) || next >= 1000000) return Result::IoError;
    char suffix[16]{};
    std::snprintf(suffix, sizeof(suffix), "%06u.zip", next);
    const auto path = dir + "/" + prefix + suffix;
    const auto part = path + ".part";
    if (!Absent(path) || !Absent(part)) return Result::IoError;
    auto zip = zipOpen64(part.c_str(), APPEND_STATUS_CREATE);
    if (!zip) return Result::IoError;
    const bool packed = Pack(zip, live_, tree, info, program_);
    Snapshot verified;
    if (zipClose(zip, nullptr) != ZIP_OK || !packed || !Flush(part) ||
        !ReadZip(part, program_, verified, false) || !Absent(path) || !Move(part, path)) {
        ::unlink(part.c_str());
        return Result::IoError;
    }
    return Result::Ok;
}

Result SaveStore::Backup(Kind kind, const std::string& label) const {
    if (kind == Kind::Portable || kind == Kind::Recycled || !program_) return Result::Invalid;
    auto status = Recover();
    if (status != Result::Ok && status != Result::Recovered) return status;
    if (Absent(live_)) return Result::Empty;
    if (!MakeLocal()) return Result::IoError;
    const auto saved = Write(local_, kind, label);
    if (saved != Result::Ok) return saved;
    // Only rotate our own completed automatic copies. Named and pre-restore copies are permanent.
    Timeline list;
    if (List(local_, -1, list)) {
        PruneBin(local_, list);
        if (kind != Kind::Automatic) return Result::Ok;
        std::sort(list.copies.begin(), list.copies.end(), [](const auto& a, const auto& b) {
            return a.file > b.file;
        });
        unsigned autos = 0;
        for (const auto& item : list.copies) {
            if (item.kind == Kind::Automatic && ++autos > kAutomaticCopies) {
                ::unlink((local_ + "/" + item.file).c_str());
            }
        }
    }
    return Result::Ok;
}

Result SaveStore::Export() const {
    auto status = Recover();
    if (status != Result::Ok && status != Result::Recovered) return status;
    const auto drive = UsbRoot(mounts_);
    if (drive.empty()) return Result::NoUsb;
    const auto base = drive + "/mariachii";
    const auto dir = base + "/saves/" + key_;
    if (!Make(base) || !Make(base + "/saves") || !Make(dir)) return Result::IoError;
    return Write(dir, Kind::Portable, {});
}

Result SaveStore::Recycle() const {
    auto status = Recover();
    if (status != Result::Ok && status != Result::Recovered) return status;
    if (!MakeLocal()) return Result::IoError;
    status = Write(local_, Kind::Recycled, {});
    if (status != Result::Ok) return status;
    if (!Move(live_, discarded_)) return Result::IoError;
    RemoveTemp(discarded_);
    return Result::Ok;
}

Result SaveStore::Restore(const Snapshot& copy) const {
    if (!ValidZipName(copy.file) || !program_) return Result::Invalid;
    const auto status = Recover();
    if (status != Result::Ok && status != Result::Recovered) return status;
    if (!MakeLocal()) return Result::IoError;
    const auto dir = copy.usb < 0 ? local_ : UsbDir(copy.usb);
    if (dir.empty()) return Result::NoUsb;
    if (::mkdir(stage_.c_str(), 0755) != 0) return Result::IoError;
    Snapshot checked;
    if (!ReadZip(dir + "/" + copy.file, program_, checked, false, &stage_) ||
        checked.created != copy.created || checked.size != copy.size || checked.kind != copy.kind ||
        checked.label != copy.label) {
        RemoveTemp(stage_);
        return Result::Invalid;
    }
    const bool existing = Directory(live_);
    if (existing) {
        // Do not call Recover again between extraction and the two renames.
        const auto r = Write(local_, Kind::Previous, {});
        if ((r != Result::Ok && r != Result::Empty) || !Move(live_, previous_)) {
            RemoveTemp(stage_);
            return Result::IoError;
        }
    }
    if (!Move(stage_, live_)) {
        if (existing) Move(previous_, live_);
        RemoveTemp(stage_);
        return Result::IoError;
    }
    if (existing) RemoveTemp(previous_);
    return Result::Ok;
}

} // namespace mariachii::ui
