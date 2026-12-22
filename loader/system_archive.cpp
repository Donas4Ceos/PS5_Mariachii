// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "loader/system_archive.h"

#include "platform/ps5/log.h"

#include <array>
#include <cstddef>
#include <cstring>
#include <pthread.h>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace mariachii::loader {

namespace {

constexpr uint64_t kSysDataBase = 0x0100000000000800ull;
constexpr uint64_t kSysDataEnd = 0x01000000000008FFull;
constexpr uint64_t kIdMiiModel = 0x0100000000000802ull;
constexpr uint64_t kIdNgWord1 = 0x0100000000000806ull;
constexpr uint64_t kIdNgWord2 = 0x0100000000000823ull;

void WriteU16Le(std::vector<uint8_t>& buf, size_t off, uint16_t v) {
    buf[off] = static_cast<uint8_t>(v & 0xFFu);
    buf[off + 1u] = static_cast<uint8_t>((v >> 8) & 0xFFu);
}

void WriteU32Le(std::vector<uint8_t>& buf, size_t off, uint32_t v) {
    buf[off] = static_cast<uint8_t>(v & 0xFFu);
    buf[off + 1u] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    buf[off + 2u] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    buf[off + 3u] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

void WriteArchiveHeader(std::vector<uint8_t>& buf, const char magic[4], size_t kinds) {
    std::memcpy(buf.data(), magic, 4u);
    WriteU32Le(buf, 4u, 1u);
    for (size_t k = 0; k < kinds; ++k) {
        WriteU32Le(buf, 0x0Cu + k * 4u, 0x1000u);
        WriteU32Le(buf, 0x0Cu + (kinds + k) * 4u, 0x1000u);
    }
}

// Writes a valid zlib stream containing a single final stored-DEFLATE block of `size` zero bytes.
// Adler-32 of `size` zero bytes is (size << 16) | 1 (big-endian trailer).
void WriteBlankZlib(std::vector<uint8_t>& buf, size_t off, uint16_t size) {
    buf[off] = 0x78u;
    buf[off + 1u] = 0x01u;
    buf[off + 2u] = 0x01u;
    WriteU16Le(buf, off + 3u, size);
    WriteU16Le(buf, off + 5u, static_cast<uint16_t>(~size));
    // Payload bytes [off + 7 .. off + 7 + size) are already zero-initialized.
    buf[off + 7u + size] = static_cast<uint8_t>((size >> 8) & 0xFFu);
    buf[off + 8u + size] = static_cast<uint8_t>(size & 0xFFu);
    buf[off + 9u + size] = 0x00u;
    buf[off + 10u + size] = 0x01u;
}

std::vector<uint8_t> BuildBlankTextures() {
    constexpr size_t kDataOffset = 0x2430u;
    constexpr uint32_t kDataBytes = 0x200u;
    constexpr uint32_t kZlibOverhead = 11u;

    struct KindDesc {
        uint16_t count;
        uint8_t format;
    };
    constexpr std::array<KindDesc, 11> kKinds{{
        {132, 4}, {62, 8}, {24, 8}, {2, 10}, {12, 10}, {12, 10},
        {20, 1}, {2, 8}, {37, 8}, {6, 9}, {18, 1},
    }};
    static_assert(0x64u + 327u * 0x1Cu <= kDataOffset);

    std::vector<uint8_t> data(kDataOffset + kDataBytes + kZlibOverhead, 0u);
    WriteArchiveHeader(data, "NFTR", kKinds.size());
    size_t entry = 0x64u;
    for (const auto& kind : kKinds) {
        for (uint16_t i = 0; i < kind.count; ++i, entry += 0x1Cu) {
            WriteU32Le(data, entry, static_cast<uint32_t>(kDataOffset));
            WriteU32Le(data, entry + 4u, kDataBytes);
            WriteU32Le(data, entry + 8u, kDataBytes + kZlibOverhead);
            WriteU32Le(data, entry + 0x10u, kDataBytes);
            WriteU16Le(data, entry + 0x14u, 8u);
            WriteU16Le(data, entry + 0x16u, 8u);
            data[entry + 0x18u] = 1u;
            data[entry + 0x19u] = kind.format;
        }
    }
    WriteBlankZlib(data, kDataOffset, static_cast<uint16_t>(kDataBytes));
    return data;
}

std::vector<uint8_t> BuildBlankShapes() {
    constexpr size_t kDataOffset = 0x14DE0u;
    constexpr uint32_t kDataBytes = 0x20u;
    constexpr uint32_t kZlibOverhead = 11u;
    constexpr size_t kShapeCount = 857u;
    static_assert(0x6Cu + kShapeCount * 0x58u + 132u * 0x48u + 12u * 0x24u <= kDataOffset);

    std::vector<uint8_t> data(kDataOffset + kDataBytes + kZlibOverhead, 0u);
    WriteArchiveHeader(data, "NFSR", 12u);
    for (size_t i = 0; i < kShapeCount; ++i) {
        const size_t entry = 0x6Cu + i * 0x58u;
        WriteU32Le(data, entry, static_cast<uint32_t>(kDataOffset));
        WriteU32Le(data, entry + 4u, kDataBytes);
        WriteU32Le(data, entry + 8u, kDataBytes + kZlibOverhead);
        WriteU32Le(data, entry + 36u, 8u);  // One position vertex (four half floats)
        WriteU32Le(data, entry + 56u, 0x10u);
        WriteU32Le(data, entry + 60u, 6u);  // Three u16 indices referencing vertex zero
    }
    WriteBlankZlib(data, kDataOffset, static_cast<uint16_t>(kDataBytes));
    return data;
}

std::unique_ptr<VirtualRomFs> BuildMiiModelArchive() {
    const std::vector<uint8_t> textures = BuildBlankTextures();
    const std::vector<uint8_t> shapes = BuildBlankShapes();

    std::vector<std::pair<std::string, std::vector<uint8_t>>> files;
    files.reserve(6u);
    for (const char* name : {"NXTextureLowLinear.dat", "NXTextureLowSRGB.dat",
                             "NXTextureMidLinear.dat", "NXTextureMidSRGB.dat"}) {
        files.emplace_back(name, textures);
    }
    for (const char* name : {"ShapeHigh.dat", "ShapeMid.dat"}) {
        files.emplace_back(name, shapes);
    }

    auto fs = std::make_unique<VirtualRomFs>();
    if (!fs->MountMemoryFiles(files)) return nullptr;
    return fs;
}

std::unique_ptr<VirtualRomFs> BuildNgWord1Archive() {
    constexpr size_t kNumFiles = 16u;
    static constexpr uint8_t kVersionDat[4] = {0x00u, 0x00u, 0x00u, 0x20u};
    // UTF-16BE BOM + "^verybadword$\n" placeholder entry matching clean-room filter layout.
    static constexpr uint8_t kWordTxt[30] = {
        0xFEu, 0xFFu, 0x00u, 0x5Eu, 0x00u, 0x76u, 0x00u, 0x65u, 0x00u, 0x72u,
        0x00u, 0x79u, 0x00u, 0x62u, 0x00u, 0x61u, 0x00u, 0x64u, 0x00u, 0x77u,
        0x00u, 0x6Fu, 0x00u, 0x72u, 0x00u, 0x64u, 0x00u, 0x24u, 0x00u, 0x0Au,
    };
    const std::vector<uint8_t> word_bytes(kWordTxt, kWordTxt + sizeof(kWordTxt));
    const std::vector<uint8_t> ver_bytes(kVersionDat, kVersionDat + sizeof(kVersionDat));

    std::vector<std::pair<std::string, std::vector<uint8_t>>> files;
    files.reserve(kNumFiles + 2u);
    for (size_t i = 0; i < kNumFiles; ++i) {
        files.emplace_back(std::to_string(i) + ".txt", word_bytes);
    }
    files.emplace_back("common.txt", word_bytes);
    files.emplace_back("version.dat", ver_bytes);

    auto fs = std::make_unique<VirtualRomFs>();
    if (!fs->MountMemoryFiles(files)) return nullptr;
    return fs;
}

std::unique_ptr<VirtualRomFs> BuildNgWord2Archive() {
    constexpr size_t kNumGroups = 16u;
    static constexpr uint8_t kVersionDat[4] = {0x00u, 0x00u, 0x00u, 0x1Au};
    // Empty gzipped automaton payload (deserializes to zero filtered entries).
    static constexpr uint8_t kEmptyAcData[44] = {
        0x1Fu, 0x8Bu, 0x08u, 0x08u, 0xD5u, 0x2Cu, 0x09u, 0x5Cu, 0x04u, 0x00u, 0x61u,
        0x63u, 0x72u, 0x61u, 0x77u, 0x00u, 0xEDu, 0xC1u, 0x01u, 0x0Du, 0x00u, 0x00u,
        0x00u, 0xC2u, 0x20u, 0xFBu, 0xA7u, 0xB6u, 0xC7u, 0x07u, 0x0Cu, 0x00u, 0x00u,
        0x00u, 0xC8u, 0x3Bu, 0x11u, 0x00u, 0x1Cu, 0xC7u, 0x00u, 0x10u, 0x00u, 0x00u,
    };
    const std::vector<uint8_t> ac_bytes(kEmptyAcData, kEmptyAcData + sizeof(kEmptyAcData));
    const std::vector<uint8_t> ver_bytes(kVersionDat, kVersionDat + sizeof(kVersionDat));

    std::vector<std::pair<std::string, std::vector<uint8_t>>> files;
    files.reserve(kNumGroups * 3u + 4u);
    for (size_t i = 0; i < kNumGroups; ++i) {
        const std::string idx = std::to_string(i);
        files.emplace_back("ac_" + idx + "_b1_nx", ac_bytes);
        files.emplace_back("ac_" + idx + "_b2_nx", ac_bytes);
        files.emplace_back("ac_" + idx + "_not_b_nx", ac_bytes);
    }
    files.emplace_back("ac_common_b1_nx", ac_bytes);
    files.emplace_back("ac_common_b2_nx", ac_bytes);
    files.emplace_back("ac_common_not_b_nx", ac_bytes);
    files.emplace_back("version.dat", ver_bytes);

    auto fs = std::make_unique<VirtualRomFs>();
    if (!fs->MountMemoryFiles(files)) return nullptr;
    return fs;
}

void LogUnknownSystemArchiveOnce(uint64_t data_id) {
    static pthread_mutex_t s_mtx = PTHREAD_MUTEX_INITIALIZER;
    static std::unordered_set<uint64_t> s_seen;
    bool first = false;
    pthread_mutex_lock(&s_mtx);
    first = s_seen.insert(data_id).second;
    pthread_mutex_unlock(&s_mtx);
    if (first) {
        platform::Log("sysdata: serving empty synthetic RomFS for unknown system data %016llX",
                      static_cast<unsigned long long>(data_id));
    }
}

} // namespace

std::unique_ptr<VirtualRomFs> SynthesizeSystemArchive(uint64_t data_id) {
    const uint64_t norm_id = ((data_id >> 56) == 0x04ull)
                                 ? ((data_id & 0x00FFFFFFFFFFFFFFull) | 0x0100000000000000ull)
                                 : data_id;
    switch (norm_id) {
    case kIdMiiModel:
        if (auto fs = BuildMiiModelArchive()) {
            platform::Log("sysdata: synthesized clean-room model archive for %016llX (%zu files)",
                          static_cast<unsigned long long>(data_id), fs->FileCount());
            return fs;
        }
        return nullptr;
    case kIdNgWord1:
        if (auto fs = BuildNgWord1Archive()) {
            platform::Log("sysdata: synthesized clean-room word-filter v1 archive for %016llX (%zu files)",
                          static_cast<unsigned long long>(data_id), fs->FileCount());
            return fs;
        }
        return nullptr;
    case kIdNgWord2:
        if (auto fs = BuildNgWord2Archive()) {
            platform::Log("sysdata: synthesized clean-room word-filter v2 archive for %016llX (%zu files)",
                          static_cast<unsigned long long>(data_id), fs->FileCount());
            return fs;
        }
        return nullptr;
    default:
        break;
    }

    if (norm_id >= kSysDataBase && norm_id <= kSysDataEnd) {
        LogUnknownSystemArchiveOnce(data_id);
        auto fs = std::make_unique<VirtualRomFs>();
        if (!fs->MountMemoryFiles({})) return nullptr;
        return fs;
    }
    return nullptr;
}

} // namespace mariachii::loader
