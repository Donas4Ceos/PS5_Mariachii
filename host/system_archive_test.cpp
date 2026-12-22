// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "kernel/ipc_hle.h"
#include "loader/system_archive.h"
#include "loader/virtual_romfs.h"
#include "platform/ps5/audio_out.h"

#include <zlib.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace {

int g_failures = 0;

void Check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_failures;
    }
}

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

struct RomFsDirEntry {
    uint32_t parent;
    uint32_t sibling;
    uint32_t child;
    uint32_t file;
    uint32_t hash;
    uint32_t name_size;
};

struct RomFsFileEntry {
    uint32_t parent;
    uint32_t sibling;
    uint64_t offset;
    uint64_t size;
    uint32_t hash;
    uint32_t name_size;
};

constexpr uint32_t kRomFsEmpty = 0xFFFFFFFFu;

bool ReadAll(const mariachii::loader::VirtualRomFs& fs, uint64_t off, void* dst, size_t len) {
    return fs.Read(off, static_cast<uint8_t*>(dst), len) == len;
}

bool ParseRomFs(const mariachii::loader::VirtualRomFs& fs,
                std::map<std::string, std::vector<uint8_t>>& out_files) {
    out_files.clear();
    RomFsHeader hdr{};
    if (!ReadAll(fs, 0, &hdr, sizeof(hdr))) return false;
    if (hdr.header_size != sizeof(RomFsHeader)) return false;
    if (hdr.file_partition_ofs != 0x200u) return false;
    if (hdr.dir_table_size < sizeof(RomFsDirEntry)) return false;

    std::vector<uint8_t> dir_tbl(static_cast<size_t>(hdr.dir_table_size));
    std::vector<uint8_t> file_tbl(static_cast<size_t>(hdr.file_table_size));
    if (!ReadAll(fs, hdr.dir_table_ofs, dir_tbl.data(), dir_tbl.size())) return false;
    if (!file_tbl.empty() && !ReadAll(fs, hdr.file_table_ofs, file_tbl.data(), file_tbl.size())) return false;

    auto walk = [&](auto&& self, uint32_t dir_ofs, const std::string& prefix) -> bool {
        if (dir_ofs + sizeof(RomFsDirEntry) > dir_tbl.size()) return false;
        RomFsDirEntry dent{};
        std::memcpy(&dent, dir_tbl.data() + dir_ofs, sizeof(dent));

        uint32_t fofs = dent.file;
        while (fofs != kRomFsEmpty) {
            if (fofs + sizeof(RomFsFileEntry) > file_tbl.size()) return false;
            RomFsFileEntry fent{};
            std::memcpy(&fent, file_tbl.data() + fofs, sizeof(fent));
            if (fofs + sizeof(RomFsFileEntry) + fent.name_size > file_tbl.size()) return false;
            std::string name(reinterpret_cast<const char*>(file_tbl.data() + fofs + sizeof(RomFsFileEntry)),
                             fent.name_size);
            std::string full_path = prefix.empty() ? name : (prefix + "/" + name);
            std::vector<uint8_t> data(static_cast<size_t>(fent.size));
            if (!data.empty() && !ReadAll(fs, hdr.file_partition_ofs + fent.offset, data.data(), data.size())) {
                return false;
            }
            out_files.emplace(std::move(full_path), std::move(data));
            fofs = fent.sibling;
        }

        uint32_t cofs = dent.child;
        while (cofs != kRomFsEmpty) {
            if (cofs + sizeof(RomFsDirEntry) > dir_tbl.size()) return false;
            RomFsDirEntry cent{};
            std::memcpy(&cent, dir_tbl.data() + cofs, sizeof(cent));
            if (cofs + sizeof(RomFsDirEntry) + cent.name_size > dir_tbl.size()) return false;
            std::string name(reinterpret_cast<const char*>(dir_tbl.data() + cofs + sizeof(RomFsDirEntry)),
                             cent.name_size);
            std::string sub_prefix = prefix.empty() ? name : (prefix + "/" + name);
            if (!self(self, cofs, sub_prefix)) return false;
            cofs = cent.sibling;
        }
        return true;
    };

    return walk(walk, 0u, "");
}

void VerifyBlankZlib(const std::vector<uint8_t>& blob, size_t off, size_t comp_len,
                     size_t expected_uncomp_len, const char* label) {
    Check(off + comp_len <= blob.size(), label);
    if (off + comp_len > blob.size()) return;
    Check(blob[off] == 0x78u && blob[off + 1u] == 0x01u, "zlib header 0x78 0x01");
    Check(blob[off + 2u] == 0x01u, "stored final DEFLATE block");

    std::vector<uint8_t> out(expected_uncomp_len, 0xAAu);
    uLongf out_len = static_cast<uLongf>(out.size());
    const int zrc = uncompress(out.data(), &out_len, blob.data() + off, static_cast<uLong>(comp_len));
    Check(zrc == Z_OK, "zlib uncompress Z_OK");
    Check(out_len == expected_uncomp_len, "zlib decompressed size matches");
    bool all_zero = true;
    for (uint8_t b : out) {
        if (b != 0u) {
            all_zero = false;
            break;
        }
    }
    Check(all_zero, "zlib decompressed payload is zeroed");
    const uLong expected_adler = adler32(0L, Z_NULL, 0);
    const uLong got_adler = adler32(expected_adler, out.data(), static_cast<uInt>(out.size()));
    const uint32_t trailer_adler = (static_cast<uint32_t>(blob[off + comp_len - 4u]) << 24) |
                                   (static_cast<uint32_t>(blob[off + comp_len - 3u]) << 16) |
                                   (static_cast<uint32_t>(blob[off + comp_len - 2u]) << 8) |
                                   static_cast<uint32_t>(blob[off + comp_len - 1u]);
    Check(trailer_adler == static_cast<uint32_t>(got_adler), "zlib Adler-32 trailer matches");
}

void TestModelArchive() {
    auto fs = mariachii::loader::SynthesizeSystemArchive(0x0400000000000802ull);
    Check(fs != nullptr && fs->IsMounted(), "model archive 0x04...0802 mounts");
    if (!fs) return;
    Check(fs->FileCount() == 6u, "model archive has 6 files");

    std::map<std::string, std::vector<uint8_t>> files;
    Check(ParseRomFs(*fs, files), "model archive RomFS parses cleanly");
    Check(files.size() == 6u, "parsed 6 files from model archive");

    for (const char* name : {"NXTextureLowLinear.dat", "NXTextureLowSRGB.dat",
                             "NXTextureMidLinear.dat", "NXTextureMidSRGB.dat"}) {
        auto it = files.find(name);
        Check(it != files.end(), name);
        if (it == files.end()) continue;
        Check(it->second.size() == 0x2430u + 0x200u + 11u, "NFTR size matches");
        Check(std::memcmp(it->second.data(), "NFTR", 4u) == 0, "NFTR magic");
        VerifyBlankZlib(it->second, 0x2430u, 0x200u + 11u, 0x200u, "NFTR zlib block");
    }

    for (const char* name : {"ShapeHigh.dat", "ShapeMid.dat"}) {
        auto it = files.find(name);
        Check(it != files.end(), name);
        if (it == files.end()) continue;
        Check(it->second.size() == 0x14DE0u + 0x20u + 11u, "NFSR size matches");
        Check(std::memcmp(it->second.data(), "NFSR", 4u) == 0, "NFSR magic");
        VerifyBlankZlib(it->second, 0x14DE0u, 0x20u + 11u, 0x20u, "NFSR zlib block");
    }

    // Exercise small unaligned reads (VirtualRomFs readahead path) as well as full header reads.
    RomFsHeader hdr{};
    Check(ReadAll(*fs, 0, &hdr, sizeof(hdr)), "read header for readahead check");
    uint8_t magic[4]{};
    Check(fs->Read(hdr.file_partition_ofs, magic, 4u) == 4u, "small read at file start");
    Check(std::memcmp(magic, "NFTR", 4u) == 0, "small read returns NFTR");
}

void TestWordFilterAndFallbackArchives() {
    auto ng1 = mariachii::loader::SynthesizeSystemArchive(0x0100000000000806ull);
    Check(ng1 != nullptr && ng1->IsMounted(), "word filter v1 mounts");
    if (ng1) {
        std::map<std::string, std::vector<uint8_t>> files;
        Check(ParseRomFs(*ng1, files), "word filter v1 parses");
        Check(files.size() == 18u, "word filter v1 has 16 numbered + common + version");
        Check(files.count("0.txt") == 1u && files.count("15.txt") == 1u &&
                  files.count("common.txt") == 1u && files.count("version.dat") == 1u,
              "word filter v1 expected filenames present");
    }

    auto ng2 = mariachii::loader::SynthesizeSystemArchive(0x0400000000000823ull);
    Check(ng2 != nullptr && ng2->IsMounted(), "word filter v2 mounts");
    if (ng2) {
        std::map<std::string, std::vector<uint8_t>> files;
        Check(ParseRomFs(*ng2, files), "word filter v2 parses");
        Check(files.size() == 52u, "word filter v2 has 16*3 + 3 + 1 files");
        Check(files.count("ac_0_b1_nx") == 1u && files.count("ac_15_not_b_nx") == 1u &&
                  files.count("ac_common_b2_nx") == 1u && files.count("version.dat") == 1u,
              "word filter v2 expected filenames present");
    }

    auto unknown_nx2 = mariachii::loader::SynthesizeSystemArchive(0x0400000000000849ull);
    Check(unknown_nx2 != nullptr && unknown_nx2->IsMounted(), "unknown 0x04...0849 returns empty mounted RomFS");
    if (unknown_nx2) {
        Check(unknown_nx2->FileCount() == 0u, "empty RomFS file count is 0");
        std::map<std::string, std::vector<uint8_t>> files;
        Check(ParseRomFs(*unknown_nx2, files) && files.empty(), "empty RomFS parses with 0 files");
    }

    auto missing = mariachii::loader::SynthesizeSystemArchive(0x0100AABBCCDD0000ull);
    Check(missing == nullptr, "non-system data ID returns nullptr");

    mariachii::loader::VirtualRomFs nested;
    std::vector<std::pair<std::string, std::vector<uint8_t>>> mem_files{
        {"sub/dir/hello.bin", {1, 2, 3, 4, 5}},
        {"root.txt", {'o', 'k'}},
    };
    Check(nested.MountMemoryFiles(mem_files), "nested MountMemoryFiles succeeds");
    std::map<std::string, std::vector<uint8_t>> parsed;
    Check(ParseRomFs(nested, parsed) && parsed.size() == 2u, "nested RomFS parses 2 files");
    Check(parsed["sub/dir/hello.bin"].size() == 5u && parsed["sub/dir/hello.bin"][4] == 5u,
          "nested file payload matches");
    Check(parsed["root.txt"].size() == 2u && parsed["root.txt"][0] == 'o' && parsed["root.txt"][1] == 'k',
          "root file payload matches");
}

void TestDualStreamAudioMix() {
    mariachii::platform::Ps5AudioOut ao;
    Check(ao.Init(), "Ps5AudioOut host Init succeeds");

    // Fill main ring (audout) with 2048 frames of +2000 while aux ring (audren) stays empty.
    std::vector<int16_t> main_buf(2048u * 2u, 2000);
    ao.PushStereoS16(main_buf.data(), 2048u);
    Check(ao.BufferedFrames() == 2048u, "main ring depth is 2048");
    Check(ao.AuxBufferedFrames() == 0u, "aux ring depth stays 0 independently of main ring");

    // Push 240 frames of +3000 into aux ring (audren).
    std::vector<int16_t> aux_buf(240u * 2u, 3000);
    ao.PushAuxStereoS16(aux_buf.data(), 240u);
    Check(ao.BufferedFrames() == 2048u, "main ring unchanged after aux push");
    Check(ao.AuxBufferedFrames() == 240u, "aux ring depth is 240");

    // Pop one 256-frame grain: first 240 frames sum to 5000, remaining 16 frames stay 2000.
    std::vector<int16_t> grain(256u * 2u, 0);
    const size_t got = ao.PopMixedGrain(grain.data(), 256u);
    Check(got == 256u, "PopMixedGrain returns 256 frames");
    Check(ao.AuxBufferedFrames() == 0u, "aux ring drained after pop");
    Check(ao.BufferedFrames() == 1792u, "main ring reduced to 1792 after pop");
    bool mix_ok = true;
    for (size_t i = 0; i < 240u * 2u; ++i) {
        if (grain[i] != 5000) mix_ok = false;
    }
    for (size_t i = 240u * 2u; i < 256u * 2u; ++i) {
        if (grain[i] != 2000) mix_ok = false;
    }
    Check(mix_ok, "dual-stream grain sum exact");

    // Test int16 saturation clamping in both positive and negative directions.
    ao.ClearAux();
    std::vector<int16_t> drain(2048u * 2u, 0);
    (void)ao.PopMixedGrain(drain.data(), 2048u);
    const int16_t main_sat[4] = {25000, -25000, 1000, -1000};
    const int16_t aux_sat[4] = {20000, -20000, 500, -500};
    ao.PushStereoS16(main_sat, 2u);
    ao.PushAuxStereoS16(aux_sat, 2u);
    int16_t out_sat[4]{};
    Check(ao.PopMixedGrain(out_sat, 2u) == 2u, "sat grain returns 2 frames");
    Check(out_sat[0] == 32767 && out_sat[1] == -32768 && out_sat[2] == 1500 && out_sat[3] == -1500,
          "int16 saturation clamping exact");

    // Verify ClearAux only clears aux ring and leaves main ring untouched.
    ao.PushStereoS16(main_sat, 2u);
    ao.PushAuxStereoS16(aux_sat, 2u);
    ao.ClearAux();
    Check(ao.AuxBufferedFrames() == 0u, "ClearAux resets aux ring");
    Check(ao.BufferedFrames() == 2u, "ClearAux preserves main ring");

    ao.Shutdown();
}

void TestAudRenWorkBufferSize() {
    using Params = mariachii::kernel::IpcHle::AudioRendererParameterInternal;
    constexpr uint32_t kRev15 =
        static_cast<uint32_t>('R') | (static_cast<uint32_t>('E') << 8) |
        (static_cast<uint32_t>('V') << 16) | (static_cast<uint32_t>('?') << 24);
    constexpr uint32_t kNativeRev16 =
        static_cast<uint32_t>('R') | (static_cast<uint32_t>('E') << 8) |
        (static_cast<uint32_t>('v') << 16) | (static_cast<uint32_t>('@') << 24);

    // Zeroed malformed input must still yield a valid 0x1000-aligned floor.
    const uint64_t zero_sz = mariachii::kernel::IpcHle::ComputeAudioRendererWorkBufferSize(Params{});
    Check(zero_sz >= 0x1000u && (zero_sz & 0xFFFu) == 0u,
          "audren zeroed params return non-zero 0x1000-aligned floor");

    // Typical lightweight session: must be 0x1000-aligned and strictly below legacy hardcoded 1 MiB.
    Params base{};
    base.sample_rate = 48000u;
    base.sample_count = 240u;
    base.mixes = 6u;
    base.sub_mixes = 0u;
    base.voices = 32u;
    base.sinks = 1u;
    base.effects = 0u;
    base.perf_frames = 0u;
    base.splitter_infos = 0u;
    base.splitter_destinations = 0;
    base.revision = kRev15;
    const uint64_t base_sz = mariachii::kernel::IpcHle::ComputeAudioRendererWorkBufferSize(base);
    Check(base_sz >= 0x1000u && (base_sz & 0xFFFu) == 0u,
          "audren base size is non-zero and 0x1000-aligned");
    Check(base_sz < 0x100000u,
          "audren base size is strictly less than hardcoded 0x100000 (1 MiB)");

    // Scaling up voices, mixes, effects, and perf_frames must monotonically increase the size.
    Params more_voices = base;
    more_voices.voices = 96u;
    const uint64_t voices_sz = mariachii::kernel::IpcHle::ComputeAudioRendererWorkBufferSize(more_voices);
    Check(voices_sz > base_sz && (voices_sz & 0xFFFu) == 0u,
          "audren size scales up with voices");

    Params more_mixes = more_voices;
    more_mixes.mixes = 24u;
    more_mixes.sub_mixes = 4u;
    const uint64_t mixes_sz = mariachii::kernel::IpcHle::ComputeAudioRendererWorkBufferSize(more_mixes);
    Check(mixes_sz > voices_sz && (mixes_sz & 0xFFFu) == 0u,
          "audren size scales up with mixes and sub_mixes");

    Params more_effects = more_mixes;
    more_effects.effects = 16u;
    const uint64_t effects_sz = mariachii::kernel::IpcHle::ComputeAudioRendererWorkBufferSize(more_effects);
    Check(effects_sz > mixes_sz && (effects_sz & 0xFFFu) == 0u,
          "audren size scales up with effects");

    Params more_perf = more_effects;
    more_perf.perf_frames = 8u;
    more_perf.revision = kNativeRev16;
    const uint64_t perf_sz = mariachii::kernel::IpcHle::ComputeAudioRendererWorkBufferSize(more_perf);
    Check(perf_sz > effects_sz && (perf_sz & 0xFFFu) == 0u,
          "audren size scales up with perf_frames on native REv revision");

    // Pre-splitter legacy revision (rev 0) uses fixed 0x18000 command buffer.
    Params rev0 = base;
    rev0.revision = 0u;
    const uint64_t rev0_sz = mariachii::kernel::IpcHle::ComputeAudioRendererWorkBufferSize(rev0);
    Check(rev0_sz >= 0x18000u && rev0_sz < 0x100000u && (rev0_sz & 0xFFFu) == 0u,
          "audren rev0 size includes 0x18000 command buffer and stays below 1 MiB");

    // Malformed huge counts must saturate cleanly to the 256 MiB cap without wrapping to 0.
    Params huge = base;
    huge.voices = 0xFFFFFFFFu;
    huge.sub_mixes = 0xFFFFFFFFu;
    huge.splitter_destinations = -5;
    const uint64_t huge_sz = mariachii::kernel::IpcHle::ComputeAudioRendererWorkBufferSize(huge);
    Check(huge_sz == 0x10000000ull, "audren huge malformed params saturate cleanly to 256 MiB cap");
}

} // namespace

int main() {
    TestModelArchive();
    TestWordFilterAndFallbackArchives();
    TestDualStreamAudioMix();
    TestAudRenWorkBufferSize();

    if (g_failures != 0) {
        std::fprintf(stderr, "system_archive_test: %d failure(s)\n", g_failures);
        return EXIT_FAILURE;
    }
    std::printf("system_archive_test: PASS\n");
    return EXIT_SUCCESS;
}
