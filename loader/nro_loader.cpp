// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "loader/nro_loader.h"
#include "loader/control_titles.h"
#include "loader/display_images.h"
#include "loader/pfs0_romfs.h"
#include "platform/ps5/log.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <vector>

namespace mariachii::loader {

namespace {

struct NroAsetSection {
    uint64_t offset;
    uint64_t size;
};

struct NroAsetHeader {
    char magic[4];
    uint32_t version;
    NroAsetSection icon;
    NroAsetSection nacp;
    NroAsetSection romfs;
};
static_assert(sizeof(NroAsetHeader) == 0x38);

struct HomebrewConfigEntry {
    uint32_t key;
    uint32_t flags;
    uint64_t value[2];
};
static_assert(sizeof(HomebrewConfigEntry) == 24);

uint32_t Fnv1a32Bytes(const void* ptr, size_t len) {
    const auto* p = static_cast<const uint8_t*>(ptr);
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < len; ++i) {
        h ^= p[i];
        h *= 16777619u;
    }
    return h ? h : 1u;
}

std::string ReadFixedCString(const uint8_t* src, size_t cap) {
    size_t n = 0;
    while (n < cap && src[n] != 0) ++n;
    return std::string(reinterpret_cast<const char*>(src), n);
}

void ParseNacpSlice(const uint8_t* nacp, size_t nacp_sz, NroMetadata& meta) {
    if (nacp == nullptr || nacp_sz < 0x3070) return;
    ControlTitles localized;
    localized.Read(nacp, nacp_sz);
    meta.supported_languages = ControlTitles::SupportedLanguages(nacp, nacp_sz);
    meta.title = std::move(localized.title);
    meta.author = std::move(localized.publisher);
    meta.alternate_titles = std::move(localized.aliases);
    meta.localized_titles = std::move(localized.localized);
    meta.version = ReadFixedCString(nacp + 0x3060, 0x10);
}

bool DetectMod0Ounce(const uint8_t* data, size_t avail, const NroHeader& hdr,
                     uint32_t* out_bss_start, uint32_t* out_bss_end) {
    if (out_bss_start) *out_bss_start = hdr.file_size;
    if (out_bss_end) *out_bss_end = hdr.file_size + hdr.bss_size;
    uint32_t mod0_off = 0;
    std::memcpy(&mod0_off, hdr.start_trampoline + 4, sizeof(mod0_off));
    if (mod0_off == 0 || static_cast<size_t>(mod0_off) + 0x1C > avail || mod0_off >= hdr.file_size) {
        return false;
    }
    if (std::memcmp(data + mod0_off, "MOD0", 4) != 0) {
        return false;
    }
    int32_t bss_start_rel = 0;
    int32_t bss_end_rel = 0;
    std::memcpy(&bss_start_rel, data + mod0_off + 0x08, 4);
    std::memcpy(&bss_end_rel, data + mod0_off + 0x0C, 4);
    const int64_t bs = static_cast<int64_t>(mod0_off) + bss_start_rel;
    const int64_t be = static_cast<int64_t>(mod0_off) + bss_end_rel;
    if (bs >= static_cast<int64_t>(hdr.data.file_offset) && be >= bs && be <= 0x40000000ll) {
        if (out_bss_start) *out_bss_start = static_cast<uint32_t>(bs);
        if (out_bss_end) *out_bss_end = static_cast<uint32_t>(be);
    }
    const size_t scan_end = (static_cast<size_t>(mod0_off) + 0x64 < avail)
                                ? (static_cast<size_t>(mod0_off) + 0x64)
                                : avail;
    for (size_t off = static_cast<size_t>(mod0_off) + 0x1C; off + 4 <= scan_end; off += 4) {
        if (std::memcmp(data + off, "OUN0", 4) == 0) {
            return true;
        }
    }
    return false;
}

} // namespace

bool NroLoader::IsNroPath(const char* path) {
    if (path == nullptr) return false;
    const size_t len = std::strlen(path);
    if (len < 4) return false;
    const char* ext = path + len - 4;
    return (ext[0] == '.') &&
           (ext[1] == 'n' || ext[1] == 'N') &&
           (ext[2] == 'r' || ext[2] == 'R') &&
           (ext[3] == 'o' || ext[3] == 'O');
}

bool NroLoader::ProbeMetadata(const char* path, NroMetadata* out, DisplayImages* images) {
    if (images) *images = {};
    if (out) *out = NroMetadata{};
    if (path == nullptr) return false;
    FILE* fp = std::fopen(path, "rb");
    if (!fp) return false;

    if (std::fseek(fp, 0, SEEK_END) != 0) {
        std::fclose(fp);
        return false;
    }
    const long total_sz = std::ftell(fp);
    std::fseek(fp, 0, SEEK_SET);
    if (total_sz < static_cast<long>(sizeof(NroHeader)) || total_sz > 512L * 1024L * 1024L) {
        std::fclose(fp);
        return false;
    }

    NroHeader hdr{};
    if (std::fread(&hdr, 1, sizeof(hdr), fp) != sizeof(hdr) ||
        std::memcmp(hdr.magic, "NRO0", 4) != 0 ||
        hdr.file_size < sizeof(NroHeader) ||
        static_cast<uint64_t>(hdr.file_size) > static_cast<uint64_t>(total_sz)) {
        std::fclose(fp);
        return false;
    }

    NroMetadata meta{};
    meta.ok = true;
    meta.file_size = static_cast<uint64_t>(total_sz);
    meta.program_id = 0x0100000000000000ull |
                      static_cast<uint64_t>(Fnv1a32Bytes(hdr.module_id, sizeof(hdr.module_id)));

    uint32_t mod0_off = 0;
    std::memcpy(&mod0_off, hdr.start_trampoline + 4, sizeof(mod0_off));
    if (mod0_off >= sizeof(NroHeader) && static_cast<uint64_t>(mod0_off) + 0x1C <= hdr.file_size) {
        uint8_t mod_buf[0x64]{};
        const size_t want = (static_cast<uint64_t>(mod0_off) + sizeof(mod_buf) <= hdr.file_size)
                                ? sizeof(mod_buf)
                                : static_cast<size_t>(hdr.file_size - mod0_off);
        if (std::fseek(fp, static_cast<long>(mod0_off), SEEK_SET) == 0 &&
            std::fread(mod_buf, 1, want, fp) == want &&
            std::memcmp(mod_buf, "MOD0", 4) == 0) {
            for (size_t off = 0x1C; off + 4 <= want; off += 4) {
                if (std::memcmp(mod_buf + off, "OUN0", 4) == 0) {
                    meta.is_ounce = true;
                    break;
                }
            }
        }
    }

    if (static_cast<uint64_t>(total_sz) >= static_cast<uint64_t>(hdr.file_size) + sizeof(NroAsetHeader)) {
        NroAsetHeader aset{};
        if (std::fseek(fp, static_cast<long>(hdr.file_size), SEEK_SET) == 0 &&
            std::fread(&aset, 1, sizeof(aset), fp) == sizeof(aset) &&
            std::memcmp(aset.magic, "ASET", 4) == 0) {
            meta.has_aset = true;
            const uint64_t aset_base = hdr.file_size;
            const auto fits = [&](NroAsetSection section) {
                const uint64_t available = total_sz - aset_base;
                return section.offset >= sizeof(aset) && section.offset <= available &&
                       section.size <= available - section.offset;
            };
            if (images && fits(aset.romfs))
                RomFsView::ProbeDisplayImages(fp, aset_base + aset.romfs.offset, aset.romfs.size, *images);
            if (aset.icon.size > 0 && aset.icon.size <= 4 * 1024 * 1024 &&
                fits(aset.icon)) {
                meta.icon_bytes.resize(static_cast<size_t>(aset.icon.size));
                if (std::fseek(fp, static_cast<long>(aset_base + aset.icon.offset), SEEK_SET) != 0 ||
                    std::fread(meta.icon_bytes.data(), 1, meta.icon_bytes.size(), fp) != meta.icon_bytes.size()) {
                    meta.icon_bytes.clear();
                }
            }
            if (aset.nacp.size >= 0x3070 && aset.nacp.size <= 0x10000 &&
                fits(aset.nacp)) {
                std::vector<uint8_t> nacp(static_cast<size_t>(aset.nacp.size));
                if (std::fseek(fp, static_cast<long>(aset_base + aset.nacp.offset), SEEK_SET) == 0 &&
                    std::fread(nacp.data(), 1, nacp.size(), fp) == nacp.size()) {
                    ParseNacpSlice(nacp.data(), nacp.size(), meta);
                }
            }
        }
    }
    // Some homebrew omits its build ID. Use the binary itself for the library
    // identity, keeping the existing runtime save slot independent of the path.
    if (std::all_of(std::begin(hdr.module_id), std::end(hdr.module_id), [](auto b) { return b == 0; })) {
        uint64_t hash = 14695981039346656037ull;
        uint8_t sample[4096];
        const size_t n = std::min<size_t>(hdr.file_size, sizeof(sample));
        const size_t end = hdr.file_size - n;
        for (size_t offset : {size_t(0), end / 2, end}) {
            if (std::fseek(fp, static_cast<long>(offset), SEEK_SET) ||
                std::fread(sample, 1, n, fp) != n) {
                std::fclose(fp);
                return false;
            }
            for (size_t j = 0; j < n; ++j) hash = (hash ^ sample[j]) * 1099511628211ull;
            if (!end) break;
        }
        meta.library_id = hash ? hash : 1;
    }

    std::fclose(fp);
    if (out) *out = std::move(meta);
    return true;
}

LoadedNro NroLoader::LoadFromMemory(memory::GuestMemory& mem, const uint8_t* data, size_t size,
                                    size_t first_backing_unit, const NroEnvConfig* env_cfg) {
    LoadedNro out{};
    if (data == nullptr || size < sizeof(NroHeader)) {
        platform::Log("nro_loader: image too small (%zu bytes)", size);
        return out;
    }

    NroHeader hdr{};
    std::memcpy(&hdr, data, sizeof(hdr));
    if (std::memcmp(hdr.magic, "NRO0", 4) != 0 || hdr.file_size < sizeof(NroHeader)) {
        platform::Log("nro_loader: bad magic or file_size (expected NRO0)");
        return out;
    }

    const size_t copy_bytes = size < hdr.file_size ? size : hdr.file_size;
    uint32_t mod0_bss_start = hdr.file_size;
    uint32_t mod0_bss_end = hdr.file_size + hdr.bss_size;
    const bool is_ounce = DetectMod0Ounce(data, copy_bytes, hdr, &mod0_bss_start, &mod0_bss_end);

    size_t total_image = static_cast<size_t>(hdr.file_size) + static_cast<size_t>(hdr.bss_size);
    if (mod0_bss_end > total_image) {
        total_image = mod0_bss_end;
    }
    const size_t image_units = (total_image + memory::kUnitSize - 1) / memory::kUnitSize;
    const size_t stack_units = (kDefaultStackSize + memory::kUnitSize - 1) / memory::kUnitSize;

    size_t unit = first_backing_unit;
    for (size_t i = 0; i < image_units; ++i) {
        if (!mem.MapFastmemUnit(kDefaultBaseVa + i * memory::kUnitSize, unit++)) {
            platform::Log("nro_loader: failed to map image unit %zu", i);
            return out;
        }
    }
    for (size_t i = 0; i < stack_units; ++i) {
        if (!mem.MapFastmemUnit(kDefaultStackVa + i * memory::kUnitSize, unit++)) {
            platform::Log("nro_loader: failed to map stack unit %zu", i);
            return out;
        }
    }
    if (!mem.MapFastmemUnit(kDefaultTlsVa, unit++)) {
        platform::Log("nro_loader: failed to map TLS unit");
        return out;
    }
    if (!mem.MapFastmemUnit(kDefaultEnvVa, unit++)) {
        platform::Log("nro_loader: failed to map env ConfigEntry unit");
        return out;
    }

    uint8_t* dst = mem.FastmemBase() + kDefaultBaseVa;
    std::memset(dst, 0, image_units * memory::kUnitSize);
    std::memcpy(dst, data, copy_bytes);
    const size_t zero_start = (mod0_bss_start < copy_bytes && mod0_bss_start >= hdr.data.file_offset)
                                  ? static_cast<size_t>(mod0_bss_start)
                                  : copy_bytes;
    if (total_image > zero_start) {
        std::memset(dst + zero_start, 0, total_image - zero_start);
    }

    std::memset(mem.FastmemBase() + kDefaultStackVa, 0, stack_units * memory::kUnitSize);
    std::memset(mem.FastmemBase() + kDefaultTlsVa, 0, memory::kUnitSize);
    std::memset(mem.FastmemBase() + kDefaultEnvVa, 0, memory::kUnitSize);

    // Populate main thread handle in TLS (+0x110) and build homebrew ConfigEntry[] table at kDefaultEnvVa
    const uint32_t main_thread_handle = 0x00028001u;
    std::memcpy(mem.FastmemBase() + kDefaultTlsVa + 0x110, &main_thread_handle, sizeof(main_thread_handle));

    uint8_t* env_base = mem.FastmemBase() + kDefaultEnvVa;
    const char* argv_s = (env_cfg && env_cfg->argv_str && env_cfg->argv_str[0] != '\0')
                             ? env_cfg->argv_str
                             : "sdmc:/app.nro";
    const size_t argv_len = std::strlen(argv_s);
    const size_t argv_copy = argv_len < 0x3F0u ? argv_len : 0x3F0u;
    std::memcpy(env_base + 0x400, argv_s, argv_copy);
    env_base[0x400 + argv_copy] = '\0';

    const uint32_t uid[4] = {0x4D415249u, 0x41434849u, 1u, 0u};
    std::memcpy(env_base + 0x800, uid, sizeof(uid));

    // Exit trampoline at kDefaultEnvVa + 0xF00: svc #0x07 (svcExitProcess); ret
    const uint32_t exit_stub[2] = {0xD40000E1u, 0xD65F03C0u};
    std::memcpy(env_base + 0xF00, exit_stub, sizeof(exit_stub));

    HomebrewConfigEntry entries[12]{};
    size_t ne = 0;
    entries[ne++] = {1u, 0u, {main_thread_handle, 0ull}}; // EntryType_MainThreadHandle
    entries[ne++] = {10u, 0u, {0xFFFF8001ull, 0ull}};     // EntryType_ProcessHandle
    if (env_cfg && env_cfg->heap_override_va != 0 && env_cfg->heap_override_size != 0) {
        entries[ne++] = {3u, 0u, {env_cfg->heap_override_va, env_cfg->heap_override_size}}; // EntryType_OverrideHeap
    }
    entries[ne++] = {5u, 0u, {0ull, kDefaultEnvVa + 0x400ull}}; // EntryType_Argv
    entries[ne++] = {7u, 0u, {3ull, 1ull}};                     // EntryType_AppletType (Application + Override)
    entries[ne++] = {14u, 0u, {0x9E3779B97F4A7C15ull, 0xBF58476D1CE4E5B9ull}}; // EntryType_RandomSeed
    entries[ne++] = {15u, 0u, {kDefaultEnvVa + 0x800ull, 0ull}};               // EntryType_UserIdStorage
    entries[ne++] = {16u, 0u, {(20ull << 16), is_ounce ? 0x4f554e434548454eULL : 0ull}}; // EntryType_HosVersion
    entries[ne++] = {6u, 0u, {~0ull, ~0ull}};                   // EntryType_SyscallAvailableHint
    entries[ne++] = {17u, 0u, {~0ull, 0ull}};                   // EntryType_SyscallAvailableHint2
    entries[ne++] = {0u, 0u, {0ull, 0ull}};                     // EntryType_EndOfList
    std::memcpy(env_base, entries, ne * sizeof(HomebrewConfigEntry));

    // Parse trailing ASET section (icon, NACP, embedded RomFS) if present
    out.meta.ok = true;
    out.meta.is_ounce = is_ounce;
    out.meta.file_size = size;
    out.meta.program_id = 0x0100000000000000ull |
                          static_cast<uint64_t>(Fnv1a32Bytes(hdr.module_id, sizeof(hdr.module_id)));
    if (size >= static_cast<size_t>(hdr.file_size) + sizeof(NroAsetHeader)) {
        NroAsetHeader aset{};
        std::memcpy(&aset, data + hdr.file_size, sizeof(aset));
        if (std::memcmp(aset.magic, "ASET", 4) == 0) {
            out.meta.has_aset = true;
            const size_t aset_base = hdr.file_size;
            if (aset.icon.size > 0 && aset.icon.size <= 4 * 1024 * 1024 &&
                aset_base + aset.icon.offset + aset.icon.size <= size) {
                out.meta.icon_bytes.assign(data + aset_base + aset.icon.offset,
                                           data + aset_base + aset.icon.offset + aset.icon.size);
            }
            if (aset.nacp.size >= 0x3070 && aset.nacp.size <= 0x10000 &&
                aset_base + aset.nacp.offset + aset.nacp.size <= size) {
                ParseNacpSlice(data + aset_base + aset.nacp.offset, static_cast<size_t>(aset.nacp.size), out.meta);
            }
            if (aset.romfs.size > 0 && aset_base + aset.romfs.offset + aset.romfs.size <= size) {
                out.romfs_bytes.assign(data + aset_base + aset.romfs.offset,
                                       data + aset_base + aset.romfs.offset + aset.romfs.size);
            }
        }
    }

    out.ok = true;
    out.is_ounce = is_ounce;
    out.base_va = kDefaultBaseVa;
    out.entry_pc = kDefaultBaseVa;
    out.stack_top = kDefaultStackVa + kDefaultStackSize - 16;
    out.tls_va = kDefaultTlsVa;
    out.env_context_va = kDefaultEnvVa;
    out.exit_trampoline_va = kDefaultEnvVa + 0xF00ull;
    out.text_offset = hdr.text.file_offset;
    out.text_size = hdr.text.size;
    out.ro_offset = hdr.ro.file_offset;
    out.ro_size = hdr.ro.size;
    out.data_offset = hdr.data.file_offset;
    out.data_size = hdr.data.size;
    out.bss_size = static_cast<uint32_t>(total_image > hdr.file_size ? (total_image - hdr.file_size) : hdr.bss_size);
    out.mapped_image_size = image_units * memory::kUnitSize;

    platform::Log("nro_loader: loaded %s NRO0 at 0x%llx | text=%u B ro=%u B data=%u B bss=%u B | env=0x%llx sp=0x%llx title='%s'",
                  is_ounce ? "Switch2(OUN0)" : "Switch1",
                  static_cast<unsigned long long>(out.base_va), out.text_size, out.ro_size,
                  out.data_size, out.bss_size, static_cast<unsigned long long>(out.env_context_va),
                  static_cast<unsigned long long>(out.stack_top),
                  out.meta.title.empty() ? "(untitled)" : out.meta.title.c_str());
    return out;
}

LoadedNro NroLoader::LoadFromFile(memory::GuestMemory& mem, const char* path,
                                  size_t first_backing_unit, const NroEnvConfig* env_cfg) {
    FILE* fp = std::fopen(path, "rb");
    if (!fp) {
        return {};
    }
    std::fseek(fp, 0, SEEK_END);
    const long sz = std::ftell(fp);
    std::fseek(fp, 0, SEEK_SET);
    if (sz <= 0 || sz > 512L * 1024L * 1024L) {
        std::fclose(fp);
        return {};
    }
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    const size_t got = std::fread(buf.data(), 1, buf.size(), fp);
    std::fclose(fp);
    if (got != buf.size()) {
        return {};
    }
    NroEnvConfig default_cfg{};
    if (env_cfg == nullptr) {
        default_cfg.argv_str = path;
        env_cfg = &default_cfg;
    }
    return LoadFromMemory(mem, buf.data(), buf.size(), first_backing_unit, env_cfg);
}

} // namespace mariachii::loader
