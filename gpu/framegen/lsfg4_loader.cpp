// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "gpu/framegen/lsfg4_loader.h"

#include <cstdio>
#include <cstring>
#include <sys/stat.h>

namespace mariachii::gpu {
namespace {

constexpr size_t kMaxDllBytes = 64u * 1024u * 1024u; // 64 MiB safety ceiling
constexpr uint32_t kRtRcData = 10u;
constexpr uint32_t kRtVersion = 16u;
constexpr uint32_t kLsfg3FirstId = 255u;
constexpr uint32_t kLsfg3LastId = 302u;

bool ReadU16(const uint8_t* data, size_t size, size_t off, uint16_t& out) {
    if (off + 2u > size) return false;
    std::memcpy(&out, data + off, 2u);
    return true;
}

bool ReadU32(const uint8_t* data, size_t size, size_t off, uint32_t& out) {
    if (off + 4u > size) return false;
    std::memcpy(&out, data + off, 4u);
    return true;
}

struct PeSection {
    uint32_t virt_addr = 0;
    uint32_t virt_size = 0;
    uint32_t raw_off = 0;
    uint32_t raw_size = 0;
};

bool RvaToFileOffset(const std::vector<PeSection>& secs, uint32_t rva, size_t& out_off) {
    for (const auto& s : secs) {
        const uint32_t span = (s.virt_size > s.raw_size) ? s.virt_size : s.raw_size;
        if (rva >= s.virt_addr && rva - s.virt_addr < span) {
            const uint32_t delta = rva - s.virt_addr;
            if (delta < s.raw_size) {
                out_off = static_cast<size_t>(s.raw_off) + static_cast<size_t>(delta);
                return true;
            }
        }
    }
    return false;
}

// Validates a DXBC container and confirms it is a Compute Shader SM 5.0 (cs_5_0).
bool ValidateDxbcComputeShader(const uint8_t* blob, size_t size) {
    if (!blob || size < 36u) return false;
    if (blob[0] != 'D' || blob[1] != 'X' || blob[2] != 'B' || blob[3] != 'C') return false;
    uint32_t total_size = 0;
    uint32_t chunk_count = 0;
    if (!ReadU32(blob, size, 24u, total_size) || !ReadU32(blob, size, 28u, chunk_count)) return false;
    if (total_size > size || chunk_count == 0u || chunk_count > 32u) return false;
    if (32u + static_cast<size_t>(chunk_count) * 4u > size) return false;

    bool has_cs5 = false;
    for (uint32_t i = 0; i < chunk_count; ++i) {
        uint32_t coff = 0;
        if (!ReadU32(blob, size, 32u + static_cast<size_t>(i) * 4u, coff)) return false;
        if (static_cast<size_t>(coff) + 8u > size) return false;
        uint32_t csize = 0;
        if (!ReadU32(blob, size, static_cast<size_t>(coff) + 4u, csize)) return false;
        if (static_cast<size_t>(coff) + 8u + static_cast<size_t>(csize) > size) return false;
        const bool is_shex = (blob[coff] == 'S' && blob[coff + 1] == 'H' &&
                              blob[coff + 2] == 'E' && blob[coff + 3] == 'X');
        const bool is_shdr = (blob[coff] == 'S' && blob[coff + 1] == 'H' &&
                              blob[coff + 2] == 'D' && blob[coff + 3] == 'R');
        if ((is_shex || is_shdr) && csize >= 8u) {
            uint32_t ver_tok = 0;
            uint32_t tok_len = 0;
            if (ReadU32(blob, size, static_cast<size_t>(coff) + 8u, ver_tok) &&
                ReadU32(blob, size, static_cast<size_t>(coff) + 12u, tok_len)) {
                const uint32_t stype = (ver_tok >> 16) & 0xffffu;
                const uint32_t major = (ver_tok >> 4) & 0xfu;
                if (stype == 5u && major >= 5u && tok_len >= 2u &&
                    static_cast<size_t>(tok_len) * 4u <= static_cast<size_t>(csize)) {
                    has_cs5 = true;
                }
            }
        }
    }
    return has_cs5;
}

// Extracts ASCII UTF-16LE key/value strings (like "FileVersion" / "ProductName") from RT_VERSION.
void ExtractVersionStrings(const uint8_t* blob, size_t size, std::string& out_ver, std::string& out_prod) {
    if (!blob || size < 64u) return;
    auto find_utf16_ascii = [&](const char* key) -> std::string {
        const size_t klen = std::strlen(key);
        const size_t kbytes = (klen + 1u) * 2u; // includes NUL terminator
        if (kbytes + 4u > size) return {};
        for (size_t i = 0; i + kbytes + 4u <= size; i += 2u) {
            bool match = true;
            for (size_t j = 0; j < klen; ++j) {
                if (blob[i + j * 2u] != static_cast<uint8_t>(key[j]) || blob[i + j * 2u + 1u] != 0u) {
                    match = false;
                    break;
                }
            }
            if (!match) continue;
            if (blob[i + klen * 2u] != 0u || blob[i + klen * 2u + 1u] != 0u) continue;
            // Value starts at next 4-byte aligned offset after key + NUL.
            size_t voff = (i + kbytes + 3u) & ~size_t(3u);
            std::string val;
            while (voff + 2u <= size && val.size() < 48u) {
                uint16_t ch = 0;
                std::memcpy(&ch, blob + voff, 2u);
                voff += 2u;
                if (ch == 0u) break;
                if (ch >= 0x20u && ch <= 0x7eu) val.push_back(static_cast<char>(ch));
            }
            if (!val.empty()) return val;
        }
        return {};
    };
    out_ver = find_utf16_ascii("FileVersion");
    if (out_ver.empty()) out_ver = find_utf16_ascii("ProductVersion");
    out_prod = find_utf16_ascii("ProductName");
}

struct RsrcLeaf {
    uint32_t type_id = 0;
    uint32_t res_id = 0;
    size_t file_off = 0;
    uint32_t size = 0;
};

void WalkResourceDir(const uint8_t* data, size_t size, const std::vector<PeSection>& secs,
                     size_t rsrc_base, uint32_t dir_off, int depth,
                     uint32_t cur_type, uint32_t cur_id, std::vector<RsrcLeaf>& out) {
    if (depth > 3 || out.size() > 2048u) return;
    const size_t base = rsrc_base + static_cast<size_t>(dir_off);
    if (base + 16u > size) return;
    uint16_t n_named = 0;
    uint16_t n_id = 0;
    if (!ReadU16(data, size, base + 12u, n_named) || !ReadU16(data, size, base + 14u, n_id)) return;
    const uint32_t total = static_cast<uint32_t>(n_named) + static_cast<uint32_t>(n_id);
    if (total > 1024u) return;
    for (uint32_t i = 0; i < total; ++i) {
        const size_t eoff = base + 16u + static_cast<size_t>(i) * 8u;
        uint32_t name_or_id = 0;
        uint32_t data_or_sub = 0;
        if (!ReadU32(data, size, eoff, name_or_id) || !ReadU32(data, size, eoff + 4u, data_or_sub)) break;
        const bool is_named = (name_or_id & 0x80000000u) != 0u;
        const uint32_t key = is_named ? 0u : name_or_id;
        const uint32_t next_type = (depth == 0) ? key : cur_type;
        const uint32_t next_id = (depth == 1) ? key : cur_id;
        if ((data_or_sub & 0x80000000u) != 0u) {
            WalkResourceDir(data, size, secs, rsrc_base, data_or_sub & 0x7fffffffu,
                            depth + 1, next_type, next_id, out);
        } else {
            const size_t loff = rsrc_base + static_cast<size_t>(data_or_sub);
            uint32_t drva = 0;
            uint32_t dsz = 0;
            if (!ReadU32(data, size, loff, drva) || !ReadU32(data, size, loff + 4u, dsz)) continue;
            size_t foff = 0;
            if (!RvaToFileOffset(secs, drva, foff)) continue;
            if (foff + static_cast<size_t>(dsz) > size) continue;
            out.push_back({next_type, next_id, foff, dsz});
        }
    }
}

bool FileExistsRegular(const std::string& path, uint64_t* out_size = nullptr) {
    struct stat st{};
    if (::stat(path.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) return false;
    if (out_size) *out_size = static_cast<uint64_t>(st.st_size);
    return true;
}

bool ReadWholeFile(const std::string& path, std::vector<uint8_t>& out, uint64_t& out_size) {
    uint64_t fsz = 0;
    if (!FileExistsRegular(path, &fsz)) return false;
    out_size = fsz;
    if (fsz == 0u || fsz > kMaxDllBytes) return false;
    std::FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) return false;
    out.resize(static_cast<size_t>(fsz));
    const size_t got = std::fread(out.data(), 1u, out.size(), fp);
    std::fclose(fp);
    return got == out.size();
}

} // namespace

std::string DefaultLsfg4Directory(const std::string& data_root) {
    if (data_root.empty()) return "/data/mariachii/framegen";
    if (data_root.back() == '/') return data_root + "framegen";
    return data_root + "/framegen";
}

std::string DefaultLsfg4DllPath(const std::string& data_root) {
    return DefaultLsfg4Directory(data_root) + "/Lossless.dll";
}

Lsfg4Inspection ParseLsfg4PeBuffer(const uint8_t* data, size_t size, Lsfg4ShaderBundle* out_bundle) {
    Lsfg4Inspection info{};
    info.file_size_bytes = static_cast<uint64_t>(size);
    if (!data || size < 0x100u || data[0] != 'M' || data[1] != 'Z') {
        info.status = Lsfg4Status::InvalidPe;
        info.detail = "Not a valid Windows PE DLL (missing MZ header).";
        return info;
    }

    uint32_t pe_off = 0;
    if (!ReadU32(data, size, 0x3cu, pe_off) || static_cast<size_t>(pe_off) + 24u > size) {
        info.status = Lsfg4Status::InvalidPe;
        info.detail = "Corrupt PE header offset.";
        return info;
    }
    if (data[pe_off] != 'P' || data[pe_off + 1] != 'E' || data[pe_off + 2] != 0 || data[pe_off + 3] != 0) {
        info.status = Lsfg4Status::InvalidPe;
        info.detail = "Missing PE signature.";
        return info;
    }

    uint16_t machine = 0;
    uint16_t num_secs = 0;
    uint16_t opt_size = 0;
    uint16_t opt_magic = 0;
    if (!ReadU16(data, size, pe_off + 4u, machine) ||
        !ReadU16(data, size, pe_off + 6u, num_secs) ||
        !ReadU16(data, size, pe_off + 20u, opt_size) ||
        !ReadU16(data, size, pe_off + 24u, opt_magic)) {
        info.status = Lsfg4Status::InvalidPe;
        info.detail = "Truncated PE COFF/Optional header.";
        return info;
    }
    if (machine != 0x8664u || opt_magic != 0x20bu || opt_size < 136u || num_secs == 0u || num_secs > 64u) {
        info.status = Lsfg4Status::InvalidPe;
        info.detail = "Expected 64-bit x86_64 Lossless.dll (PE32+).";
        return info;
    }

    const size_t sec_table = static_cast<size_t>(pe_off) + 24u + static_cast<size_t>(opt_size);
    if (sec_table + static_cast<size_t>(num_secs) * 40u > size) {
        info.status = Lsfg4Status::InvalidPe;
        info.detail = "Truncated PE section table.";
        return info;
    }

    std::vector<PeSection> secs;
    secs.reserve(num_secs);
    for (uint16_t i = 0; i < num_secs; ++i) {
        const size_t o = sec_table + static_cast<size_t>(i) * 40u;
        PeSection s{};
        ReadU32(data, size, o + 8u, s.virt_size);
        ReadU32(data, size, o + 12u, s.virt_addr);
        ReadU32(data, size, o + 16u, s.raw_size);
        ReadU32(data, size, o + 20u, s.raw_off);
        secs.push_back(s);
    }

    // PE32+ DataDirectory[2] = Resource table (offset 112 + 16 = 128 from Optional header).
    uint32_t rsrc_rva = 0;
    uint32_t rsrc_sz = 0;
    if (!ReadU32(data, size, pe_off + 24u + 128u, rsrc_rva) ||
        !ReadU32(data, size, pe_off + 24u + 132u, rsrc_sz) ||
        rsrc_rva == 0u || rsrc_sz == 0u) {
        info.status = Lsfg4Status::InvalidPe;
        info.detail = "DLL has no PE resource section (.rsrc).";
        return info;
    }

    size_t rsrc_base = 0;
    if (!RvaToFileOffset(secs, rsrc_rva, rsrc_base) || rsrc_base >= size) {
        info.status = Lsfg4Status::InvalidPe;
        info.detail = "Invalid PE resource section RVA.";
        return info;
    }

    std::vector<RsrcLeaf> leaves;
    WalkResourceDir(data, size, secs, rsrc_base, 0u, 0, 0u, 0u, leaves);

    std::array<bool, Lsfg4Inspection::kExpectedShaderCount> seen_v4{};
    std::array<bool, kLsfg3LastId - kLsfg3FirstId + 1u> seen_v3{};

    for (const auto& leaf : leaves) {
        if (leaf.type_id == kRtVersion && info.file_version.empty()) {
            ExtractVersionStrings(data + leaf.file_off, leaf.size, info.file_version, info.product_name);
        } else if (leaf.type_id == kRtRcData) {
            if (leaf.res_id >= Lsfg4Inspection::kFirstShaderId &&
                leaf.res_id <= Lsfg4Inspection::kLastShaderId) {
                const uint32_t idx = leaf.res_id - Lsfg4Inspection::kFirstShaderId;
                if (!seen_v4[idx] && ValidateDxbcComputeShader(data + leaf.file_off, leaf.size)) {
                    seen_v4[idx] = true;
                    ++info.lsfg4_shader_count;
                    if (out_bundle) {
                        out_bundle->dxbc[idx].assign(data + leaf.file_off,
                                                     data + leaf.file_off + leaf.size);
                    }
                }
            } else if (leaf.res_id >= kLsfg3FirstId && leaf.res_id <= kLsfg3LastId) {
                const uint32_t idx = leaf.res_id - kLsfg3FirstId;
                if (!seen_v3[idx] && ValidateDxbcComputeShader(data + leaf.file_off, leaf.size)) {
                    seen_v3[idx] = true;
                    ++info.lsfg3_shader_count;
                }
            }
        }
    }

    if (info.lsfg4_shader_count == Lsfg4Inspection::kExpectedShaderCount) {
        info.status = Lsfg4Status::Ready;
        char buf[160]{};
        if (!info.file_version.empty()) {
            std::snprintf(buf, sizeof(buf), "LSFG 4 verified (v%s · %u/%u shaders)",
                          info.file_version.c_str(), info.lsfg4_shader_count,
                          Lsfg4Inspection::kExpectedShaderCount);
        } else {
            std::snprintf(buf, sizeof(buf), "LSFG 4 verified (%u/%u shaders)",
                          info.lsfg4_shader_count, Lsfg4Inspection::kExpectedShaderCount);
        }
        info.detail = buf;
    } else if (info.lsfg4_shader_count == 0u && info.lsfg3_shader_count >= 20u) {
        info.status = Lsfg4Status::OlderVersionLsfg3Only;
        info.detail = "Older Lossless.dll detected (LSFG 3 only). Update Lossless Scaling to 3.3+ for LSFG 4.";
    } else {
        info.status = Lsfg4Status::IncompleteShaders;
        char buf[160]{};
        std::snprintf(buf, sizeof(buf), "Missing LSFG 4 shaders (%u/%u found). Copy Lossless.dll from Steam.",
                      info.lsfg4_shader_count, Lsfg4Inspection::kExpectedShaderCount);
        info.detail = buf;
    }

    if (out_bundle) {
        out_bundle->info = info;
    }
    return info;
}

Lsfg4Inspection InspectLsfg4DllFile(const std::string& dll_path) {
    Lsfg4Inspection info{};
    info.resolved_path = dll_path;
    if (!FileExistsRegular(dll_path, &info.file_size_bytes)) {
        info.status = Lsfg4Status::Missing;
        info.detail = "Place Lossless.dll in /data/mariachii/framegen/Lossless.dll";
        return info;
    }
    std::vector<uint8_t> bytes;
    uint64_t fsz = 0;
    if (!ReadWholeFile(dll_path, bytes, fsz)) {
        info.status = Lsfg4Status::ReadError;
        info.file_size_bytes = fsz;
        info.detail = "Could not read Lossless.dll (empty, too large, or unreadable).";
        return info;
    }
    info = ParseLsfg4PeBuffer(bytes.data(), bytes.size(), nullptr);
    info.resolved_path = dll_path;
    return info;
}

Lsfg4Inspection InspectLsfg4Directory(const std::string& data_root) {
    const std::string dir = DefaultLsfg4Directory(data_root);
    const std::string primary = dir + "/Lossless.dll";
    if (FileExistsRegular(primary)) {
        return InspectLsfg4DllFile(primary);
    }
    const std::string lower = dir + "/lossless.dll";
    if (FileExistsRegular(lower)) {
        return InspectLsfg4DllFile(lower);
    }
    Lsfg4Inspection missing{};
    missing.status = Lsfg4Status::Missing;
    missing.resolved_path = primary;
    missing.detail = "Lossless.dll not found in " + dir;
    return missing;
}

bool LoadLsfg4ShadersFromFile(const std::string& dll_path, Lsfg4ShaderBundle& out_bundle) {
    out_bundle = {};
    out_bundle.info.resolved_path = dll_path;
    std::vector<uint8_t> bytes;
    uint64_t fsz = 0;
    if (!ReadWholeFile(dll_path, bytes, fsz)) {
        out_bundle.info.status = FileExistsRegular(dll_path) ? Lsfg4Status::ReadError : Lsfg4Status::Missing;
        out_bundle.info.file_size_bytes = fsz;
        out_bundle.info.detail = (out_bundle.info.status == Lsfg4Status::Missing)
                                     ? "Lossless.dll not found."
                                     : "Failed to read Lossless.dll.";
        return false;
    }
    out_bundle.info = ParseLsfg4PeBuffer(bytes.data(), bytes.size(), &out_bundle);
    out_bundle.info.resolved_path = dll_path;
    return out_bundle.info.IsReady();
}

bool LoadLsfg4ShadersFromDirectory(const std::string& data_root, Lsfg4ShaderBundle& out_bundle) {
    const Lsfg4Inspection insp = InspectLsfg4Directory(data_root);
    if (!insp.IsReady()) {
        out_bundle = {};
        out_bundle.info = insp;
        return false;
    }
    return LoadLsfg4ShadersFromFile(insp.resolved_path, out_bundle);
}

const char* Lsfg4StatusShortName(Lsfg4Status st) {
    switch (st) {
        case Lsfg4Status::Ready: return "Ready";
        case Lsfg4Status::Missing: return "Missing DLL";
        case Lsfg4Status::OlderVersionLsfg3Only: return "Update 3.3+";
        case Lsfg4Status::IncompleteShaders: return "Incomplete";
        case Lsfg4Status::InvalidPe: return "Invalid DLL";
        case Lsfg4Status::ReadError: return "Read Error";
        default: return "Missing DLL";
    }
}

} // namespace mariachii::gpu
