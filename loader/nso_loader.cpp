// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "loader/nso_loader.h"
#include "platform/ps5/log.h"

#include <cstdio>
#include <cstring>
#include <span>
#include <vector>

#ifndef MARIACHII_HOST_BUILD
namespace Common::Compression {
int DecompressDataZBIC(std::span<uint8_t> dst, std::span<const uint8_t> src);
}
#endif

namespace mariachii::loader {

bool NsoLoader::DecompressZbicBlock(const uint8_t* src, size_t src_size,
                                    uint8_t* dst, size_t dst_size) {
    if (!src || !dst || src_size == 0 || dst_size == 0) return false;
#ifndef MARIACHII_HOST_BUILD
    const int r = Common::Compression::DecompressDataZBIC(
        std::span<uint8_t>{dst, dst_size},
        std::span<const uint8_t>{src, src_size});
    if (r <= 0) {
        platform::Log("nso_loader: ZBIC decompress failed (src=%zu dst=%zu r=%d)", src_size, dst_size, r);
        return false;
    }
    return static_cast<size_t>(r) == dst_size;
#else
    return false;
#endif
}

bool NsoLoader::DecompressLz4Block(const uint8_t* src, size_t src_size,
                                   uint8_t* dst, size_t dst_size) {
    size_t sp = 0;
    size_t dp = 0;
    while (sp < src_size) {
        const uint8_t token = src[sp++];
        size_t lit_len = token >> 4;
        if (lit_len == 15) {
            uint8_t extra = 0;
            do {
                if (sp >= src_size) return false;
                extra = src[sp++];
                lit_len += extra;
            } while (extra == 255);
        }
        if (sp + lit_len > src_size || dp + lit_len > dst_size) {
            return false;
        }
        if (lit_len > 0) {
            std::memcpy(dst + dp, src + sp, lit_len);
            sp += lit_len;
            dp += lit_len;
        }
        if (sp >= src_size) {
            break;
        }
        if (sp + 2 > src_size) return false;
        const uint16_t match_off = static_cast<uint16_t>(src[sp]) |
                                   (static_cast<uint16_t>(src[sp + 1]) << 8);
        sp += 2;
        if (match_off == 0 || match_off > dp) return false;

        size_t match_len = (token & 0x0Fu) + 4;
        if ((token & 0x0Fu) == 15) {
            uint8_t extra = 0;
            do {
                if (sp >= src_size) return false;
                extra = src[sp++];
                match_len += extra;
            } while (extra == 255);
        }
        if (dp + match_len > dst_size) return false;
        for (size_t i = 0; i < match_len; ++i) {
            dst[dp] = dst[dp - match_off];
            ++dp;
        }
    }
    return dp == dst_size;
}

LoadedNso NsoLoader::LoadFromMemory(memory::GuestMemory& mem, const uint8_t* data, size_t size,
                                    size_t first_backing_unit) {
    LoadedNso out{};
    if (!data || size < sizeof(NsoHeader)) {
        platform::Log("nso_loader: image too small (%zu bytes)", size);
        return out;
    }

    NsoHeader hdr{};
    std::memcpy(&hdr, data, sizeof(hdr));
    if (std::memcmp(hdr.magic, "NSO0", 4) != 0) {
        platform::Log("nso_loader: bad magic (expected NSO0)");
        return out;
    }

    auto end_of = [](const NsoSegmentHeader& s) -> size_t {
        return static_cast<size_t>(s.memory_offset) + static_cast<size_t>(s.decompressed_size);
    };
    size_t total_mem = end_of(hdr.text);
    if (end_of(hdr.ro) > total_mem) total_mem = end_of(hdr.ro);
    if (end_of(hdr.data) + hdr.bss_size > total_mem) total_mem = end_of(hdr.data) + hdr.bss_size;
    if (total_mem == 0 || total_mem > 256ull * 1024 * 1024) {
        platform::Log("nso_loader: invalid image size %zu", total_mem);
        return out;
    }

    const size_t img_units = (total_mem + memory::kUnitSize - 1) / memory::kUnitSize;
    const size_t stack_units = (kDefaultStackSize + memory::kUnitSize - 1) / memory::kUnitSize;
    size_t unit = first_backing_unit;
    for (size_t i = 0; i < img_units; ++i) {
        if (!mem.MapFastmemUnit(kDefaultBaseVa + i * memory::kUnitSize, unit++)) return out;
    }
    for (size_t i = 0; i < stack_units; ++i) {
        if (!mem.MapFastmemUnit(kDefaultStackVa + i * memory::kUnitSize, unit++)) return out;
    }
    if (!mem.MapFastmemUnit(kDefaultTlsVa, unit++)) return out;

    uint8_t* base = mem.FastmemBase() + kDefaultBaseVa;
    std::memset(base, 0, img_units * memory::kUnitSize);

    auto load_seg = [&](const NsoSegmentHeader& seg, uint32_t comp_size, bool lz4) -> bool {
        if (seg.decompressed_size == 0) return true;
        if (lz4) {
            if (static_cast<size_t>(seg.file_offset) + comp_size > size) return false;
            return DecompressLz4Block(data + seg.file_offset, comp_size,
                                      base + seg.memory_offset, seg.decompressed_size);
        }
        if (static_cast<size_t>(seg.file_offset) + seg.decompressed_size > size) return false;
        std::memcpy(base + seg.memory_offset, data + seg.file_offset, seg.decompressed_size);
        return true;
    };

    const bool text_lz4 = (hdr.flags & 1u) != 0;
    const bool ro_lz4 = (hdr.flags & 2u) != 0;
    const bool data_lz4 = (hdr.flags & 4u) != 0;
    if (!load_seg(hdr.text, hdr.text_compressed_size, text_lz4) ||
        !load_seg(hdr.ro, hdr.ro_compressed_size, ro_lz4) ||
        !load_seg(hdr.data, hdr.data_compressed_size, data_lz4)) {
        platform::Log("nso_loader: segment load/LZ4 decompression failed");
        return out;
    }

    out.ok = true;
    out.base_va = kDefaultBaseVa;
    out.entry_pc = kDefaultBaseVa + hdr.text.memory_offset;
    out.stack_top = kDefaultStackVa + kDefaultStackSize - 16;
    out.tls_va = kDefaultTlsVa;
    out.text_size = hdr.text.decompressed_size;
    out.ro_size = hdr.ro.decompressed_size;
    out.data_size = hdr.data.decompressed_size;
    out.bss_size = hdr.bss_size;
    out.was_lz4 = text_lz4 || ro_lz4 || data_lz4;

    platform::Log("nso_loader: loaded NSO0 at 0x%llx | text=%u B%s ro=%u B data=%u B bss=%u B",
                  static_cast<unsigned long long>(out.base_va), out.text_size,
                  text_lz4 ? "(LZ4)" : "", out.ro_size, out.data_size, out.bss_size);
    return out;
}

LoadedNso NsoLoader::LoadFromFile(memory::GuestMemory& mem, const char* path,
                                  size_t first_backing_unit) {
    FILE* fp = std::fopen(path, "rb");
    if (!fp) return {};
    std::fseek(fp, 0, SEEK_END);
    const long sz = std::ftell(fp);
    std::fseek(fp, 0, SEEK_SET);
    if (sz <= 0 || sz > 128 * 1024 * 1024) {
        std::fclose(fp);
        return {};
    }
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    const size_t got = std::fread(buf.data(), 1, buf.size(), fp);
    std::fclose(fp);
    if (got != buf.size()) return {};
    return LoadFromMemory(mem, buf.data(), buf.size(), first_backing_unit);
}

} // namespace mariachii::loader
