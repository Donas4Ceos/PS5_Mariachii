// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "memory/guest_memory.h"

#include <cstddef>
#include <cstdint>

namespace mariachii::loader {

struct NsoSegmentHeader {
    uint32_t file_offset;
    uint32_t memory_offset;
    uint32_t decompressed_size;
};

struct NsoHeader {
    char magic[4];                  // 0x00: "NSO0"
    uint32_t version;               // 0x04
    uint32_t reserved0;             // 0x08
    uint32_t flags;                 // 0x0C: bit0=text_lz4, bit1=ro_lz4, bit2=data_lz4
    NsoSegmentHeader text;          // 0x10
    uint32_t module_name_offset;    // 0x1C
    NsoSegmentHeader ro;            // 0x20
    uint32_t module_name_size;      // 0x2C
    NsoSegmentHeader data;          // 0x30
    uint32_t bss_size;              // 0x3C
    uint8_t build_id[0x20];         // 0x40
    uint32_t text_compressed_size;  // 0x60
    uint32_t ro_compressed_size;    // 0x64
    uint32_t data_compressed_size;  // 0x68
    uint8_t reserved1[0x94];        // 0x6C..0xFF
};
static_assert(sizeof(NsoHeader) == 0x100);

struct LoadedNso {
    bool ok = false;
    uint64_t base_va = 0;
    uint64_t entry_pc = 0;
    uint64_t stack_top = 0;
    uint64_t tls_va = 0;
    uint32_t text_offset = 0;
    uint32_t ro_offset = 0;
    uint32_t data_offset = 0;
    uint32_t text_size = 0;
    uint32_t ro_size = 0;
    uint32_t data_size = 0;
    uint32_t bss_size = 0;
    bool was_lz4 = false;
};

// Loads an AArch64 NSO0 executable (with LZ4 segment decompression) into GuestMemory fastmem.
class NsoLoader {
public:
    static constexpr uint64_t kDefaultBaseVa = 0x0C000000ull;
    static constexpr uint64_t kDefaultStackVa = 0x0D000000ull;
    static constexpr size_t kDefaultStackSize = 128 * 1024;
    static constexpr uint64_t kDefaultTlsVa = 0x0D040000ull;

    static bool DecompressLz4Block(const uint8_t* src, size_t src_size,
                                   uint8_t* dst, size_t dst_size);
    static bool DecompressZbicBlock(const uint8_t* src, size_t src_size,
                                    uint8_t* dst, size_t dst_size);

    static LoadedNso LoadFromMemory(memory::GuestMemory& mem, const uint8_t* data, size_t size,
                                    size_t first_backing_unit = 20480);
    static LoadedNso LoadFromFile(memory::GuestMemory& mem, const char* path,
                                  size_t first_backing_unit = 20480);
};

} // namespace mariachii::loader
