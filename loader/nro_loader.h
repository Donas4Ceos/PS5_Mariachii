// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "loader/title_language.h"

#include "memory/guest_memory.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace mariachii::loader {

struct DisplayImages;

struct NroSegmentHeader {
    uint32_t file_offset;
    uint32_t size;
};

struct NroHeader {
    uint8_t start_trampoline[0x10]; // 0x00: branch to entry + mod0 offset
    char magic[4];                  // 0x10: "NRO0"
    uint32_t version;               // 0x14
    uint32_t file_size;             // 0x18
    uint32_t flags;                 // 0x1C
    NroSegmentHeader text;          // 0x20
    NroSegmentHeader ro;            // 0x28
    NroSegmentHeader data;          // 0x30
    uint32_t bss_size;              // 0x38
    uint32_t reserved0;             // 0x3C
    uint8_t module_id[0x20];        // 0x40
    uint32_t dso_handle_offset;     // 0x60
    uint32_t reserved1;             // 0x64
    NroSegmentHeader api_info;      // 0x68
    NroSegmentHeader dynstr;        // 0x70
    NroSegmentHeader dynsym;        // 0x78
};
static_assert(sizeof(NroHeader) == 0x80);

struct NroMetadata {
    bool ok = false;
    bool is_ounce = false;
    bool has_aset = false;
    std::string title;
    std::string author;
    std::vector<std::string> alternate_titles;
    LocalizedTitles localized_titles;
    std::string version;
    uint32_t supported_languages = 0;
    uint64_t program_id = 0;
    uint64_t library_id = 0; // Only for builds without a module ID.
    uint64_t file_size = 0;
    std::vector<uint8_t> icon_bytes;
};

struct NroEnvConfig {
    uint64_t heap_override_va = 0;
    uint64_t heap_override_size = 0;
    const char* argv_str = nullptr;
};

struct LoadedNro {
    bool ok = false;
    bool is_ounce = false;
    uint64_t base_va = 0;
    uint64_t entry_pc = 0;
    uint64_t stack_top = 0;
    uint64_t tls_va = 0;
    uint64_t env_context_va = 0;
    uint64_t exit_trampoline_va = 0;
    uint32_t text_offset = 0;
    uint32_t text_size = 0;
    uint32_t ro_offset = 0;
    uint32_t ro_size = 0;
    uint32_t data_offset = 0;
    uint32_t data_size = 0;
    uint32_t bss_size = 0;
    uint64_t mapped_image_size = 0;
    NroMetadata meta{};
    std::vector<uint8_t> romfs_bytes;
};

// Loads an AArch64 NRO0 homebrew binary (Switch 1 libnx or Switch 2 libounce/OunceVK) into GuestMemory fastmem.
class NroLoader {
public:
    static constexpr uint64_t kDefaultBaseVa = 0x08000000ull;
    static constexpr uint64_t kDefaultTlsVa = 0x7DF00000ull;
    static constexpr uint64_t kDefaultEnvVa = 0x3FF80000ull;
    static constexpr uint64_t kDefaultStackVa = 0x7E000000ull;
    static constexpr size_t kDefaultStackSize = 2 * 1024 * 1024;

    static bool IsNroPath(const char* path);
    static bool ProbeMetadata(const char* path, NroMetadata* out, DisplayImages* images = nullptr);
    static LoadedNro LoadFromMemory(memory::GuestMemory& mem, const uint8_t* data, size_t size,
                                    size_t first_backing_unit = 16384,
                                    const NroEnvConfig* env_cfg = nullptr);
    static LoadedNro LoadFromFile(memory::GuestMemory& mem, const char* path,
                                  size_t first_backing_unit = 16384,
                                  const NroEnvConfig* env_cfg = nullptr);
};

} // namespace mariachii::loader
