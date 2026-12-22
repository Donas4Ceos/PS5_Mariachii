// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "loader/nso_loader.h"
#include "memory/guest_memory.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace mariachii::loader {

struct NsoModuleInput {
    std::string name;
    const uint8_t* data = nullptr;
    size_t size = 0;
};

struct LoadedMultiNso {
    bool ok = false;
    uint64_t entry_pc = 0;
    uint64_t stack_top = 0;
    uint64_t tls_va = 0;
    uint64_t max_module_end_va = 0;
    size_t next_free_unit = 0;
    uint32_t relocations_applied = 0;
    std::vector<LoadedNso> modules;
};

class NupArchive;

// Loads an ordered chain of Switch NSO0 modules (rtld, main, subsdk*, sdk) into contiguous
// 16 KiB-aligned GuestMemory fastmem regions, parsing MOD0 headers and applying DT_RELA
// R_AARCH64_RELATIVE relocations.
class MultiNsoLoader {
public:
    // Code/BSS chain occupies [kBaseVa, kCodeRegionEndVa) (3.875 GiB).
    static constexpr uint64_t kBaseVa = 0x08000000ull;
    static constexpr uint64_t kCodeRegionEndVa = 0x100000000ull;
    // Dedicated Stack/TLS region placed above Alias and Heap so large multi-NSO .bss segments
    // never collide with stack, main TLS, UserExceptionCtx, or per-thread TLS slots.
    static constexpr uint64_t kStackRegionVa = 0x1500000000ull;
    static constexpr uint64_t kStackRegionSize = 0x20000000ull;   // 512 MiB
    static constexpr uint64_t kStackVa = kStackRegionVa;
    static constexpr size_t kStackSize = 1024 * 1024;             // 1 MiB stack for retail Switch 2 titles
    static constexpr uint64_t kTlsVa = kStackRegionVa + 0x200000ull;
    static constexpr uint64_t kUserExceptionCtxVa = kTlsVa + 0x8000ull;
    static constexpr size_t kMaxGuestThreads = 256;
    static constexpr uint64_t kThreadTlsBaseVa = kStackRegionVa + 0x210000ull; // 1 MiB (256 x 4 KiB TLS slots)
    static constexpr uint64_t kThreadTlsSize = kMaxGuestThreads * 0x1000ull;
    static constexpr size_t kThreadTlsUnits = kThreadTlsSize / memory::kUnitSize;

    static_assert(kStackVa >= kStackRegionVa);
    static_assert(kStackVa + kStackSize <= kTlsVa);
    static_assert(kUserExceptionCtxVa >= kTlsVa && kUserExceptionCtxVa < kTlsVa + memory::kUnitSize);
    static_assert(kTlsVa + memory::kUnitSize <= kThreadTlsBaseVa);
    static_assert(kThreadTlsBaseVa + kThreadTlsSize <= kStackRegionVa + kStackRegionSize);

    static LoadedMultiNso LoadChain(memory::GuestMemory& mem,
                                    const std::vector<NsoModuleInput>& inputs,
                                    size_t first_backing_unit = 32768);
    static LoadedMultiNso LoadFromExefsDir(memory::GuestMemory& mem, const char* exefs_dir,
                                           size_t first_backing_unit = 32768);
    static LoadedMultiNso LoadFromNup(memory::GuestMemory& mem, const NupArchive& nup,
                                      size_t first_backing_unit = 32768);
};

} // namespace mariachii::loader
