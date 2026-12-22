// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "gpu/mframe.h"
#include "shader/lichii_sass_bridge.h"

namespace mariachii::gpu {

// Compiler-assigned slots and program indices are local to one translation.
// Hash explicit fields so struct padding and handle table order cannot leak in.
inline uint64_t BindingSource(const shader::DescriptorBindingSpec& b,
                              const std::vector<std::vector<uint32_t>>& programs) {
    const bool indirect = b.handle_program != UINT32_MAX;
    const uint32_t fields[] = {
        b.stage_mask, b.type, b.count, b.cbuf_index, b.cbuf_offset, b.indirect_offset,
        b.is_written, b.img_format, b.shift_left, b.has_secondary,
        b.sec_cbuf_index, b.sec_cbuf_offset, b.sec_shift_left, indirect,
    };
    uint64_t hash = MframeChecksum(fields, sizeof(fields));
    if (indirect) {
        if (b.handle_program >= programs.size()) return 0;
        const auto& program = programs[b.handle_program];
        hash ^= MframeChecksum(program.data(), program.size() * sizeof(uint32_t));
    }
    return hash ? hash : 1;
}
} // namespace mariachii::gpu
