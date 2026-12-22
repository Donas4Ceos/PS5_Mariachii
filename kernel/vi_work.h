// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>
#include <utility>

namespace mariachii::kernel {

// The guest can wait for a readback after rendering but before requesting
// display. Keep the renderer's completed submissions until the next VI request.
struct FlushedWork {
    uint64_t first = 0, last = 0, draws = 0, passes = 0, computes = 0, macros = 0;
    uint64_t uploads = 0, evictions = 0, reuploads = 0, failures = 0, unsupported = 0, missing = 0;
    uint64_t elapsed_ns = 0;
    bool contiguous = true;

    void Record(uint64_t submission, bool ok) {
        if (!ok || !submission || (last && submission != last + 1)) contiguous = false;
        if (!first) first = submission;
        last = submission;
    }

    bool Produced(uint64_t source, uint64_t blit, bool presented) const {
        return presented && contiguous && first && first <= source && source <= last && blit == last + 1;
    }

    FlushedWork Take() { return std::exchange(*this, FlushedWork{}); }
};

} // namespace mariachii::kernel
