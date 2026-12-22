// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <atomic>
#include <cstdint>

namespace mariachii::ui {

enum class ArtStage : uint8_t { Idle, Titles, Connecting, Catalog, Matching, Images };

// The menu consumes one coherent snapshot. A missing length stays indeterminate.
struct ArtworkProgress {
    ArtStage stage = ArtStage::Idle;
    uint8_t percent = 255;
    uint16_t completed = 0;
    uint32_t total = 0;

    static ArtworkProgress Bytes(ArtStage stage, uint64_t bytes, uint64_t size) {
        if (!size || bytes > size) return {stage};
        return {stage, static_cast<uint8_t>(bytes * 100 / size)};
    }
    static ArtworkProgress Images(uint32_t done, uint32_t count) {
        auto p = Bytes(ArtStage::Images, done, count);
        if (count <= 65535) {
            p.completed = static_cast<uint16_t>(done);
            p.total = count;
        }
        return p;
    }
};
using ArtworkMeter = std::atomic<ArtworkProgress>;
static_assert(ArtworkMeter::is_always_lock_free);

} // namespace mariachii::ui
