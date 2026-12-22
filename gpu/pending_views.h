// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "gpu/image_registry.h"

namespace mariachii::gpu {

// A worker visits ascending draw indices. Only the renderer may materialize
// a missing view, after all read-only lookups in this batch have finished.
struct PendingView {
    SurfaceMatch match;
    VkImage owner;
    uint32_t draw;
    uint16_t binding;
    uint16_t swizzle;
    uint8_t format;
    uint8_t component;
    bool array;
    VkFormat want_vk_fmt = VK_FORMAT_UNDEFINED;
};

template<uint32_t Capacity>
class PendingViews {
public:
    void Reset() { read_ = written_ = 0; }
    uint32_t Size() const { return written_; }
    void CancelDraw(uint32_t begin) { written_ = begin; }
    bool Append(const PendingView& request) {
        if (written_ == Capacity || request.owner == VK_NULL_HANDLE) return false;
        entries_[written_++] = request;
        return true;
    }
    template<class Resolve>
    bool FinishDraw(uint32_t draw, Resolve&& resolve) {
        if (read_ == written_ || entries_[read_].draw != draw) return false;
        bool ok = true;
        do {
            const auto& request = entries_[read_++];
            if (ok) ok = resolve(request);
        } while (read_ < written_ && entries_[read_].draw == draw);
        return ok;
    }
private:
    alignas(64) uint32_t read_ = 0, written_ = 0;
    PendingView entries_[Capacity];
};

} // namespace mariachii::gpu
