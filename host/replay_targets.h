// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "gpu/parallel_recorder.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <vector>

namespace mariachii::replay {

// Own the first render's output before the next restore recycles its readback buffer.
class RestoredTargets {
    using Entry = gpu::ParallelRecorder::PassImageEntry;
    struct Snapshot {
        Entry entry;
        std::vector<uint8_t> bytes;
    };
    std::vector<Snapshot> initial_;

public:
    bool Check(const std::vector<Entry>& targets, const uint8_t* data, bool first) {
        if (!data || targets.empty() || (!first && targets.size() != initial_.size())) {
            std::fprintf(stderr, "targets: expected=%zu available=%zu\n", initial_.size(), targets.size());
            return false;
        }
        size_t total = 0, changed = 0, peak = 0, inputs = 0, clipped = 0;
        for (size_t i = 0; i < targets.size(); ++i) {
            const auto& t = targets[i];
            if (!t.bytes) {
                std::fprintf(stderr, "targets: incomplete readback at target %zu\n", i);
                return false;
            }
            const auto* bytes = data + t.offset;
            total += t.bytes;
            if (!t.aspect && t.bytes >= sizeof(uint32_t)) {
                uint32_t groups;
                std::memcpy(&groups, bytes, sizeof(groups));
                ++inputs;
                clipped += groups > t.width;
                if (groups > t.width || t.bytes > sizeof(groups))
                    std::printf("mesh input: pass=%u draw=%u groups=%u capacity=%u bytes=%zu\n",
                                t.pass, t.after_draws, groups, t.width, size_t(t.bytes));
            }
            if (first) {
                initial_.push_back({t, {bytes, bytes + t.bytes}});
                continue;
            }
            const auto& [s, ref] = initial_[i];
            if (s.pass != t.pass || s.rt != t.rt || s.width != t.width || s.height != t.height ||
                s.format != t.format || s.compute != t.compute || s.va != t.va || s.bytes != t.bytes ||
                s.aspect != t.aspect || s.layer != t.layer || s.mip != t.mip || s.after_draws != t.after_draws) {
                std::fprintf(stderr, "targets: different resource at target %zu\n", i);
                return false;
            }
            if (std::memcmp(ref.data(), bytes, ref.size()) == 0) continue;
            const auto it = std::mismatch(ref.begin(), ref.end(), bytes).first;
            const size_t start = it - ref.begin();
            size_t count = 1;
            for (size_t j = start + 1; j < ref.size(); ++j) count += ref[j] != bytes[j];
            if (changed == 0 || count > peak || t.after_draws) {
                std::printf("targets: %s %s[%u:%u] va=%llx %ux%u fmt=%u changed_bytes=%zu/%zu "
                            "first_byte=%zu %02x -> %02x plane=%s layer=%u mip=%u after_draws=%u\n",
                            !changed ? "first" : t.after_draws ? "checkpoint" : "larger",
                            t.compute ? "compute" : "pass", t.pass, t.rt,
                            static_cast<unsigned long long>(t.va), t.width, t.height, unsigned(t.format),
                            count, ref.size(), start, ref[start], bytes[start],
                            t.aspect == VK_IMAGE_ASPECT_DEPTH_BIT ? "depth" :
                            t.aspect == VK_IMAGE_ASPECT_STENCIL_BIT ? "stencil" : !t.aspect ? "storage" : "color",
                            t.layer, t.mip, t.after_draws);
            }
            ++changed;
            peak = std::max(peak, count);
        }
        std::printf("targets: %s 2D outputs=%zu bytes=%zu changed=%zu\n",
                    first ? "initial" : "restored", targets.size() - inputs, total, changed);
        if (inputs) std::printf("mesh input: checked=%zu over_capacity=%zu\n", inputs, clipped);
        return changed == 0 && clipped == 0;
    }
};

} // namespace mariachii::replay
