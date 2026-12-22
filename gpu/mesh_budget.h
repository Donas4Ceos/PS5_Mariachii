// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace mariachii::gpu {

// The CPU sees a historical count. The GPU generates the actual work list
// later. Divide spare bytes proportionally, without shrinking another list.
template<class Plan>
void ExpandMeshLists(Plan& items, size_t fixed, size_t estimated, size_t available) {
    if (fixed >= available || estimated >= available - fixed) return;
    size_t demand = 0;
    auto extra = [](const auto& item) -> size_t {
        // Do not let a low history sample reduce a list below its cold
        // reservation if the pass still has room for the original capacity.
        if (!item.is_indirect || item.is_task || !item.per_g || !item.groups || item.groups >= 1024u) return 0;
        return 1024u - item.groups;
    };
    for (const auto& item : items) demand += extra(item) * item.per_g;
    if (!demand) return;
    const size_t spare = std::min(demand, available - fixed - estimated);
    for (auto& item : items) {
        const size_t want = extra(item);
        if (want) item.groups += static_cast<uint32_t>(want * spare / demand);
    }
}
} // namespace mariachii::gpu
