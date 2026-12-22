// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "shader/pipeline_cache.h"

#include <algorithm>
#include <cstddef>
#include <numeric>
#include <vector>

namespace mariachii::gpu {

// Jobs and reflection results each own many arrays. Order compact indices,
// breaking ties by discovery order, then move each record at most twice.
template<class T, class Before>
void OrderCompileBatch(std::vector<T>& items, Before before) {
    if (items.size() < 2 || std::is_sorted(items.begin(), items.end(), before)) return;
    std::vector<size_t> order(items.size());
    std::iota(order.begin(), order.end(), size_t{0});
    std::sort(order.begin(), order.end(), [&](size_t i, size_t j) {
        return before(items[i], items[j]) || (!before(items[j], items[i]) && i < j);
    });
    for (size_t start = 0; start < order.size(); ++start) {
        if (order[start] == start) continue;
        T first = std::move(items[start]);
        size_t i = start;
        while (order[i] != start) {
            const size_t next = order[i];
            items[i] = std::move(items[next]);
            order[i] = i;
            i = next;
        }
        items[i] = std::move(first);
        order[i] = i;
    }
}

inline size_t AcoWorkWords(const shader::PipelineCache::PendingAcoJob& j) {
    using Kind = shader::PipelineCache::PendingAcoKind;
    if (j.kind == Kind::Compute) return j.cs_out.spirv.size() * (j.cs_out.uses_hmma ? 2u : 1u);
    if (j.kind == Kind::Mesh) {
        const auto& m = j.mesh_bundle;
        return m.mesh_cs_spirv.size() + m.task_cs_spirv.size() + m.dist_cs_spirv.size() +
               m.emul_vs_spirv.size() + m.fs_spirv.size();
    }
    const auto& g = j.gfx_pair;
    return g.vs_spirv.size() + g.tcs_spirv.size() + g.tes_spirv.size() + g.gs_spirv.size() + g.fs_spirv.size();
}

inline void SortAcoJobs(std::vector<shader::PipelineCache::PendingAcoJob>& jobs) {
    OrderCompileBatch(jobs, [](const auto& a, const auto& b) { return AcoWorkWords(a) > AcoWorkWords(b); });
}

} // namespace mariachii::gpu
