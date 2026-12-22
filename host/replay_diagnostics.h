// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "gpu/mframe.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <map>
#include <set>

namespace mariachii::replay {

struct Ranges {
    std::map<uint64_t, uint64_t> ends;

    void Add(uint64_t start, size_t size) {
        auto& end = ends[start];
        end = std::max(end, start + size);
    }
    void Merge() {
        for (auto it = ends.begin(); it != ends.end();) {
            auto next = std::next(it);
            if (next == ends.end() || next->first > it->second) {
                ++it;
            } else {
                it->second = std::max(it->second, next->second);
                ends.erase(next);
            }
        }
    }
    uint64_t Missing(uint64_t start, uint64_t size) const {
        if (!size || size > UINT64_MAX - start) return std::max<uint64_t>(1, size);
        const auto it = ends.upper_bound(start);
        const uint64_t end = it == ends.begin() ? 0 : std::prev(it)->second;
        if (end <= start) return size;
        return start + size > end ? start + size - end : 0;
    }
};

inline size_t Coverage(const gpu::MframeData& f) {
    Ranges storage, vertices;
    size_t missing = 0, fallbacks = 0, patches = 0, holes = 0;
    size_t image_bytes = 0, texture_bytes = 0, buffer_bytes = 0;
    for (const auto& r : f.history) image_bytes += r.data.size();
    for (const auto& t : f.textures) {
        holes += std::count(t.resident.begin(), t.resident.end(), 0);
        for (const auto& r : t.stripes) texture_bytes += r.data.size();
    }
    for (const auto& b : f.ssbo_patches) {
        if (b.flags & gpu::kStorageCpuPatch) continue;
        storage.Add(b.info.offset, b.data.size());
        buffer_bytes += b.data.size();
    }
    for (const auto& b : f.vertex_slices) vertices.Add(b.gpu_va, b.data.size());
    storage.Merge();
    vertices.Merge();
    auto check = [&](const Ranges& ranges, uint64_t off, size_t bytes, const char* kind, size_t i) {
        const size_t gap = ranges.Missing(off, bytes);
        if (gap && missing < 2048)
            std::fprintf(stderr, "coverage: %s[%zu] offset=%#llx bytes=%zu missing=%zu\n",
                         kind, i, static_cast<unsigned long long>(off), bytes, gap);
        missing += gap;
    };
    for (const auto& b : f.ssbo_patches) {
        if (b.flags & gpu::kStorageCpuPatch) check(storage, b.info.offset, b.data.size(), "patch", patches++);
    }
    for (const auto& b : f.bindings) {
        if (b.fallback) ++fallbacks;
        else if (b.type == 1 || b.type == 4 || b.type == 5)
            check(storage, b.key, b.size, b.compute ? "compute" : "draw", b.index);
    }
    for (size_t i = 0; i < f.draw_res.size(); ++i) {
        const auto& d = f.draw_res[i];
        if (d.indirect_gpu_va && d.host_indirect_off != UINT64_MAX)
            check(d.indirect_in_ssbo ? storage : vertices, d.host_indirect_off, d.indexed ? 20 : 16, "args", i);
        if (d.indexed && d.host_ib_off != UINT64_MAX && d.ib_gpu_va) {
            const uint64_t bytes = d.indirect_gpu_va ? 1u :
                std::max<uint64_t>(1u, uint64_t(f.draws[i].vertex_count) * (d.ib_format == 2u ? 4u : 2u));
            check(d.ib_in_ssbo ? storage : vertices, d.host_ib_off, bytes, "indices", i);
        }
        for (size_t s = 0; s < 8; ++s) {
            if ((d.vb_valid_mask & (1u << s)) && d.host_vb_off[s] != UINT64_MAX)
                check((d.vb_in_ssbo_mask & (1u << s)) ? storage : vertices, d.host_vb_off[s], 1, "vertices", i);
        }
    }
    std::printf("coverage: history=%zu stripes/%zu bytes textures=%zu/%zu bytes sparse holes=%zu "
                "storage=%zu bytes patches=%zu bindings=%zu live fallbacks=%zu probes=%zu missing=%zu bytes\n",
                f.history.size(), image_bytes, f.textures.size(), texture_bytes, holes, buffer_bytes, patches,
                f.bindings.size(), fallbacks, f.probes.size(), missing);
    return missing;
}

inline bool Manifest(const char* path, const gpu::MframeData& f) {
    auto* file = std::fopen(path, "w");
    if (!file) return false;
    std::fprintf(file, "version\t%u\tframe\t%llu\ttruncated\t%u\n", f.hdr.version,
                 static_cast<unsigned long long>(f.hdr.frame_num), f.hdr.flags);
    auto image = [&](const gpu::ImageHistoryRecord& r) {
        const auto& h = r.header;
        std::fprintf(file, "image\t%u\t%u\t%llx\t%u\t%u\t%ux%ux%u\t%u\t%u\t%u\t%u\t%u\t%zu\t%016llx\n",
                     h.kind, h.slot, static_cast<unsigned long long>(h.gpu_va), h.format, h.layout, h.width,
                     h.height, h.depth, h.aspect, h.mip, h.layer, h.z, h.row, r.data.size(),
                     static_cast<unsigned long long>(gpu::MframeChecksum(r.data.data(), r.data.size())));
    };
    for (const auto& h : f.history) image(h);
    for (const auto& t : f.textures) {
        std::fprintf(file, "texture\t%u\t%llx\t%llx\t%u\t%u\t%u\t%u\n", t.descriptor.image.slot,
                     static_cast<unsigned long long>(t.descriptor.image.gpu_va),
                     static_cast<unsigned long long>(t.descriptor.view_key), t.descriptor.image.mips,
                     t.descriptor.image.layers, t.descriptor.base_mip, t.descriptor.view_mips);
        for (const auto& h : t.stripes) image(h);
    }
    auto bytes = [&](const char* name, uint64_t va, uint64_t off, const auto& data, uint32_t flags) {
        std::fprintf(file, "%s\t%llx\t%llu\t%zu\t%u\t%016llx\n", name, static_cast<unsigned long long>(va),
                     static_cast<unsigned long long>(off), data.size(), flags,
                     static_cast<unsigned long long>(gpu::MframeChecksum(data.data(), data.size())));
    };
    bytes("ubo", f.hdr.orig_ubo_base, f.hdr.ubo_slot_start, f.ubo_slice, 0);
    for (const auto& b : f.ssbo_patches) bytes("storage", b.gpu_va, b.info.offset, b.data, b.flags);
    for (const auto& b : f.vertex_slices) bytes("vertex", 0, b.gpu_va, b.data, 0);
    for (const auto& b : f.bindings)
        std::fprintf(file, "%s\t%u\t%u\t%u\t%llx\t%llx\t%u\t%u\t%016llx\n", b.compute ? "compute" : "draw",
                     b.index, b.binding, b.type, static_cast<unsigned long long>(b.gpu_va),
                     static_cast<unsigned long long>(b.key), b.size, b.fallback,
                     static_cast<unsigned long long>(b.source));
    const bool ok = !std::ferror(file);
    return std::fclose(file) == 0 && ok;
}

inline bool CompareProbes(const std::vector<gpu::MframeProbe>& a, const std::vector<gpu::MframeProbe>& b,
                          const char* label, bool list) {
    const size_t count = std::min(a.size(), b.size());
    size_t changed = std::max(a.size(), b.size()) - count;
    bool printed = false;
    for (size_t i = 0; i < count; ++i) {
        const auto& x = a[i];
        const auto& y = b[i];
        size_t diff = 0, sample = 0;
        for (size_t j = 0; j < 16; ++j) {
            if (!std::memcmp(x.samples[j], y.samples[j], sizeof(x.samples[j]))) continue;
            if (!diff++) sample = j;
        }
        const bool metadata = x.gpu_va == y.gpu_va && x.index == y.index && x.binding == y.binding &&
            x.format == y.format && x.width == y.width && x.height == y.height && x.compute == y.compute;
        if (!diff && metadata) continue;
        ++changed;
        if (printed && !list) continue;
        printed = true;
        auto pixel = [&](const gpu::MframeProbe& r) {
            uint32_t bits;
            std::memcpy(&bits, r.samples[sample], 4);
            return bits;
        };
        std::printf("%s: probe %zu %s[%u:%u] va=%llx %ux%u fmt=%u changed=%zu/16 sample[%zu]=%08x -> "
                    "%08x metadata_match=%d replay=%s[%u:%u] va=%llx\n", label, i, x.compute ? "compute" : "pass",
                    x.index, x.binding, static_cast<unsigned long long>(x.gpu_va), x.width, x.height,
                    x.format, diff, sample, pixel(x), pixel(y), metadata, y.compute ? "compute" : "pass",
                    y.index, y.binding, static_cast<unsigned long long>(y.gpu_va));
    }
    std::printf("%s: probes expected=%zu replayed=%zu changed=%zu\n", label, a.size(), b.size(), changed);
    return changed == 0;
}

inline bool CompareBindings(const std::vector<gpu::MframeBinding>& a, const std::vector<gpu::MframeBinding>& b,
                            const char* label = "live") {
    // Lists are in draw/compute, packet, descriptor order. A missing pipeline
    // must produce one gap, not shift every subsequent descriptor comparison.
    auto key = [](const gpu::MframeBinding& x) {
        return (uint64_t(x.compute) << 48) | (uint64_t(x.index) << 16) | x.binding;
    };
    auto same_resource = [](const auto& x, const auto& y) {
        return x.type == y.type && x.gpu_va == y.gpu_va && x.key == y.key && x.size == y.size &&
               x.fallback == y.fallback;
    };
    auto same = [&](const auto& x, const auto& y) {
        return same_resource(x, y) && (!x.source || x.source == y.source);
    };
    size_t traced = 0, source_changed = 0;
    size_t changed = 0, new_fallback = 0, missing = 0, extra = 0, storage = 0, images = 0;
    for (size_t i = 0, j = 0; i < a.size() || j < b.size();) {
        if (j == b.size() || (i < a.size() && key(a[i]) < key(b[j]))) {
            const auto& x = a[i++];
            if (missing++ < 8) std::printf("binding: missing %s[%u:%u] type=%u\n",
                                           x.compute ? "compute" : "draw", x.index, x.binding, x.type);
            ++changed;
            continue;
        }
        if (i == a.size() || key(a[i]) > key(b[j])) {
            const auto& y = b[j++];
            if (extra++ < 8) std::printf("binding: extra %s[%u:%u] type=%u\n",
                                         y.compute ? "compute" : "draw", y.index, y.binding, y.type);
            ++changed;
            continue;
        }
        const auto& x = a[i++];
        const auto& y = b[j++];
        traced += x.source != 0;
        source_changed += x.source && x.source != y.source;
        if (same(x, y)) continue;
        ++changed;
        const bool fallback = !x.fallback && y.fallback;
        if (fallback) ++new_fallback;
        auto& category = (x.type == 2 || x.type == 3) ? images : storage;
        if (category++ < 8 || (fallback && new_fallback <= 8))
            std::printf("binding: %s[%u:%u] type=%u/%u %llx/%llx/%u fallback=%u -> %llx/%llx/%u fallback=%u\n",
                        x.compute ? "compute" : "draw", x.index, x.binding, x.type, y.type,
                        static_cast<unsigned long long>(x.gpu_va), static_cast<unsigned long long>(x.key),
                        x.size, x.fallback, static_cast<unsigned long long>(y.gpu_va),
                        static_cast<unsigned long long>(y.key), y.size, y.fallback);
    }
    // A compiler can assign different slots to the same sampled images. A
    // permutation alone cannot prove correct shader use, so keep the failure.
    size_t permuted = 0, paired = 0;
    if (images && !missing && !extra) {
        for (size_t start = 0, end; start < a.size(); start = end) {
            end = start + 1;
            while (end < a.size() && a[start].compute == a[end].compute && a[start].index == a[end].index) ++end;
            size_t differences = 0;
            for (size_t k = start; k < end; ++k) {
                if (same(a[k], b[k])) continue;
                if (a[k].type != 2 || b[k].type != 2) { differences = 0; break; }
                ++differences;
            }
            if (differences && std::is_permutation(a.begin() + start, a.begin() + end, b.begin() + start, same_resource)) {
                permuted += differences;
                if (std::all_of(a.begin() + start, a.begin() + end, [](const auto& x) { return x.source != 0; }) &&
                    std::is_permutation(a.begin() + start, a.begin() + end, b.begin() + start,
                        [&](const auto& x, const auto& y) { return x.source == y.source && same_resource(x, y); }))
                    paired += differences;
            }
        }
    }
    std::printf("bindings: expected=%zu replayed=%zu changed=%zu new_fallback=%zu missing=%zu extra=%zu "
                "storage=%zu images=%zu sampled_slots_permuted=%zu source=%s\n",
                a.size(), b.size(), changed, new_fallback, missing, extra, storage, images, permuted, label);
    std::printf("binding sources: traced=%zu changed_slots=%zu permuted_with_matching_source=%zu source=%s\n",
                traced, source_changed, paired, label);
    return changed == 0;
}

inline bool ComparePixels(const std::vector<uint32_t>& reference, VkFormat input, const uint32_t* actual,
                          VkFormat output, const char* label, std::vector<uint32_t>* error) {
    if (!actual || reference.empty()) return false;
    auto bgra = [](VkFormat f) { return f == VK_FORMAT_B8G8R8A8_UNORM || f == VK_FORMAT_B8G8R8A8_SRGB; };
    const bool swap = bgra(input) != bgra(output);
    uint64_t sum = 0;
    uint32_t peak = 0;
    size_t changed = 0, gt1 = 0, gt8 = 0, gt32 = 0, black = 0, gray = 0, first = 0;
    size_t xlo = 1920, xhi = 0, ylo = 1080, yhi = 0, edge = 0;
    if (error) error->resize(reference.size());
    for (size_t i = 0; i < reference.size(); ++i) {
        uint32_t x = reference[i] & 0xffffff;
        const uint32_t y = actual[i] & 0xffffff;
        if (swap) x = ((x & 255) << 16) | (x & 0xff00) | (x >> 16);
        if (x == y) {
            if (error) (*error)[i] = 0;
            continue;
        }
        if (!changed++) first = i;
        xlo = std::min(xlo, i % 1920);
        xhi = std::max(xhi, i % 1920);
        ylo = std::min(ylo, i / 1920);
        yhi = std::max(yhi, i / 1920);
        edge += (i % 1920 == 0 || i % 1920 == 1919 || i / 1920 == 0 || i / 1920 == 1079);
        uint32_t maximum = 0;
        for (unsigned c = 0; c < 24; c += 8) {
            const uint32_t d = std::abs(int((x >> c) & 255) - int((y >> c) & 255));
            sum += d;
            maximum = std::max(maximum, d);
        }
        peak = std::max(peak, maximum);
        gt1 += maximum > 1;
        gt8 += maximum > 8;
        gt32 += maximum > 32;
        black += y == 0;
        gray += (y && y == (y & 255) * 0x10101u && x != (x & 255) * 0x10101u);
        if (error) (*error)[i] = std::min(255u, maximum * 8u) * 0x10101u;
    }
    std::printf("%s: changed RGB pixels=%zu/%zu >1=%zu >8=%zu >32=%zu max=%u MAE=%.6f unexpected_black=%zu "
                "new_gray=%zu first=(%zu,%zu)\n", label, changed, reference.size(), gt1, gt8, gt32, peak,
                double(sum) / (3. * reference.size()), black, gray, first % 1920, first / 1920);
    if (changed)
        std::printf("%s: differing bounds=(%zu,%zu)..(%zu,%zu) outer edge=%zu interior=%zu\n",
                    label, xlo, ylo, xhi, yhi, edge, changed - edge);
    return changed == 0;
}

} // namespace mariachii::replay
