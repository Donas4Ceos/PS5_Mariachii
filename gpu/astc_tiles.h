// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "gpu/volume_upload.h"

namespace mariachii::gpu {

// The decoder expects tightly packed ASTC blocks. Split on whole GOBs so a
// tile can be untiled directly into the upload ring. Each non-edge extent
// must also end on a BC3 block boundary, including 5x5 and 10x6 ASTC.
struct AstcTiles {
    static constexpr uint32_t kExtent = 4096;
    struct Tile {
        uint32_t x, y, width, height;
        uint32_t bx, by, cols, rows;
        size_t offset;
    };
    const TegraMipLevelInfo& mip;
    uint32_t block_w, block_h;
    bool linear;

    uint32_t RowsPerGroup() const { return linear ? 4u : 8u * mip.bh_gobs; }
    uint32_t Columns() const { return kExtent / block_w / 4u * 4u; }
    uint32_t Rows() const { return kExtent / block_h / RowsPerGroup() * RowsPerGroup(); }
    uint32_t Count() const {
        return ((mip.blocks_w + Columns() - 1) / Columns()) * ((mip.blocks_h + Rows() - 1) / Rows());
    }

    template<class F>
    bool Visit(F&& visit) const {
        size_t offset = 0;
        for (uint32_t by = 0; by < mip.blocks_h; by += Rows()) {
            const uint32_t rows = std::min(Rows(), mip.blocks_h - by);
            for (uint32_t bx = 0; bx < mip.blocks_w; bx += Columns()) {
                const uint32_t cols = std::min(Columns(), mip.blocks_w - bx);
                const uint32_t x = bx * block_w, y = by * block_h;
                if (!visit(Tile{x, y, std::min(cols * block_w, mip.width - x),
                                std::min(rows * block_h, mip.height - y), bx, by, cols, rows, offset})) {
                    return false;
                }
                offset += size_t(cols) * rows * 16;
            }
        }
        return true;
    }

    bool Stage(const VolumeSource& source, size_t layer_offset, size_t pitch, uint8_t* dst,
               bool maxwell, uint8_t* scratch, size_t capacity) const {
        return Visit([&](const Tile& t) {
            const uint32_t group = linear ? 1u : RowsPerGroup();
            const size_t stride = linear ? pitch : size_t(mip.gobs_x) * mip.bh_gobs * 512;
            const size_t bytes = linear ? t.cols * 16u : ((t.cols + 3u) / 4u) * mip.bh_gobs * 512u;
            if (bytes > capacity) return false;
            for (uint32_t row = 0; row < t.rows; row += group) {
                const size_t pos = ((t.by + row) / group) * stride + size_t(t.bx) * 16 * group;
                const auto* src = source.Read(layer_offset + mip.src_offset + pos, bytes, scratch);
                if (!src) return false;
                auto* out = dst + t.offset + size_t(row) * t.cols * 16;
                if (linear) std::memcpy(out, src, bytes);
                else DeswizzleBlockLinearAligned(out, src, t.cols, std::min(group, t.rows - row),
                                                 16, mip.bh_gobs, 0, maxwell);
            }
            return true;
        });
    }
};

} // namespace mariachii::gpu
