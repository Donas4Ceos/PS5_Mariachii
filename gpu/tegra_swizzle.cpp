// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "gpu/tegra_swizzle.h"

#include <algorithm>
#include <cstring>
#include <vector>

namespace mariachii::gpu {

namespace {

constexpr uint32_t kGobWidthBytes = 64;
constexpr uint32_t kGobHeightRows = 8;
constexpr uint32_t kGobSizeBytes = kGobWidthBytes * kGobHeightRows; // 512 bytes

inline uint32_t DivCeil(uint32_t a, uint32_t b) {
    return (a + b - 1) / b;
}

inline uint32_t IntraGobOffsetSel(uint32_t x, uint32_t y, bool maxwell_gob) {
    return TegraIntraGobOffset(x, y, maxwell_gob);
}

inline void UnpackFullGobSwitch2(uint8_t* dst0, size_t row_bytes, const uint8_t* gob) {
    for (uint32_t y = 0; y < kGobHeightRows; ++y) {
        uint8_t* d = dst0 + static_cast<size_t>(y) * row_bytes;
        const uint32_t ybase = ((y & 4u) << 5) | ((y & 3u) << 4);
        std::memcpy(d +  0u, gob + ybase +   0u, 16);
        std::memcpy(d + 16u, gob + ybase +  64u, 16);
        std::memcpy(d + 32u, gob + ybase + 256u, 16);
        std::memcpy(d + 48u, gob + ybase + 320u, 16);
    }
}

inline void UnpackFullGobMaxwell(uint8_t* dst0, size_t row_bytes, const uint8_t* gob) {
    for (uint32_t y = 0; y < kGobHeightRows; ++y) {
        uint8_t* d = dst0 + static_cast<size_t>(y) * row_bytes;
        const uint32_t ybase = ((y & 6u) << 5) | ((y & 1u) << 4);
        std::memcpy(d +  0u, gob + ybase +   0u, 16);
        std::memcpy(d + 16u, gob + ybase +  32u, 16);
        std::memcpy(d + 32u, gob + ybase + 256u, 16);
        std::memcpy(d + 48u, gob + ybase + 288u, 16);
    }
}

} // namespace

size_t BlockLinearSize(uint32_t width, uint32_t height, uint32_t bpp, uint32_t block_height_gobs) {
    const uint32_t bh = block_height_gobs > 0 ? block_height_gobs : 1;
    const uint32_t gobs_x = DivCeil(width * bpp, kGobWidthBytes);
    const uint32_t blocks_y = DivCeil(height, kGobHeightRows * bh);
    return static_cast<size_t>(gobs_x) * blocks_y * bh * kGobSizeBytes;
}

void SwizzleBlockLinear(uint8_t* dst_swizzled, const uint8_t* src_linear,
                        uint32_t width, uint32_t height, uint32_t bpp,
                        uint32_t block_height_gobs, bool maxwell_gob) {
    const uint32_t bh = block_height_gobs > 0 ? block_height_gobs : 1;
    const uint32_t row_bytes = width * bpp;
    const uint32_t gobs_x = DivCeil(row_bytes, kGobWidthBytes);
    const size_t block_stride = static_cast<size_t>(bh) * kGobSizeBytes;

    for (uint32_t y = 0; y < height; ++y) {
        const uint32_t gob_y = y >> 3;
        const uint32_t in_gob_y = y & 7u;
        const uint32_t block_y = gob_y / bh;
        const uint32_t in_block_y = gob_y % bh;
        const size_t row_block_base =
            static_cast<size_t>(block_y) * gobs_x * block_stride + static_cast<size_t>(in_block_y) * kGobSizeBytes;
        const uint8_t* src_row = src_linear + static_cast<size_t>(y) * row_bytes;

        for (uint32_t x = 0; x < row_bytes; x += 16) {
            const uint32_t gob_x = x >> 6;
            const uint32_t in_gob_x = x & 63u;
            const size_t dst_off =
                row_block_base + static_cast<size_t>(gob_x) * block_stride +
                IntraGobOffsetSel(in_gob_x, in_gob_y, maxwell_gob);
            const uint32_t take = (row_bytes - x) < 16 ? (row_bytes - x) : 16;
            std::memcpy(dst_swizzled + dst_off, src_row + x, take);
        }
    }
}

void DeswizzleBlockLinear(uint8_t* dst_linear, const uint8_t* src_swizzled,
                          uint32_t width, uint32_t height, uint32_t bpp,
                          uint32_t block_height_gobs, bool maxwell_gob) {
    DeswizzleBlockLinearAligned(dst_linear, src_swizzled, width, height, bpp,
                                block_height_gobs, 0u, maxwell_gob);
}

// Source is a contiguous window of whole GOB blocks in a 3D mip. Destinations
// are disjoint even when a window starts partway through a row or depth group.
void DeswizzleVolumeTiles(uint8_t* dst, const uint8_t* src, const TegraMipLevelInfo& level,
                         uint32_t bpb, uint32_t first, uint32_t count, bool maxwell_gob) {
    const uint32_t pitch = level.blocks_w * bpb;
    const size_t slice = static_cast<size_t>(pitch) * level.blocks_h;
    const uint32_t rows = level.bh_gobs * kGobHeightRows;
    const uint32_t tiles_y = DivCeil(level.blocks_h, rows);
    const size_t tile_bytes = size_t(level.bh_gobs) * level.bd_gobs * kGobSizeBytes;
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t index = first + i;
        const uint32_t x = (index % level.gobs_x) * kGobWidthBytes;
        if (x >= pitch) continue;
        const uint32_t yz = index / level.gobs_x;
        const uint32_t y0 = (yz % tiles_y) * rows;
        const uint32_t z0 = (yz / tiles_y) * level.bd_gobs;
        const uint32_t cols = std::min(kGobWidthBytes, pitch - x);
        const auto* tile = src + i * tile_bytes;
        for (uint32_t z = 0; z < level.bd_gobs && z0 + z < level.depth; ++z) {
            for (uint32_t gy = 0; gy < level.bh_gobs; ++gy) {
                const uint32_t y = y0 + gy * kGobHeightRows;
                if (y >= level.blocks_h) break;
                const auto* gob = tile + (z * level.bh_gobs + gy) * kGobSizeBytes;
                auto* out = dst + (z0 + z) * slice + size_t(y) * pitch + x;
                if (cols == kGobWidthBytes && level.blocks_h - y >= kGobHeightRows) {
                    if (maxwell_gob) UnpackFullGobMaxwell(out, pitch, gob);
                    else UnpackFullGobSwitch2(out, pitch, gob);
                } else {
                    for (uint32_t r = 0; r < kGobHeightRows && y + r < level.blocks_h; ++r) {
                        for (uint32_t col = 0; col < cols; col += 16)
                            std::memcpy(out + r * pitch + col, gob + IntraGobOffsetSel(col, r, maxwell_gob),
                                        std::min(16u, cols - col));
                    }
                }
            }
        }
    }
}

void DeswizzleBlockLinear3D(uint8_t* dst_linear, const uint8_t* src_swizzled,
                            uint32_t width, uint32_t height, uint32_t depth, uint32_t bpp,
                            uint32_t block_height_gobs, uint32_t block_depth_gobs,
                            bool maxwell_gob) {
    uint32_t bh = block_height_gobs > 0 ? block_height_gobs : 1u;
    uint32_t bd = block_depth_gobs > 0 ? block_depth_gobs : 1u;
    while (bh > 1u && height <= (bh >> 1) * kGobHeightRows) bh >>= 1;
    // block_depth_gobs is NOT shrunk against depth on single-mip 3D volumes (matches tegra_swizzle.h).

    const uint32_t row_bytes = width * bpp;
    const size_t slice_bytes = static_cast<size_t>(height) * row_bytes;
    const uint32_t gobs_x = DivCeil(row_bytes, kGobWidthBytes);
    const uint32_t blocks_y = DivCeil(height, kGobHeightRows * bh);
    const size_t gob_block_xy = static_cast<size_t>(bh) * kGobSizeBytes;
    const size_t block_stride = gob_block_xy * bd;
    const size_t z_block_stride = static_cast<size_t>(gobs_x) * blocks_y * block_stride;

    for (uint32_t z = 0; z < depth; ++z) {
        const uint32_t block_z = z / bd;
        const uint32_t in_block_z = z % bd;
        const size_t z_base = static_cast<size_t>(block_z) * z_block_stride +
                              static_cast<size_t>(in_block_z) * gob_block_xy;
        uint8_t* dst_slice = dst_linear + static_cast<size_t>(z) * slice_bytes;
        for (uint32_t y = 0; y < height; ++y) {
            const uint32_t gob_y = y >> 3;
            const uint32_t in_gob_y = y & 7u;
            const uint32_t block_y = gob_y / bh;
            const uint32_t in_block_y = gob_y % bh;
            const size_t row_base = z_base +
                                    static_cast<size_t>(block_y) * gobs_x * block_stride +
                                    static_cast<size_t>(in_block_y) * kGobSizeBytes;
            uint8_t* dst_row = dst_slice + static_cast<size_t>(y) * row_bytes;
            for (uint32_t x = 0; x < row_bytes; x += 16) {
                const uint32_t gob_x = x >> 6;
                const uint32_t in_gob_x = x & 63u;
                const size_t src_off = row_base +
                                       static_cast<size_t>(gob_x) * block_stride +
                                       IntraGobOffsetSel(in_gob_x, in_gob_y, maxwell_gob);
                const uint32_t take = (row_bytes - x) < 16 ? (row_bytes - x) : 16;
                std::memcpy(dst_row + x, src_swizzled + src_off, take);
            }
        }
    }
}

void SwizzleSubrect(uint8_t* dst_swizzled, size_t dst_cap, const uint8_t* src_linear, size_t src_cap,
                    uint32_t bpp, uint32_t dst_width, uint32_t dst_height,
                    uint32_t dst_x, uint32_t dst_y, uint32_t copy_w, uint32_t copy_h,
                    uint32_t block_height_gobs, uint32_t src_pitch, bool maxwell_gob) {
    if (!dst_swizzled || !src_linear || bpp == 0 || dst_width == 0 || dst_height == 0 || copy_w == 0 || copy_h == 0) {
        return;
    }
    uint32_t bh = block_height_gobs > 0 ? block_height_gobs : 1u;
    while (bh > 1u && dst_height <= (bh >> 1) * kGobHeightRows) bh >>= 1;
    const uint32_t gobs_x = DivCeil(dst_width * bpp, kGobWidthBytes);
    const size_t block_stride = static_cast<size_t>(bh) * kGobSizeBytes;
    const uint32_t copy_bytes = copy_w * bpp;
    const uint32_t x0_bytes = dst_x * bpp;
    const uint32_t pitch = src_pitch >= copy_bytes ? src_pitch : copy_bytes;

    const bool aligned16 = ((x0_bytes & 15u) == 0u) && ((copy_bytes & 15u) == 0u);
    for (uint32_t ry = 0; ry < copy_h; ++ry) {
        const uint32_t y = dst_y + ry;
        if (y >= dst_height) break;
        const size_t src_row_off = static_cast<size_t>(ry) * pitch;
        if (src_row_off + copy_bytes > src_cap) break;
        const uint32_t gob_y = y >> 3;
        const uint32_t in_gob_y = y & 7u;
        const uint32_t block_y = gob_y / bh;
        const uint32_t in_block_y = gob_y % bh;
        const size_t row_block_base =
            static_cast<size_t>(block_y) * gobs_x * block_stride + static_cast<size_t>(in_block_y) * kGobSizeBytes;
        const uint8_t* src_row = src_linear + src_row_off;
        if (aligned16) {
            const uint32_t intra_x_lut[4] = {
                TegraIntraGobOffset(0u, in_gob_y, maxwell_gob),
                TegraIntraGobOffset(16u, in_gob_y, maxwell_gob),
                TegraIntraGobOffset(32u, in_gob_y, maxwell_gob),
                TegraIntraGobOffset(48u, in_gob_y, maxwell_gob),
            };
            for (uint32_t rx = 0; rx < copy_bytes; rx += 16u) {
                const uint32_t xb = x0_bytes + rx;
                const size_t dst_off =
                    row_block_base + static_cast<size_t>(xb >> 6) * block_stride + intra_x_lut[(xb >> 4) & 3u];
                if (dst_off + 16u <= dst_cap) {
                    std::memcpy(dst_swizzled + dst_off, src_row + rx, 16u);
                }
            }
            continue;
        }
        uint32_t rx = 0;
        while (rx < copy_bytes) {
            const uint32_t xb = x0_bytes + rx;
            const uint32_t rem_in_16 = 16u - (xb & 15u);
            const uint32_t take = (copy_bytes - rx) < rem_in_16 ? (copy_bytes - rx) : rem_in_16;
            const uint32_t gob_x = xb >> 6;
            const uint32_t in_gob_x = xb & 63u;
            const size_t dst_off =
                row_block_base + static_cast<size_t>(gob_x) * block_stride +
                IntraGobOffsetSel(in_gob_x, in_gob_y, maxwell_gob);
            if (dst_off + take <= dst_cap) {
                std::memcpy(dst_swizzled + dst_off, src_row + rx, take);
            }
            rx += take;
        }
    }
}

void UnswizzleSubrect(uint8_t* dst_linear, size_t dst_cap, const uint8_t* src_swizzled, size_t src_cap,
                      uint32_t bpp, uint32_t src_width, uint32_t src_height,
                      uint32_t src_x, uint32_t src_y, uint32_t copy_w, uint32_t copy_h,
                      uint32_t block_height_gobs, uint32_t dst_pitch, bool maxwell_gob) {
    if (!dst_linear || !src_swizzled || bpp == 0 || src_width == 0 || src_height == 0 || copy_w == 0 || copy_h == 0) {
        return;
    }
    uint32_t bh = block_height_gobs > 0 ? block_height_gobs : 1u;
    while (bh > 1u && src_height <= (bh >> 1) * kGobHeightRows) bh >>= 1;
    const uint32_t gobs_x = DivCeil(src_width * bpp, kGobWidthBytes);
    const size_t block_stride = static_cast<size_t>(bh) * kGobSizeBytes;
    const uint32_t copy_bytes = copy_w * bpp;
    const uint32_t x0_bytes = src_x * bpp;
    const uint32_t pitch = dst_pitch >= copy_bytes ? dst_pitch : copy_bytes;

    const bool aligned16 = ((x0_bytes & 15u) == 0u) && ((copy_bytes & 15u) == 0u);
    for (uint32_t ry = 0; ry < copy_h; ++ry) {
        const uint32_t y = src_y + ry;
        if (y >= src_height) break;
        const size_t dst_row_off = static_cast<size_t>(ry) * pitch;
        if (dst_row_off + copy_bytes > dst_cap) break;
        const uint32_t gob_y = y >> 3;
        const uint32_t in_gob_y = y & 7u;
        const uint32_t block_y = gob_y / bh;
        const uint32_t in_block_y = gob_y % bh;
        const size_t row_block_base =
            static_cast<size_t>(block_y) * gobs_x * block_stride + static_cast<size_t>(in_block_y) * kGobSizeBytes;
        uint8_t* dst_row = dst_linear + dst_row_off;
        if (aligned16) {
            const uint32_t intra_x_lut[4] = {
                TegraIntraGobOffset(0u, in_gob_y, maxwell_gob),
                TegraIntraGobOffset(16u, in_gob_y, maxwell_gob),
                TegraIntraGobOffset(32u, in_gob_y, maxwell_gob),
                TegraIntraGobOffset(48u, in_gob_y, maxwell_gob),
            };
            for (uint32_t rx = 0; rx < copy_bytes; rx += 16u) {
                const uint32_t xb = x0_bytes + rx;
                const size_t src_off =
                    row_block_base + static_cast<size_t>(xb >> 6) * block_stride + intra_x_lut[(xb >> 4) & 3u];
                if (src_off + 16u <= src_cap) {
                    std::memcpy(dst_row + rx, src_swizzled + src_off, 16u);
                }
            }
            continue;
        }
        uint32_t rx = 0;
        while (rx < copy_bytes) {
            const uint32_t xb = x0_bytes + rx;
            const uint32_t rem_in_16 = 16u - (xb & 15u);
            const uint32_t take = (copy_bytes - rx) < rem_in_16 ? (copy_bytes - rx) : rem_in_16;
            const uint32_t gob_x = xb >> 6;
            const uint32_t in_gob_x = xb & 63u;
            const size_t src_off =
                row_block_base + static_cast<size_t>(gob_x) * block_stride +
                IntraGobOffsetSel(in_gob_x, in_gob_y, maxwell_gob);
            if (src_off + take <= src_cap) {
                std::memcpy(dst_row + rx, src_swizzled + src_off, take);
            }
            rx += take;
        }
    }
}

size_t BlockLinearSize3D(uint32_t width, uint32_t height, uint32_t depth, uint32_t bpp,
                         uint32_t block_height_gobs, uint32_t block_depth_gobs) {
    if (width == 0u || height == 0u || depth == 0u || bpp == 0u) return 0u;
    const uint32_t bh = block_height_gobs > 0u ? block_height_gobs : 1u;
    const uint32_t bd = block_depth_gobs > 0u ? block_depth_gobs : 1u;
    const uint32_t gobs_x = DivCeil(static_cast<uint32_t>(width * bpp), kGobWidthBytes);
    const uint32_t blocks_y = DivCeil(height, kGobHeightRows * bh);
    const uint32_t blocks_z = DivCeil(depth, bd);
    return static_cast<size_t>(gobs_x) * blocks_y * blocks_z * bh * bd * kGobSizeBytes;
}

size_t BlockLinearColumnOffset3D(uint32_t width, uint32_t height, uint32_t bpp,
                                 uint32_t block_height_gobs, uint32_t block_depth_gobs,
                                 uint32_t gob_x, uint32_t block_y, uint32_t z) {
    const uint32_t bh = block_height_gobs > 0u ? block_height_gobs : 1u;
    const uint32_t bd = block_depth_gobs > 0u ? block_depth_gobs : 1u;
    const uint32_t gobs_x = DivCeil(static_cast<uint32_t>(width * bpp), kGobWidthBytes);
    const uint32_t blocks_y = DivCeil(height, kGobHeightRows * bh);
    const size_t xy_gob_bytes = static_cast<size_t>(bh) * kGobSizeBytes;
    const size_t block_stride = xy_gob_bytes * bd;
    const size_t z_block_stride = static_cast<size_t>(gobs_x) * blocks_y * block_stride;
    const uint32_t bz = z / bd;
    const uint32_t in_blk_z = z % bd;
    return static_cast<size_t>(bz) * z_block_stride +
           static_cast<size_t>(block_y) * gobs_x * block_stride +
           static_cast<size_t>(gob_x) * block_stride +
           static_cast<size_t>(in_blk_z) * xy_gob_bytes;
}

void SwizzleSubrect3DCols(uint32_t dst_width, uint32_t dst_height, uint32_t dst_depth,
                          uint32_t bpp, uint32_t dst_x, uint32_t dst_y, uint32_t dst_z,
                          uint32_t copy_w, uint32_t num_lines,
                          uint32_t block_height_gobs, uint32_t block_depth_gobs,
                          const uint8_t* src_linear, size_t src_cap, uint32_t src_pitch,
                          BlockLinearColReadFn read_col, BlockLinearColWriteFn write_col,
                          void* user, bool maxwell_gob,
                          size_t* out_min_off, size_t* out_max_end) {
    if (out_min_off != nullptr) *out_min_off = ~size_t{0};
    if (out_max_end != nullptr) *out_max_end = 0u;
    if (!src_linear || !write_col || bpp == 0u ||
        dst_width == 0u || dst_height == 0u || dst_depth == 0u ||
        copy_w == 0u || num_lines == 0u ||
        dst_x >= dst_width || dst_y >= dst_height || dst_z >= dst_depth) {
        return;
    }
    const uint32_t bh = block_height_gobs > 0u ? block_height_gobs : 1u;
    const uint32_t bd = block_depth_gobs > 0u ? block_depth_gobs : 1u;
    const size_t row_bytes_sz = static_cast<size_t>(dst_width) * bpp;
    const size_t x0_bytes_sz = static_cast<size_t>(dst_x) * bpp;
    const size_t copy_bytes_sz = static_cast<size_t>(copy_w) * bpp;
    if (row_bytes_sz == 0u || x0_bytes_sz >= row_bytes_sz) return;
    const uint32_t row_bytes = static_cast<uint32_t>(row_bytes_sz);
    const uint32_t x0_bytes = static_cast<uint32_t>(x0_bytes_sz);
    const uint32_t copy_bytes = static_cast<uint32_t>(std::min(copy_bytes_sz, row_bytes_sz - x0_bytes_sz));
    if (copy_bytes == 0u) return;
    const uint32_t x1_bytes = x0_bytes + copy_bytes;
    const uint32_t pitch = src_pitch >= static_cast<uint32_t>(copy_bytes_sz)
                               ? src_pitch
                               : static_cast<uint32_t>(copy_bytes_sz);

    const uint32_t gobs_x = DivCeil(row_bytes, kGobWidthBytes);
    const uint32_t blocks_y = DivCeil(dst_height, kGobHeightRows * bh);
    const uint32_t blocks_z = DivCeil(dst_depth, bd);
    const size_t xy_gob_bytes = static_cast<size_t>(bh) * kGobSizeBytes;
    const size_t block_stride = xy_gob_bytes * bd;
    const size_t z_block_stride = static_cast<size_t>(gobs_x) * blocks_y * block_stride;
    const size_t total_vol_bytes = static_cast<size_t>(blocks_z) * z_block_stride;

    const uint32_t gx_begin = x0_bytes >> 6;
    const uint32_t gx_end = (x1_bytes - 1u) >> 6;
    const uint32_t bh_rows = bh * kGobHeightRows;

    uint8_t stack_col[8192];
    std::vector<uint8_t> heap_col;
    uint8_t* col_buf = stack_col;
    if (xy_gob_bytes > sizeof(stack_col)) {
        heap_col.resize(xy_gob_bytes);
        col_buf = heap_col.data();
    }

    uint32_t unprocessed = num_lines;
    const uint32_t extent_y = std::min(num_lines, dst_height - dst_y);
    size_t src_slice_base = 0u;

    for (uint32_t s = 0u; dst_z + s < dst_depth && unprocessed > 0u; ++s) {
        const uint32_t z = dst_z + s;
        const uint32_t lines_in_y = std::min(unprocessed, extent_y);
        const uint32_t y_end = dst_y + lines_in_y;
        const uint32_t by_begin = (dst_y >> 3) / bh;
        const uint32_t by_end = ((y_end - 1u) >> 3) / bh;
        const size_t z_base = static_cast<size_t>(z / bd) * z_block_stride +
                              static_cast<size_t>(z % bd) * xy_gob_bytes;

        if (src_slice_base + copy_bytes > src_cap) break;

        for (uint32_t by = by_begin; by <= by_end && by < blocks_y; ++by) {
            const uint32_t col_y0 = by * bh_rows;
            const uint32_t col_y1 = std::min(col_y0 + bh_rows, dst_height);
            const uint32_t ov_y0 = std::max(col_y0, dst_y);
            const uint32_t ov_y1 = std::min(col_y1, y_end);
            if (ov_y1 <= ov_y0) continue;

            const size_t last_row_off = src_slice_base + static_cast<size_t>(ov_y1 - 1u - dst_y) * pitch;
            if (src_slice_base + static_cast<size_t>(ov_y0 - dst_y) * pitch + copy_bytes > src_cap) continue;
            const bool rows_in_cap = (last_row_off + copy_bytes <= src_cap);
            const size_t by_base = z_base + static_cast<size_t>(by) * gobs_x * block_stride;

            for (uint32_t gx = gx_begin; gx <= gx_end && gx < gobs_x; ++gx) {
                const uint32_t col_x0 = gx * kGobWidthBytes;
                const uint32_t col_x1 = std::min(col_x0 + kGobWidthBytes, row_bytes);
                const uint32_t ov_x0 = std::max(col_x0, x0_bytes);
                const uint32_t ov_x1 = std::min(col_x1, x1_bytes);
                if (ov_x1 <= ov_x0) continue;

                const size_t col_off = by_base + static_cast<size_t>(gx) * block_stride;
                if (col_off + xy_gob_bytes > total_vol_bytes) continue;

                const bool full_col = rows_in_cap &&
                                      ov_x0 == col_x0 && ov_x1 == col_x1 &&
                                      ov_y0 == col_y0 && ov_y1 == col_y1;
                if (full_col || read_col == nullptr) {
                    std::memset(col_buf, 0, xy_gob_bytes);
                } else {
                    read_col(col_off, col_buf, xy_gob_bytes, user);
                }

                for (uint32_t y = ov_y0; y < ov_y1; ++y) {
                    const size_t lin_row_off = src_slice_base + static_cast<size_t>(y - dst_y) * pitch;
                    if (lin_row_off + copy_bytes > src_cap) break;
                    const uint32_t in_gob_y = y & 7u;
                    const uint32_t in_blk_y = (y >> 3) - by * bh;
                    const size_t gob_base = static_cast<size_t>(in_blk_y) * kGobSizeBytes;
                    const uint8_t* lin_ptr = src_linear + lin_row_off + (ov_x0 - x0_bytes);
                    uint32_t xb = ov_x0;
                    while (xb < ov_x1) {
                        const uint32_t rem_in_16 = 16u - (xb & 15u);
                        const uint32_t take = std::min(ov_x1 - xb, rem_in_16);
                        const size_t off = gob_base + IntraGobOffsetSel(xb & 63u, in_gob_y, maxwell_gob);
                        std::memcpy(col_buf + off, lin_ptr + (xb - ov_x0), take);
                        xb += take;
                    }
                }

                write_col(col_off, col_buf, xy_gob_bytes, user);
                if (out_min_off != nullptr && col_off < *out_min_off) *out_min_off = col_off;
                if (out_max_end != nullptr && col_off + xy_gob_bytes > *out_max_end) {
                    *out_max_end = col_off + xy_gob_bytes;
                }
            }
        }

        unprocessed -= lines_in_y;
        src_slice_base += static_cast<size_t>(lines_in_y) * pitch;
    }
}

void UnswizzleSubrect3DCols(uint8_t* dst_linear, size_t dst_cap, uint32_t dst_pitch,
                            uint32_t src_width, uint32_t src_height, uint32_t src_depth,
                            uint32_t bpp, uint32_t src_x, uint32_t src_y, uint32_t src_z,
                            uint32_t copy_w, uint32_t num_lines,
                            uint32_t block_height_gobs, uint32_t block_depth_gobs,
                            BlockLinearColReadFn read_col, void* user,
                            bool maxwell_gob) {
    if (!dst_linear || !read_col || bpp == 0u ||
        src_width == 0u || src_height == 0u || src_depth == 0u ||
        copy_w == 0u || num_lines == 0u ||
        src_x >= src_width || src_y >= src_height || src_z >= src_depth) {
        return;
    }
    const uint32_t bh = block_height_gobs > 0u ? block_height_gobs : 1u;
    const uint32_t bd = block_depth_gobs > 0u ? block_depth_gobs : 1u;
    const size_t row_bytes_sz = static_cast<size_t>(src_width) * bpp;
    const size_t x0_bytes_sz = static_cast<size_t>(src_x) * bpp;
    const size_t copy_bytes_sz = static_cast<size_t>(copy_w) * bpp;
    if (row_bytes_sz == 0u || x0_bytes_sz >= row_bytes_sz) return;
    const uint32_t row_bytes = static_cast<uint32_t>(row_bytes_sz);
    const uint32_t x0_bytes = static_cast<uint32_t>(x0_bytes_sz);
    const uint32_t copy_bytes = static_cast<uint32_t>(std::min(copy_bytes_sz, row_bytes_sz - x0_bytes_sz));
    if (copy_bytes == 0u) return;
    const uint32_t x1_bytes = x0_bytes + copy_bytes;
    const uint32_t pitch = dst_pitch >= static_cast<uint32_t>(copy_bytes_sz)
                               ? dst_pitch
                               : static_cast<uint32_t>(copy_bytes_sz);

    const uint32_t gobs_x = DivCeil(row_bytes, kGobWidthBytes);
    const uint32_t blocks_y = DivCeil(src_height, kGobHeightRows * bh);
    const uint32_t blocks_z = DivCeil(src_depth, bd);
    const size_t xy_gob_bytes = static_cast<size_t>(bh) * kGobSizeBytes;
    const size_t block_stride = xy_gob_bytes * bd;
    const size_t z_block_stride = static_cast<size_t>(gobs_x) * blocks_y * block_stride;
    const size_t total_vol_bytes = static_cast<size_t>(blocks_z) * z_block_stride;

    const uint32_t gx_begin = x0_bytes >> 6;
    const uint32_t gx_end = (x1_bytes - 1u) >> 6;
    const uint32_t bh_rows = bh * kGobHeightRows;

    uint8_t stack_col[8192];
    std::vector<uint8_t> heap_col;
    uint8_t* col_buf = stack_col;
    if (xy_gob_bytes > sizeof(stack_col)) {
        heap_col.resize(xy_gob_bytes);
        col_buf = heap_col.data();
    }

    uint32_t unprocessed = num_lines;
    const uint32_t extent_y = std::min(num_lines, src_height - src_y);
    size_t dst_slice_base = 0u;

    for (uint32_t s = 0u; src_z + s < src_depth && unprocessed > 0u; ++s) {
        const uint32_t z = src_z + s;
        const uint32_t lines_in_y = std::min(unprocessed, extent_y);
        const uint32_t y_end = src_y + lines_in_y;
        const uint32_t by_begin = (src_y >> 3) / bh;
        const uint32_t by_end = ((y_end - 1u) >> 3) / bh;
        const size_t z_base = static_cast<size_t>(z / bd) * z_block_stride +
                              static_cast<size_t>(z % bd) * xy_gob_bytes;

        if (dst_slice_base + copy_bytes > dst_cap) break;

        for (uint32_t by = by_begin; by <= by_end && by < blocks_y; ++by) {
            const uint32_t col_y0 = by * bh_rows;
            const uint32_t col_y1 = std::min(col_y0 + bh_rows, src_height);
            const uint32_t ov_y0 = std::max(col_y0, src_y);
            const uint32_t ov_y1 = std::min(col_y1, y_end);
            if (ov_y1 <= ov_y0) continue;
            if (dst_slice_base + static_cast<size_t>(ov_y0 - src_y) * pitch + copy_bytes > dst_cap) continue;

            const size_t by_base = z_base + static_cast<size_t>(by) * gobs_x * block_stride;
            for (uint32_t gx = gx_begin; gx <= gx_end && gx < gobs_x; ++gx) {
                const uint32_t col_x0 = gx * kGobWidthBytes;
                const uint32_t col_x1 = std::min(col_x0 + kGobWidthBytes, row_bytes);
                const uint32_t ov_x0 = std::max(col_x0, x0_bytes);
                const uint32_t ov_x1 = std::min(col_x1, x1_bytes);
                if (ov_x1 <= ov_x0) continue;

                const size_t col_off = by_base + static_cast<size_t>(gx) * block_stride;
                if (col_off + xy_gob_bytes > total_vol_bytes) continue;

                read_col(col_off, col_buf, xy_gob_bytes, user);

                for (uint32_t y = ov_y0; y < ov_y1; ++y) {
                    const size_t lin_row_off = dst_slice_base + static_cast<size_t>(y - src_y) * pitch;
                    if (lin_row_off + copy_bytes > dst_cap) break;
                    const uint32_t in_gob_y = y & 7u;
                    const uint32_t in_blk_y = (y >> 3) - by * bh;
                    const size_t gob_base = static_cast<size_t>(in_blk_y) * kGobSizeBytes;
                    uint8_t* lin_ptr = dst_linear + lin_row_off + (ov_x0 - x0_bytes);
                    uint32_t xb = ov_x0;
                    while (xb < ov_x1) {
                        const uint32_t rem_in_16 = 16u - (xb & 15u);
                        const uint32_t take = std::min(ov_x1 - xb, rem_in_16);
                        const size_t off = gob_base + IntraGobOffsetSel(xb & 63u, in_gob_y, maxwell_gob);
                        std::memcpy(lin_ptr + (xb - ov_x0), col_buf + off, take);
                        xb += take;
                    }
                }
            }
        }

        unprocessed -= lines_in_y;
        dst_slice_base += static_cast<size_t>(lines_in_y) * pitch;
    }
}

void SwizzleSubrect3D(uint8_t* dst_swizzled, size_t dst_cap, const uint8_t* src_linear, size_t src_cap,
                      uint32_t bpp, uint32_t dst_width, uint32_t dst_height, uint32_t dst_depth,
                      uint32_t dst_x, uint32_t dst_y, uint32_t dst_z,
                      uint32_t copy_w, uint32_t num_lines,
                      uint32_t block_height_gobs, uint32_t block_depth_gobs,
                      uint32_t src_pitch, bool maxwell_gob) {
    if (!dst_swizzled || dst_cap == 0u) return;
    struct BufIo {
        uint8_t* buf;
        size_t cap;
        static void Read(size_t off, uint8_t* dst, size_t bytes, void* user) {
            auto* io = static_cast<BufIo*>(user);
            if (off + bytes <= io->cap) {
                std::memcpy(dst, io->buf + off, bytes);
            } else {
                std::memset(dst, 0, bytes);
            }
        }
        static void Write(size_t off, const uint8_t* src, size_t bytes, void* user) {
            auto* io = static_cast<BufIo*>(user);
            if (off + bytes <= io->cap) {
                std::memcpy(io->buf + off, src, bytes);
            }
        }
    };
    BufIo io{dst_swizzled, dst_cap};
    SwizzleSubrect3DCols(dst_width, dst_height, dst_depth, bpp, dst_x, dst_y, dst_z,
                         copy_w, num_lines, block_height_gobs, block_depth_gobs,
                         src_linear, src_cap, src_pitch, BufIo::Read, BufIo::Write, &io, maxwell_gob);
}

void UnswizzleSubrect3D(uint8_t* dst_linear, size_t dst_cap, const uint8_t* src_swizzled, size_t src_cap,
                        uint32_t bpp, uint32_t src_width, uint32_t src_height, uint32_t src_depth,
                        uint32_t src_x, uint32_t src_y, uint32_t src_z,
                        uint32_t copy_w, uint32_t num_lines,
                        uint32_t block_height_gobs, uint32_t block_depth_gobs,
                        uint32_t dst_pitch, bool maxwell_gob) {
    if (!src_swizzled || src_cap == 0u) return;
    struct BufIo {
        const uint8_t* buf;
        size_t cap;
        static void Read(size_t off, uint8_t* dst, size_t bytes, void* user) {
            auto* io = static_cast<BufIo*>(user);
            if (off + bytes <= io->cap) {
                std::memcpy(dst, io->buf + off, bytes);
            } else {
                std::memset(dst, 0, bytes);
            }
        }
    };
    BufIo io{src_swizzled, src_cap};
    UnswizzleSubrect3DCols(dst_linear, dst_cap, dst_pitch, src_width, src_height, src_depth,
                           bpp, src_x, src_y, src_z, copy_w, num_lines,
                           block_height_gobs, block_depth_gobs, BufIo::Read, &io, maxwell_gob);
}

namespace {

inline uint32_t Log2Floor(uint32_t v) {
    uint32_t s = 0;
    while (v > 1u) {
        v >>= 1;
        ++s;
    }
    return s;
}

inline uint32_t AdjustTileShift(uint32_t shift, uint32_t unit_factor, uint32_t dimension) {
    if (shift == 0u) return 0u;
    uint32_t x = unit_factor << (shift - 1u);
    if (x >= dimension) {
        while (--shift > 0u) {
            x >>= 1;
            if (x < dimension) break;
        }
    }
    return shift;
}

inline uint32_t AlignUpU32(uint32_t v, uint32_t align) {
    return (align > 1u) ? (((v + align - 1u) / align) * align) : v;
}

inline size_t AlignUpLog2Sz(size_t v, uint32_t shift) {
    const size_t mask = (size_t{1} << shift) - 1u;
    return (v + mask) & ~mask;
}

} // namespace

void ComputeTegraMipLayout(uint32_t width, uint32_t height, uint32_t depth,
                           uint32_t tile_w, uint32_t tile_h, uint32_t bpb,
                           uint32_t base_bh_gobs, uint32_t base_bd_gobs,
                           uint32_t tile_width_spacing, uint32_t num_levels,
                           bool is_3d, TegraMipLevelInfo out_mips[16],
                           size_t* out_layer_stride) {
    if (num_levels == 0u) num_levels = 1u;
    if (num_levels > 16u) num_levels = 16u;
    if (tile_w == 0u) tile_w = 1u;
    if (tile_h == 0u) tile_h = 1u;
    if (bpb == 0u) bpb = 4u;
    const uint32_t bh_shift0 = Log2Floor(base_bh_gobs > 0u ? base_bh_gobs : 1u);
    const uint32_t bd_shift0 = is_3d ? Log2Floor(base_bd_gobs > 0u ? base_bd_gobs : 1u) : 0u;
    const uint32_t eff_depth0 = is_3d ? (depth > 0u ? depth : 1u) : 1u;
    const uint32_t bpb_log2 = Log2Floor(bpb);
    const uint32_t gob_w_shift = (6u >= bpb_log2 ? (6u - bpb_log2) : 0u) + tile_width_spacing;
    const uint32_t gob_h_shift = 3u + bh_shift0;

    size_t offset = 0;
    for (uint32_t m = 0; m < num_levels; ++m) {
        const uint32_t mw = (width >> m) > 0u ? (width >> m) : 1u;
        const uint32_t mh = (height >> m) > 0u ? (height >> m) : 1u;
        const uint32_t md = is_3d ? ((eff_depth0 >> m) > 0u ? (eff_depth0 >> m) : 1u) : 1u;
        const uint32_t mbw = DivCeil(mw, tile_w);
        const uint32_t mbh = DivCeil(mh, tile_h);

        uint32_t bh_shift = bh_shift0;
        uint32_t bd_shift = bd_shift0;
        if (!(m == 0u && num_levels == 1u)) {
            bh_shift = AdjustTileShift(bh_shift0, kGobHeightRows, mbh);
            bd_shift = AdjustTileShift(bd_shift0, 1u, md);
        }

        const uint32_t row_bytes = mbw * bpb;
        uint32_t gobs_x = DivCeil(row_bytes, kGobWidthBytes);
        if (tile_width_spacing > 0u) {
            const bool is_small = (row_bytes <= (1u << gob_w_shift)) ||
                                  (mbh <= (1u << gob_h_shift)) ||
                                  (md < (1u << bd_shift0));
            if (!is_small) {
                const uint32_t gx_align = 1u << tile_width_spacing;
                gobs_x = (gobs_x + gx_align - 1u) & ~(gx_align - 1u);
            }
        }
        const uint32_t gobs_y = DivCeil(mbh, kGobHeightRows);
        const uint32_t tiles_y = DivCeil(gobs_y, 1u << bh_shift);
        const uint32_t tiles_z = DivCeil(md, 1u << bd_shift);
        const size_t level_bytes =
            (static_cast<size_t>(gobs_x) * tiles_y * tiles_z) << (9u + bh_shift + bd_shift);

        out_mips[m].width = mw;
        out_mips[m].height = mh;
        out_mips[m].depth = md;
        out_mips[m].blocks_w = mbw;
        out_mips[m].blocks_h = mbh;
        out_mips[m].bh_gobs = 1u << bh_shift;
        out_mips[m].bd_gobs = 1u << bd_shift;
        out_mips[m].gobs_x = gobs_x;
        out_mips[m].src_offset = offset;
        out_mips[m].src_bytes = level_bytes;
        offset += level_bytes;
    }

    if (out_layer_stride != nullptr) {
        if (tile_width_spacing > 0u) {
            *out_layer_stride = AlignUpLog2Sz(offset, 9u + tile_width_spacing + bh_shift0 + bd_shift0);
        } else {
            // Exact Lichii AlignLayerSize (util.cpp:309): aligned_height is in TEXELS (AlignUp(height, tile_h))!
            const uint32_t aligned_h = AlignUpU32(height, tile_h);
            uint32_t bh = bh_shift0;
            uint32_t bd = bd_shift0;
            while (bh > 0u && aligned_h <= (1u << (bh - 1u)) * kGobHeightRows) --bh;
            while (bd > 0u && eff_depth0 <= (1u << (bd - 1u))) --bd;
            *out_layer_stride = AlignUpLog2Sz(offset, 9u + bh + bd);
        }
    }
}

uint32_t BlockLinearTileCount(uint32_t width_blocks, uint32_t height_blocks, uint32_t bpb,
                              uint32_t block_height_gobs) {
    if (width_blocks == 0u || height_blocks == 0u || bpb == 0u) return 0u;
    const uint32_t bh = block_height_gobs > 0u ? block_height_gobs : 1u;
    const uint32_t min_gx = DivCeil(width_blocks * bpb, kGobWidthBytes);
    const uint32_t total_gobs_y = DivCeil(height_blocks, kGobHeightRows);
    const uint32_t blocks_y = DivCeil(total_gobs_y, bh);
    return blocks_y * min_gx;
}

void DeswizzleBlockLinearAlignedTiles(uint8_t* dst_linear, const uint8_t* src_swizzled,
                                      uint32_t width_blocks, uint32_t height_blocks, uint32_t bpb,
                                      uint32_t block_height_gobs, uint32_t gobs_x_override,
                                      uint32_t tile_begin, uint32_t tile_end,
                                      bool maxwell_gob) {
    if (width_blocks == 0u || height_blocks == 0u || bpb == 0u || tile_begin >= tile_end) return;
    const uint32_t bh = block_height_gobs > 0u ? block_height_gobs : 1u;
    const uint32_t row_bytes = width_blocks * bpb;
    const uint32_t min_gx = DivCeil(row_bytes, kGobWidthBytes);
    const uint32_t gobs_x = (gobs_x_override >= min_gx) ? gobs_x_override : min_gx;
    const size_t block_stride = static_cast<size_t>(bh) * kGobSizeBytes;
    const uint32_t total_gobs_y = DivCeil(height_blocks, kGobHeightRows);
    const uint32_t blocks_y = DivCeil(total_gobs_y, bh);
    const uint32_t total_tiles = blocks_y * min_gx;
    if (tile_end > total_tiles) tile_end = total_tiles;

    for (uint32_t t = tile_begin; t < tile_end; ++t) {
        const uint32_t block_y = t / min_gx;
        const uint32_t gob_x = t % min_gx;
        const size_t by_base = static_cast<size_t>(block_y) * gobs_x * block_stride;
        const uint32_t gob_y0 = block_y * bh;
        const uint32_t gobs_in_blk =
            (gob_y0 + bh <= total_gobs_y) ? bh : (total_gobs_y - gob_y0);
        const uint32_t x_base = gob_x << 6;
        const bool full_x = (x_base + kGobWidthBytes <= row_bytes);
        const uint8_t* blk_src = src_swizzled + by_base + static_cast<size_t>(gob_x) * block_stride;

        for (uint32_t in_blk_y = 0; in_blk_y < gobs_in_blk; ++in_blk_y) {
            const uint32_t y_base = (gob_y0 + in_blk_y) << 3;
            const uint8_t* gob_src = blk_src + static_cast<size_t>(in_blk_y) * kGobSizeBytes;

            if (full_x && y_base + kGobHeightRows <= height_blocks) {
                uint8_t* dst0 = dst_linear + static_cast<size_t>(y_base) * row_bytes + x_base;
                if (maxwell_gob) {
                    UnpackFullGobMaxwell(dst0, row_bytes, gob_src);
                } else {
                    UnpackFullGobSwitch2(dst0, row_bytes, gob_src);
                }
            } else {
                const uint32_t rows = (y_base + kGobHeightRows <= height_blocks)
                                          ? kGobHeightRows
                                          : (height_blocks - y_base);
                const uint32_t cols = (x_base + kGobWidthBytes <= row_bytes)
                                          ? kGobWidthBytes
                                          : (row_bytes - x_base);
                for (uint32_t ly = 0; ly < rows; ++ly) {
                    uint8_t* dst_row = dst_linear + static_cast<size_t>(y_base + ly) * row_bytes + x_base;
                    for (uint32_t lx = 0; lx < cols; lx += 16u) {
                        const uint32_t take = (cols - lx) < 16u ? (cols - lx) : 16u;
                        const uint32_t off = IntraGobOffsetSel(lx, ly, maxwell_gob);
                        std::memcpy(dst_row + lx, gob_src + off, take);
                    }
                }
            }
        }
    }
}

void DeswizzleBlockLinearAligned(uint8_t* dst_linear, const uint8_t* src_swizzled,
                                 uint32_t width_blocks, uint32_t height_blocks, uint32_t bpb,
                                 uint32_t block_height_gobs, uint32_t gobs_x_override,
                                 bool maxwell_gob) {
    const uint32_t total = BlockLinearTileCount(width_blocks, height_blocks, bpb, block_height_gobs);
    DeswizzleBlockLinearAlignedTiles(dst_linear, src_swizzled, width_blocks, height_blocks, bpb,
                                     block_height_gobs, gobs_x_override, 0u, total, maxwell_gob);
}

} // namespace mariachii::gpu
