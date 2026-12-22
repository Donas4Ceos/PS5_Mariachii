// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <cstddef>
#include <cstdint>

namespace mariachii::gpu {

// Bijective intra-GOB byte offset for x_in_gob in [0..63], y_in_gob in [0..7].
// Switch 2 native tiling swaps bits 5 and 6 relative to Maxwell's GOB layout.
inline uint32_t TegraIntraGobOffset(uint32_t x, uint32_t y, bool maxwell_gob = false) {
    const uint32_t off = ((x & 32u) << 3) | ((y & 6u) << 5) | ((x & 16u) << 1) | ((y & 1u) << 4) | (x & 15u);
    if (maxwell_gob) return off;
    const uint32_t diff = ((off >> 5) ^ (off >> 6)) & 1u;
    return off ^ (diff << 5) ^ (diff << 6);
}

// Exact NVIDIA Tegra X1 / Switch 2 (T239) 64B x 8 GOB block-linear texture swizzle/deswizzle.
// block_height_gobs is typically 1, 2, 4, 8, or 16 (power of two).
size_t BlockLinearSize(uint32_t width, uint32_t height, uint32_t bpp, uint32_t block_height_gobs);

void SwizzleBlockLinear(uint8_t* dst_swizzled, const uint8_t* src_linear,
                        uint32_t width, uint32_t height, uint32_t bpp,
                        uint32_t block_height_gobs, bool maxwell_gob = false);

void DeswizzleBlockLinear(uint8_t* dst_linear, const uint8_t* src_swizzled,
                          uint32_t width, uint32_t height, uint32_t bpp,
                          uint32_t block_height_gobs, bool maxwell_gob = false);

void DeswizzleBlockLinear3D(uint8_t* dst_linear, const uint8_t* src_swizzled,
                            uint32_t width, uint32_t height, uint32_t depth, uint32_t bpp,
                            uint32_t block_height_gobs, uint32_t block_depth_gobs,
                            bool maxwell_gob = false);

// Subrect pitch <-> Switch 2 T239 block-linear transfer (used by MaxwellDMA CopyPitchToBlockLinear / CopyBlockLinearToPitch).
void SwizzleSubrect(uint8_t* dst_swizzled, size_t dst_cap, const uint8_t* src_linear, size_t src_cap,
                    uint32_t bpp, uint32_t dst_width, uint32_t dst_height,
                    uint32_t dst_x, uint32_t dst_y, uint32_t copy_w, uint32_t copy_h,
                    uint32_t block_height_gobs, uint32_t src_pitch, bool maxwell_gob = false);

void UnswizzleSubrect(uint8_t* dst_linear, size_t dst_cap, const uint8_t* src_swizzled, size_t src_cap,
                      uint32_t bpp, uint32_t src_width, uint32_t src_height,
                      uint32_t src_x, uint32_t src_y, uint32_t copy_w, uint32_t copy_h,
                      uint32_t block_height_gobs, uint32_t dst_pitch, bool maxwell_gob = false);

// Exact 3D Tegra block-linear volume size. block_depth_gobs is NOT shrunk against depth.
size_t BlockLinearSize3D(uint32_t width, uint32_t height, uint32_t depth, uint32_t bpp,
                         uint32_t block_height_gobs, uint32_t block_depth_gobs);

// Byte offset of one (block_height_gobs * 512)-byte XY GOB column in a 3D block-linear volume.
// Caller must pass the programmed block_depth_gobs (never shrunk against depth).
size_t BlockLinearColumnOffset3D(uint32_t width, uint32_t height, uint32_t bpp,
                                 uint32_t block_height_gobs, uint32_t block_depth_gobs,
                                 uint32_t gob_x, uint32_t block_y, uint32_t z);

// Callback-based non-clobbering 3D block-linear subrect transfers.
// Reads/writes ONLY touched (block_height_gobs * 512)-byte XY GOB columns for slices in
// [z, min(z + num_slices, depth)), never overwriting sibling Z slices sharing a block_depth
// stack and never accessing bytes >= BlockLinearSize3D(...).
using BlockLinearColReadFn = void (*)(size_t col_offset, uint8_t* dst, size_t bytes, void* user);
using BlockLinearColWriteFn = void (*)(size_t col_offset, const uint8_t* src, size_t bytes, void* user);

void SwizzleSubrect3DCols(uint32_t dst_width, uint32_t dst_height, uint32_t dst_depth,
                          uint32_t bpp, uint32_t dst_x, uint32_t dst_y, uint32_t dst_z,
                          uint32_t copy_w, uint32_t num_lines,
                          uint32_t block_height_gobs, uint32_t block_depth_gobs,
                          const uint8_t* src_linear, size_t src_cap, uint32_t src_pitch,
                          BlockLinearColReadFn read_col, BlockLinearColWriteFn write_col,
                          void* user, bool maxwell_gob = false,
                          size_t* out_min_off = nullptr, size_t* out_max_end = nullptr);

void UnswizzleSubrect3DCols(uint8_t* dst_linear, size_t dst_cap, uint32_t dst_pitch,
                            uint32_t src_width, uint32_t src_height, uint32_t src_depth,
                            uint32_t bpp, uint32_t src_x, uint32_t src_y, uint32_t src_z,
                            uint32_t copy_w, uint32_t num_lines,
                            uint32_t block_height_gobs, uint32_t block_depth_gobs,
                            BlockLinearColReadFn read_col, void* user,
                            bool maxwell_gob = false);

// Buffer convenience wrappers over SwizzleSubrect3DCols / UnswizzleSubrect3DCols.
void SwizzleSubrect3D(uint8_t* dst_swizzled, size_t dst_cap, const uint8_t* src_linear, size_t src_cap,
                      uint32_t bpp, uint32_t dst_width, uint32_t dst_height, uint32_t dst_depth,
                      uint32_t dst_x, uint32_t dst_y, uint32_t dst_z,
                      uint32_t copy_w, uint32_t num_lines,
                      uint32_t block_height_gobs, uint32_t block_depth_gobs,
                      uint32_t src_pitch, bool maxwell_gob = false);

void UnswizzleSubrect3D(uint8_t* dst_linear, size_t dst_cap, const uint8_t* src_swizzled, size_t src_cap,
                        uint32_t bpp, uint32_t src_width, uint32_t src_height, uint32_t src_depth,
                        uint32_t src_x, uint32_t src_y, uint32_t src_z,
                        uint32_t copy_w, uint32_t num_lines,
                        uint32_t block_height_gobs, uint32_t block_depth_gobs,
                        uint32_t dst_pitch, bool maxwell_gob = false);

// Exact Lichii/Tegra block-linear mipmap & layer layout math (video_core/texture_cache/util.cpp).
struct TegraMipLevelInfo {
    uint32_t width = 1;
    uint32_t height = 1;
    uint32_t depth = 1;
    uint32_t blocks_w = 1;
    uint32_t blocks_h = 1;
    uint32_t bh_gobs = 1;
    uint32_t bd_gobs = 1;
    uint32_t gobs_x = 1;
    size_t src_offset = 0;
    size_t src_bytes = 0;
};

void DeswizzleVolumeTiles(uint8_t* dst, const uint8_t* src, const TegraMipLevelInfo& level,
                         uint32_t bpb, uint32_t first, uint32_t count, bool maxwell_gob);

void ComputeTegraMipLayout(uint32_t width, uint32_t height, uint32_t depth,
                           uint32_t tile_w, uint32_t tile_h, uint32_t bpb,
                           uint32_t base_bh_gobs, uint32_t base_bd_gobs,
                           uint32_t tile_width_spacing, uint32_t num_levels,
                           bool is_3d, TegraMipLevelInfo out_mips[16],
                           size_t* out_layer_stride);

void DeswizzleBlockLinearAligned(uint8_t* dst_linear, const uint8_t* src_swizzled,
                                 uint32_t width_blocks, uint32_t height_blocks, uint32_t bpb,
                                 uint32_t block_height_gobs, uint32_t gobs_x_override,
                                 bool maxwell_gob = false);

// Tile-range variant of DeswizzleBlockLinearAligned for parallel CCX-1 workers.
// Total tiles = blocks_y * min_gx, where min_gx = ceil(width_blocks * bpb / 64) and
// blocks_y = ceil(ceil(height_blocks / 8) / max(block_height_gobs, 1)).
uint32_t BlockLinearTileCount(uint32_t width_blocks, uint32_t height_blocks, uint32_t bpb,
                              uint32_t block_height_gobs);

void DeswizzleBlockLinearAlignedTiles(uint8_t* dst_linear, const uint8_t* src_swizzled,
                                      uint32_t width_blocks, uint32_t height_blocks, uint32_t bpb,
                                      uint32_t block_height_gobs, uint32_t gobs_x_override,
                                      uint32_t tile_begin, uint32_t tile_end,
                                      bool maxwell_gob = false);

} // namespace mariachii::gpu
