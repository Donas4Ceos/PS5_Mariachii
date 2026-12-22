// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "gpu/gmmu_table.h"
#include "gpu/stage1_front.h"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace mariachii::gpu {

// Lightweight GPU VA -> Device VA -> Physical page reader populated from .lxtrace snapshot
// GmmuMap/SmmuMap/Memory records for shader heap regions (capped at 64 MiB).
struct LxTraceGpuMemory {
    struct GmmuRange {
        uint64_t gpu_va = 0;
        uint64_t device_va = 0;
        uint64_t size = 0;
    };
    struct SmmuRange {
        uint64_t device_va = 0;
        uint64_t phys_va = 0;
        uint64_t size = 0;
    };
    struct PhysWindow {
        uint64_t phys_start = 0;
        uint64_t phys_end = 0;
    };

    std::vector<GmmuRange> gmmu_maps;
    std::vector<SmmuRange> smmu_maps;
    std::vector<PhysWindow> capture_windows;
    // Map from 4 KiB-aligned physical address -> 4 KiB page bytes
    std::unordered_map<uint64_t, std::vector<uint8_t>> pages;
    uint64_t captured_bytes = 0;

    bool TranslateGpuToPhys(uint64_t gpu_va, uint64_t* out_phys) const;
    void AddCaptureRegionForGpuVa(uint64_t gpu_va);
    bool ShouldCapturePhys(uint64_t phys_addr, uint64_t size) const;
    bool ReadGpuBytes(uint64_t gpu_va, void* dst, size_t len) const;
};

// Whole guest memory image for rendering a trace (Linux host only). `arena` is indexed by device address:
// every SMMU mapping aliases its physical pages there, Memory records (snapshot and in-stream CPU writes)
// are applied to the physical image behind it, and `gmmu` maps GPU VA -> device address.
struct LxTraceFullMemory {
    uint8_t* arena = nullptr;
    uint64_t arena_size = 0;
    GmmuTable* gmmu = nullptr;

    uint64_t memory_bytes = 0;
    uint64_t blob_bytes = 0;
    uint32_t gmmu_map_count = 0;
    uint32_t failed_maps = 0;
    uint32_t deferred_entries = 0; // GPFIFO entries the GPU read from memory, not replayed yet
    uint32_t missing_blobs = 0;

    // internal
    int phys_fd = -1;
    uint8_t* phys = nullptr;
    uint8_t* blob_arena = nullptr;
    uint64_t blob_cursor = 0;
    std::unordered_map<uint64_t, std::pair<uint64_t, uint64_t>> blobs; // hash -> (offset, size) in blob_arena
};

struct LxTraceReplayResult {
    bool opened = false;
    uint32_t version = 0;
    std::string config_preview;
    uint64_t snapshot_records_skipped = 0;
    uint32_t frames_replayed = 0;
    bool macro_context_restored = false;
    bool maxwell3d_restored = false;
    uint32_t macro_slots_loaded = 0;
    uint32_t gmmu_map_count = 0;
    uint32_t smmu_map_count = 0;
    uint64_t shader_heap_bytes_captured = 0;
};

using OnPresentCallback = void (*)(uint32_t frame_index, const Stage1FrontEnd& front, void* user);

// Streams a real NX2 .lxtrace (64-byte LXGTRACE header + zstd stream),
// restores MacroContext + Maxwell3D + GMMU/SMMU + shader-heap Memory pages,
// feeds every Submit record's pushbuffer words into Stage1FrontEnd, and invokes
// `on_present` on every Present record (up to `max_frames`).
LxTraceReplayResult ReplayLxTraceToStage1(const char* path, Stage1FrontEnd& front,
                                          uint32_t max_frames, OnPresentCallback on_present,
                                          void* user, LxTraceGpuMemory* out_gpu_mem = nullptr,
                                          LxTraceFullMemory* full = nullptr);

} // namespace mariachii::gpu
