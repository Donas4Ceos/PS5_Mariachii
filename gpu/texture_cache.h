// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "gpu/ubo_ring.h"
#include "gpu/volume_upload.h"
#include "gpu/vk_context.h"
#include "platform/ps5/log.h"

#include <cstdint>
#include <memory>
#include <vector>

namespace mariachii::gpu {

struct CachedTexture {
    uint64_t gpu_va = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t block_height = 1;
    uint64_t alloc_bytes = 0;
    uint32_t mem_type = 0;
    mutable uint32_t last_frame = 0;
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    uint64_t mem_offset = 0;
    int32_t slab_id = -1;
    VkImageView view = VK_NULL_HANDLE;
    mutable VkImageView view_2d_array = VK_NULL_HANDLE;
    uint64_t view_key = 0;
    uint64_t guest_bytes = 0;
    mutable uint64_t cached_cpu_va = 0;
    mutable uint64_t cached_contig = 0;
    mutable uint64_t cached_tlb_epoch = 0;
    uint64_t content_hash = 0;
    size_t hash_bytes = 0;
    uint32_t created_frame = 0;
    bool track_cpu_dirty = false;
    bool shadow_is_mmap = false;
    bool shadow_is_stripe_hash = false;
    bool has_content_hash = false;
    bool view_is_2d = false;
    mutable uint8_t cpu_dirty_pending = 0;
    uint8_t min_lod_clamp = 0;
    uint32_t pitch_bytes = 0;
    mutable uint32_t last_dirty_check_frame = UINT32_MAX;
    uint8_t* cpu_shadow_ptr = nullptr;
    size_t cpu_shadow_bytes = 0;
    int32_t sparse_idx = -1;
    int32_t sparse_vol_idx = -1;
    uint32_t reuse_age = 0;
};

// PS5 RADV GPU Texture Cache:
// - Deswizzles Tegra block-linear guest textures into host staging memory
// - Uploads to DEVICE_LOCAL VkImage and writes VK_EXT_descriptor_buffer combined-image-sampler entries
class TextureCache {
public:
    // One set per resolver lane. Hints are translation-bounded and never
    // substitute for reading or validating the image during upload.
    struct SourceHints {
        void Add(uint64_t cpu, uint64_t contig, uint32_t width, uint32_t height,
                 uint32_t format, uint32_t component, bool srgb);
        template<class Warm>
        void Publish(Warm warm) {
            for (; published < count; ++published)
                warm(spans[published].cpu, spans[published].size);
        }
    private:
        struct Span { uint64_t cpu; uint32_t size; };
        Span spans[8];
        uint32_t count = 0, published = 0, remaining = 2u << 20;
    };

    bool Init(VkContext* ctx, size_t staging_bytes = 4 * 1024 * 1024);
    void Shutdown();

    void ResetStaging() {
        staging_.Reset();
        if (gpu_astc_ready_) {
            astc_desc_buf_.ResetRange(astc_dset_stride_, astc_desc_buf_.Capacity());
            ResetAstcBatchState();
        }
    }
    void ResetStagingForSlot(uint32_t slot) {
        const uint32_t s = slot & 1u;
        const size_t sh = staging_.Capacity() / 2u;
        staging_.ResetRange(static_cast<size_t>(s) * sh, static_cast<size_t>(s + 1u) * sh);
        if (gpu_astc_ready_) {
            const size_t ah = astc_desc_buf_.Capacity() / 2u;
            const size_t lo = (s == 0u) ? astc_dset_stride_ : ah;
            const size_t hi = (s == 0u) ? ah : astc_desc_buf_.Capacity();
            astc_desc_buf_.ResetRange(lo, hi);
            ResetAstcBatchState();
        }
    }
    void FlushAstcBatch(VkCommandBuffer cb);
    void FlushStaging() {
        staging_.FlushWritten();
        if (gpu_astc_ready_) astc_desc_buf_.FlushWritten();
    }
    void ReapCompletedStaging() {
        staging_.ReapCompletedChunks();
        if (gpu_astc_ready_) astc_desc_buf_.ReapCompletedChunks();
    }
    void BeginStagingSubmit(uint64_t serial) {
        staging_.SetCurrentFrame(serial);
        if (gpu_astc_ready_) astc_desc_buf_.SetCurrentFrame(serial);
    }
    size_t TrimIdleStaging(uint64_t completed_frame, uint64_t idle_timeout_ms = 2000ull) {
        // Keep the first 2 chunks (8 MiB) resident so sparse/large texture bursts don't pay
        // repeated synchronous vkQueueBindSparse + WaitFence round-trips on chunk 0..1.
        size_t freed = staging_.TrimIdleChunks(completed_frame, idle_timeout_ms, 2u);
        if (gpu_astc_ready_) {
            // Keep chunk 0 resident for the persistent BC3 encoder descriptor at offset 0.
            freed += astc_desc_buf_.TrimIdleChunks(completed_frame, idle_timeout_ms, 1u);
        }
        ReleaseIdleCpuScratch();
        return freed;
    }
    void ReleaseIdleCpuScratch();
    size_t StagingBoundBytes() const {
        return staging_.CommittedBytes() + (gpu_astc_ready_ ? astc_desc_buf_.CommittedBytes() : 0u);
    }
    void SetFrame(uint32_t frame) {
        if (frame != cur_frame_) {
            adaptive_stale_.OnFrameEnd(cur_frame_, ReusePressure(), cur_frame_ <= adaptive_grace_until_frame_);
        }
        cur_frame_ = frame;
        frame_uploads_ = frame_evictions_ = frame_reuploads_ = 0;
        frame_changed_ = frame_matching_ = 0;
        frame_image_failures_ = frame_unsupported_ = 0;
        frame_astc_ns_ = 0;
        frame_bc3_ns_ = 0;
        frame_max_pixels_ = 0;
        frame_max_w_ = 0;
        frame_max_h_ = 0;
        frame_max_fmt_ = 0;
        frame_top_cnt_ = 0;
        frame_sparse_astc_mips_ = 0;
        frame_sparse_px_ = 0;
        frame_sparse_layers_ = 0;
        if (!pending_free_slots_.empty()) {
            free_slots_.insert(free_slots_.end(), pending_free_slots_.begin(), pending_free_slots_.end());
            pending_free_slots_.clear();
        }
        ReapRetired();
        SyncMemoryAccount();
    }
    struct FrameUploadStats {
        uint32_t uploads = 0;
        double astc_ms = 0.0;
        double bc3_ms = 0.0;
        uint32_t max_w = 0;
        uint32_t max_h = 0;
        uint32_t max_fmt = 0;
        uint32_t evictions = 0, reuploads = 0;
        uint32_t image_failures = 0, unsupported = 0;
    };
    struct UploadInfo {
        uint64_t gpu_va = 0;
        uint32_t w = 0;
        uint32_t h = 0;
        uint32_t layers = 0;
        uint32_t mips = 0;
        uint32_t fmt = 0;
        uint8_t flags = 0; // bit0=astc, bit1=bc3, bit2=sparse, bit3=depth
    };
    uint32_t CopyTopUploads(UploadInfo* dst, uint32_t max_n) const {
        const uint32_t n = (frame_top_cnt_ < max_n) ? frame_top_cnt_ : max_n;
        for (uint32_t i = 0; i < n; ++i) dst[i] = frame_top_[i];
        return n;
    }
    FrameUploadStats GetFrameUploadStats() const {
        return {frame_uploads_, static_cast<double>(frame_astc_ns_) / 1e6,
                static_cast<double>(frame_bc3_ns_) / 1e6, frame_max_w_, frame_max_h_, frame_max_fmt_,
                frame_evictions_, frame_reuploads_, frame_image_failures_, frame_unsupported_};
    }
    // Pure header-only adaptive off-camera stale-texture age controller governed by a 64-frame
    // reupload moving window, excluding known address reuse with different content.
    struct AdaptiveStaleController {
        uint16_t hist[64]{};
        uint32_t pos = 0;
        uint32_t win_sum = 0;
        uint32_t stale_age = 300u;
        uint32_t backoff_until = 0u;
        uint32_t quiet_frames = 0u;
        void OnFrameEnd(uint32_t frame, uint32_t prev_reuploads, bool in_transition_grace = false) {
            win_sum -= hist[pos];
            const uint16_t clamped = (prev_reuploads > UINT16_MAX) ? UINT16_MAX : static_cast<uint16_t>(prev_reuploads);
            hist[pos] = clamped;
            win_sum += clamped;
            pos = (pos + 1u) & 63u;
            // During post-transition area streaming (e.g. walking from an entrance into a plaza),
            // do not ratchet stale_age into a long eviction freeze when reused VA textures reload.
            if (in_transition_grace) {
                quiet_frames = 0u;
                return;
            }
            // Balance 360-degree camera-spin anti-thrash (300f = 5s floor) against Fat/Slim DM
            // headroom (<= 1.6 GiB steady VRAM): moderate bursts back off to 600f (10s), heavy
            // thrash (> 48 reuploads/64f) backs off up to 720f, and quiet windows recover in 90f.
            if (prev_reuploads >= 6u || win_sum > 24u) {
                const uint32_t cap_age = (win_sum > 48u) ? 720u : 600u;
                const uint32_t next_age = stale_age + 120u;
                stale_age = (next_age < cap_age) ? next_age : cap_age;
                backoff_until = frame + 120u;
                quiet_frames = 0u;
            } else if (win_sum <= 4u) {
                const uint32_t recover_frames = (win_sum <= 2u) ? 90u : 120u;
                if (++quiet_frames >= recover_frames && stale_age > 300u) {
                    stale_age = (stale_age > 360u) ? (stale_age - 60u) : 300u;
                    quiet_frames = 0u;
                }
            } else {
                quiet_frames = 0u;
            }
        }
    };

    static constexpr uint64_t kTexBootTargetFreeBytes = 6144ull * 1024 * 1024;
    static constexpr uint64_t kTexGameplaySoftEnterBytes = 2560ull * 1024 * 1024;
    static constexpr uint64_t kTexGameplaySoftExitBytes = 2816ull * 1024 * 1024;
    static constexpr uint64_t kTexCreditFreeFloorBytes = 1024ull * 1024 * 1024;
    static constexpr uint32_t kTexGameplayRelaxedStaleAge = 1800u;

    // Learn the interval between uses of an evicted view. A texture that was
    // merely streamed once does not earn the longer retention window.
    static constexpr uint32_t ReuseAge(uint32_t frame, uint32_t last_use) {
        const uint32_t distance = frame - last_use;
        if (!distance || distance > kTexGameplayRelaxedStaleAge) return 0u;
        return distance <= 450u ? 900u :
               distance >= 900u ? kTexGameplayRelaxedStaleAge : 2u * distance;
    }
    static constexpr bool AllowReuse(bool playing, uint64_t free_bytes, uint64_t largest,
                                     uint64_t slack, uint64_t vram, uint64_t soft, size_t slots,
                                     bool steady = false) {
        const bool room = steady && largest >= (192ull << 20) &&
                          vram < soft && soft - vram >= (256ull << 20);
        return playing && free_bytes != UINT64_MAX &&
               free_bytes >= (room ? (640ull << 20) : (896ull << 20)) &&
               largest != UINT64_MAX && largest >= (128ull << 20) && slack <= (160ull << 20) &&
               vram < soft && slots < kMaxTextures - 256u;
    }
    static constexpr uint32_t CameraReturnAge(uint32_t age, bool reuse, bool steady,
                                               uint64_t free_bytes, uint64_t largest,
                                               uint64_t vram, uint64_t soft) {
        // The soft-pressure band still has room for a camera turn. Avoid a whole
        // group of cold decompressions on the first return, before learning reuse.
        if (reuse && steady && free_bytes >= (704ull << 20) && largest >= (192ull << 20) &&
            vram < soft && soft - vram >= (256ull << 20) && age < 900u) return 900u;
        return age;
    }
    static constexpr bool KeepReused(const CachedTexture& e, uint32_t frame) {
        return e.sparse_idx < 0 && e.sparse_vol_idx < 0 && e.reuse_age && frame - e.last_frame <= e.reuse_age;
    }

    // Hysteresis controller decoupling active gameplay (enter < 1536 MiB, exit > 1792 MiB)
    // from boot/transition reclaim (6144 MiB), eliminating steady-state texture reupload churn.
    struct GameplayWatermarkState {
        bool soft_pressure = false;
        bool Update(uint64_t dm_free_bytes, bool gameplay_active,
                    uint64_t enter_bytes = kTexGameplaySoftEnterBytes,
                    uint64_t exit_bytes = kTexGameplaySoftExitBytes) {
            if (!gameplay_active) {
                soft_pressure = (dm_free_bytes < kTexBootTargetFreeBytes);
                return soft_pressure;
            }
            if (exit_bytes < enter_bytes) exit_bytes = enter_bytes;
            if (soft_pressure) {
                if (dm_free_bytes > exit_bytes) soft_pressure = false;
            } else {
                if (dm_free_bytes < enter_bytes) soft_pressure = true;
            }
            return soft_pressure;
        }
        uint32_t EffectiveStaleAge(uint64_t dm_free_bytes, uint64_t vram_bytes,
                                   uint64_t soft_vram_budget_bytes, uint32_t adaptive_age,
                                   bool gameplay_active,
                                   uint64_t enter_bytes = kTexGameplaySoftEnterBytes) const {
            if (gameplay_active && !soft_pressure && dm_free_bytes >= enter_bytes &&
                vram_bytes <= soft_vram_budget_bytes) {
                return (adaptive_age > kTexGameplayRelaxedStaleAge) ? adaptive_age : kTexGameplayRelaxedStaleAge;
            }
            const bool relaxed_working_set =
                (dm_free_bytes >= 2560ull * 1024 * 1024) ||
                (vram_bytes < 1280ull * 1024 * 1024 && dm_free_bytes >= 2048ull * 1024 * 1024);
            const uint32_t relaxed_floor = (dm_free_bytes >= 2560ull * 1024 * 1024) ? 900u : 600u;
            return (relaxed_working_set && adaptive_age < relaxed_floor) ? relaxed_floor : adaptive_age;
        }
        bool AllowColdSlabDrain(uint64_t dm_free_bytes, uint64_t vram_bytes,
                                uint64_t soft_vram_budget_bytes, uint64_t slab_free_bytes,
                                bool gameplay_active,
                                uint64_t enter_bytes = kTexGameplaySoftEnterBytes) const {
            if (gameplay_active && !soft_pressure && dm_free_bytes >= enter_bytes &&
                vram_bytes <= soft_vram_budget_bytes) {
                return slab_free_bytes > (192ull * 1024 * 1024);
            }
            const uint64_t trim_vram_floor =
                (dm_free_bytes < (gameplay_active ? (2048ull * 1024 * 1024) : (5632ull * 1024 * 1024)))
                    ? (768ull * 1024 * 1024) : (1024ull * 1024 * 1024);
            return vram_bytes > trim_vram_floor || slab_free_bytes > (160ull * 1024 * 1024);
        }
    };

    void EvictIfNeeded();
    void EvictStale(uint32_t override_max_age = UINT32_MAX, bool emergency_lru = false,
                    bool allow_reuse = false);
    uint32_t PurgeForSceneTransition();
    void ReapRetired();
    void ReapAllRetired();
    void ReleaseEmptySlabs(bool keep_one_per_class = true, uint32_t max_free = UINT32_MAX);
    using DefragCmdBufFn = VkCommandBuffer (*)(void* user);
    // Evacuates surviving color textures out of <= 50%-occupied multi-block slabs into fuller
    // same-class slabs via vkCmdCopyImage on the caller's upload_cb_ (batched in the single
    // {upload_cb_, primary_cb_} submit). Bumps generation_ so descriptor caches invalidate cleanly.
    uint32_t DefragSparseSlabs(DefragCmdBufFn get_cb, void* cb_user,
                               uint32_t max_textures = 4u, uint64_t max_bytes = 16ull << 20,
                               uint64_t min_free_bytes = 48ull << 20);
    uint64_t DefragMigratedTotal() const { return defrag_migrated_total_; }
    size_t SlabFreeBytes() const {
        return (slab_total_bytes_ >= slab_used_bytes_) ? (slab_total_bytes_ - slab_used_bytes_) : 0;
    }
    // A full mip chain costs about 4/3 of its base level. Intermediate bins
    // avoid rounding it up to 2x. Each slab has at most two 64-bit free masks.
    static constexpr uint32_t kBlockKiB[] = {
        4, 16, 32, 64, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048, 3072,
        4096, 6144, 8192, 12288, 16384
    };
    static constexpr uint32_t kSlabClasses = sizeof(kBlockKiB) / sizeof(kBlockKiB[0]);
    static constexpr uint64_t SlabBlockBytes(uint32_t cls) {
        return kBlockKiB[cls] * 1024ull;
    }
    static constexpr uint32_t SlabClassForReq(uint64_t sz, uint64_t align) {
        for (uint32_t c = 0; c < kSlabClasses; ++c) {
            const uint64_t block = SlabBlockBytes(c);
            if (sz <= block && (align == 0 || block % align == 0)) return c;
        }
        return kSlabClasses;
    }
    static constexpr uint64_t SlabTotalBytes(uint32_t cls) {
        const uint64_t block = SlabBlockBytes(cls);
        if (block >= 8ull * 1024 * 1024) return block;
        uint32_t count = 2;
        while (count < 128 && block * count < 4ull * 1024 * 1024) count *= 2;
        return block * count;
    }
    static constexpr uint64_t EffectiveSlabBytes(uint32_t cls, uint64_t dm_free_bytes) {
        const uint64_t block = SlabBlockBytes(cls);
        if (dm_free_bytes >= (10240ull << 20)) return SlabTotalBytes(cls);
        // Under < 10 GiB DM Free, use 1x exact-fit slabs for >= 1.5 MiB textures (zero multi-slot
        // partial-slab tail waste) and cap <= 1 MiB classes at <= 2 MiB slabs to halve dead holes.
        if (block >= 1536ull * 1024u) return block;
        uint32_t count = 2u;
        while (count < 128u && block * count * 2u <= 2ull * 1024 * 1024) count *= 2u;
        return block * count;
    }
    // A single image never needs the padding to a second slot. Keep the class
    // as a reuse hint and store the actual capacity for subsequent bindings.
    static constexpr uint64_t ImageStride(uint32_t cls, uint32_t slots, uint64_t bytes, uint64_t alignment) {
        const uint64_t block = SlabBlockBytes(cls);
        if (slots != 1u || !bytes || bytes >= block) return block;
        const uint64_t granule = alignment > 65536u ? alignment : 65536u;
        if (granule > block || (granule & (granule - 1u))) return block;
        const uint64_t rounded = (bytes + granule - 1u) & ~(granule - 1u);
        return rounded < block ? rounded : block;
    }
    // Set once before guest submission. Never lower the guest's requested filtering.
    void SetTextureDetail(uint32_t mode) {
        min_anisotropy_ = mode >= 1 && mode <= 3 ? static_cast<float>(2u << mode) : 1.0f;
    }
    void SetSoftVramBudgetMiB(uint32_t mib) {
        const uint32_t eff = mib >= 512u && mib <= 3200u ? mib : 2750u;
        soft_vram_budget_bytes_ = static_cast<uint64_t>(eff) * 1024ull * 1024ull;
    }
    size_t VramBytes() const { return vram_bytes_; }
    void SetSteadyRendering(bool steady) { steady_rendering_ = steady; }
    size_t SoftVramBudgetBytes() const { return static_cast<size_t>(soft_vram_budget_bytes_); }
    void SetParallelFor(platform::GuestParallelForFn fn, void* ctx) {
        pfor_fn_ = fn;
        pfor_ctx_ = ctx;
    }

    // Invalidate any cached textures whose GPU VA falls within [va, va + size) (safe deferred GPU free).
    // Returns the number of non-sparse entries evicted (0 when no descriptor cache invalidation is needed).
    uint32_t InvalidateRanges(const std::pair<uint64_t, uint64_t>* ranges, size_t count);

    // Notify sparse 2D texture arrays when new guest pages are mapped into previously unmapped virtual
    // texture holes so newly streamed layers upload on the very next frame without evicting 2D textures.
    void NotifySparseRangesMapped(const std::pair<uint64_t, uint64_t>* ranges, size_t count);

    // Look up an already-uploaded texture without recording any GPU commands.
    const CachedTexture* Find(uint64_t gpu_va, uint32_t width, uint32_t height, uint64_t view_key = 0) const;
    bool NeedsSparseRefresh(const CachedTexture* tex) const;
    bool HasPendingSparseWork() const {
        return has_pending_sparse_ ||
               ((!sparse_arrays_.empty() || !sparse_volumes_.empty()) && (cur_frame_ & 3u) == 0u);
    }

    using IsDirtyRangeFn = bool (*)(uint64_t cpu_va, uint64_t bytes, bool cur_only, void* user);
    using TranslateSpanWorkerFn = uint64_t (*)(uint64_t gpu_va, uint64_t* out_contig, uint32_t wid, void* user);
    using ParallelForFn = void (*)(uint32_t count,
                                   void (*body)(uint32_t begin, uint32_t end, uint32_t wid, void* user),
                                   void* body_user, void* par_user);
    // Scans cached non-sparse textures against guest dirty-page flags (never touches guest RAM) and
    // latches cpu_dirty_pending so any CPU-updated font atlas / glyph buffer / texture is refreshed on next use.
    // Returns true if any active entry was invalidated because its guest bytes actually changed.
    bool MarkCpuDirtyEntries(uint64_t tlb_epoch,
                             uint64_t (*translate_span)(uint64_t gpu_va, uint64_t* out_contig, void* user),
                             void* trans_user,
                             IsDirtyRangeFn is_dirty_range, void* dirty_user,
                             const uint8_t* fastmem_base = nullptr,
                             uint64_t (*translate_va)(uint64_t gpu_va, void* user) = nullptr,
                             TranslateSpanWorkerFn translate_span_ts = nullptr,
                             ParallelForFn parallel_for = nullptr,
                             void* parallel_user = nullptr);
    // Verifies a cpu_dirty_pending non-shadowed texture against its uploaded guest byte hash.
    // Returns true if unchanged (clears pending flag); returns false and retires the stale entry if modified.
    bool VerifyOrInvalidateCpuDirty(const CachedTexture* tex, const uint8_t* fastmem_base,
                                    uint64_t (*translate_span)(uint64_t gpu_va, uint64_t* out_contig, void* user),
                                    uint64_t (*translate_va)(uint64_t gpu_va, void* user), void* user,
                                    bool defer_rehash = false);

    // Fast once-per-frame dirty check & sub-rect re-upload for CPU-updated pitch R8 font atlases.
    bool CheckDirtyPitchR8(const CachedTexture& tex, const uint8_t* src, uint32_t* out_y0, uint32_t* out_y1) const;
    bool UploadDirtyPitchR8(VkCommandBuffer cb, const CachedTexture& tex, const uint8_t* src,
                            uint32_t y0, uint32_t y1, bool* out_staging_full = nullptr);
    // Uploads uncompressed 2D guest memory (block-linear or pitch-linear) directly into an existing
    // Vulkan image (e.g. a compute storage image read via OpImageRead from CPU-written guest RAM).
    bool UploadGuest2DToImage(VkCommandBuffer cb, VkImage dst_image, VkImageLayout* in_out_layout,
                              VkImageLayout final_layout, VkPipelineStageFlags final_stage,
                              VkAccessFlags final_access,
                              uint64_t gpu_va, uint32_t width, uint32_t height, VkFormat vk_fmt,
                              bool block_linear, uint32_t block_height_gobs, uint32_t pitch_bytes,
                              uint32_t tile_width_spacing, bool maxwell_gob,
                              const TextureMapping& mapping, bool* out_staging_full = nullptr,
                              uint64_t* out_src_bytes = nullptr);
    struct ActiveDirtyPitchJob {
        uint32_t entry_idx = 0;
        const uint8_t* src = nullptr;
        uint32_t width = 0;
        uint32_t height = 0;
        uint32_t pitch_bytes = 0;
        const uint8_t* shadow = nullptr;
        bool shadow_is_stripe_hash = false;
    };
    uint32_t CollectActiveDirtyPitchR8(ActiveDirtyPitchJob* out_jobs, uint32_t max_jobs,
                                       const uint8_t* fastmem_base,
                                       uint64_t (*translate_va)(uint64_t gpu_va, void* user), void* user,
                                       bool has_dirty_pages = false);
    static void CheckDirtyPitchR8Slice(const ActiveDirtyPitchJob& job, uint32_t y_start, uint32_t y_end,
                                       uint32_t* out_min_y, uint32_t* out_max_y);
    bool FinishDirtyPitchR8(uint32_t entry_idx, const uint8_t* src, uint32_t min_y, uint32_t max_y,
                            VkCommandBuffer (*get_cb)(void* cb_user), void* cb_user,
                            bool* out_staging_full = nullptr);
    // Pre-checks all active tracked pitch-R8 textures once per frame using a lazy CB getter
    // so parallel workers never fall back to serial for HUD fonts and clean/dirty scans run at most ONCE.
    uint32_t RefreshAllDirtyPitchR8(VkCommandBuffer (*get_cb)(void* cb_user), void* cb_user,
                                    const uint8_t* fastmem_base,
                                    uint64_t (*translate_va)(uint64_t gpu_va, void* user), void* user,
                                    bool* out_staging_full = nullptr);
    bool HasDirtyPitchTracked() const { return !dirty_pitch_slots_.empty(); }

    // Uploads a Tegra block-linear RGBA8 texture into the cache (recording copy/barriers on `cb`).
    const CachedTexture* UploadBlockLinearRgba8(VkCommandBuffer cb, uint64_t gpu_va,
                                                const uint8_t* swizzled_src,
                                                uint32_t width, uint32_t height,
                                                uint32_t block_height_gobs);

    // Uploads a Tegra TIC-described texture (2D, 3D, Cube, 2D-Array, Cube-Array; RGBA8/16F/32F, BC1..BC7, ASTC) into the cache.
    const CachedTexture* UploadFromTic(VkCommandBuffer cb, uint64_t gpu_va,
                                       const uint8_t* src, uint32_t width, uint32_t height,
                                       uint32_t tic_format, bool srgb, bool block_linear,
                                       uint32_t block_height_gobs, uint32_t pitch_bytes,
                                       uint32_t swizzle_bits = 0, bool* out_staging_full = nullptr,
                                       uint32_t depth = 1u, uint32_t block_depth_gobs = 1u,
                                       uint32_t tex_type = 1u, uint32_t comp_type = 0u,
                                       uint32_t max_mip_level = 0u, uint32_t min_mip_level = 0u,
                                       uint32_t tile_width_spacing = 0u, uint32_t res_max_mip_level = 15u,
                                       size_t src_contig_bytes = 0, bool maxwell_gob = false,
                                       TextureMapping mapping = {});

    using TranslateSpanFn = uint64_t (*)(uint64_t gpu_va, uint64_t* out_contig, void* user);
    static bool IsAstcTicFormat(uint32_t tic_format);
    static bool EstimateVolumeBytes(uint32_t width, uint32_t height, uint32_t depth,
                                    uint32_t tic_format, uint32_t comp_type, bool srgb,
                                    uint32_t block_height_gobs, uint32_t block_depth_gobs,
                                    uint32_t tile_width_spacing, uint32_t max_mip_level,
                                    uint64_t* out_linear_bytes, uint64_t* out_src_bytes);
    static bool ProbeGuestRangeMapped(uint64_t base_va, uint64_t bytes,
                                      TranslateSpanFn translate_span, void* user);
    static bool ProbeGuestRangeHasHole(uint64_t base_va, uint64_t bytes, uint64_t first_contig,
                                       TranslateSpanFn translate_span, void* user);
    // Uploads or incrementally refreshes a huge sparse 2D-Array virtual texture (e.g. 8192x8192x68 ASTC/BC6H arrays).
    const CachedTexture* UploadSparseArrayFromTic(VkCommandBuffer cb, uint64_t gpu_va,
                                                  const uint8_t* fastmem_base,
                                                  TranslateSpanFn translate_span, void* translate_user,
                                                  uint32_t width, uint32_t height, uint32_t depth,
                                                  uint32_t tic_format, bool srgb, bool block_linear,
                                                  uint32_t block_height_gobs, uint32_t swizzle_bits,
                                                  uint32_t comp_type, uint32_t max_mip_level,
                                                  uint32_t min_mip_level, uint32_t tile_width_spacing,
                                                  uint32_t res_max_mip_level,
                                                  bool* out_staging_full = nullptr,
                                                  bool maxwell_gob = false);
    // Uploads or incrementally refreshes a native sparse 3D volume texture (VK_IMAGE_TYPE_3D with
    // sparseResidencyImage3D, chunked 2 MiB backing pools, shared 64 KiB zero tile, and dense fallback).
    const CachedTexture* UploadSparse3DFromTic(VkCommandBuffer cb, uint64_t gpu_va,
                                               const uint8_t* fastmem_base,
                                               TranslateSpanFn translate_span, void* translate_user,
                                               uint32_t width, uint32_t height, uint32_t depth,
                                               uint32_t tic_format, bool srgb, bool block_linear,
                                               uint32_t block_height_gobs, uint32_t block_depth_gobs,
                                               uint32_t swizzle_bits, uint32_t comp_type,
                                               uint32_t max_mip_level, uint32_t min_mip_level,
                                               uint32_t tile_width_spacing, uint32_t res_max_mip_level,
                                               bool* out_staging_full = nullptr,
                                               bool maxwell_gob = false,
                                               CaptureReads* capture = nullptr);
    struct SparseVolumeStats {
        uint32_t volumes = 0;
        uint32_t total_tiles = 0;
        uint32_t bound_tiles = 0;
        uint32_t chunk_count = 0;
        uint64_t bound_bytes = 0;
        uint32_t tile_w = 0;
        uint32_t tile_h = 0;
        uint32_t tile_d = 0;
        uint64_t tile_bytes = 0;
    };
    SparseVolumeStats GetSparseVolumeStats(const CachedTexture* tex = nullptr) const;
    void RefreshPendingSparseArrays(VkCommandBuffer (*get_cb)(void* cb_user), void* cb_user,
                                    const uint8_t* fastmem_base,
                                    TranslateSpanFn translate_span, void* translate_user);

    // Returns a cached VkSampler matching full 8-word Tegra TSCEntry (wrap, filter, mipmap, LOD, aniso, compare, reduction, border).
    VkSampler GetOrCreateSampler(const uint32_t tsc[8], uint32_t min_lod_clamp = 0u);
    // Lock-free read-only lookup for parallel Stage 2 texture resolution (returns VK_NULL_HANDLE on miss).
    VkSampler FindSampler(const uint32_t tsc[8], uint32_t min_lod_clamp = 0u) const;
    VkSampler GetOrCreateClampedDefaultSampler(uint32_t min_lod_clamp);
    VkSampler FindClampedDefaultSampler(uint32_t min_lod_clamp) const;

    // Lazily creates a VK_IMAGE_VIEW_TYPE_2D_ARRAY alias view (0 VRAM) for a 2D texture sampled as ColorArray2D.
    bool Ensure2dArrayView(const CachedTexture* tex);

    // Writes the combined image sampler descriptor for `tex` into a descriptor buffer slot.
    void WriteDescriptor(const CachedTexture& tex, void* dst_desc_ptr, VkSampler sampler = VK_NULL_HANDLE,
                         bool as_2d_array = false) const;

    VkSampler DefaultSampler() const { return sampler_; }
    void CollectCaptureRanges(std::vector<std::pair<uint64_t, uint64_t>>& ranges) const {
        for (const auto& e : entries_) {
            if (!e.gpu_va || !e.guest_bytes || e.last_frame != cur_frame_) continue;
            // Successful images are captured directly. Keep the guest bytes
            // too for single-channel masks and dynamically updated atlases.
            if (!e.view || e.track_cpu_dirty || (e.view_key & 0x7fu) == 0x1du)
                ranges.emplace_back(e.gpu_va, e.guest_bytes);
        }
    }
    size_t Count() const { return entries_.size(); }
    uint32_t Generation() const { return generation_; }
    uint32_t ViewDestroyEpoch() const { return view_destroy_epoch_; }

private:
    friend class ParallelRecorder;
#ifdef MARIACHII_HOST_BUILD
    friend struct TextureWorkspaceTest;
#endif
    static constexpr size_t kReservedTextures = 3; // fallback_tex_, neutral_fog_tex_, neutral_chroma_tex_
    static constexpr size_t kMaxTextures = 16384;
    static constexpr size_t kHashBuckets = 32768; // power of 2, load factor <= 0.5

    static size_t HashKey(uint64_t gpu_va, uint32_t width, uint32_t height, uint64_t view_key = 0) {
        uint64_t h = gpu_va ^ (static_cast<uint64_t>(width) << 32) ^ (static_cast<uint64_t>(height) << 48) ^
                     (view_key * 0x9e3779b97f4a7c15ull);
        h ^= h >> 33;
        h *= 0xff51afd7ed558ccdull;
        h ^= h >> 33;
        return static_cast<size_t>(h) & (kHashBuckets - 1u);
    }
    // Only populated on upload. Keep creation metadata outside CachedTexture
    // so RT aliases and per-draw lookups retain their original footprint.
    struct ImageViewInfo {
        VkFormat format;
        uint16_t width, height, depth, layers;
        uint8_t aspect, type, mips, base_mip, view_mips;
        uint8_t r, g, b, a;
    };
    std::vector<ImageViewInfo> views_;
    const CachedTexture* InsertEntry(const CachedTexture& tex, const VkImageCreateInfo* image = nullptr,
                                     const VkImageViewCreateInfo* view = nullptr);
    void ResetReplayTextures();
    static void FreeCpuShadow(CachedTexture& e);
    uint32_t last_cpu_dirty_scan_frame_ = UINT32_MAX;

    struct RetiredTex {
        VkImageView view = VK_NULL_HANDLE;
        VkImage image = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        uint64_t mem_offset = 0;
        int32_t slab_id = -1;
        uint64_t alloc_bytes = 0;
        uint32_t mem_type = 0;
        uint32_t retire_frame = 0;
        VkImageView view2 = VK_NULL_HANDLE;
    };
    // Homogeneous power-of-2 8/16 MiB slab suballocator for <= 4 MiB textures (7 classes: 64K..4M).
    // Prevents Direct Memory external fragmentation from thousands of individual 64K..4M allocations.
    struct MemSlab {
        VkDeviceMemory memory = VK_NULL_HANDLE;
        uint64_t slab_bytes = 0;
        uint64_t block_bytes = 0;
        uint32_t mem_type = 0;
        uint32_t size_class = 0;
        uint32_t total_blocks = 0;
        uint32_t used_blocks = 0;
        uint64_t free_mask[2]{};
        bool draining = false;
        // Scratch for one eviction sweep. Retired and hot blocks still
        // count toward used_blocks and prevent a fully cold classification.
        bool recently_reused = false;
        uint16_t cold_blocks = 0;
        uint32_t newest_cold = 0;
    };
    struct StaleCandidate {
        uint32_t index;
        uint32_t rank;
        uint32_t last_use;
        uint32_t group;
    };
    void RankStale(bool protect_reused);
    std::vector<StaleCandidate> stale_candidates_;
    void SyncMemoryAccount() const;
    bool AllocImageMem(const VkMemoryRequirements& ireq, VkDeviceMemory* out_mem,
                       uint64_t* out_offset, int32_t* out_slab_id,
                       uint64_t* out_alloc_bytes, uint32_t* out_mem_type);
    bool BindUploadedImage(CachedTexture& tex, const VkImageViewCreateInfo& view);
    const CachedTexture* ImageFailure() {
        ++frame_image_failures_;
        return nullptr;
    }
    void ReturnImageMem(VkDeviceMemory mem, uint64_t mem_offset, int32_t slab_id,
                        uint64_t alloc_bytes, uint32_t mem_type);
    bool InitGpuAstc();
    bool AllocateAstcWorkspace();
    void FreeAstcWorkspace();
    bool ReleaseUnusedAstcWorkspace();
    bool ClaimAstcWorkspace();
    void ShutdownGpuAstc();

    struct SparseArrayState {
        uint64_t gpu_va = 0;
        uint32_t guest_w = 0;
        uint32_t guest_h = 0;
        uint32_t eff_layers = 0;
        uint32_t host_w = 0;
        uint32_t host_h = 0;
        uint32_t host_mips = 1;
        uint32_t level_offset = 0;
        uint32_t mip_base = 0;
        uint32_t tic_format = 0;
        uint32_t comp_type = 0;
        uint32_t block_w = 1;
        uint32_t block_h = 1;
        uint32_t bpb = 4;
        bool is_astc = false;
        bool is_depth = false;
        bool srgb = false;
        bool maxwell_gob = false;
        bool use_gpu_astc = false;
        bool astc_as_bc3 = false;
        bool use_sparse_vk = false;
        bool single_tail = false;
        bool known_hole_fill = false;
        uint32_t created_frame = 0;
        uint32_t tail_lod = 0;
        uint32_t tile_w = 1;
        uint32_t tile_h = 1;
        uint64_t tile_bytes = 65536;
        uint64_t layer_bytes = 0;
        uint64_t mip_tail_offset = 0;
        uint64_t mip_tail_size = 0;
        uint64_t mip_tail_stride = 0;
        uint32_t mem_type_bits = 0;
        uint32_t mem_type = 0;
        uint64_t bound_bytes = 0;
        size_t src_layer_stride = 0;
        uint32_t mip_src_off[16]{};
        uint32_t mip_src_bytes[16]{};
        uint32_t mip_w[16]{};
        uint32_t mip_h[16]{};
        uint32_t mip_bw[16]{};
        uint32_t mip_bh[16]{};
        uint32_t mip_bh_gobs[16]{};
        uint32_t mip_gobs_x[16]{};
        VkImage image = VK_NULL_HANDLE;
        VkDeviceMemory zero_mem = VK_NULL_HANDLE;
        VkDeviceMemory tail_mem = VK_NULL_HANDLE;
        VkFence bind_fence = VK_NULL_HANDLE;
        std::vector<VkDeviceMemory> layer_mem;
        std::vector<uint8_t> layer_bound;
        std::vector<uint8_t> layer_dirty;
        uint32_t last_scan_frame = UINT32_MAX;
        bool needs_refresh = true;
    };
    void RefreshSparseArray(VkCommandBuffer cb, int32_t sidx, const uint8_t* fastmem_base,
                            TranslateSpanFn translate_span, void* translate_user,
                            bool* out_staging_full, bool required);
    void DestroySparseArrays();
    std::vector<SparseArrayState> sparse_arrays_;

    struct SparseVolumeTileChunk {
        VkDeviceMemory memory = VK_NULL_HANDLE;
        uint64_t bytes = 0;
        uint32_t total_tiles = 0;
        uint32_t used_tiles = 0;
        uint64_t free_mask = 0;
    };
    struct SparseVolumeState {
        uint64_t gpu_va = 0;
        uint64_t total_src_bytes = 0;
        uint32_t width = 0;
        uint32_t height = 0;
        uint32_t depth = 0;
        uint32_t mip_levels = 1;
        uint32_t tail_lod = 1;
        uint32_t tic_format = 0;
        uint32_t comp_type = 0;
        uint32_t block_w = 1;
        uint32_t block_h = 1;
        uint32_t bpb = 4;
        VkFormat vk_fmt = VK_FORMAT_UNDEFINED;
        bool srgb = false;
        bool maxwell_gob = false;
        uint32_t created_frame = 0;
        uint32_t tile_w = 1;
        uint32_t tile_h = 1;
        uint32_t tile_d = 1;
        uint64_t tile_bytes = 65536;
        uint32_t chunk_tiles = 32;
        uint64_t mip_tail_offset = 0;
        uint64_t mip_tail_size = 0;
        uint32_t mem_type = 0;
        uint64_t bound_bytes = 0;
        uint32_t total_tiles = 0;
        uint32_t bound_tile_count = 0;
        TegraMipLevelInfo mips[16]{};
        uint32_t mip_tx[16]{};
        uint32_t mip_ty[16]{};
        uint32_t mip_tz[16]{};
        uint32_t mip_tile_base[16]{};
        VkImage image = VK_NULL_HANDLE;
        VkDeviceMemory zero_mem = VK_NULL_HANDLE; // non-owning ref to shared sparse_vol_zero_mems_
        VkDeviceMemory tail_mem = VK_NULL_HANDLE;
        uint64_t tail_mem_bytes = 0;
        VkFence bind_fence = VK_NULL_HANDLE;
        std::vector<SparseVolumeTileChunk> chunks;
        std::vector<int32_t> tile_chunk;
        std::vector<uint8_t> tile_slot;
        std::vector<uint8_t> tile_dirty;
        uint8_t tail_dirty = 0;
        uint32_t last_scan_frame = UINT32_MAX;
        bool needs_refresh = true;
    };
    struct SharedSparseZeroMem {
        VkDeviceMemory memory = VK_NULL_HANDLE;
        uint64_t bytes = 0;
        uint32_t mem_type = UINT32_MAX;
    };
    VkDeviceMemory EnsureSparseVolZeroMem(uint32_t mem_type, uint64_t tile_bytes);
    void MarkSparseVolumeRangeDirty(SparseVolumeState& sv, uint64_t r0, uint64_t r1);
    void RefreshSparseVolume(VkCommandBuffer cb, int32_t svidx, const uint8_t* fastmem_base,
                             TranslateSpanFn translate_span, void* translate_user,
                             bool* out_staging_full, bool required, CaptureReads* capture = nullptr);
    void DestroySparseVolumeSlot(int32_t svidx, CachedTexture& e, uint64_t* out_freed = nullptr);
    void DestroySparseVolumes();
    std::vector<SparseVolumeState> sparse_volumes_;
    std::vector<SharedSparseZeroMem> sparse_vol_zero_mems_;
    std::vector<uint32_t> dirty_pitch_slots_;
    size_t sparse_vram_bytes_ = 0;
    uint32_t frame_sparse_astc_mips_ = 0;
    uint64_t frame_sparse_px_ = 0;
    uint32_t frame_sparse_layers_ = 0;
    uint32_t transition_burst_until_frame_ = 0;
    uint32_t adaptive_grace_until_frame_ = 0;
    uint32_t oom_wait_idle_frame_ = UINT32_MAX;
    uint32_t dm_reserve_hit_frame_ = UINT32_MAX;
    uint32_t last_slab_reap_frame_ = UINT32_MAX;
    uint32_t last_slab_reap_generation_ = 0;
    size_t last_slab_reap_used_ = 0;
    uint64_t defrag_migrated_total_ = 0;
    bool has_pending_sparse_ = false;
    DeviceBumpBuffer zero_buf_{};
    bool zero_buf_ready_ = false;
    uint8_t astc_simg_desc_[64]{};
    size_t astc_simg_desc_sz_ = 0;

    // PS5 Pro RDNA2 GPU compute ASTC decoder + BC3 encoder state (2D-atlas + 3D multi-layer batched)
    static constexpr uint32_t kAstcAtlasW = 4128u;
    static constexpr uint32_t kAstcAtlasH = 4128u;
    static constexpr uint32_t kBc3ScratchBytes = 20u * 1024u * 1024u;
    struct AstcJob {
        uint64_t src_va = 0;
        size_t src_bytes = 0;
        uint32_t block_w = 4;
        uint32_t block_h = 4;
        uint32_t mbw = 1;
        uint32_t mbh = 1;
        uint32_t dst_x = 0;
        uint32_t dst_y = 0;
        VkOffset3D image_offset{};
        uint32_t tile_pitch_x = 0;
        uint32_t tile_pitch_y = 0;
        uint32_t grid_cols = 1;
        uint32_t layer_count = 1;
        VkImage dst_image = VK_NULL_HANDLE;
        uint32_t dst_mip = 0;
        uint32_t dst_base_layer = 0;
        uint32_t mw = 1;
        uint32_t mh = 1;
        bool as_bc3 = false;
        uint32_t bc3_off = 0;
    };
    struct AstcFinalizeImg {
        VkImage image = VK_NULL_HANDLE;
        VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;
        uint32_t base_mip = 0;
        uint32_t mip_count = 1;
        uint32_t base_layer = 0;
        uint32_t layer_count = 1;
    };
    void ResetAstcBatchState() {
        astc_jobs_.clear();
        astc_pending_finalize_.clear();
        atlas_x_ = 0;
        atlas_y_ = 0;
        atlas_row_h_ = 0;
        bc3_cursor_ = 0;
    }
    void QueueAstcMipLayers(VkCommandBuffer cb, uint64_t src_va, size_t m_slice,
                            uint32_t block_w, uint32_t block_h,
                            uint32_t mw, uint32_t mh, uint32_t mbw, uint32_t mbh,
                            VkImage dst_image, uint32_t dst_mip,
                            uint32_t base_layer, uint32_t layer_count, bool as_bc3,
                            VkOffset3D image_offset = {});
    bool gpu_astc_ready_ = false;
    bool astc_workspace_claimed_ = false;
    bool astc_scratch_init_ = false;
    VkImage astc_scratch_img_ = VK_NULL_HANDLE;
    VkDeviceMemory astc_scratch_mem_ = VK_NULL_HANDLE;
    VkImageView astc_scratch_view_ = VK_NULL_HANDLE;
    VkBuffer bc3_scratch_buf_ = VK_NULL_HANDLE;
    VkDeviceMemory bc3_scratch_mem_ = VK_NULL_HANDLE;
    uint64_t bc3_scratch_va_ = 0;
    DeviceBumpBuffer astc_desc_buf_{};
    VkDeviceSize bc3_static_desc_off_ = 0;
    VkDescriptorSetLayout astc_dsl_ = VK_NULL_HANDLE;
    VkPipelineLayout astc_pl_ = VK_NULL_HANDLE;
    VkPipeline astc_pipe_ = VK_NULL_HANDLE;
    VkDeviceSize astc_dset_size_ = 0;
    VkDeviceSize astc_off_b0_ = 0;
    VkDeviceSize astc_off_b1_ = 0;
    VkDescriptorSetLayout bc3_dsl_ = VK_NULL_HANDLE;
    VkPipelineLayout bc3_pl_ = VK_NULL_HANDLE;
    VkPipeline bc3_pipe_ = VK_NULL_HANDLE;
    VkDeviceSize bc3_dset_size_ = 0;
    VkDeviceSize bc3_off_b0_ = 0;
    VkDeviceSize bc3_off_b1_ = 0;
    size_t astc_dset_stride_ = 256;
    uint32_t atlas_x_ = 0;
    uint32_t atlas_y_ = 0;
    uint32_t atlas_row_h_ = 0;
    uint32_t bc3_cursor_ = 0;
    std::vector<AstcJob> astc_jobs_;
    std::vector<AstcFinalizeImg> astc_pending_finalize_;
    std::vector<VkImageCopy> astc_copy_scratch_;
    std::vector<VkImageMemoryBarrier> astc_barrier_scratch_;

    static constexpr size_t kBaseScratchBytes = 4ull * 1024 * 1024;
    static constexpr size_t kMaxScratchBytes = 32ull * 1024 * 1024;
    bool EnsureScratchLinear(size_t need_bytes);
    bool EnsureScratchAstc(size_t need_bytes);
    struct RetiredStagingBuf {
        std::unique_ptr<DeviceBumpBuffer> buf;
        uint32_t retire_frame = 0;
    };
    std::vector<RetiredStagingBuf> retired_staging_;
    std::vector<RetiredTex> retired_;
    std::vector<MemSlab> slabs_;
    size_t slab_total_bytes_ = 0;
    size_t slab_used_bytes_ = 0;
    size_t dedicated_vram_bytes_ = 0;
    size_t astc_scratch_bytes_ = 0;
    uint8_t* scratch_linear_ = nullptr;
    size_t scratch_linear_cap_ = 0;
    bool scratch_linear_malloc_ = false;
    uint8_t* scratch_astc_ = nullptr;
    size_t scratch_astc_cap_ = 0;
    bool scratch_astc_malloc_ = false;
    uint32_t last_big_scratch_frame_ = 0;
    uint32_t last_scratch_release_frame_ = 0;
    uint32_t cold_slab_drain_age_ = 360u;
    uint32_t last_cold_slab_drain_frame_ = 0;
    uint64_t init_ns_ = 0;
    bool steady_rendering_ = false;
    GameplayWatermarkState gameplay_wm_{};
    AdaptiveStaleController adaptive_stale_{};

    VkContext* ctx_ = nullptr;
    float min_anisotropy_ = 1.0f;
    VkSampler sampler_ = VK_NULL_HANDLE;
    static constexpr size_t kSamplerHashBuckets = 2048;
    struct CachedSampler {
        uint64_t key_lo = 0;
        uint64_t key_hi = 0;
        uint32_t bc[4]{};
        VkSampler sampler = VK_NULL_HANDLE;
    };
    std::vector<CachedSampler> samplers_;
    std::vector<int32_t> sampler_hash_;
    uint32_t custom_border_count_ = 0;
    DeviceBumpBuffer staging_{};
    std::vector<CachedTexture> entries_; // reserved to kMaxTextures in Init(); pointer-stable
    std::vector<int32_t> hash_slots_;
    std::vector<uint32_t> free_slots_;
    std::vector<uint32_t> pending_free_slots_;
    size_t active_count_ = 0;
    uint32_t cur_frame_ = 0;
    uint32_t last_evict_frame_ = UINT32_MAX;
    uint32_t generation_ = 1;
    uint32_t view_destroy_epoch_ = 1;
    size_t vram_bytes_ = 0;
    uint64_t soft_vram_budget_bytes_ = 2750ull * 1024 * 1024;
    platform::GuestParallelForFn pfor_fn_ = nullptr;
    void* pfor_ctx_ = nullptr;
    uint32_t frame_image_failures_ = 0, frame_unsupported_ = 0;
    uint32_t frame_uploads_ = 0, frame_evictions_ = 0, frame_reuploads_ = 0;
    uint32_t frame_changed_ = 0, frame_matching_ = 0;
    uint32_t ReusePressure() const { return frame_reuploads_ - frame_changed_; }
    // A collision can only undercount. Require every field to match before
    // charging a fresh upload to an earlier LRU eviction.
    struct EvictedView { uint64_t va, key; uint32_t width, height, last_use, tag; };
    static_assert(sizeof(EvictedView) == 32);
    void RememberEviction(const CachedTexture& e);
    void LearnReuse(CachedTexture& e, size_t slot);
    std::vector<EvictedView> evicted_views_;
    uint64_t frame_astc_ns_ = 0;
    uint64_t frame_bc3_ns_ = 0;
    uint64_t frame_max_pixels_ = 0;
    uint32_t frame_max_w_ = 0;
    uint32_t frame_max_h_ = 0;
    uint32_t frame_max_fmt_ = 0;
    UploadInfo frame_top_[4]{};
    uint32_t frame_top_cnt_ = 0;
    void NoteFrameUpload(uint64_t gva, uint32_t w, uint32_t h, uint32_t layers,
                         uint32_t mips, uint32_t fmt, uint8_t flags) {
        const uint64_t score = static_cast<uint64_t>(w) * h * (layers ? layers : 1u) * ((flags & 1u) ? 4ull : 1ull);
        if (frame_top_cnt_ < 4u) {
            frame_top_[frame_top_cnt_++] = {gva, w, h, layers, mips, fmt, flags};
            return;
        }
        uint32_t min_i = 0;
        uint64_t min_s = UINT64_MAX;
        for (uint32_t i = 0; i < 4u; ++i) {
            const auto& u = frame_top_[i];
            const uint64_t s = static_cast<uint64_t>(u.w) * u.h * (u.layers ? u.layers : 1u) * ((u.flags & 1u) ? 4ull : 1ull);
            if (s < min_s) { min_s = s; min_i = i; }
        }
        if (score > min_s) frame_top_[min_i] = {gva, w, h, layers, mips, fmt, flags};
    }
};

} // namespace mariachii::gpu
