// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "cpu/cpu_state.h"
#include "gpu/draw_packet.h"
#include "gpu/mframe.h"
#include "gpu/mme64.h"
#include "gpu/mme64_jit.h"
#include "gpu/rcu_cache.h"
#include "gpu/sync_classifier.h"
#include "gpu/ubo_ring.h"

#include <atomic>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

namespace mariachii::hot { class HotLoader; }

namespace mariachii::gpu {

// A non-waiting report must never pass an older, overlapping deferred report.
// Keep the low page offset so that the two semaphore pages and their aliases
// always collide. False positives simply keep the later write on the fence.
class SemaphoreOrder {
public:
    bool Defer(ReleasePoint point, uint64_t cpu_va, bool long_report) {
        const uint32_t first = static_cast<uint32_t>(cpu_va >> 2u) & 1023u;
        const uint32_t count = (long_report ? 4u : 1u) + ((cpu_va & 3u) != 0u);
        if (point == ReleasePoint::InputsConsumed && cpu_va != 0u) {
            bool conflict = false;
            for (uint32_t i = 0; i < count; ++i) {
                const uint32_t w = (first + i) & 1023u;
                conflict |= (pending_[w / 64u] & (1ull << (w % 64u))) != 0u;
            }
            if (!conflict) return false;
        }
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t w = (first + i) & 1023u;
            pending_[w / 64u] |= 1ull << (w % 64u);
        }
        return true;
    }

private:
    uint64_t pending_[16]{};
};

struct Stage1FrameStats {
    uint32_t submits = 0;
    uint32_t pushbuffer_words = 0;
    uint32_t direct_draws = 0;
    uint32_t macro_calls = 0;
    uint32_t dispatches = 0;
    uint32_t clears = 0;
    uint32_t cb_inline_words = 0;
    uint32_t rt_switches = 0;
    uint32_t passes_built = 0;
    uint32_t draws_built = 0;
    uint32_t mme_code_words = 0;
    uint32_t mme_binds = 0;
    uint32_t external_resumes = 0;
    uint32_t watchdog_resumes = 0;
    uint32_t seal_resumes = 0;
    double parse_ms = 0.0;
};

// Immutable per-frame snapshot of Maxwell3D/KeplerCompute TIC/TSC descriptor pool prefixes
// (32 bytes per entry). Protects earlier draws/dispatches against intra-frame CPU slot overwrites.
struct PoolSnapDesc {
    uint64_t pool_va = 0ull;
    uint32_t offset = 0u;
    uint32_t entry_count = 0u;
};

struct TicTscPoolSnapshots {
    std::vector<uint8_t> tic_bytes;
    std::vector<PoolSnapDesc> tic_snaps; // index 0 unused; snap_id is 1-based
    std::vector<uint16_t> draw_tic_snap; // indexed by draw_idx (0 = read live fastmem)
    std::vector<uint16_t> comp_tic_snap; // indexed by compute_idx (0 = read live fastmem)

    std::vector<uint8_t> tsc_bytes;
    std::vector<PoolSnapDesc> tsc_snaps; // index 0 unused; snap_id is 1-based
    std::vector<uint16_t> draw_tsc_snap; // indexed by draw_idx (0 = read live fastmem)
    std::vector<uint16_t> comp_tsc_snap; // indexed by compute_idx (0 = read live fastmem)

    void Clear() {
        tic_bytes.clear();
        tic_snaps.clear();
        draw_tic_snap.clear();
        comp_tic_snap.clear();
        tsc_bytes.clear();
        tsc_snaps.clear();
        draw_tsc_snap.clear();
        comp_tsc_snap.clear();
    }
    void Swap(TicTscPoolSnapshots& o) noexcept {
        tic_bytes.swap(o.tic_bytes);
        tic_snaps.swap(o.tic_snaps);
        draw_tic_snap.swap(o.draw_tic_snap);
        comp_tic_snap.swap(o.comp_tic_snap);
        tsc_bytes.swap(o.tsc_bytes);
        tsc_snaps.swap(o.tsc_snaps);
        draw_tsc_snap.swap(o.draw_tsc_snap);
        comp_tsc_snap.swap(o.comp_tsc_snap);
    }
    bool Empty() const { return tic_snaps.size() <= 1u && tsc_snaps.size() <= 1u; }
    uint16_t DrawTicSnapId(uint32_t draw_idx) const {
        return draw_idx < draw_tic_snap.size() ? draw_tic_snap[draw_idx] : 0u;
    }
    uint16_t DrawTscSnapId(uint32_t draw_idx) const {
        return draw_idx < draw_tsc_snap.size() ? draw_tsc_snap[draw_idx] : 0u;
    }
    uint16_t CompTicSnapId(uint32_t comp_idx) const {
        return comp_idx < comp_tic_snap.size() ? comp_tic_snap[comp_idx] : 0u;
    }
    uint16_t CompTscSnapId(uint32_t comp_idx) const {
        return comp_idx < comp_tsc_snap.size() ? comp_tsc_snap[comp_idx] : 0u;
    }
    const uint8_t* LookupEntry(bool is_tsc, uint16_t snap_id, uint64_t pool_va, uint32_t idx) const {
        if (snap_id == 0u) return nullptr;
        const auto& snaps = is_tsc ? tsc_snaps : tic_snaps;
        const auto& bytes = is_tsc ? tsc_bytes : tic_bytes;
        if (snap_id >= snaps.size()) return nullptr;
        const PoolSnapDesc& s = snaps[snap_id];
        if (s.pool_va != pool_va || idx >= s.entry_count) return nullptr;
        const size_t off = static_cast<size_t>(s.offset) + static_cast<size_t>(idx) * 32u;
        if (off + 32u > bytes.size()) return nullptr;
        return bytes.data() + off;
    }
};

// Stage 1 GPU Front-End (Maxwell3D / KeplerCompute GPFIFO State Machine):
// - Consumes real NX2 GPFIFO pushbuffer words
// - Snapshots inline/bound uniforms into the per-frame UboBumpRing
// - Publishes RCU buffer/texture snapshots lock-free
// - Emits flat 64-byte POD DrawPackets partitioned into PassBatches for Stage 2 CCX-1 workers
class Stage1FrontEnd {
public:
    static constexpr size_t kNumRegs = 0xE00;
    static constexpr size_t kJitRegCap = 0x1000;

    using SemaphoreCallbackFn = void (*)(uint64_t gpu_va, uint32_t payload, bool long_report,
                                         ReleasePoint point, void* user);
    using SemaphoreExCallbackFn = void (*)(uint64_t gpu_va, uint32_t payload, bool long_report,
                                           ReleasePoint point, uint8_t producer_mask,
                                           int32_t channel_id, void* user);
    using SemFirstPageFn = bool (*)(uint64_t gpu_va, void* user);
    using GpuVaToCpuFn = uint8_t* (*)(uint64_t gpu_va, void* user);
    using GpuVaToSpanFn = uint8_t* (*)(uint64_t gpu_va, uint64_t* out_contig, void* user);
    // Packets, geometry and formats of passes with draws are stable.
    // Never read the open pass's counts or a mutable constant pointer.
    // A later inline write can still publish a prior draw's snapshot.
    struct DrawPrefix {
        const DrawPacket* draws = nullptr;
        const DrawResources* resources = nullptr;
        uint32_t count = 0;
        const PassBatch* passes = nullptr;
        uint32_t pass_count = 0;
    };
    using DrawPrefixFn = void (*)(DrawPrefix, void*);
    static constexpr uint32_t kDrawCapacity = 16384;
    static constexpr uint32_t kBatchDraws = 256;
    void SetDrawPrefixCallback(DrawPrefixFn fn, void* user) {
        draw_prefix_fn_ = fn;
        draw_prefix_user_ = user;
    }
    DrawPrefix CurrentDrawPrefix() const {
        if (HasParkedChannels() || draws_.size() <= kBatchDraws || passes_.empty()) return {};
        const uint32_t stable = static_cast<uint32_t>(draws_.size() - 1u);
        return {draws_.data(), draw_resources_.data(), stable, passes_.data(),
                static_cast<uint32_t>(passes_.size())};
    }

    void Init(DeviceBumpBuffer* ubo_ring, size_t desc_stride);
    void SetSemaphoreCallback(SemaphoreCallbackFn cb, void* user) {
        sem_cb_ = cb;
        sem_cb_user_ = user;
    }
    void SetSemaphoreExCallback(SemaphoreExCallbackFn cb, void* user) {
        sem_ex_cb_ = cb;
        sem_ex_cb_user_ = user;
    }
    uint8_t ChannelProducerMask(int32_t channel_id) const {
        for (uint32_t s = 0; s < channel_count_; ++s) {
            if (channels_[s].id == channel_id) return channels_[s].producer_mask;
        }
        return kProdNone;
    }
    uint8_t CurrentChannelProducerMask() const {
        return cur_channel_ < channel_count_ ? channels_[cur_channel_].producer_mask
                                             : static_cast<uint8_t>(kProdNone);
    }
    void SetSemFirstPageCallback(SemFirstPageFn fn, void* user) {
        sem_first_page_fn_ = fn;
        sem_first_page_user_ = user;
    }
    void SetGpuVaMapper(GpuVaToCpuFn fn, void* user) {
        gpu_va_fn_ = fn;
        gpu_va_user_ = user;
    }
    using TryParallelForFn = bool (*)(uint32_t count, uint32_t max_workers,
                                      void (*body)(uint32_t begin, uint32_t end, uint32_t wid, void* u),
                                      void* body_user, void* pctx);
    void SetTryParallelFor(TryParallelForFn fn, void* user) {
        try_pfor_fn_ = fn;
        try_pfor_user_ = user;
    }
    void SetGpuVaSpanMapper(GpuVaToSpanFn fn, void* user) {
        gpu_va_span_fn_ = fn;
        gpu_va_span_user_ = user;
    }
    void RegisterShaderCbufHints(uint64_t vs_va, uint64_t fs_va,
                                 const uint32_t need_mask[3], const uint32_t need_sizes[3][18],
                                 uint64_t gs_va = 0);
    // Lock-free SPSC producer entry called by RenderThread (c11); drained exclusively by
    // Stage1FrontEnd (c12) at BeginFrame() so cbuf_hints_ is never mutated cross-thread.
    bool EnqueueShaderCbufHints(uint64_t vs_va, uint64_t fs_va,
                                const uint32_t need_mask[3], const uint32_t need_sizes[3][18],
                                uint64_t gs_va = 0);
    uint32_t DrainShaderCbufHints();
    void RestoreMaxwell3DRegs(const uint32_t* regs, size_t count);
    void RestoreMaxwell3DShadowRegs(const uint32_t* shadow_regs, size_t count);
    // Trace snapshots: the compute engine's registers and the compute macro bank (code + bind table).
    void RestoreComputeState(const uint32_t* regs, size_t count, bool uploaded);
    void RestoreGraphicsMacros(const uint32_t* code, size_t code_words, const uint32_t* positions, size_t slots);
    void RestoreMacroDataRam(const uint32_t* words, size_t count);
    // Trace snapshots: one bound constant buffer; `stage` is Maxwell3D's (0 vertex, 2/3 tess-eval/geometry, 4 fragment).
    void RestoreConstBuffer(uint32_t stage, uint32_t slot, uint64_t va, uint32_t size, bool enabled);
    // Call before a channel's pushbuffer words: binds that channel's compute registers and macro data RAM.
    void SelectChannel(int32_t id);
    // A parked channel can resume inside another submit, even on the same channel
    // with several queued runs. Keep the fence interval with the words it covers.
    struct SubmissionStamp {
        uint32_t seq, before, after;
        uint8_t syncpt;
    };
    void SetSubmissionStamp(SubmissionStamp stamp) { submission_ = stamp; }
    SubmissionStamp CurrentSubmission() const { return submission_; }
    static constexpr uint32_t kTrackedSyncpoints = 32;
    uint8_t ResumedProducerMask(uint32_t sp) const {
        return sp < kTrackedSyncpoints ? resumed_producers_[sp] : static_cast<uint8_t>(kProdNone);
    }
    // Semaphore-ordered channels: a channel stops at a semaphore acquire that is not met yet and its remaining
    // words are parked; a release from another channel (or a guest CPU store) resumes it. Titles order work
    // across channels this way, e.g. compute jobs that must run after the pass whose output they read.
    // `force` runs whatever is still parked (frame end, or a caller that knows nothing else will arrive).
    bool HasParkedChannels() const { return parked_channels_ != 0; }
    bool CurrentChannelParked() const { return channels_[cur_channel_].suspended; }
    enum class ResumeMode { Ready, External, Watchdog, Seal };
    void ResumeParkedChannels(ResumeMode mode = ResumeMode::Ready);
    void RestoreComputeMacros(const uint32_t* code, size_t code_words, const uint32_t* positions, size_t slots);

    // Only packets change owners. The parser retains registers, channels and semaphore state.
    struct FrameArena {
        std::vector<PassBatch> passes;
        std::vector<DrawPacket> draws;
        std::vector<DrawResources> resources;
        DrawFrameArenas arenas;
        std::vector<ComputeDispatchPacket> computes;
        std::vector<GpuCopyPacket> copies;
        std::vector<uint8_t> inline_data;
        std::vector<OccSpan> spans;
        std::vector<OcclusionQueryOp> queries;
        std::vector<std::pair<uint64_t, uint64_t>> invalidations;
        std::vector<std::pair<uint64_t, uint64_t>> cpu_tex_uploads;
        std::vector<std::pair<uint64_t, uint64_t>> native_order_writes;
        TicTscPoolSnapshots tic_tsc_snaps;
        MframeStage1Data stage1_capture;
    };
    void ExchangeFrame(FrameArena& frame);
    void CaptureStateSnapshot(MframeStage1Snapshot& out) const;
    void RestoreStateSnapshot(const MframeStage1Snapshot& in);
    void SetRawPushbufCapture(bool enable) { raw_capture_armed_ = enable; }
    bool RawPushbufCaptureActive() const { return raw_capture_active_; }
    const MframeStage1Data& CapturedStage1() const {
        static const MframeStage1Data kEmpty{};
        return captured_stage1_ ? *captured_stage1_ : kEmpty;
    }
    void BeginFrame(uint32_t frame_slot = 0);
    void OnSubmitBoundary();
    void FlushDeferredCbufsNow();
    void SnapshotUnsnapshottedVbRanges();
    void SnapshotActiveTicTscPools(bool snap_tic = true, bool snap_tsc = true);
    void SetGpuTlbEpochPtr(const std::atomic<uint64_t>* ptr) {
        gpu_tlb_epoch_ptr_ = ptr;
        last_seen_tlb_epoch_ = ptr ? ptr->load(std::memory_order_acquire) : 0ull;
    }
    void ProcessPushbuffer(const uint32_t* words, size_t count, uint64_t base_gpu_va = 0, uint32_t next_hdr = 0);
    // Service a completed frame between entries, outside ParseWords and
    // parked-channel recursion. The parser is still the sole owner.
    struct Progress {
        std::atomic<bool>& pending;
        void (*service)(void*);
        void* owner;
        uint64_t service_ns = 0;
    };
    void ProcessSubmissionEntries(const uint32_t* words, size_t total_words,
                                  const uint32_t* lengths, const uint64_t* gvas,
                                  size_t gvas_size, size_t n_ent, Progress* progress = nullptr);
    void EndFrame();

    struct DiscoveredShader {
        uint32_t stage = 0; // 0=VertexA, 1=VertexB, 2=TessCtrl, 3=TessEval, 4=Geom, 5=Fragment
        uint64_t gpu_va = 0;
    };

    const std::vector<PassBatch>& Passes() const { return passes_; }
    std::vector<PassBatch>& MutablePasses() { return passes_; }
    const std::vector<DrawPacket>& Draws() const { return draws_; }
    std::vector<DrawPacket>& MutableDraws() { return draws_; }
    const std::vector<DrawResources>& DrawResourcesList() const { return draw_resources_; }
    std::vector<DrawResources>& MutableDrawResources() { return draw_resources_; }
    const DrawFrameArenas& DrawArenas() const { return draw_arenas_; }
    DrawFrameArenas& MutableDrawArenas() { return draw_arenas_; }
    const std::vector<ComputeDispatchPacket>& Computes() const { return computes_; }
    std::vector<ComputeDispatchPacket>& MutableComputes() { return computes_; }
    const std::vector<GpuCopyPacket>& GpuCopies() const { return gpu_copies_; }
    const std::vector<uint8_t>& InlineCopyData() const { return inline_copy_data_; }
    const std::vector<OccSpan>& OccSpans() const { return occ_spans_; }
    const std::vector<OcclusionQueryOp>& OccQueries() const { return occ_queries_; }
    void SetGpuWrittenFilter(const uint64_t bloom[512], bool bloom_all, uint64_t min_g, uint64_t max_e,
                             const std::pair<uint64_t, uint64_t>* ranges, size_t range_count) {
        if (bloom != nullptr) {
            std::memcpy(gpu_written_bloom_, bloom, sizeof(gpu_written_bloom_));
        } else {
            std::memset(gpu_written_bloom_, 0, sizeof(gpu_written_bloom_));
        }
        gpu_written_bloom_all_ = bloom_all;
        gpu_written_min_g_ = min_g;
        gpu_written_max_e_ = max_e;
        // Sorted starts and prefix maxima answer exact overlap and containment queries
        // even when a large buffer contains thousands of smaller ranges.
        gpu_written_ranges_.clear();
        gpu_written_ranges_.reserve(range_count);
        uint64_t furthest = 0;
        for (size_t i = 0; i < range_count; ++i) {
            if (ranges[i].second <= furthest) continue;
            furthest = ranges[i].second;
            gpu_written_ranges_.push_back(ranges[i]);
        }
        ClearCbPageCache();
    }
    bool IsGpuWrittenRange(uint64_t gva, uint64_t len) const { return IsInsideGpuWrittenSsbo(gva, len); }
    DeviceBumpBuffer* UboRingPtr() const { return ubo_ring_; }
    const Stage1FrameStats& Stats() const { return stats_; }
    const RcuBufferCache& BufferCache() const { return buffer_cache_; }
    const RcuTextureCache& TextureCache() const { return texture_cache_; }
    Mme64Interpreter& Mme64() { return mme64_; }
    const Mme64Interpreter& Mme64() const { return mme64_; }
    uint64_t ProgramRegionVa() const { return program_region_va_; }
    uint64_t TicPoolVa() const { return tic_pool_va_; }
    uint64_t BoundCbufVa(uint32_t stage, uint32_t slot) const {
        return (stage < 5 && slot < 18) ? bound_cbuf_va_[stage][slot] : 0ull;
    }
    uint32_t BoundCbufSize(uint32_t stage, uint32_t slot) const {
        return (stage < 5 && slot < 18) ? bound_cbuf_size_[stage][slot] : 0u;
    }
    const std::vector<DiscoveredShader>& DiscoveredShaders() const { return discovered_shaders_; }
    uint64_t DmaCopiesExecuted() const { return dma_copies_executed_; }
    uint64_t I2mUploadsExecuted() const { return i2m_uploads_executed_; }

    void SignalExternalSemaphore(uint64_t addr, uint32_t payload) { ReleaseSemaphore(addr, payload, false); }
    const std::vector<std::pair<uint64_t, uint64_t>>& DmaTexInvalidations() const { return dma_tex_invalidations_; }
    void ClearDmaTexInvalidations() { dma_tex_invalidations_.clear(); }
    const std::vector<std::pair<uint64_t, uint64_t>>& SwNativeOrderWrites() const { return sw_native_order_writes_; }
    void ClearSwNativeOrderWrites() { sw_native_order_writes_.clear(); }
    uint64_t DmaPitchToBlCount() const { return dma_pitch_to_bl_count_; }
    uint64_t DmaBlToBlCount() const { return dma_bl_to_bl_count_; }
    uint64_t DmaBufClearCount() const { return dma_buf_clear_count_; }

private:
    void RecordShaderVa(uint32_t stage, uint64_t va);
    void ReserveFrame();
    DrawPrefixFn draw_prefix_fn_ = nullptr;
    void* draw_prefix_user_ = nullptr;
    void WriteGuestBytes(uint64_t gva, const void* src, size_t len);
    void MarkInlineCbuf(uint64_t gva, uint64_t size);
    inline bool IsInlineCbuf(uint64_t gva) const {
        const uint32_t h = static_cast<uint32_t>(((gva >> 8) ^ (gva >> 20)) & 65535u);
        const uint64_t bits = inline_cbuf_bits_[h >> 6] | inline_cbuf_bits_prev_[h >> 6];
        return ((bits >> (h & 63u)) & 1ull) != 0ull;
    }
    bool SnapshotGuestCbuf(uint64_t gva, uint32_t sz, uint64_t* out_host_va);
    void BumpCbufFrameEpoch();
    bool GuestCbufMatchesSnapshot(uint64_t gva, uint32_t sz, uint64_t host_va) const;
    bool LookupCbufFrameCache(uint64_t gva, uint32_t sz, uint64_t* out_host_va, uint32_t* out_sz = nullptr);
    void StoreCbufFrameCache(uint64_t gva, uint64_t host_va, uint32_t sz);
    void InvalidateCbufFrameCacheRange(uint64_t gva, uint64_t size, bool mark_inline_bits);
    void InvalidateGuestCbuf(uint64_t gva, uint64_t size);
    void WriteMethod(uint32_t method, uint32_t value, uint32_t subchannel);
    [[gnu::noinline]] void WriteSwappedGuestBytes(uint64_t dst_addr, const uint8_t* src, size_t len);
    [[gnu::noinline]] void FillGuestBytes(uint64_t dst_addr, uint64_t total_bytes, uint32_t val, uint32_t comp_sz);
    void QueueMacroWord(uint32_t method, uint32_t value, uint32_t subch = 0, uint64_t param_gva = 0, bool from_indirect = false);
    void QueueMacroWords(uint32_t method, const uint32_t* values, size_t count, uint32_t subch = 0, uint64_t param_gva = 0, bool from_indirect = false);
    void FlushPendingMacro();
    bool IsMaxwell3D() const {
        return subch_class_[0] != 0u && (subch_class_[0] & 0xFFu) == 0x97u && (subch_class_[0] >> 8) < 0xC5u;
    }
    bool IsMaxwellCompute() const {
        if (subch_class_[1] != 0u && (subch_class_[1] & 0xFFu) == 0xC0u) return (subch_class_[1] >> 8) < 0xC5u;
        if (subch_class_[0] != 0u && (subch_class_[0] & 0xFFu) == 0xC0u) return (subch_class_[0] >> 8) < 0xC5u;
        return subch_class_[1] == 0u && IsMaxwell3D();
    }
    bool IsMaxwellGob() const {
        if (IsMaxwell3D()) return true;
        if (subch_class_[1] != 0u && (subch_class_[1] & 0xFFu) == 0xC0u) return (subch_class_[1] >> 8) < 0xC5u;
        if (subch_class_[4] != 0u && (subch_class_[4] & 0xFFu) == 0xB5u) return (subch_class_[4] >> 8) < 0xC5u;
        return seen_maxwell_class_ && !seen_ampere_class_;
    }
    void ExecuteMaxwellMme32(uint32_t slot, const uint32_t* params, size_t param_count);
    void UploadInlineWords(const uint32_t* words, size_t n);
    bool ExecuteIndirectMacro(uint32_t slot, const uint32_t* params, size_t param_count, uint64_t param1_gva);
    bool ExecuteIndirectCountMacro(uint32_t slot, const uint32_t* params, size_t param_count,
                                   uint64_t param4_gva, uint64_t param5_gva);
#ifndef MARIACHII_PUBLIC_BUILD
    hot::HotLoader* macro_loader_ = nullptr;
    bool stage1_hot_active_ = false;
#endif
    void ExecuteMacroSlow(uint32_t method, const uint32_t* params, size_t count, uint32_t subch,
                          uint64_t param0_gva, bool param0_indirect,
                          uint64_t param1_gva, bool param1_indirect,
                          uint64_t param4_gva = 0, bool param4_indirect = false,
                          uint64_t param5_gva = 0, bool param5_indirect = false);
    void ExecuteMacroCall(uint32_t method, const uint32_t* params, size_t param_count, uint32_t subch = 0,
                          uint64_t param0_gva = 0, bool param0_indirect = false,
                          uint64_t param1_gva = 0, bool param1_indirect = false,
                          uint64_t param4_gva = 0, bool param4_indirect = false,
                          uint64_t param5_gva = 0, bool param5_indirect = false);
    void EnqueueComputeQmd(const uint32_t qmd[64], bool force_barrier = false);
    void SignalComputeQmd(uint64_t qmd_addr, uint32_t arg, const uint32_t* preloaded_qmd = nullptr);
    void EmitDrawPacket(uint32_t vertex_count, uint32_t instance_count, bool indexed = false, uint64_t indirect_gva = 0);
    [[gnu::noinline]] void EmitDrawCbufSlow(DrawResources& res, const PassBatch& cur, uint32_t cur_draw_idx,
                                            uint64_t hk_vs, uint64_t hk_gs, uint64_t fs_va,
                                            uint32_t num_cbuf_stages, bool same_prog);
    void StartNewPass(bool clear_color, bool clear_depth = false);
    void FlushInlineUbo();
    uint64_t ActiveRt0Va(uint32_t* out_w = nullptr, uint32_t* out_h = nullptr) const;
    uint32_t ActiveRts(uint64_t out_vas[8], uint32_t* out_w = nullptr, uint32_t* out_h = nullptr) const;
    void ScaledZetaDims(uint32_t& out_zw, uint32_t& out_zh) const;
    void RecordMsaaSurface(uint64_t va, uint8_t log2_x, uint8_t log2_y);
    void LookupMsaaSurface(uint64_t va, uint8_t& out_log2_x, uint8_t& out_log2_y) const;
    void RecordRecentRtVa(uint64_t va, uint64_t end_va = 0ull);
    bool IsRecentOrPassRt(uint64_t addr) const;
    void RegisterDrawVbRanges(uint32_t draw_idx, const DrawResources& res, const DrawPacket& pkt);
    [[gnu::noinline]] void PreSnapshotOverlappingVbRangesSlow(uint64_t dst_gva, uint64_t len);
    inline void PreSnapshotOverlappingVbRanges(uint64_t dst_gva, uint64_t len) {
        if (__builtin_expect(active_vb_ranges_.empty() || len == 0ull || dst_gva < 0x100000ull, 1)) return;
        const uint64_t dst_end = (dst_gva <= UINT64_MAX - len) ? (dst_gva + len) : UINT64_MAX;
        if (__builtin_expect(dst_end <= active_vb_min_gva_ || dst_gva >= active_vb_max_end_, 1)) return;
        PreSnapshotOverlappingVbRangesSlow(dst_gva, len);
    }
    void UpdateActiveRt();
    inline void ForcePassBoundary() {
        if (!passes_.empty() &&
            (passes_.back().draw_count > 0u || passes_.back().clear_on_load ||
             passes_.back().rt_clear_mask != 0u || passes_.back().clear_depth_on_load ||
             passes_.back().clear_stencil_on_load || passes_.back().clear_rect_count > 0u)) {
            current_rt_set_hash_ = 0;
            force_pass_boundary_ = true;
            channel_rt_stale_ = true;
        }
    }
    inline void FlushActiveRt() {
        if (__builtin_expect((jit_ctx_.state_dirty_mask & kDirtyRt) != 0u, 0)) {
            jit_ctx_.state_dirty_mask &= ~kDirtyRt;
            UpdateActiveRt();
        }
    }

    DeviceBumpBuffer* ubo_ring_ = nullptr;
    uint32_t cur_ubo_slot_ = 0u;
    const std::atomic<uint64_t>* gpu_tlb_epoch_ptr_ = nullptr;
    uint64_t last_seen_tlb_epoch_ = 0ull;
    size_t desc_stride_ = 16;

    static constexpr uint16_t kDirtyVbAddr    = 1u << 0;
    static constexpr uint16_t kDirtyVp        = 1u << 1;
    static constexpr uint16_t kDirtySc        = 1u << 2;
    static constexpr uint16_t kDirtyBlend     = 1u << 3;
    static constexpr uint16_t kDirtyStencil   = 1u << 4;
    static constexpr uint16_t kDirtyVtxAttrib = 1u << 5;
    static constexpr uint16_t kDirtyRaster    = 1u << 6;
    static constexpr uint16_t kDirtyRt        = 1u << 7;
    static constexpr uint16_t kDirtyCmask     = 1u << 8;
    static constexpr uint16_t kDirtyVbStride  = 1u << 9;
    static constexpr uint16_t kDirtyVtxLayout = kDirtyVtxAttrib | kDirtyVbStride;
    static constexpr uint32_t kDirtyAll       = 0x37Fu; // intentionally excludes kDirtyRt

    uint32_t regs_[kJitRegCap]{};
    uint8_t method_needs_action_[kJitRegCap]{};
    uint16_t reg_dirty_bits_[kJitRegCap]{};
    uint16_t same_dirty_span_[kNumRegs]{};
    uint16_t pure_reg_span_[kNumRegs]{};
    uint64_t current_rt_va_ = 0;
    uint64_t current_rt_set_hash_ = 0;
    uint64_t current_zeta_va_ = 0;
    struct RecentMsaaSurface {
        uint64_t va = 0ull;
        uint8_t log2_x = 0u;
        uint8_t log2_y = 0u;
    };
    static constexpr uint32_t kRecentMsaaSlots = 64u;
    RecentMsaaSurface recent_msaa_surfaces_[kRecentMsaaSlots]{};
    uint32_t recent_msaa_next_ = 0u;
    struct RecentRtEntry {
        uint64_t va = 0ull;
        uint64_t end_va = 0ull;
        uint64_t cpu_va = 0ull;
        uint64_t cpu_end_va = 0ull;
    };
    inline uint64_t TranslateGpuToCpuVa(uint64_t gva) const {
        if (gva < 0x100000ull) return 0ull;
        const uint8_t* p = nullptr;
        if (gpu_va_span_fn_ != nullptr) {
            uint64_t contig = 0ull;
            p = gpu_va_span_fn_(gva, &contig, gpu_va_span_user_);
        } else if (gpu_va_fn_ != nullptr) {
            p = gpu_va_fn_(gva, gpu_va_user_);
        }
        if (p == nullptr) return 0ull;
        if (fastmem_base_ != nullptr && p >= fastmem_base_) {
            const uint64_t cva = static_cast<uint64_t>(p - fastmem_base_);
            return (cva >= 0x100000ull && cva < 0x4000000000ull) ? cva : 0ull;
        }
        return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(p));
    }
    static constexpr uint32_t kRecentRtSlots = 64u;
    RecentRtEntry recent_rt_vas_[kRecentRtSlots]{};
    uint32_t recent_rt_next_ = 0u;
    uint32_t last_msaa_idx_ = 0u;
    uint32_t last_recent_rt_idx_ = 0u;
    uint64_t last_vb_bloom_pg_[4]{};
    uint32_t last_vb_bloom_next_ = 0u;
    struct ActiveVbRange {
        uint64_t gva;
        uint64_t end_gva;
        uint32_t draw_idx;
        uint8_t stream; // 0..15 = VB stream, 0xFF = index buffer
        uint8_t snapped;
        uint8_t exact;  // 1 = end_gva is exact byte range; 0 = indexed VB estimate
        uint8_t ib_fmt; // 0=u8, 1=u16, 2=u32 (for lazy indexed VB sizing)
    };
    std::vector<ActiveVbRange> active_vb_ranges_;
    std::vector<uint8_t> vb_presnap_tmp_ib_;
    // Epoch-tagged member caches for SnapshotUnsnapshottedVbRanges (eliminates ~6 KiB stack zeroing
    // per mid-frame syncpoint poll and persists clean IB max-index bounds across syncpoint batches).
    struct VbDedupSlot { uint64_t gva; uint32_t want; uint32_t off; uint32_t got; uint32_t epoch; };
    struct VbIbMaxSlot { uint64_t ib_gva; uint32_t count; uint32_t max_idx; uint32_t epoch; uint8_t isz; uint8_t any; };
    struct VbCleanSlot { uint64_t gva; uint64_t end_gva; uint32_t epoch; };
    VbDedupSlot vb_dedup_tab_[512][2]{};
    uint8_t vb_dedup_rr_[512]{};
    struct VbCopyChunk {
        const uint8_t* src;
        uint32_t dst_off;
        uint32_t len;
    };
    std::vector<VbCopyChunk> vb_copy_chunks_;
    TryParallelForFn try_pfor_fn_ = nullptr;
    void* try_pfor_user_ = nullptr;
    VbIbMaxSlot vb_ib_max_cache_[1024]{};
    VbCleanSlot vb_clean_cache_[2048]{};
    struct GvaSpanSlot { uint64_t gva; const uint8_t* ptr; uint64_t contig; };
    mutable GvaSpanSlot gva_span_cache_[256]{};
    uint32_t vb_batch_epoch_ = 0u;
    uint32_t vb_ib_frame_epoch_ = 0u;
    uint32_t unsnapped_vb_cursor_ = 0u;
    uint64_t active_vb_bloom_[1024]{}; // 65536-bit 4 KiB page bloom for fast non-overlapping write rejection
    uint64_t active_vb_min_gva_ = UINT64_MAX;
    uint64_t active_vb_max_end_ = 0ull;
    uint32_t vb_write_epoch_ = 1u;
    bool channel_rt_stale_ = false;
    bool force_pass_boundary_ = false;
    uint64_t last_inline_cb_va_ = 0;
    uint32_t last_inline_cb_epoch_ = 0;
    uint32_t last_inline_cb_size_ = 0;
    uint32_t cb_inline_epoch_ = 1;
    struct CbPageCacheEntry {
        uint64_t page_va = 0;
        uint8_t* ptr = nullptr;
        bool may_ssbo = false;
    };
    CbPageCacheEntry cb_page_cache_[4]{};
    uint32_t cb_page_next_ = 0u;
    uint64_t current_cb_page_va_ = 0;
    uint8_t* current_cb_page_ptr_ = nullptr;
    bool current_cb_page_may_ssbo_ = false;
    inline void ClearCbPageCache() {
        for (auto& e : cb_page_cache_) e = {};
        current_cb_page_va_ = 0;
        current_cb_page_ptr_ = nullptr;
        current_cb_page_may_ssbo_ = false;
    }
    inline uint8_t* ResolveCbPage(uint64_t page) {
        if (__builtin_expect(page == current_cb_page_va_ && current_cb_page_ptr_ != nullptr, 1)) {
            return current_cb_page_ptr_;
        }
        for (uint32_t k = 0; k < 4u; ++k) {
            if (cb_page_cache_[k].page_va == page && cb_page_cache_[k].ptr != nullptr) {
                current_cb_page_va_ = page;
                current_cb_page_ptr_ = cb_page_cache_[k].ptr;
                current_cb_page_may_ssbo_ = cb_page_cache_[k].may_ssbo;
                return current_cb_page_ptr_;
            }
        }
        uint8_t* p = gpu_va_fn_(page, gpu_va_user_);
        const bool ssbo = MayTouchGpuWrittenSsbo(page, 4096u);
        current_cb_page_va_ = page;
        current_cb_page_ptr_ = p;
        current_cb_page_may_ssbo_ = ssbo;
        if (p != nullptr) {
            cb_page_cache_[cb_page_next_ & 3u] = {page, p, ssbo};
            ++cb_page_next_;
        }
        return p;
    }
    // Dirty-bit-driven cached draw state (recomputed ONLY when tracked regs change)
    uint64_t cached_vb_gpu_va_[kMaxVbStreams]{};
    uint32_t cached_vb_raw_stride_[kMaxVbStreams]{};
    uint16_t cached_vb_enabled_mask_ = 0;
    uint16_t cached_vb_valid_mask_ = 0;
    uint8_t cached_vb_max_s_ = 0;
    DrawRenderState ds_cache_{};
    const DrawRenderState* cur_draw_state_ = nullptr;
    bool ds_state_dirty_ = true;
    bool last_state_was_mesh_ = false;
    uint32_t bl_cache_blend_bits_ = 0;
    uint32_t st_cache_raw_[9]{}; // {flags, front[0..3], back[0..3]} to skip PackStencilAndExtraState on ref-only writes
    bool st_cache_raw_valid_ = false;
    uint32_t raster_cache_flags_ = 0;
    uint8_t raster_cache_po_mask_ = 0; // bit 0=point, 1=line, 2=fill polygon offset enable
    // Fast 1-entry MRU per-draw cbuf replay metadata (cold template payload lives at the end of Stage1FrontEnd)
    struct CbufSizePlan {
        uint32_t need;
        uint32_t snapshot;
    };
    uint32_t cbuf_ver_ = 1;
    uint32_t last_cbuf_ver_ = 0;
    uint64_t last_cbuf_vs_ = 0;
    uint64_t last_cbuf_gs_ = 0;
    uint64_t last_cbuf_fs_ = 0;
    DrawCbufBlock* last_cbuf_block_ = nullptr;
    uint64_t last_cbuf_root_va_ = 0ull;
    uint32_t last_cbuf_stages_ = 0;
    uint32_t last_cbuf_pass_idx_ = UINT32_MAX;
    uint32_t last_cbuf_guest_mask_[3]{};
    uint32_t last_cbuf_valid_mask_[3]{};
    uint32_t last_cbuf_inline_mask_[3]{};
    uint32_t last_cbuf_hint_mask_[3]{};
    uint32_t last_cbuf_def_cnt_ = 0;
    uint32_t last_cbuf_count_ = 0;
    uint32_t last_inline_count_ = 0;
    uint8_t last_cbuf_tex_slot_ = 0xFFu;
    uint8_t last_cbuf_f2i_ = 0xFFu;
    bool last_cbuf_has_root_ = false;
    bool hle_dp_skip_cached_ = true;
    uint64_t last_hle_cb_va_ = 0ull;
    uint32_t last_hle_cb_bank_ = 0u;
    inline void BindConstBufferInline(uint32_t st_idx, uint32_t v);
    [[gnu::noinline]] void BindConstBufferFast(uint32_t st_idx, uint32_t v);
    inline void WriteInlineCbufWord(uint32_t value);
    [[gnu::noinline]] void PrepareInlineCbuf(uint64_t cb_va, uint32_t cb_sz);
    inline void PrepareInlineCbufFast(uint64_t cb_va, uint32_t cb_sz) {
        const uint32_t size = cb_sz ? cb_sz : 65536u;
        if (__builtin_expect(last_inline_cb_va_ == cb_va && last_inline_cb_epoch_ == cb_inline_epoch_ &&
                             last_inline_cb_size_ >= size, 1)) {
            return;
        }
        PrepareInlineCbuf(cb_va, cb_sz);
    }
    inline bool TryFastM3dAction(uint32_t m, uint32_t v);
    [[gnu::noinline]] bool TryFastM3dActionSlow(uint32_t m, uint32_t v);
    [[gnu::noinline]] bool TryFastComputeAction(uint32_t m, uint32_t v);
    uint64_t prep_cache_va_ = 0;
    uint64_t prep_cache_end_ = 0;
    uint32_t prep_cache_mask_[5]{};
    bool prep_cache_other_overlap_ = false;
    inline void OnCbufUnbound(uint32_t st, uint32_t bit) {
        if ((prep_cache_mask_[st] & bit) != 0u) prep_cache_va_ = 0ull;
    }
    uint64_t tic_pool_va_ = 0;
    uint64_t tsc_pool_va_ = 0;
    uint64_t bound_cbuf_va_[5][18]{};   // [0]=VS/Task, [1]=FS, [2]=GS, [3]=TE/Mesh, [4]=TC
    uint32_t bound_cbuf_size_[5][18]{};
    uint64_t cbuf_host_va_[5][18]{};
    uint32_t cbuf_host_sz_[5][18]{};
    uint32_t cbuf_bound_mask_[5]{};
    // A binding spans at most two 64 KiB pages. Exact ranges confirm every hit.
    uint32_t cbuf_candidates_[128][5]{};
    inline void IndexCbuf(uint32_t stage, uint32_t slot, uint64_t gva, uint32_t size);
    struct InlineScan { uint64_t gva, size; size_t end; };
    InlineScan inline_scanned_[128]{};
    uint32_t cbuf_dirty_mask_[5]{};
    uint32_t cbuf_tracked_size_[5][18]{};
    uint32_t cbuf_is_inline_mask_[5]{};
    uint64_t last_snap_gva_ = 0;
    const uint8_t* last_snap_ptr_ = nullptr;
    uint64_t last_snap_contig_ = 0;
    struct InlineCbPtrSlot {
        uint64_t gva = 0;
        const uint8_t* ptr = nullptr;
        uint64_t contig = 0;
    };
    static constexpr size_t kInlineCbPtrCacheSlots = 64;
    InlineCbPtrSlot inline_cb_ptr_cache_[kInlineCbPtrCacheSlots]{};
    uint32_t inline_cb_ptr_next_ = 0;
    struct CbufFrameSlot {
        uint64_t gva;
        uint64_t host_va;
        uint32_t sz;
        uint32_t epoch;
        uint32_t submit_epoch;
    };
    static constexpr uint32_t kCbufActiveBuckets = 64u;
    static constexpr uint32_t kCbufActiveBucketCap = 64u;
    static constexpr uint32_t kCbufCacheSets = 4096u;
    static constexpr uint32_t kCbufCacheSlots = kCbufCacheSets * 2u; // 2-way set associative (8192 slots)
    CbufFrameSlot cbuf_frame_cache_[kCbufCacheSlots]{};
    uint16_t cbuf_active_bkt_[kCbufActiveBuckets][kCbufActiveBucketCap]{};
    uint8_t cbuf_active_cnt_[kCbufActiveBuckets]{};
    uint64_t cbuf_active_nonempty_mask_ = 0ull;
    uint64_t cbuf_active_overflow_mask_ = 0ull;
    uint32_t cbuf_frame_epoch_ = 1;
    uint32_t cbuf_submit_epoch_ = 1;
    uint32_t cbuf_frame_cache_max_sz_ = 0;
    uint64_t inline_cbuf_bits_[1024]{};      // current-frame 65536-bit bloom of inline/DMA-written cbufs
    uint64_t inline_cbuf_bits_prev_[1024]{}; // previous-frame 65536-bit bloom (2-frame decay avoids stale collisions)
    struct DeferredPage {
        uint64_t kb_mask;    // bit k = 1 KiB chunk [k*1024 .. (k+1)*1024) in this 64 KiB block has deferred cbuf
        uint16_t version;    // max draw_resources_.size() that tracked this page (1..kDrawCapacity)
        uint16_t first_draw; // min draw index that tracked this page (0..kDrawCapacity-1)
        uint16_t tag;        // (block >> 12) & 0x7FFFu, or 0xFFFFu if multiple blocks collided
        uint16_t epoch;      // matches def_page_epoch_ (avoids per-frame memset)
    };
    static_assert(sizeof(DeferredPage) == 16 && kDrawCapacity <= 65535u);
    DeferredPage deferred_pages_[4096]{};
    uint16_t def_page_epoch_ = 1u;
    void TrackDeferredCbuf(uint32_t stage, uint32_t slot, uint64_t gva, uint32_t size);
    bool MarkInlineCbufInternal(uint64_t gva, uint64_t size);
    uint32_t def_cb_pending_ = 0;
    struct ShaderCbufHint {
        uint64_t vs_va = 0;
        uint64_t gs_va = 0;
        uint64_t fs_va = 0;
        uint32_t mask[3]{0x3FFFFu, 0x3FFFFu, 0x3FFFFu};
        uint32_t sizes[3][18]{};
    };
    static constexpr size_t kCbufHintSlots = 4096;
    ShaderCbufHint cbuf_hints_[kCbufHintSlots]{};
    struct HintL1Slot {
        uint64_t vs_va = 0;
        uint64_t gs_va = 0;
        uint64_t fs_va = 0;
        const ShaderCbufHint* ptr = nullptr;
    };
    static constexpr size_t kHintL1Slots = 64;
    HintL1Slot hint_l1_[kHintL1Slots]{};
    uint64_t last_hint_vs_ = 0;
    uint64_t last_hint_gs_ = 0;
    uint64_t last_hint_fs_ = 0;
    const ShaderCbufHint* last_hint_ptr_ = nullptr;
    Mme64JitCtx jit_ctx_{};
    uint64_t program_region_va_ = 0;
    uint64_t stage1_frame_seq_ = 0;
    uint64_t last_ubo_gpu_va_ = 0;
    uint32_t last_ubo_size_ = 128;
    std::vector<DiscoveredShader> discovered_shaders_;

    // Staging scratch for inline const_buffer updates (method 0x8E4..0x8F3)
    uint32_t inline_ubo_words_[64]{};
    uint32_t inline_ubo_count_ = 0;

    // Ampere / Switch 2 inline RootTables (methods 0x141 select, 0x142 load -> banks 24..31 in cbuf 17)
    uint32_t root_tables_[8][64]{};
    uint32_t root_table_sel_ = 0;
    uint32_t root_table_off_ = 0;
    bool root_tables_loaded_ = false;
    bool root_tables_dirty_ = false;
    uint64_t root_tables_host_va_ = 0;

    std::vector<PassBatch> passes_;
    std::vector<DrawPacket> draws_;
    std::vector<DrawResources> draw_resources_;
    DrawFrameArenas draw_arenas_;
    std::vector<ComputeDispatchPacket> computes_;
    std::vector<GpuCopyPacket> gpu_copies_;
    std::vector<uint8_t> inline_copy_data_;
    std::vector<OccSpan> occ_spans_;
    std::vector<OcclusionQueryOp> occ_queries_;
    TicTscPoolSnapshots tic_tsc_snaps_;
    std::vector<uint8_t> tic_snap_scratch_;
    std::vector<uint8_t> tsc_snap_scratch_;
    uint32_t tic_snap_patched_draws_ = 0u;
    uint32_t tic_snap_patched_comps_ = 0u;
    uint32_t tsc_snap_patched_draws_ = 0u;
    uint32_t tsc_snap_patched_comps_ = 0u;
    uint16_t last_tic_snap_id_ = 0u;
    uint16_t last_tsc_snap_id_ = 0u;
    bool tic_pool_snap_needed_ = false;
    bool tsc_pool_snap_needed_ = false;
    bool tic_pool_dma_dirty_ = false;
    bool tsc_pool_dma_dirty_ = false;
    uint16_t CapturePoolSnapshot(bool is_tsc, uint64_t pool_va, uint32_t limit_reg);
    void NoteGuestWriteForTicTsc(uint64_t gva, uint64_t span);
    bool zpass_enabled_ = false;
    bool zpass_ever_set_ = false;
    bool zpass_cleared_this_frame_ = false;
    uint32_t zpass_seg_start_ = UINT32_MAX;
    uint32_t zpass_acc_first_span_ = 0u;
    // A negative bit excludes a table probe. Positive bits still require an
    // exact address (and the current frame for occlusion reports).
    struct ReportWords {
        uint64_t blocks[512]{};
        static uint32_t Bucket(uint64_t address) {
            return static_cast<uint32_t>(((address >> 8) ^ (address >> 19)) & 511u);
        }
        void Add(uint64_t address) {
            blocks[Bucket(address)] |= 1ull << ((address >> 2) & 63u);
        }
        void Clear() { std::memset(blocks, 0, sizeof(blocks)); }
        template<class Fn>
        void Visit(uint64_t address, uint32_t count, Fn fn) const {
            uint32_t i = 0;
            while (i < count) {
                const uint64_t va = address + i * 4ull;
                const uint32_t offset = (va >> 2) & 63u;
                uint64_t candidates = blocks[Bucket(va)] >> offset;
                if (count - i < 64u) candidates &= (1ull << (count - i)) - 1u;
                while (candidates) {
                    fn(i + static_cast<uint32_t>(__builtin_ctzll(candidates)));
                    candidates &= candidates - 1u;
                }
                i += 64u - offset;
            }
        }
    };
    ReportWords sem_words_, occ_words_;
    static constexpr uint32_t kOccFrameSlots = 16384u;
    struct OccFrameEntry { uint64_t addr = 0; uint32_t value = 0; uint32_t epoch = 0; };
    std::vector<OccFrameEntry> occ_frame_table_ = std::vector<OccFrameEntry>(kOccFrameSlots);
    uint32_t occ_frame_epoch_ = 1u;
    void RecordOccFrameAddr(uint64_t addr, uint32_t val) {
        if (addr == 0) return;
        for (uint32_t h = static_cast<uint32_t>((addr >> 2) * 2654435761ull) & (kOccFrameSlots - 1u), p = 0; p < 64u; ++p) {
            auto& e = occ_frame_table_[(h + p) & (kOccFrameSlots - 1u)];
            if (e.epoch != occ_frame_epoch_ || e.addr == addr) {
                occ_words_.Add(addr);
                e.addr = addr; e.value = val; e.epoch = occ_frame_epoch_; return;
            }
        }
    }
    bool LookupOccFrameAddr(uint64_t addr, uint32_t* out) const {
        for (uint32_t h = static_cast<uint32_t>((addr >> 2) * 2654435761ull) & (kOccFrameSlots - 1u), p = 0; p < 64u; ++p) {
            const auto& e = occ_frame_table_[(h + p) & (kOccFrameSlots - 1u)];
            if (e.epoch != occ_frame_epoch_) return false;
            if (e.addr == addr) { *out = e.value; return true; }
        }
        return false;
    }
    void FlushOpenOccSpan() {
        const uint32_t cur_d = static_cast<uint32_t>(draws_.size());
        if (zpass_seg_start_ < cur_d) {
            occ_spans_.push_back({zpass_seg_start_, cur_d - zpass_seg_start_});
        }
        zpass_seg_start_ = UINT32_MAX;
    }
    uint64_t gpu_written_bloom_[512]{};
    bool gpu_written_bloom_all_ = false;
    uint64_t gpu_written_min_g_ = 0;
    uint64_t gpu_written_max_e_ = 0;
    std::vector<std::pair<uint64_t, uint64_t>> gpu_written_ranges_;
    bool MayTouchGpuWrittenSsbo(uint64_t gva, uint64_t len) const {
        if (gpu_written_ranges_.empty() || len == 0 || gva < 0x100000ull) return false;
        const uint64_t end = gva + len;
        if (end <= gpu_written_min_g_ || gva >= gpu_written_max_e_) return false;
        if (!gpu_written_bloom_all_) {
            bool bloom_hit = false;
            for (uint64_t pg = gva & ~0xFFFFull; pg < end; pg += 0x10000ull) {
                const uint32_t h1 = static_cast<uint32_t>(((pg >> 16) ^ (pg >> 28)) & 32767u);
                if (((gpu_written_bloom_[h1 >> 6] >> (h1 & 63u)) & 1ull) == 0ull) continue;
                const uint32_t h2 = static_cast<uint32_t>(((pg >> 12) * 2654435761ull) >> 17) & 32767u;
                if (((gpu_written_bloom_[h2 >> 6] >> (h2 & 63u)) & 1ull) != 0ull) {
                    bloom_hit = true;
                    break;
                }
            }
            if (!bloom_hit) return false;
        }
        // Exact sorted range check eliminates 100% of 64 KiB page false positives!
        size_t lo = 0, hi = gpu_written_ranges_.size();
        while (lo < hi) {
            const size_t mid = (lo + hi) >> 1;
            if (gpu_written_ranges_[mid].first < end) lo = mid + 1u;
            else hi = mid;
        }
        return lo != 0 && gpu_written_ranges_[lo - 1].second > gva;
    }
    bool IsInsideGpuWrittenSsbo(uint64_t gva, uint64_t len) const {
        if (gpu_written_ranges_.empty() || len == 0 || gva < 0x100000ull) return false;
        const uint64_t end = gva + len;
        if (gva < gpu_written_min_g_ || end > gpu_written_max_e_) return false;
        if (!gpu_written_bloom_all_) {
            const uint64_t pg = gva & ~0xFFFFull;
            const uint32_t h1 = static_cast<uint32_t>(((pg >> 16) ^ (pg >> 28)) & 32767u);
            if (((gpu_written_bloom_[h1 >> 6] >> (h1 & 63u)) & 1ull) == 0ull) return false;
            const uint32_t h2 = static_cast<uint32_t>(((pg >> 12) * 2654435761ull) >> 17) & 32767u;
            if (((gpu_written_bloom_[h2 >> 6] >> (h2 & 63u)) & 1ull) == 0ull) return false;
        }
        size_t lo = 0, hi = gpu_written_ranges_.size();
        while (lo < hi) {
            const size_t mid = (lo + hi) >> 1;
            if (gpu_written_ranges_[mid].first <= gva) lo = mid + 1u;
            else hi = mid;
        }
        return lo != 0 && gpu_written_ranges_[lo - 1].second >= end;
    }
    uint32_t CurrentBeforePassIndex() {
        FlushActiveRt();
        uint32_t bp = static_cast<uint32_t>(passes_.size());
        if (!passes_.empty() && passes_.back().draw_count == 0u &&
            passes_.back().rt_clear_mask == 0u && !passes_.back().clear_on_load &&
            !passes_.back().clear_depth_on_load && !passes_.back().clear_stencil_on_load &&
            passes_.back().clear_rect_count == 0u) {
            bp = static_cast<uint32_t>(passes_.size() - 1u);
        }
        return bp;
    }
    bool RecordInlineSsboWrite(uint64_t dst_gva, const void* data, size_t len) {
        if (len == 0 || data == nullptr || inline_copy_data_.size() + len > 4u * 1024u * 1024u) return false;
        const uint32_t bp = CurrentBeforePassIndex();
        const uint32_t bc = static_cast<uint32_t>(computes_.size());
        const auto* bytes = static_cast<const uint8_t*>(data);
        if (!gpu_copies_.empty()) {
            auto& back = gpu_copies_.back();
            if (back.kind == GpuCopyKind::InlineBufferWrite &&
                back.before_pass_index == bp && back.before_compute_index == bc &&
                back.dst_va + back.copy_bytes == dst_gva &&
                back.src_va + back.copy_bytes == inline_copy_data_.size() &&
                back.copy_bytes + len <= 65536u) {
                inline_copy_data_.insert(inline_copy_data_.end(), bytes, bytes + len);
                back.copy_bytes += static_cast<uint32_t>(len);
                ForcePassBoundary();
                return true;
            }
        }
        if (gpu_copies_.size() >= 16384u) return false;
        GpuCopyPacket gp{};
        gp.before_pass_index = bp;
        gp.before_compute_index = bc;
        gp.kind = GpuCopyKind::InlineBufferWrite;
        gp.src_va = inline_copy_data_.size();
        gp.dst_va = dst_gva;
        gp.copy_bytes = static_cast<uint32_t>(len);
        inline_copy_data_.insert(inline_copy_data_.end(), bytes, bytes + len);
        gpu_copies_.push_back(gp);
        MarkComputeBarrier(7u);
        ForcePassBoundary();
        return true;
    }
    Stage1FrameStats stats_{};
    uint64_t frame_parse_ns_ = 0;

    RcuBufferCache buffer_cache_{};
    RcuTextureCache texture_cache_{};
    Mme64Interpreter mme64_{};
    Mme64Jit mme64_jit_{};
    std::vector<uint32_t> mme_code_ram_;
    uint32_t mme_positions_[256]{};
    uint32_t mme_write_offset_ = 0;
    uint32_t mme_bind_ptr_ = 0;
    bool mme_dirty_ = false;
    // Subchannel 1 (KeplerCompute / AmpereCompute) MME64 macro bank & QMD state
    Mme64Interpreter compute_mme64_{};
    Mme64Jit compute_mme64_jit_{};
    Mme64JitCtx compute_jit_ctx_{};
    // The 3D macro bank compiled against the compute engine's registers (see ExecuteMacroCall).
    Mme64Interpreter compute_on3d_mme64_{};
    Mme64Jit compute_on3d_mme64_jit_{};
    bool compute_on3d_dirty_ = false;
    uint8_t compute_method_needs_action_[0x800]{};
    std::vector<uint32_t> compute_mme_code_ram_;
    uint32_t compute_mme_positions_[256]{};
    uint32_t compute_mme_write_offset_ = 0;
    uint32_t compute_mme_bind_ptr_ = 0;
    bool compute_mme_dirty_ = false;
    uint32_t compute_tex_cb_index_ = 2u;
    struct UploadState {
        uint32_t line_len = 0;
        uint32_t line_count = 0;
        uint64_t dst_addr = 0;
        uint32_t dst_pitch = 0;
        uint32_t cur_line = 0;
        uint32_t line_off = 0;
        uint8_t* cached_dst = nullptr;
        uint64_t cached_contig = 0;
        bool linear = false;
        bool active = false;
        bool inv_sent = false;
        bool may_hit_ssbo = false;
    };
    // Full per-channel GPU engine state: each /dev/nvhost-gpu queue maintains its own 3D, compute,
    // 2D, DMA, I2M, subchannel binding, constant-buffer binding, pool VA, shadow-RAM, and macro
    // data-RAM state so secondary 3D queues never clobber the primary rendering channel.
    struct ChannelState {
        int32_t id = 0;
        // Pusher state that follows the channel: a method header split across entries, a macro call still
        // collecting parameters, the puller's semaphore registers, and work parked behind an unmet acquire.
        uint32_t rem_words = 0, rem_mode = 0, rem_method = 0, rem_subch = 0;
        uint32_t pend_method = 0, pend_subch = 0;
        uint64_t pend_p0_gva = 0;
        bool pend_p0_indirect = false;
        uint64_t pend_p1_gva = 0;
        bool pend_p1_indirect = false;
        std::vector<uint32_t> pend_words;
        uint64_t sem_addr = 0;
        uint32_t sem_payload = 0;
        uint64_t amp_sem_addr = 0;
        uint64_t amp_sem_payload = 0;
        bool wfi_pending = false;
        bool suspended = false, running = false;
        uint8_t producer_mask = kProdNone;
        uint64_t acq_addr = 0;
        uint32_t acq_op = 0;
        uint64_t acq_value = 0;
        bool acq_is_64b = false;
        uint64_t cpu_poll_generation = 0;
        struct Run {
            size_t first, count;
            uint64_t base_gpu_va;
            SubmissionStamp submission;
        };
        std::vector<uint32_t> parked;
        std::vector<Run> parked_runs;
        size_t parked_next = 0;
        bool compute_uploaded = false; // this channel wrote the compute engine's macro code or bind pointer
        bool rt_dirty = false;
        uint32_t subch_class[8]{};
        uint32_t regs[kNumRegs]{};
        uint32_t shadow_regs[kNumRegs]{};
        uint8_t shadow_saved[kNumRegs]{};
        uint32_t shadow_dirty_cnt = 0;
        uint32_t shadow_ram_mode = 1u;
        uint64_t zeta_va = 0;
        uint64_t tic_pool_va = 0;
        uint64_t tsc_pool_va = 0;
        uint64_t program_region_va = 0;
        uint64_t bound_cbuf_va[5][18]{};
        uint32_t bound_cbuf_size[5][18]{};
        uint32_t cbuf_bound_mask[5]{};
        uint32_t root_tables[8][64]{};
        uint32_t root_table_sel = 0;
        uint32_t root_table_off = 0;
        bool root_tables_loaded = false;
        uint64_t dma_sem_addr = 0;
        uint32_t dma_sem_payload = 0;
        uint64_t dma_src_addr = 0;
        uint64_t dma_dst_addr = 0;
        uint32_t dma_pitch_in = 0;
        uint32_t dma_pitch_out = 0;
        uint32_t dma_line_len = 0;
        uint32_t dma_line_count = 0;
        uint32_t dma_remap[3]{};
        uint32_t dma_dst_params[6]{};
        uint32_t dma_src_params[6]{};
        uint32_t fermi2d_regs[0x258]{};
        UploadState upload[8]{};
        uint32_t mme_write_offset = 0;
        uint32_t mme_bind_ptr = 0;
        uint32_t compute_mme_write_offset = 0;
        uint32_t compute_tex_cb_index = 2u;
        uint32_t compute_mme_bind_ptr = 0;
        uint32_t compute_regs[0x800]{};
        uint32_t dram[Mme64Interpreter::kDataRamWords]{};
    };
    uint64_t last_mme_bank_hash_ = 0;
    static constexpr uint32_t kMaxChannels = 16;
    SubmissionStamp submission_{};
    uint8_t resumed_producers_[kTrackedSyncpoints]{};
    std::vector<ChannelState> channels_ = std::vector<ChannelState>(kMaxChannels);
    uint32_t channel_count_ = 1;
    uint32_t cur_channel_ = 0;
    uint32_t* compute_regs_ = channels_[0].compute_regs;
    void BindChannel();
    void SwitchChannel(uint32_t slot);
    size_t ParseWords(const uint32_t* words, size_t count, uint64_t base_gpu_va, uint32_t next_hdr = 0);
    void ParkWords(ChannelState& ch, const uint32_t* words, size_t count, uint64_t base_gpu_va);
    static uint32_t ReduceSemaphoreValue(uint32_t op, bool is_signed, uint32_t cur, uint32_t payload);
    static uint64_t ReduceSemaphoreValue64(uint32_t op, bool is_signed, uint64_t cur, uint64_t payload);
    static uint32_t MapHostDmaReductionOp(uint32_t host_op);
    void ReleaseSemaphore(uint64_t addr, uint32_t payload, bool long_report,
                          ReleasePoint point = ReleasePoint::Completion);
    void ReleaseSemaphore64(uint64_t addr, uint64_t payload, bool long_report,
                            ReleasePoint point = ReleasePoint::Completion);
    void ExecuteAmpereSemExecute(uint32_t value);
    void ExecuteReportSemaphore(uint32_t addr_hi, uint32_t addr_lo, uint32_t payload,
                                uint32_t report_d, bool is_3d);
    bool SemaphoreWord(uint64_t addr, uint32_t* out) const; // last released value, else guest memory
    bool AcquireMet(uint64_t addr, uint32_t op, uint64_t value, uint8_t* out_prod_mask = nullptr,
                    uint64_t* cpu_poll_generation = nullptr, bool is_64b = false) const;
    bool IsGpuReleasedSemaphore(uint64_t addr) const;
    void MarkExternalUnmetSemaphore(uint64_t addr);
    struct SemEntry {
        uint64_t addr = 0;
        uint32_t value = 0;
        uint8_t flags = 0; // bit 0: released by a GPU channel; bit 1: external/CPU-only acquire forced at EndFrame
        uint8_t producer_mask = kProdNone;
    };
    static constexpr uint32_t kSemSlots = 8192;
    std::vector<SemEntry> sem_table_ = std::vector<SemEntry>(kSemSlots); // GPU-released values (large enough for 700+ queries/frame)
    uint32_t sem_table_used_ = 0;
    uint32_t shadow_regs_[kJitRegCap]{};
    uint8_t shadow_saved_[kJitRegCap]{};
    uint8_t shadow_excluded_[kJitRegCap]{}; // non-state trigger/FIFO/multiplexed-bind methods excluded from shadow RAM
    uint8_t all_action_table_[kJitRegCap]{}; // all-1s table swapped into jit_ctx_.fast_action during PASSTHROUGH/REPLAY
    uint32_t shadow_dirty_cnt_ = 0;
    uint16_t shadow_blk_cnt_[64]{};
    uint64_t shadow_saved_blk_mask_ = 0ull;
    uint32_t shadow_ram_mode_ = 1u; // 0=TRACK, 1=TRACK_WITH_FILTER, 2=PASSTHROUGH, 3=REPLAY
    bool shadow_ram_special_ = false;
    bool shadow_active_ = false;
    inline void UpdateShadowActive() {
        shadow_active_ = shadow_ram_special_ || (shadow_dirty_cnt_ != 0u);
    }
    inline void RebuildShadowBlkMask() {
        std::memset(shadow_blk_cnt_, 0, sizeof(shadow_blk_cnt_));
        shadow_saved_blk_mask_ = 0ull;
        if (shadow_dirty_cnt_ != 0u) {
            for (size_t m = 0x80u; m < kNumRegs; ++m) {
                if (shadow_saved_[m]) {
                    const uint32_t b = static_cast<uint32_t>(m) >> 6;
                    if (shadow_blk_cnt_[b]++ == 0u) shadow_saved_blk_mask_ |= (1ull << b);
                }
            }
        }
        UpdateShadowActive();
    }
    inline void SetShadowRamMode(uint32_t mode) {
        const uint32_t m = mode & 3u;
        if (__builtin_expect(m == shadow_ram_mode_, 1)) return;
        shadow_ram_mode_ = m;
        jit_ctx_.shadow_ram_mode_plus1 = m + 1u;
        shadow_ram_special_ = (shadow_ram_mode_ >= 2u);
        jit_ctx_.fast_action = shadow_ram_special_ ? all_action_table_ : method_needs_action_;
        UpdateShadowActive();
    }
    inline void ClearShadowSavedFlags() {
        for (size_t m = 0x80u; m < kNumRegs; ++m) {
            if (shadow_saved_[m]) {
                shadow_saved_[m] = 0u;
                method_needs_action_[m] &= ~static_cast<uint8_t>(2u);
            }
        }
        shadow_dirty_cnt_ = 0;
        std::memset(shadow_blk_cnt_, 0, sizeof(shadow_blk_cnt_));
        shadow_saved_blk_mask_ = 0ull;
        UpdateShadowActive();
    }
    inline void ApplyShadowRam(uint32_t method, uint32_t& value) {
        if (shadow_excluded_[method]) return;
        if (shadow_ram_mode_ == 2u) {
            if (!shadow_saved_[method]) {
                shadow_regs_[method] = regs_[method];
                shadow_saved_[method] = 1u;
                method_needs_action_[method] |= 2u;
                ++shadow_dirty_cnt_;
                const uint32_t b = method >> 6;
                if (b < 64u && shadow_blk_cnt_[b]++ == 0u) shadow_saved_blk_mask_ |= (1ull << b);
                shadow_active_ = true;
            }
        } else if (shadow_ram_mode_ == 3u) {
            if (shadow_saved_[method]) {
                value = shadow_regs_[method];
                shadow_saved_[method] = 0u;
                method_needs_action_[method] &= ~static_cast<uint8_t>(2u);
                --shadow_dirty_cnt_;
                const uint32_t b = method >> 6;
                if (b < 64u && shadow_blk_cnt_[b] > 0u && --shadow_blk_cnt_[b] == 0u) {
                    shadow_saved_blk_mask_ &= ~(1ull << b);
                }
                UpdateShadowActive();
            } else {
                value = regs_[method];
            }
        } else if (shadow_saved_[method]) {
            shadow_saved_[method] = 0u;
            method_needs_action_[method] &= ~static_cast<uint8_t>(2u);
            --shadow_dirty_cnt_;
            const uint32_t b = method >> 6;
            if (b < 64u && shadow_blk_cnt_[b] > 0u && --shadow_blk_cnt_[b] == 0u) {
                shadow_saved_blk_mask_ &= ~(1ull << b);
            }
            UpdateShadowActive();
        }
    }
    static_assert(kMaxChannels <= 32);
    uint32_t parked_channels_ = 0; // bit per channel with queued runs
    uint64_t report_generation_ = 1;
    uint32_t forced_acquires_ = 0;
    uint32_t parse_depth_ = 0;
    bool suspend_now_ = false;   // the current channel hit an unmet acquire: stop at the next header
    bool resume_pending_ = false; // a semaphore was released while channels are parked
    struct QmdSchedEntry {
        uint64_t addr = 0;
        int32_t deps = 0;
        int32_t deferred = 0;
        bool loaded = false;
        bool scheduled = false;
        bool completed = false;
        bool waited_on_dep = false;
    };
    bool compute_barrier_pending_ = true;
    uint8_t compute_barrier_reason_ = 0u; // 0=frame/ch, 1=wfi, 2=inv_sh, 3=inv_tex, 4=sem, 5=puller, 6=draw/clr, 7=copy, 8=qmd_dep
    uint32_t prof_csbar_cnt_[10]{};
    void MarkComputeBarrier(uint8_t reason) {
        if (!compute_barrier_pending_) compute_barrier_reason_ = reason;
        compute_barrier_pending_ = true;
    }
    QmdSchedEntry qmd_sched_[4096]{};
    uint32_t qmd_sched_used_ = 0;
    // In-order SetObject, Puller semaphores, MaxwellDMA (subch 4 / class 0xB5), and per-subchannel I2M uploads (0x60..0x6D)
    uint32_t subch_class_[8]{};
    uint64_t pull_sem_addr_ = 0;
    uint32_t pull_sem_payload_ = 0;
    uint64_t amp_sem_addr_ = 0;
    uint64_t amp_sem_payload_ = 0;
    bool wfi_pending_ = false;
    uint64_t dma_sem_addr_ = 0;
    uint32_t dma_sem_payload_ = 0;
    uint64_t dma_src_addr_ = 0;
    uint64_t dma_dst_addr_ = 0;
    uint32_t dma_pitch_in_ = 0;
    uint32_t dma_pitch_out_ = 0;
    uint32_t dma_line_len_ = 0;
    uint32_t dma_line_count_ = 0;
    uint32_t dma_remap_[3]{};
    uint32_t dma_dst_params_[6]{};
    uint32_t dma_src_params_[6]{};
    uint64_t dma_copies_executed_ = 0;
    uint64_t dma_pitch_to_bl_count_ = 0;
    uint64_t dma_bl_to_bl_count_ = 0;
    uint64_t dma_buf_clear_count_ = 0;
    uint32_t fermi2d_regs_[0x258]{};
    uint64_t fermi2d_blits_executed_ = 0;
    std::vector<std::pair<uint64_t, uint64_t>> dma_tex_invalidations_;
    std::vector<std::pair<uint64_t, uint64_t>> dma_cpu_tex_uploads_;
    std::vector<std::pair<uint64_t, uint64_t>> sw_native_order_writes_;
    bool seen_maxwell_class_ = false;
    bool seen_ampere_class_ = false;
    std::vector<uint8_t> dma_scratch_src_;
    std::vector<uint8_t> dma_scratch_dst_;
    std::vector<uint8_t> dma_scratch_mid_;
    std::vector<uint8_t> dma_scratch_lin_;
    uint64_t i2m_uploads_executed_ = 0;
    UploadState upload_[8]{};
    uint32_t pending_macro_method_ = 0;
    uint32_t pending_macro_subch_ = 0;
    uint32_t pending_macro_buf_[4096]{};
    uint32_t pending_macro_count_ = 0;
    uint64_t pending_macro_p0_gva_ = 0;
    uint64_t pending_macro_p1_gva_ = 0;
    uint64_t pending_macro_p4_gva_ = 0;
    uint64_t pending_macro_p5_gva_ = 0;
    bool pending_macro_p0_indirect_ = false;
    bool pending_macro_p1_indirect_ = false;
    bool pending_macro_p4_indirect_ = false;
    bool pending_macro_p5_indirect_ = false;
    uint64_t pending_indirect_gva_ = 0;
    uint64_t pending_fifo_indirect_gva_ = 0;
    uint64_t pending_fifo_indirect_count_gva_ = 0;
    uint64_t pending_indirect_count_gva_ = 0;
    uint32_t pending_indirect_max_draws_ = 1;
    uint32_t pending_indirect_stride_ = 0;
    uint8_t pending_indirect_kind_ = 0; // 1=DrawArraysIndirect, 2=DrawIndexedIndirect, 4=DrawMeshTasksIndirect, 5=MultiDrawIndexedIndirectCount, 6=MultiDrawIndirectCount
    uint32_t cur_macro_method_ = 0;
    uint32_t cur_macro_params_[6]{};
#ifndef MARIACHII_PUBLIC_BUILD
    uint32_t mme_dma_gw_logs_ = 0;
#endif
    bool pass_cap_warned_ = false;
    uint64_t comp_ind_gvas_[64]{};
    uint32_t comp_ind_next_ = 0;
    int32_t pending_indirect_bv_hint_ = 0;
    uint32_t pending_hle_cb_bank_ = 0;
    uint32_t pending_hle_bv_off_ = UINT32_MAX;
    uint32_t pending_hle_bi_off_ = UINT32_MAX;
    uint8_t mme_indirect_kind_[256]{}; // 0=unknown, 1=DrawArraysIndirect, 2=DrawIndexedIndirect, 3=other
    int16_t mme_indirect_bv_delta_[256]{};
    int16_t mme_indirect_bi_delta_[256]{};
    uint32_t rem_words_ = 0;
    uint32_t rem_mode_ = 0;
    uint32_t rem_method_ = 0;
    uint32_t rem_subch_ = 0;
    uint32_t cur_instance_idx_ = 0;
    bool cur_draw_subsequent_ = false;
    bool rcu_dirty_ = false;
    SemaphoreCallbackFn sem_cb_ = nullptr;
    void* sem_cb_user_ = nullptr;
    SemaphoreExCallbackFn sem_ex_cb_ = nullptr;
    void* sem_ex_cb_user_ = nullptr;
    SemFirstPageFn sem_first_page_fn_ = nullptr;
    void* sem_first_page_user_ = nullptr;
    GpuVaToCpuFn gpu_va_fn_ = nullptr;
    void* gpu_va_user_ = nullptr;
    GpuVaToSpanFn gpu_va_span_fn_ = nullptr;
    void* gpu_va_span_user_ = nullptr;
    Progress* active_progress_ = nullptr;
    struct DebugControlState* dbg_state_ = nullptr;
    bool prof_frame_ = false;
    bool prof_next_frame_ = false;
    uint32_t prof_pb_calls_ = 0;
    uint32_t prof_polls_ = 0, prof_fast_polls_ = 0;
    uint64_t prof_macro_ns_ = 0;
    uint64_t prof_macro_slot_ns_[256]{};
    uint32_t prof_macro_slot_cnt_[256]{};
    uint32_t prof_linear_calls_ = 0;
    uint64_t prof_emit_draw_ns_ = 0;
    uint64_t prof_emit_cbuf_ns_ = 0;
    uint64_t prof_snap_ns_ = 0;
    uint32_t prof_snap_cnt_ = 0;
    uint64_t prof_snap_bytes_ = 0;
    uint32_t prof_mesh_draws_ = 0;
    uint32_t prof_hint_hits_ = 0;
    uint32_t prof_hint_misses_ = 0;
    uint64_t prof_cb_inline_ns_ = 0;
    uint32_t prof_cb_noop_ = 0;
    uint64_t prof_qmd_ns_ = 0;
    uint32_t prof_qmd_cnt_ = 0;
    uint64_t prof_wm_ns_ = 0;
    uint32_t prof_wm_calls_ = 0;
    uint32_t prof_cbuf_cache_bumps_ = 0;
    uint64_t prof_cbuf_match_ns_ = 0;
    uint32_t prof_shadow_macro_calls_ = 0;
    uint64_t prof_tic_snap_ns_ = 0;
    uint32_t prof_tic_snap_cnt_ = 0;
    uint64_t prof_vb_snap_ns_ = 0;
    uint32_t prof_vb_snap_cnt_ = 0;
    uint64_t prof_vb_snap_bytes_ = 0;
    uint64_t last_dirty_cb_page_va_ = UINT64_MAX;
    uint32_t last_dirty_cb_epoch_ = 0;
    uint8_t* dirty_pages_ = nullptr;
    const uint8_t* dirty_pages_next_ = nullptr;
    const uint8_t* dirty_pages_prev_ = nullptr;
    std::atomic<uint8_t*>* dirty_pages_ptr_ = nullptr;
    const uint8_t* fastmem_base_ = nullptr;
    inline uint8_t* ActiveDirtyPages() const {
        return (dirty_pages_ptr_ != nullptr) ? dirty_pages_ptr_->load(std::memory_order_acquire) : dirty_pages_;
    }
    inline bool HasDirtyPageTracking() const {
        return ActiveDirtyPages() != nullptr && fastmem_base_ != nullptr;
    }
    inline bool IsHostRangeDirty(const uint8_t* ptr, size_t len, bool include_prev) const {
        const uint8_t* dp0 = ActiveDirtyPages();
        if (dp0 == nullptr || fastmem_base_ == nullptr || ptr == nullptr || len == 0u) return true;
        if (ptr < fastmem_base_) return true;
        const uint64_t cva = static_cast<uint64_t>(ptr - fastmem_base_);
        if (cva >= 0x4000000000ull) return true;
        const uint64_t end_va = cva + static_cast<uint64_t>(len) - 1ull;
        const uint64_t s0 = cva >> cpu::kDirtyPageShift;
        const uint64_t s1 = end_va >> cpu::kDirtyPageShift;
        const uint8_t* dp1 = dirty_pages_next_;
        const uint8_t* dp2 = include_prev ? dirty_pages_prev_ : nullptr;
        for (uint64_t s = s0; s <= s1; ++s) {
            const uint32_t idx = static_cast<uint32_t>(s & cpu::kDirtyPageMask);
            uint8_t v = __atomic_load_n(&dp0[idx], __ATOMIC_RELAXED);
            if (dp1 != nullptr) v |= __atomic_load_n(&dp1[idx], __ATOMIC_RELAXED);
            if (dp2 != nullptr) v |= __atomic_load_n(&dp2[idx], __ATOMIC_RELAXED);
            if (v != 0u) return true;
        }
        return false;
    }
    inline bool IsGvaRangeDirty(uint64_t gva, uint64_t len, bool include_prev) const {
        if (!HasDirtyPageTracking() || len == 0ull || gva < 0x100000ull) return true;
        if (gpu_va_span_fn_ != nullptr) {
            uint64_t done = 0ull;
            while (done < len) {
                const uint64_t cur = gva + done;
                const uint32_t sc = static_cast<uint32_t>(((cur >> 12) ^ (cur >> 22)) & 255u);
                const auto& ce = gva_span_cache_[sc];
                const uint8_t* p = nullptr;
                uint64_t contig = 0ull;
                if (ce.ptr != nullptr && cur >= ce.gva && cur < ce.gva + ce.contig) {
                    const uint64_t off = cur - ce.gva;
                    p = ce.ptr + off;
                    contig = ce.contig - off;
                } else {
                    p = gpu_va_span_fn_(cur, &contig, gpu_va_span_user_);
                    if (p != nullptr && contig > 0ull) {
                        gva_span_cache_[sc] = {cur, p, contig};
                    }
                }
                if (!p || contig == 0ull) return true;
                const uint64_t take = (len - done < contig) ? (len - done) : contig;
                if (IsHostRangeDirty(p, static_cast<size_t>(take), include_prev)) return true;
                done += take;
            }
            return false;
        }
        return true;
    }
    inline void MarkDirtyHostPtr(const uint8_t* dst, size_t len) const {
        uint8_t* dp = ActiveDirtyPages();
        if (dp != nullptr && fastmem_base_ != nullptr && dst >= fastmem_base_) {
            const uint64_t cva = static_cast<uint64_t>(dst - fastmem_base_);
            if (cva < 0x4000000000ull) {
                cpu::MarkGuestDirtyPages(dp, cva, len);
            }
        }
    }

public:
    void SetDebugState(struct DebugControlState* dbg) { dbg_state_ = dbg; }
    void SetDirtyPageTable(uint8_t* dirty_pages, const uint8_t* fastmem_base,
                           const uint8_t* dirty_pages_next = nullptr,
                           const uint8_t* dirty_pages_prev = nullptr) {
        dirty_pages_ = dirty_pages;
        dirty_pages_next_ = dirty_pages_next;
        dirty_pages_prev_ = dirty_pages_prev;
        fastmem_base_ = fastmem_base;
    }
    void SetDirtyPageTablePtr(std::atomic<uint8_t*>* dirty_pages_ptr, const uint8_t* fastmem_base) {
        dirty_pages_ptr_ = dirty_pages_ptr;
        fastmem_base_ = fastmem_base;
    }
    void AddParseNs(uint64_t ns) { frame_parse_ns_ += ns; }
private:
    void RecordRawPushbuf(int32_t channel_id, const uint32_t* words, size_t count,
                          uint64_t base_gpu_va, uint32_t next_hdr);
    void NoteRawCaptureReadRange(uint64_t gva, uint64_t bytes) const;
    bool raw_capture_armed_ = false;
    bool raw_capture_active_ = false;
    size_t raw_capture_words_ = 0u;
    mutable std::unique_ptr<MframeStage1Data> captured_stage1_;

    // Lock-free SPSC queue for c11 -> c12 shader cbuf hint publication (drained in BeginFrame).
    struct QueuedCbufHint {
        uint64_t vs_va = 0;
        uint64_t fs_va = 0;
        uint64_t gs_va = 0;
        uint32_t need_mask[3]{};
        uint32_t need_sizes[3][18]{};
    };
    static constexpr uint32_t kHintQueueCap = 256u; // power of 2
    QueuedCbufHint hint_queue_[kHintQueueCap]{};
    alignas(64) std::atomic<uint32_t> hint_q_head_{0u};
    alignas(64) std::atomic<uint32_t> hint_q_tail_{0u};

    // Cold 1-entry MRU cbuf template payload placed after jit_ctx_ so hot parser state
    // (regs_, cached_vb_*, ds_cache_, bound_cbuf_va_, cbuf_dirty_mask_, jit_ctx_) stays compact in L1D.
    // Owned exclusively by Stage1FrontEnd; draws receive immutable copies in draw_arenas_.
    DrawCbufEntry last_cbuf_entries_[54]{};
    CbufSizePlan last_cbuf_sizes_[54]{};
    uint8_t last_cbuf_slot_idx_[3][18]{};
    uint8_t last_inline_indices_[54]{};
};

} // namespace mariachii::gpu
