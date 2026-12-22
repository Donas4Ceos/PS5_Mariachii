// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace mariachii::timeline {

// One row per VI present. Timestamps are platform::NowNs() except for raw
// device ticks. The column names are embedded in the little-endian export.
#define MARIACHII_FRAME_COLUMNS(X) \
    X(Seq) X(PaceEnd) X(Request) X(Enqueue) X(SwapWord) X(SwapInterval) X(GuestHz) \
    X(GuestWake) X(GuestExit) X(GuestJitNs) X(GuestSchedWaitNs) X(Snapshot) X(PresentStart) X(CpuDone) \
    X(FirstGpfifo) X(LastGpfifo) X(FirstQueued) X(LastQueued) X(NumGpfifo) \
    X(ParseBegin) X(ParseEnd) X(ParseNs) X(SealBegin) X(SealEnd) X(QueueWaitMaxNs) \
    X(ParkedSubmissions) X(ForcedResumes) X(ExtraChannelSubmissions) \
    X(ExternalResumes) X(WatchdogResumes) X(SealResumes) \
    X(PrefixDraws) X(PrefixPipelines) X(PrefixGeometry) X(PrefixConstants) X(PrefixNs) X(VertexCheckNs) X(IndexScannedBytes) X(IndexReusedBytes) X(IndexRanges) X(IndexCheckNs) \
    X(Ch0Id) X(Ch0Count) X(Ch0ParseNs) X(Ch0FirstFence) X(Ch0LastFence) X(Ch0Parked) \
    X(Ch1Id) X(Ch1Count) X(Ch1ParseNs) X(Ch1FirstFence) X(Ch1LastFence) X(Ch1Parked) \
    X(Ch2Id) X(Ch2Count) X(Ch2ParseNs) X(Ch2FirstFence) X(Ch2LastFence) X(Ch2Parked) \
    X(Ch3Id) X(Ch3Count) X(Ch3ParseNs) X(Ch3FirstFence) X(Ch3LastFence) X(Ch3Parked) \
    X(Draws) X(Passes) X(Macros) X(Computes) X(Empty) X(VertexBegin) \
    X(ResolveBegin) X(ResolveEnd) X(RecordBegin) X(RecordEnd) X(ParseWindow) X(OverlapNs) \
    X(Worker0Begin) X(Worker1Begin) X(Worker2Begin) X(Worker3Begin) \
    X(Worker0End) X(Worker1End) X(Worker2End) X(Worker3End) \
    X(PrimaryBegin) X(PrimaryEnd) X(SubmitBegin) X(SubmitEnd) X(SubmitOk) \
    X(GpuStartTicks) X(GpuEndTicks) X(GpuBusyNs) X(FenceNs) X(PresentOk) \
    X(CallbackNs) X(QueuePresentNs) X(ReportedDrop) X(FlipMarker) X(FlipSubmitNs) \
    X(FlipShownNs) X(FlipVblank) X(FlipEpoch) X(RefreshMilliHz) X(FlipDivisor) \
    X(Uploads) X(Evictions) X(Reuploads) X(ImageFailures) X(UnsupportedTextures) X(ShaderCompileNs) \
    X(DmFreeBytes) X(DmLargestBytes) X(PackedUnits) X(PackedSwapUnits) X(UnpackTotal) \
    X(SwapReads) X(SwapReadNs) X(SwapWrites) X(SwapWriteNs) X(LazySwapReads) X(LazySwapNs) \
    X(FaultNs) X(PinNs) X(LazyNs) X(UnitLockNs) X(MapNs) X(AllocNs) X(DecompNs) \
    X(RenderDequeued) X(GeometryBegin) X(GeometryEnd) X(GeometryJoin) X(GeometryReady) X(GeometryPublished) X(GeometryRoots) X(GeometryProbed) X(GeometryResident) X(GeometryProbeNs) \
    X(ConstantJoinNs) X(ComputeResolveNs) X(GeometryAndBindingsNs) X(SerialBindingsNs) \
    X(StorageRelocateNs) X(StorageRelocations) X(SnapshotCommitNs) X(ColdPipelineNs) X(MissingPipelineDraws) \
    X(RenderCpuMask) X(PeakChannel) X(PeakSubmit) X(PeakQueued) X(PeakBegin) X(PeakEnd) X(PeakWords) \
    X(Core0JitNs) X(Core1JitNs) X(Core2JitNs) X(Core3JitNs) X(Core4JitNs) X(Core5JitNs) \
    X(Core0WaitNs) X(Core1WaitNs) X(Core2WaitNs) X(Core3WaitNs) X(Core4WaitNs) X(Core5WaitNs) \
    X(StorageRebuilds) X(StorageRebuildNs) X(StorageInserts) X(StorageShiftBytes) X(StorageInsertNs) \
    X(StorageActiveNs) X(StorageHashNs) X(StorageGrowths) X(StorageGrowNs) X(StorageProbes) X(StorageProbeSpans) \
    X(StorageAllocs) X(StorageOwners) X(StorageActive) X(StoragePreSyncNs) X(StorageAliasNs) \
    X(GpuMapCount) X(GpuMapEpoch) X(GpuWaitArmed) X(GpuWaitMask) X(GpuDrainBegin) X(GpuDrainEnd) \
    X(SlotSemaphores) X(SlotReadbacks) X(SlotQueries) X(SlotDma) X(LastParseBegin) X(PeakGapStart) X(PeakGapEnd) \
    X(SnapshotSemaphores) X(OrderedSemaphores) \
    X(JitColdBlocks) X(JitColdNs) X(JitQueuedNs) X(LongestGuestRunNs) X(LongestCoreWaitNs) \
    X(BusiestColorWidth) X(BusiestColorHeight) X(BusiestColorDraws) X(PresentWidth) X(PresentHeight) \
    X(LongestGuestCore) X(LongestGuestThread) X(AcquireNs) X(RewarmFaults) X(BackingFaults) \
    X(SerialDraws) X(ViewPatchDraws) X(ViewRequests) X(ViewFallbacks) X(FlipWakeNs) \
    X(FlipStatus0) X(FlipStatus1) X(FlipStatus2) \
    X(StorageVersionsNs) X(StorageVersionWrites) X(StorageUntrackedWrites) \
    X(SubmitSerial) X(BlitSourceSerial) X(FlushedDraws) X(FlushedNs)

#define MARIACHII_FIELD_ENUM(name) name,
enum Field : size_t { MARIACHII_FRAME_COLUMNS(MARIACHII_FIELD_ENUM) FieldCount };
#undef MARIACHII_FIELD_ENUM
#define MARIACHII_FIELD_NAME(name) #name "\0"
inline constexpr char kNames[] = MARIACHII_FRAME_COLUMNS(MARIACHII_FIELD_NAME);
#undef MARIACHII_FIELD_NAME
#undef MARIACHII_FRAME_COLUMNS

inline constexpr uint64_t kMissing = UINT64_MAX;
inline constexpr size_t kCapacity = 16384; // ~273 s at 60 Hz. Export after the clean run.
static_assert(std::atomic<uint64_t>::is_always_lock_free);
struct Row {
    uint64_t session;
    uint64_t values[FieldCount];
};
// Use the SDK atomic builtins on plain BSS storage. A large std::atomic array
// generates dynamic initialization and a full-ring memset on PS5.
inline Row rows[kCapacity]{};
inline std::atomic<uint64_t> latest{}, generation{};

inline void Reset() {
    latest.store(0, std::memory_order_release);
    generation.fetch_add(1, std::memory_order_release);
}

// Only the VI producer opens a row. Guest/GPU/WSI writers are bounded by
// outstanding frames and complete long before its next reuse.
inline void Open(uint64_t seq) {
    auto& row = rows[seq % kCapacity];
    auto& values = row.values;
    __atomic_store_n(&values[Seq], 0, __ATOMIC_RELEASE);
    if (seq <= latest.load(std::memory_order_relaxed)) return; // Ambiguous ID.
    __atomic_store_n(&row.session, generation.load(std::memory_order_relaxed), __ATOMIC_RELEASE);
    for (size_t i = 1; i < FieldCount; ++i) __atomic_store_n(&values[i], kMissing, __ATOMIC_RELEASE);
    __atomic_store_n(&values[Seq], seq, __ATOMIC_RELEASE);
    latest.store(seq, std::memory_order_release);
}

inline void Set(uint64_t seq, Field field, uint64_t value) {
    auto& values = rows[seq % kCapacity].values;
    if (seq && __atomic_load_n(&values[Seq], __ATOMIC_ACQUIRE) == seq)
        __atomic_store_n(&values[field], value, __ATOMIC_RELEASE);
}

inline void Worker(uint64_t seq, uint32_t index, uint64_t begin, uint64_t end) {
    if (index >= 4) return;
    Set(seq, static_cast<Field>(Worker0Begin + index), begin);
    Set(seq, static_cast<Field>(Worker0End + index), end);
}

// Snapshot on the debug thread only. In-flight fields stay missing, including
// asynchronous fence and flip observations on the last few frames. Discard a
// slot if the producer wraps while copying and reject cross-session exports.
inline std::vector<uint8_t> Export() {
    const uint64_t session = generation.load(std::memory_order_acquire);
    const uint64_t last = latest.load(std::memory_order_acquire);
    const uint64_t first = last >= kCapacity ? last - kCapacity + 1 : 1;
    constexpr uint64_t names_size = sizeof(kNames) - 1;
    constexpr size_t prefix = 32 + names_size;
    uint64_t copy[FieldCount];
    std::vector<uint8_t> out(prefix + (last + 1 - first) * sizeof(copy));
    std::memcpy(out.data(), "MRFRAME1", 8);
    std::memcpy(out.data() + 32, kNames, names_size);
    uint64_t count = 0;
    for (uint64_t seq = first; seq <= last; ++seq) {
        const auto& row = rows[seq % kCapacity];
        const auto& values = row.values;
        if (__atomic_load_n(&row.session, __ATOMIC_ACQUIRE) != session) continue;
        for (size_t i = 0; i < FieldCount; ++i) copy[i] = __atomic_load_n(&values[i], __ATOMIC_ACQUIRE);
        if (copy[Seq] != seq || __atomic_load_n(&values[Seq], __ATOMIC_ACQUIRE) != seq) continue;
        std::memcpy(out.data() + prefix + count++ * sizeof(copy), copy, sizeof(copy));
    }
    if (session != generation.load(std::memory_order_acquire)) return {};
    const uint64_t header[] = {FieldCount, names_size, count};
    std::memcpy(out.data() + 8, header, sizeof(header));
    out.resize(prefix + count * sizeof(copy));
    return out;
}

} // namespace mariachii::timeline
