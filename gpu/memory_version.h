// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace mariachii::gpu {

// Distinct lifecycle milestones for guest-backed GPU memory (Workstream 2).
enum class OwnershipPhase : uint8_t {
    InputConsumed = 0,        // Guest inputs snapshotted; guest CPU may overwrite dynamic rings
    DeviceCompleted = 1,      // Vulkan fence signaled; GPU reads/writes finished
    GuestVisiblePublished = 2,// Required GPU->CPU readback bytes landed in guest RAM
    StorageRecycled = 3,      // Host/GPU slice returned to allocator once all readers finished
};

enum class VisibilityClass : uint8_t {
    GpuOnly = 0,          // Never read by guest CPU (e.g. XFB / GPU-only pool) — no CPU readback
    CpuReadCandidate = 1, // Mapped CPU-accessible; conservatively tracked for readback
    CpuVisibleStrict = 2, // Proven CPU-read SSBO, DMA destination, or occ query — strict ordering
};

enum VersionFlags : uint8_t {
    kVerNone = 0u,
    kVerDirtyCpu = 1u << 0,
    kVerDirtyGpu = 1u << 1,
    kVerCowActive = 1u << 2,
    kVerAliased = 1u << 3,
    kVerAmbiguousFallback = 1u << 4,
};

struct BackingKey {
    uint64_t cpu_phys_base = 0ull; // Translated backing identity in fastmem/guest physical space
    uint32_t map_epoch = 0u;       // gpu_tlb_epoch_ + gpu_map_count_ generation at translation
    uint32_t size_bytes = 0u;      // Byte length (or conservative 16 KiB span for split maps)
    bool noncontiguous = false;    // True when TranslateGpuVaSpan < size_bytes

    bool operator==(const BackingKey& o) const {
        return cpu_phys_base == o.cpu_phys_base && map_epoch == o.map_epoch &&
               size_bytes == o.size_bytes && noncontiguous == o.noncontiguous;
    }
};

struct GpuMapMeta {
    uint32_t alloc_flags = 0u;
    uint32_t map_flags = 0u;
    uint32_t heap_mask = 0u;
    uint32_t cpu_attr = 0u;
    uint32_t svc80_attr = 0u;
    uint8_t nvmap_kind = 0u;
    uint8_t cpu_perm = 3u;       // Horizon svcSetMemoryPermission (0=Perm_None/CPU_NO_ACCESS, 1=R, 3=RW)
    uint8_t gpu_only_region = 0u; // Non-zero if mapped inside nx2:gpu SubCreateGpuOnlyRegion (tipc 214)
    bool valid = false;
};

struct VersionEntry {
    BackingKey key{};
    uint64_t gva_lo = 0ull;
    uint64_t gva_hi = 0ull;
    uint64_t phys_lo = 0ull; // Conservative physical coverage start (16 KiB aligned if noncontiguous)
    uint64_t phys_hi = 0ull; // Conservative physical coverage end
    uint64_t content_version = 0ull;
    uint64_t last_writer_seq = 0ull;
    uint64_t retire_token = 0ull; // Slot generation required before recycling old host slice
    uint64_t host_slice_off = 0ull;
    uint32_t host_slice_bytes = 0u;
    uint32_t ssbo_entry_idx = UINT32_MAX;
    uint32_t producer_channel_sp = 0u;
    uint32_t gpu_reader_slot_mask = 0u; // bit 0 = slot 0, bit 1 = slot 1
    uint64_t reader_gen[2]{};
    uint32_t retained_slices = 0;
    uint32_t cpu_reader_refcnt = 0u;
    uint64_t dirty_subrange_mask = 0ull; // Up to 64 conservative sub-blocks
    GpuMapMeta map_meta{};
    VisibilityClass vis_class = VisibilityClass::CpuReadCandidate;
    OwnershipPhase phase = OwnershipPhase::InputConsumed;
    uint8_t flags = kVerNone;
    bool active = false;
};

struct CowSliceRecord {
    uint32_t version_idx = UINT32_MAX;
    uint64_t old_host_off = 0ull;
    uint32_t old_host_bytes = 0u;
    uint64_t retire_token = 0ull;
    uint32_t retire_slot = 0;
    bool active = false;
};

// Bounded fixed-capacity ownership & versioning table for guest-backed GPU buffers.
// Never duplicates the guest address space or allocates unbounded shadow pools.
class MemoryVersionTable {
public:
    static constexpr uint32_t kMaxEntries = 2048u;
    static constexpr uint32_t kRangeBuckets = 4096u;
    static constexpr uint32_t kMaxCowSlabs = 128u;
    static constexpr uint64_t kDefaultMaxCowBytes = 64ull * 1024ull * 1024ull;
    static constexpr uint64_t kPageShift = 14u; // 16 KiB guest page granule
    static constexpr uint64_t kPageMask = (1ull << kPageShift) - 1ull;

    MemoryVersionTable() { Reset(); }

    void Reset(uint64_t max_cow_bytes = kDefaultMaxCowBytes, uint32_t max_cow_slabs = kMaxCowSlabs) {
        max_cow_bytes_ = max_cow_bytes;
        max_cow_slabs_ = std::min(max_cow_slabs, kMaxCowSlabs);
        active_count_ = 0u;
        cow_active_count_ = 0u;
        cow_active_bytes_ = 0ull;
        cow_exhaustions_ = 0u;
        alias_promotions_ = 0u;
        remap_invalidations_ = 0u;
        plan_epoch_ = 1ull;
        std::memset(heads_, 0, sizeof(heads_));
        std::memset(physical_, 0, sizeof(physical_));
        std::fill_n(winner_, 2 * kMaxEntries, kNoVictim);
        std::fill_n(idle_seq_, kMaxEntries + 1u, UINT64_MAX);
        completed_gen_[0] = completed_gen_[1] = 0;
        slot_reader_cnt_[0] = slot_reader_cnt_[1] = 0u;
        for (uint32_t i = 0u; i < kMaxEntries; ++i) entries_[i] = {};
        for (uint32_t i = 0u; i < kMaxCowSlabs; ++i) cow_records_[i] = {};
    }

    uint64_t PlanEpoch() const { return plan_epoch_; }
    uint32_t ActiveCount() const { return active_count_; }
    uint32_t CowActiveCount() const { return cow_active_count_; }
    uint64_t CowActiveBytes() const { return cow_active_bytes_; }
    uint64_t CowExhaustions() const { return cow_exhaustions_; }
    uint64_t AliasPromotions() const { return alias_promotions_; }
    uint64_t RemapInvalidations() const { return remap_invalidations_; }

    const VersionEntry* Entry(uint32_t idx) const {
        return (idx < kMaxEntries && entries_[idx].active) ? &entries_[idx] : nullptr;
    }
    uint32_t FindByGva(uint64_t gva, uint32_t size_bytes) const {
        const uint64_t end = gva + size_bytes;
        for (uint16_t link = heads_[Bucket(gva, size_bytes)]; link; link = next_[link - 1u]) {
            const uint32_t i = link - 1u;
            if (entries_[i].gva_lo == gva && entries_[i].gva_hi == end) return i;
        }
        return UINT32_MAX;
    }

    // Registers or refreshes a tracked range. Detects overlapping physical aliases
    // across distinct guest VAs and invalidates stale map_epoch entries.
    uint32_t RegisterOrUpdate(uint64_t gva, uint32_t size_bytes, const BackingKey& key,
                              uint64_t host_slice_off, uint32_t host_slice_bytes,
                              VisibilityClass vis_class, const GpuMapMeta& meta = {},
                              uint32_t ssbo_entry_idx = UINT32_MAX) {
        if (!gva || !size_bytes || gva > UINT64_MAX - size_bytes) return UINT32_MAX;
        const uint64_t gva_end = gva + size_bytes;
        const uint64_t phys_lo = key.noncontiguous ? (key.cpu_phys_base & ~kPageMask) : key.cpu_phys_base;
        const uint64_t phys_hi = key.noncontiguous
                                     ? ((key.cpu_phys_base + size_bytes + kPageMask) & ~kPageMask)
                                     : (key.cpu_phys_base + size_bytes);

        uint32_t idx = FindByGva(gva, size_bytes);
        bool check_aliases = true;
        if (idx == UINT32_MAX) {
            // Allocate a free slot; evict oldest idle (zero readers) slot if full.
            if (active_count_ == kMaxEntries) {
                idx = winner_[1];
                if (idx == kNoVictim) return UINT32_MAX;
                const auto& old = entries_[idx];
                IndexPhysical(idx, old.phys_lo, old.phys_hi, false);
                auto* link = &heads_[Bucket(old.gva_lo, static_cast<uint32_t>(old.gva_hi - old.gva_lo))];
                while (*link && *link != idx + 1u) link = &next_[*link - 1u];
                if (*link) *link = next_[idx];
                ++plan_epoch_;
            } else {
                idx = active_count_++;
            }
            entries_[idx] = {};
            entries_[idx].active = true;
            entries_[idx].vis_class = vis_class;
            entries_[idx].content_version = 1ull;
            UpdateVictim(idx);
            auto& head = heads_[Bucket(gva, size_bytes)];
            next_[idx] = head;
            head = static_cast<uint16_t>(idx + 1u);
        } else {
            auto& e = entries_[idx];
            // A range entering or moving in the table marks both sides of
            // every overlap. A stable, unaliased binding needs no new scan.
            check_aliases = (e.flags & kVerAliased) || e.phys_lo != phys_lo || e.phys_hi != phys_hi;
            if (e.key.map_epoch != key.map_epoch || e.key.cpu_phys_base != key.cpu_phys_base ||
                e.key.noncontiguous != key.noncontiguous) {
                e.flags |= kVerAmbiguousFallback;
                ++e.content_version;
                ++remap_invalidations_;
                ++plan_epoch_;
            }
        }

        auto& e = entries_[idx];
        if (e.phys_lo != phys_lo || e.phys_hi != phys_hi) {
            IndexPhysical(idx, e.phys_lo, e.phys_hi, false);
            IndexPhysical(idx, phys_lo, phys_hi, true);
        }
        e.key = key;
        e.gva_lo = gva;
        e.gva_hi = gva_end;
        e.phys_lo = phys_lo;
        e.phys_hi = phys_hi;
        e.host_slice_off = host_slice_off;
        e.host_slice_bytes = host_slice_bytes;
        e.ssbo_entry_idx = ssbo_entry_idx;
        e.map_meta = meta;
        e.vis_class = vis_class;
        if (key.noncontiguous) {
            e.flags |= kVerAmbiguousFallback;
        }

        // Check for overlapping physical backing aliases across distinct GVA ranges.
        if (check_aliases && phys_lo != 0ull && phys_hi > phys_lo) {
            ForPhysicalCandidates(phys_lo, phys_hi, [&](uint32_t i) {
                if (i == idx) return;
                auto& other = entries_[i];
                if (phys_lo < other.phys_hi && other.phys_lo < phys_hi) {
                    e.flags |= kVerAliased;
                    other.flags |= kVerAliased;
                    // Conservative promotion: if either alias actually requires CPU visibility,
                    // both must observe strict ordering so no readback/upload races across aliases.
                    if (e.vis_class == VisibilityClass::CpuVisibleStrict ||
                        other.vis_class == VisibilityClass::CpuVisibleStrict) {
                        if (e.vis_class != VisibilityClass::CpuVisibleStrict ||
                            other.vis_class != VisibilityClass::CpuVisibleStrict) {
                            ++alias_promotions_;
                        }
                        e.vis_class = VisibilityClass::CpuVisibleStrict;
                        other.vis_class = VisibilityClass::CpuVisibleStrict;
                        e.flags |= kVerAmbiguousFallback;
                        other.flags |= kVerAmbiguousFallback;
                    }
                }
            });
        }
        return idx;
    }

    // Invalidates all tracked entries whose map_epoch < new_map_epoch (called on unmap/remap).
    uint32_t InvalidateOnMapEpoch(uint32_t new_map_epoch) {
        uint32_t n = 0u;
        for (uint32_t i = 0u; i < kMaxEntries; ++i) {
            if (!entries_[i].active) continue;
            if (entries_[i].key.map_epoch != new_map_epoch) {
                entries_[i].flags |= kVerAmbiguousFallback;
                ++entries_[i].content_version;
                ++n;
            }
        }
        if (n > 0u) {
            remap_invalidations_ += n;
            ++plan_epoch_;
        }
        return n;
    }

    // Invalidates tracked entries overlapping a remapped/unmapped GVA interval.
    uint32_t InvalidateGvaRange(uint64_t gva_lo, uint64_t gva_hi, uint32_t new_map_epoch) {
        uint32_t n = 0u;
        for (uint32_t i = 0u; i < kMaxEntries; ++i) {
            if (!entries_[i].active) continue;
            if (entries_[i].gva_lo < gva_hi && gva_lo < entries_[i].gva_hi) {
                entries_[i].flags |= kVerAmbiguousFallback;
                entries_[i].key.map_epoch = new_map_epoch;
                ++entries_[i].content_version;
                ++n;
            }
        }
        if (n > 0u) {
            remap_invalidations_ += n;
            ++plan_epoch_;
        }
        return n;
    }

    bool MatchesFast(uint32_t idx, uint64_t gva, uint32_t size_bytes, uint64_t host_slice_off,
                     uint32_t host_slice_bytes, uint32_t map_epoch) const {
        if (idx >= kMaxEntries) return false;
        const auto& e = entries_[idx];
        return e.active && e.gva_lo == gva && e.gva_hi == gva + size_bytes &&
               e.host_slice_off == host_slice_off && e.host_slice_bytes == host_slice_bytes &&
               e.key.map_epoch == map_epoch && (e.flags & kVerAliased) == 0u;
    }

    void SetVisibilityFast(uint32_t idx, VisibilityClass vis) {
        if (idx >= kMaxEntries || !entries_[idx].active) return;
        auto& e = entries_[idx];
        if (vis == VisibilityClass::CpuVisibleStrict ||
            (e.vis_class != VisibilityClass::CpuVisibleStrict && e.vis_class != vis)) {
            e.vis_class = vis;
        }
    }

    void TouchGpuWriterReaderFast(uint32_t idx, uint64_t writer_seq, uint32_t channel_sp,
                                  uint32_t slot, uint64_t slot_gen) {
        if (idx >= kMaxEntries || !entries_[idx].active) return;
        const uint32_t s = slot & 1u;
        const uint32_t sbit = 1u << s;
        auto& e = entries_[idx];
        const bool was_marked = (e.gpu_reader_slot_mask & sbit) != 0u;
        e.last_writer_seq = writer_seq;
        e.producer_channel_sp = channel_sp;
        e.flags |= kVerDirtyGpu;
        e.dirty_subrange_mask = ~0ull;
        ++e.content_version;
        e.gpu_reader_slot_mask |= sbit;
        if (!was_marked && slot_reader_cnt_[s] < kMaxEntries) {
            slot_readers_[s][slot_reader_cnt_[s]++] = static_cast<uint16_t>(idx);
        }
        auto& generation = e.reader_gen[s];
        generation = std::max(generation, slot_gen);
        e.phase = OwnershipPhase::InputConsumed;
        if (slot_gen > e.retire_token) e.retire_token = slot_gen;
        UpdateVictim(idx);
    }

    void MarkGpuReader(uint32_t idx, uint32_t slot, uint64_t slot_gen) {
        if (idx >= kMaxEntries || !entries_[idx].active) return;
        const uint32_t s = slot & 1u;
        const uint32_t sbit = 1u << s;
        const bool was_marked = (entries_[idx].gpu_reader_slot_mask & sbit) != 0u;
        entries_[idx].gpu_reader_slot_mask |= sbit;
        if (!was_marked && slot_reader_cnt_[s] < kMaxEntries) {
            slot_readers_[s][slot_reader_cnt_[s]++] = static_cast<uint16_t>(idx);
        }
        UpdateVictim(idx);
        auto& generation = entries_[idx].reader_gen[s];
        generation = std::max(generation, slot_gen);
        entries_[idx].phase = OwnershipPhase::InputConsumed;
        if (slot_gen > entries_[idx].retire_token) entries_[idx].retire_token = slot_gen;
    }

    void MarkGpuWriter(uint32_t idx, uint64_t writer_seq, uint32_t channel_sp, uint64_t dirty_mask = ~0ull) {
        if (idx >= kMaxEntries || !entries_[idx].active) return;
        auto& e = entries_[idx];
        e.last_writer_seq = writer_seq;
        UpdateVictim(idx);
        e.producer_channel_sp = channel_sp;
        e.flags |= kVerDirtyGpu;
        e.dirty_subrange_mask |= dirty_mask;
        ++e.content_version;
    }

    void AddCpuReader(uint32_t idx) {
        if (idx < kMaxEntries && entries_[idx].active) {
            ++entries_[idx].cpu_reader_refcnt;
            UpdateVictim(idx);
        }
    }
    void ReleaseCpuReader(uint32_t idx) {
        if (idx < kMaxEntries && entries_[idx].active && entries_[idx].cpu_reader_refcnt > 0u) {
            --entries_[idx].cpu_reader_refcnt;
            UpdateVictim(idx);
        }
    }

    // Attempts to reserve a bounded COW version for an entry still read by prev_slot.
    // Returns false if budget (max_cow_slabs_ or max_cow_bytes_) is exhausted, signaling
    // caller to fall back to waiting on prev_slot's fence before mutating in place.
    bool TryReserveCow(uint32_t idx, uint64_t old_host_off, uint32_t old_host_bytes,
                       uint64_t new_host_off, uint32_t new_host_bytes, uint32_t retire_slot,
                       uint64_t retire_token) {
        if (idx >= kMaxEntries || !entries_[idx].active) return false;
        if (retire_slot >= 2u || !retire_token) return false;
        if (cow_active_count_ >= max_cow_slabs_ ||
            cow_active_bytes_ + old_host_bytes > max_cow_bytes_) {
            ++cow_exhaustions_;
            return false;
        }
        uint32_t slot = UINT32_MAX;
        for (uint32_t i = 0u; i < max_cow_slabs_; ++i) {
            if (!cow_records_[i].active) {
                slot = i;
                break;
            }
        }
        if (slot == UINT32_MAX) {
            ++cow_exhaustions_;
            return false;
        }
        cow_records_[slot] = {idx, old_host_off, old_host_bytes, retire_token, retire_slot, true};
        ++entries_[idx].retained_slices;
        ++cow_active_count_;
        cow_active_bytes_ += old_host_bytes;
        auto& e = entries_[idx];
        e.host_slice_off = new_host_off;
        e.host_slice_bytes = new_host_bytes;
        e.flags |= kVerCowActive;
        UpdateVictim(idx);
        ++e.content_version;
        return true;
    }

    // Reclaims all COW slices whose GPU slot generation has completed AND whose entry
    // has no live CPU readers. Clears gpu_reader_slot_mask bit for the completed slot.
    template <class FreeFn>
    uint32_t ReclaimCompletedSlot(uint32_t completed_slot, uint64_t completed_slot_gen, FreeFn&& free_fn) {
        if (completed_slot >= 2u || !completed_slot_gen) return 0;
        auto& done = completed_gen_[completed_slot];
        done = std::max(done, completed_slot_gen);
        const uint32_t slot_bit = 1u << completed_slot;
        uint32_t keep = 0u;
        const uint32_t cnt = slot_reader_cnt_[completed_slot];
        for (uint32_t r = 0u; r < cnt; ++r) {
            const uint32_t i = slot_readers_[completed_slot][r];
            if (i >= active_count_ || !entries_[i].active ||
                !(entries_[i].gpu_reader_slot_mask & slot_bit)) {
                continue;
            }
            if (entries_[i].reader_gen[completed_slot] > done) {
                slot_readers_[completed_slot][keep++] = static_cast<uint16_t>(i);
                continue;
            }
            entries_[i].gpu_reader_slot_mask &= ~slot_bit;
            UpdateVictim(i);
            if (entries_[i].gpu_reader_slot_mask == 0u &&
                entries_[i].phase == OwnershipPhase::InputConsumed) {
                entries_[i].phase = OwnershipPhase::DeviceCompleted;
            }
        }
        slot_reader_cnt_[completed_slot] = keep;
        uint32_t reclaimed = 0u;
        for (uint32_t i = 0u; i < max_cow_slabs_; ++i) {
            auto& cr = cow_records_[i];
            if (!cr.active) continue;
            if (cr.retire_token > completed_gen_[cr.retire_slot]) continue;
            if (cr.version_idx < kMaxEntries && entries_[cr.version_idx].active &&
                entries_[cr.version_idx].cpu_reader_refcnt > 0u) {
                continue; // Hold until live CPU reader releases its token!
            }
            free_fn(cr.old_host_off, cr.old_host_bytes);
            if (cow_active_bytes_ >= cr.old_host_bytes) cow_active_bytes_ -= cr.old_host_bytes;
            else cow_active_bytes_ = 0ull;
            if (cow_active_count_ > 0u) --cow_active_count_;
            if (cr.version_idx < kMaxEntries && entries_[cr.version_idx].active) {
                auto& e = entries_[cr.version_idx];
                if (--e.retained_slices == 0u) {
                    e.flags &= ~kVerCowActive;
                    UpdateVictim(cr.version_idx);
                    if (!e.gpu_reader_slot_mask) e.phase = OwnershipPhase::StorageRecycled;
                }
            }
            cr = {};
            ++reclaimed;
        }
        return reclaimed;
    }

    // Checks if a readback captured at submitted_map_epoch is still valid to write back.
    bool CanPublishReadback(uint32_t idx, uint32_t submitted_map_epoch, uint32_t current_map_epoch) const {
        if (submitted_map_epoch != current_map_epoch) return false;
        if (idx >= kMaxEntries || !entries_[idx].active) return false;
        return entries_[idx].key.map_epoch == submitted_map_epoch;
    }

    // Race-safe atomic CAS readback of a single 32-bit guest word against concurrent
    // guest CPU writes (including CPU 0->0 zero-resets on dirty pages).
    // Returns true if the GPU word was committed to guest RAM, false if a newer CPU
    // write won the race (preserving the guest's write without clobbering it).
    static bool PublishReadbackWordCas(uint32_t* guest_word, uint32_t* shadow_word,
                                       uint32_t gpu_val, bool page_cpu_dirty,
                                       bool active_this_frame) {
        if (guest_word == nullptr || shadow_word == nullptr) return false;
        uint32_t expected = *shadow_word;
        if (!active_this_frame && expected == 0u && gpu_val != 0u && page_cpu_dirty) {
            return false; // Preserve newer CPU zero-reset on inactive ping-pong buffer
        }
        if (__atomic_compare_exchange_n(guest_word, &expected, gpu_val, false,
                                        __ATOMIC_RELEASE, __ATOMIC_RELAXED)) {
            *shadow_word = gpu_val;
            return true;
        }
        return false; // Newer guest CPU write intervened; do NOT clobber
    }

    // Subrange-aware readback that only touches words where gpu_words[i] != host_words[i]
    // and preserves untouched bytes + newer guest CPU writes.
    static uint32_t PublishReadbackSubrange(uint32_t* guest_base, uint32_t* shadow_base,
                                            uint32_t* gpu_prev_base, const uint32_t* host_gpu_out,
                                            uint32_t word_count, bool page_cpu_dirty,
                                            bool active_this_frame) {
        uint32_t written = 0u;
        for (uint32_t i = 0u; i < word_count; ++i) {
            const uint32_t hv = host_gpu_out[i];
            if (hv == gpu_prev_base[i]) continue; // GPU did not modify this word: preserve untouched bytes!
            gpu_prev_base[i] = hv;
            if (PublishReadbackWordCas(guest_base + i, shadow_base + i, hv, page_cpu_dirty, active_this_frame)) {
                ++written;
            }
        }
        return written;
    }

private:
    // Keep the oldest idle slot at the root. Left children win ties, matching
    // a linear scan in slot order even when a whole frame retires together.
    static_assert((kMaxEntries & (kMaxEntries - 1u)) == 0 && kMaxEntries % 64 == 0);
    static constexpr uint16_t kNoVictim = kMaxEntries;
    void UpdateVictim(uint32_t idx) {
        const auto& e = entries_[idx];
        const uint64_t seq = (e.gpu_reader_slot_mask || e.cpu_reader_refcnt || (e.flags & kVerCowActive))
                                 ? UINT64_MAX : e.last_writer_seq;
        if (idle_seq_[idx] == seq) return;
        idle_seq_[idx] = seq;
        uint32_t node = kMaxEntries + idx;
        winner_[node] = seq == UINT64_MAX ? kNoVictim : static_cast<uint16_t>(idx);
        while ((node >>= 1u) != 0u) {
            const uint16_t left = winner_[node * 2u], right = winner_[node * 2u + 1u];
            const uint16_t best = idle_seq_[left] <= idle_seq_[right] ? left : right;
            if (best == winner_[node] && best != idx) break;
            winner_[node] = best;
        }
    }
    uint64_t idle_seq_[kMaxEntries + 1u]{};
    uint16_t winner_[2 * kMaxEntries]{};

    // Single-region ranges share a candidate mask. Cross-region ranges use
    // a separate mask included in every lookup. Always test the full interval
    // and visit candidates in ascending slot order for visibility promotion.
    static constexpr uint32_t kPhysicalBuckets = 256, kRegionShift = 18;
    static uint32_t PhysicalBucket(uint64_t region) {
        return static_cast<uint32_t>((region ^ (region >> 8u)) & (kPhysicalBuckets - 1u));
    }
    void IndexPhysical(uint32_t idx, uint64_t lo, uint64_t hi, bool add) {
        if (!lo || hi <= lo) return;
        const uint64_t first = lo >> kRegionShift, last = (hi - 1u) >> kRegionShift;
        auto& mask = physical_[first == last ? PhysicalBucket(first) : kPhysicalBuckets][idx >> 6u];
        const uint64_t bit = 1ull << (idx & 63u);
        if (add) mask |= bit;
        else mask &= ~bit;
    }
    template<class Fn>
    void ForPhysicalCandidates(uint64_t lo, uint64_t hi, Fn fn) const {
        const uint64_t first = lo >> kRegionShift, last = (hi - 1u) >> kRegionShift;
        if (last - first >= 8u) {
            for (uint32_t i = 0; i < active_count_; ++i) {
                if (entries_[i].phys_lo && entries_[i].phys_hi > entries_[i].phys_lo) fn(i);
            }
            return;
        }
        const auto* base = physical_[PhysicalBucket(first)];
        for (uint32_t w = 0; w * 64u < active_count_; ++w) {
            uint64_t bits = base[w] | physical_[kPhysicalBuckets][w];
            for (uint64_t r = first + 1u; r <= last; ++r) bits |= physical_[PhysicalBucket(r)][w];
            while (bits) {
                fn(w * 64u + static_cast<uint32_t>(__builtin_ctzll(bits)));
                bits &= bits - 1u;
            }
        }
    }
    uint64_t physical_[kPhysicalBuckets + 1u][kMaxEntries / 64u]{};
    static_assert(kMaxEntries < UINT16_MAX && (kRangeBuckets & (kRangeBuckets - 1u)) == 0u);
    static uint32_t Bucket(uint64_t gva, uint32_t size) {
        const uint64_t x = (gva ^ (uint64_t{size} << 32)) * 0x9e3779b97f4a7c15ull;
        return static_cast<uint32_t>(x >> 32) % kRangeBuckets;
    }
    uint16_t heads_[kRangeBuckets]{}, next_[kMaxEntries]{}; // index + 1, zero terminates
    uint16_t slot_readers_[2][kMaxEntries]{};
    uint32_t slot_reader_cnt_[2]{};
    uint64_t completed_gen_[2]{};
    VersionEntry entries_[kMaxEntries]{};
    CowSliceRecord cow_records_[kMaxCowSlabs]{};
    uint64_t max_cow_bytes_ = kDefaultMaxCowBytes;
    uint32_t max_cow_slabs_ = kMaxCowSlabs;
    uint32_t active_count_ = 0u;
    uint32_t cow_active_count_ = 0u;
    uint64_t cow_active_bytes_ = 0ull;
    uint64_t cow_exhaustions_ = 0u;
    uint64_t alias_promotions_ = 0u;
    uint64_t remap_invalidations_ = 0u;
    uint64_t plan_epoch_ = 1ull;
};

} // namespace mariachii::gpu
