// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "gpu/lxtrace_stream.h"

#include <algorithm>
#include <sys/mman.h>
#include <unistd.h>
#include "platform/ps5/log.h"

#include <zstd.h>

#include <cstdio>
#include <cstring>

namespace mariachii::gpu {

bool LxTraceGpuMemory::TranslateGpuToPhys(uint64_t gpu_va, uint64_t* out_phys) const {
    uint64_t dev_va = 0;
    bool found_gmmu = false;
    // Search in reverse so newer mappings override older ones
    for (size_t i = gmmu_maps.size(); i > 0; --i) {
        const auto& m = gmmu_maps[i - 1];
        if (gpu_va >= m.gpu_va && gpu_va < m.gpu_va + m.size) {
            dev_va = m.device_va + (gpu_va - m.gpu_va);
            found_gmmu = true;
            break;
        }
    }
    if (!found_gmmu) return false;
    for (size_t i = smmu_maps.size(); i > 0; --i) {
        const auto& s = smmu_maps[i - 1];
        if (dev_va >= s.device_va && dev_va < s.device_va + s.size) {
            *out_phys = s.phys_va + (dev_va - s.device_va);
            return true;
        }
    }
    return false;
}

void LxTraceGpuMemory::AddCaptureRegionForGpuVa(uint64_t gpu_va) {
    // Center a +/- 16 MiB capture window around gpu_va inside its GMMU mapping so large (>64 MiB)
    // Switch 2 shader heaps never clip out the active shaders.
    for (size_t i = gmmu_maps.size(); i > 0; --i) {
        const auto& m = gmmu_maps[i - 1];
        if (gpu_va < m.gpu_va || gpu_va >= m.gpu_va + m.size) continue;
        const uint64_t target_dev = m.device_va + (gpu_va - m.gpu_va);
        constexpr uint64_t kHalfWin = 16ull << 20;
        const uint64_t win_lo = (target_dev > m.device_va + kHalfWin) ? (target_dev - kHalfWin) : m.device_va;
        const uint64_t m_end = m.device_va + m.size;
        const uint64_t win_hi = (target_dev + kHalfWin < m_end) ? (target_dev + kHalfWin) : m_end;

        for (const auto& s : smmu_maps) {
            const uint64_t s_end = s.device_va + s.size;
            const uint64_t lo = win_lo > s.device_va ? win_lo : s.device_va;
            const uint64_t hi = win_hi < s_end ? win_hi : s_end;
            if (lo < hi) {
                const uint64_t p_lo = s.phys_va + (lo - s.device_va);
                const uint64_t p_hi = s.phys_va + (hi - s.device_va);
                bool dup = false;
                for (const auto& w : capture_windows) {
                    if (w.phys_start == p_lo && w.phys_end == p_hi) {
                        dup = true;
                        break;
                    }
                }
                if (!dup) capture_windows.push_back({p_lo, p_hi});
            }
        }
        return;
    }
}

bool LxTraceGpuMemory::ShouldCapturePhys(uint64_t phys_addr, uint64_t size) const {
    if (captured_bytes >= (64ull << 20)) return false;
    const uint64_t end = phys_addr + size;
    for (const auto& w : capture_windows) {
        if (phys_addr < w.phys_end && end > w.phys_start) return true;
    }
    return false;
}

bool LxTraceGpuMemory::ReadGpuBytes(uint64_t gpu_va, void* dst, size_t len) const {
    auto* out = static_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < len) {
        uint64_t phys = 0;
        if (!TranslateGpuToPhys(gpu_va + done, &phys)) return false;
        const uint64_t page_base = phys & ~0xFFFull;
        const size_t page_off = static_cast<size_t>(phys & 0xFFFu);
        const size_t avail = 4096 - page_off;
        const size_t take = (len - done) < avail ? (len - done) : avail;
        auto it = pages.find(page_base);
        if (it == pages.end() || it->second.size() < page_off + take) {
            // Unrecorded zero page
            std::memset(out + done, 0, take);
        } else {
            std::memcpy(out + done, it->second.data() + page_off, take);
        }
        done += take;
    }
    return true;
}

namespace {

struct LxFileHeader {
    char magic[8];
    uint32_t version;
    uint32_t header_size;
    uint8_t reserved[48];
};
static_assert(sizeof(LxFileHeader) == 64);

struct LxRecordHeader {
    uint32_t type;
    uint32_t reserved;
    uint64_t size;
};
static_assert(sizeof(LxRecordHeader) == 16);

struct LxGmmuMapRecord {
    uint32_t address_space;
    uint32_t kind;
    uint64_t gpu_address;
    uint64_t device_address;
    uint64_t size;
    uint8_t big_pages;
    uint8_t sparse;
    uint8_t padding[6];
};
static_assert(sizeof(LxGmmuMapRecord) == 40);

struct LxSmmuMapRecord {
    uint64_t device_address;
    uint64_t physical_address;
    uint64_t size;
};
static_assert(sizeof(LxSmmuMapRecord) == 24);

struct LxStateRecord {
    uint32_t kind;
    int32_t channel;
};

struct LxBlobRecord {
    uint64_t hash[2];
};

struct LxMemoryRecord {
    uint64_t physical_address;
    uint64_t size;
    uint64_t hash[2];
};
static_assert(sizeof(LxMemoryRecord) == 32);

struct LxSubmitRecord {
    int32_t channel;
    uint32_t entry_count;
    uint32_t prefetch_count;
    uint32_t offset_count;
    uint64_t word_count;
    uint32_t deferred_count;
    uint32_t padding;
};

constexpr uint32_t kRecConfig = 1;
constexpr uint32_t kRecGmmuMap = 3;
constexpr uint32_t kRecSmmuMap = 5;
constexpr uint32_t kRecState = 8;
constexpr uint32_t kRecBlob = 9;
constexpr uint32_t kRecMemory = 10;
constexpr uint32_t kRecSnapshotEnd = 11;
constexpr uint32_t kRecSubmit = 12;
constexpr uint32_t kRecPresent = 13;
constexpr uint32_t kRecEnd = 15;

constexpr uint32_t kStateKindMaxwell3D = 2;
constexpr uint32_t kStateKindKeplerCompute = 3;
constexpr uint32_t kStateKindMacroContext = 7;

class ZstdFileReader {
public:
    bool Open(FILE* fp) {
        fp_ = fp;
        dstream_ = ZSTD_createDStream();
        if (!dstream_) return false;
        ZSTD_initDStream(dstream_);
        in_buf_.resize(ZSTD_DStreamInSize());
        out_buf_.resize(ZSTD_DStreamOutSize());
        return true;
    }
    ~ZstdFileReader() {
        if (dstream_) ZSTD_freeDStream(dstream_);
    }

    bool ReadExact(void* dst, size_t len) {
        auto* out = static_cast<uint8_t*>(dst);
        while (len > 0) {
            if (out_pos_ < out_size_) {
                const size_t avail = out_size_ - out_pos_;
                const size_t take = avail < len ? avail : len;
                if (out) {
                    std::memcpy(out, out_buf_.data() + out_pos_, take);
                    out += take;
                }
                out_pos_ += take;
                len -= take;
                continue;
            }
            if (!Refill()) return false;
        }
        return true;
    }

    bool Skip(size_t len) { return ReadExact(nullptr, len); }

private:
    bool Refill() {
        out_pos_ = 0;
        out_size_ = 0;
        while (out_size_ == 0) {
            if (in_pos_ == in_size_) {
                in_size_ = std::fread(in_buf_.data(), 1, in_buf_.size(), fp_);
                in_pos_ = 0;
                if (in_size_ == 0) return false;
            }
            ZSTD_inBuffer zin{in_buf_.data(), in_size_, in_pos_};
            ZSTD_outBuffer zout{out_buf_.data(), out_buf_.size(), 0};
            const size_t rc = ZSTD_decompressStream(dstream_, &zout, &zin);
            in_pos_ = zin.pos;
            out_size_ = zout.pos;
            if (ZSTD_isError(rc)) return false;
            if (out_size_ == 0 && in_pos_ == in_size_ && std::feof(fp_)) return false;
        }
        return true;
    }

    FILE* fp_ = nullptr;
    ZSTD_DStream* dstream_ = nullptr;
    std::vector<uint8_t> in_buf_;
    std::vector<uint8_t> out_buf_;
    size_t in_pos_ = 0, in_size_ = 0;
    size_t out_pos_ = 0, out_size_ = 0;
};

bool LooksLikeSm86ShaderPage(const uint8_t* data, size_t len) {
    if (len < 128) return false;
    // 1. Check 256-byte-aligned NVIDIA Ampere/Turing SPH (Shader Program Header)
    for (size_t off = 0; off + 128 <= len; off += 256) {
        uint32_t w0 = 0, w1 = 0, w2 = 0, w3 = 0;
        std::memcpy(&w0, data + off + 0, 4);
        std::memcpy(&w1, data + off + 4, 4);
        std::memcpy(&w2, data + off + 8, 4);
        std::memcpy(&w3, data + off + 12, 4);
        const uint32_t sph_type = w0 & 0x1Fu;
        const uint32_t version = (w0 >> 5) & 0x1Fu;
        const uint32_t shader_type = (w0 >> 10) & 0xFu;
        const uint32_t res1 = (w0 >> 21) & 0x3u;
        const uint32_t res2 = (w0 >> 25) & 0x1u;
        if ((sph_type == 1 || sph_type == 2 || sph_type == 3) &&
            (version == 3 || version == 4) &&
            (shader_type >= 1 && shader_type <= 5) &&
            res1 == 0 && res2 == 0 &&
            (w1 < 0x100000u) && ((w0 | w1 | w2 | w3) != 0)) {
            return true;
        }
    }
    // 2. Check 16-byte-aligned SM86 unconditional EXIT (opcode 0x94D, PT=7 -> 0x794D in low 16 bits)
    for (size_t off = 0; off + 16 <= len; off += 16) {
        uint64_t lo = 0;
        std::memcpy(&lo, data + off, 8);
        if ((lo & 0xFFFFFFFFFFFFull) == 0x00000000794Dull) {
            return true;
        }
    }
    return false;
}

} // namespace

LxTraceReplayResult ReplayLxTraceToStage1(const char* path, Stage1FrontEnd& front,
                                          uint32_t max_frames, OnPresentCallback on_present,
                                          void* user, LxTraceGpuMemory* out_gpu_mem, LxTraceFullMemory* full) {
    LxTraceReplayResult res{};
    FILE* fp = std::fopen(path, "rb");
    if (!fp) return res;

    LxFileHeader hdr{};
    if (std::fread(&hdr, 1, sizeof(hdr), fp) != sizeof(hdr) ||
        std::memcmp(hdr.magic, "LXGTRACE", 8) != 0) {
        std::fclose(fp);
        return res;
    }

    res.opened = true;
    res.version = hdr.version;

    ZstdFileReader z;
    if (!z.Open(fp)) {
        std::fclose(fp);
        return res;
    }

    constexpr uint64_t kBlobArena = 64ull << 30; // sparse: only stored blobs take memory
    constexpr uint64_t kPhysSize = 64ull << 30; // sparse as well
#if defined(__linux__)
    if (full != nullptr && full->blob_arena == nullptr) {
        void* ba = mmap(nullptr, kBlobArena, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        full->phys_fd = memfd_create("lxtrace-phys", 0);
        void* pa = MAP_FAILED;
        if (full->phys_fd >= 0 && ftruncate(full->phys_fd, static_cast<off_t>(kPhysSize)) == 0) {
            pa = mmap(nullptr, kPhysSize, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_NORESERVE, full->phys_fd, 0);
        }
        if (ba == MAP_FAILED || pa == MAP_FAILED) {
            full = nullptr;
        } else {
            full->blob_arena = static_cast<uint8_t*>(ba);
            full->phys = static_cast<uint8_t*>(pa);
        }
    }
#else
    full = nullptr; // the device view needs memfd aliasing: host tool only
#endif
    auto blob_key = [](const uint64_t h[2]) { return h[0] ^ (h[1] * 0x9E3779B97F4A7C15ull); };

    bool in_stream = false;
    std::vector<uint32_t> scratch_words;
    std::vector<uint64_t> scratch_entries;
    std::vector<uint32_t> scratch_offsets;
    uint64_t last_blob_hash[2]{0, 0};
    std::vector<uint8_t> last_blob_bytes;
    uint32_t trail_pages = 0;
    LxRecordHeader rh{};

    while (z.ReadExact(&rh, sizeof(rh))) {
        if (rh.type == kRecEnd) break;

        if (rh.type == kRecConfig && rh.size > 0 && rh.size < 65536) {
            std::string cfg(static_cast<size_t>(rh.size), '\0');
            if (!z.ReadExact(cfg.data(), cfg.size())) break;
            if (cfg.size() > 160) cfg.resize(160);
            res.config_preview = cfg;
            continue;
        }
        if (rh.type == kRecGmmuMap && rh.size >= sizeof(LxGmmuMapRecord)) {
            LxGmmuMapRecord gm{};
            if (!z.ReadExact(&gm, sizeof(gm))) break;
            if (rh.size > sizeof(gm) && !z.Skip(rh.size - sizeof(gm))) break;
            if (full && gm.sparse == 0 && gm.size > 0) {
                full->gmmu->AddMap({gm.gpu_address, gm.device_address, gm.size, 0u, 0ull}, false);
                ++full->gmmu_map_count;
            }
            if (out_gpu_mem && gm.sparse == 0 && gm.size > 0) {
                out_gpu_mem->gmmu_maps.push_back({gm.gpu_address, gm.device_address, gm.size});
                ++res.gmmu_map_count;
            }
            continue;
        }
        if (rh.type == kRecSmmuMap && rh.size >= sizeof(LxSmmuMapRecord)) {
            LxSmmuMapRecord sm{};
            if (!z.ReadExact(&sm, sizeof(sm))) break;
            if (rh.size > sizeof(sm) && !z.Skip(rh.size - sizeof(sm))) break;
#if defined(__linux__)
            // Alias the physical pages at their device address, so a buffer the GPU sees as contiguous
            // is contiguous in the arena even when its physical pages are scattered.
            if (full && sm.size > 0 && ((sm.device_address | sm.physical_address | sm.size) & 0xFFFull) == 0 &&
                sm.device_address + sm.size <= full->arena_size && sm.physical_address + sm.size <= kPhysSize) {
                if (mmap(full->arena + sm.device_address, sm.size, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED,
                         full->phys_fd, static_cast<off_t>(sm.physical_address)) == MAP_FAILED) {
                    ++full->failed_maps;
                }
            } else if (full && sm.size > 0) {
                ++full->failed_maps;
            }
#endif
            if (out_gpu_mem && sm.size > 0) {
                out_gpu_mem->smmu_maps.push_back({sm.device_address, sm.physical_address, sm.size});
                ++res.smmu_map_count;
            }
            continue;
        }
        if (full && rh.type == kRecBlob && rh.size >= sizeof(LxBlobRecord)) {
            LxBlobRecord br{};
            if (!z.ReadExact(&br, sizeof(br))) break;
            const uint64_t len = rh.size - sizeof(br);
            if (full->blob_cursor + len > kBlobArena) {
                if (!z.Skip(len)) break;
                continue;
            }
            if (len > 0 && !z.ReadExact(full->blob_arena + full->blob_cursor, len)) break;
            full->blobs[blob_key(br.hash)] = {full->blob_cursor, len};
            full->blob_cursor += len;
            full->blob_bytes += len;
            continue;
        }
        if (full && rh.type == kRecMemory && rh.size >= sizeof(LxMemoryRecord)) {
            LxMemoryRecord mr{};
            if (!z.ReadExact(&mr, sizeof(mr))) break;
            if (rh.size > sizeof(mr) && !z.Skip(rh.size - sizeof(mr))) break;
            const auto it = full->blobs.find(blob_key(mr.hash));
            if (it == full->blobs.end() || it->second.second != mr.size) {
                ++full->missing_blobs;
            } else if (mr.physical_address + mr.size <= kPhysSize) {
                std::memcpy(full->phys + mr.physical_address, full->blob_arena + it->second.first, mr.size);
                full->memory_bytes += mr.size;
            }
            continue;
        }
        if (rh.type == kRecSnapshotEnd) {
            in_stream = true;
            if (rh.size > 0) z.Skip(rh.size);
            if (out_gpu_mem) {
                res.shader_heap_bytes_captured = out_gpu_mem->captured_bytes;
            }
            front.BeginFrame();
            continue;
        }

        if (!in_stream) {
            if (rh.type == kRecState && rh.size >= sizeof(LxStateRecord)) {
                LxStateRecord st{};
                if (!z.ReadExact(&st, sizeof(st))) break;
                const size_t rem = static_cast<size_t>(rh.size) - sizeof(st);

                if (st.kind == kStateKindMaxwell3D && rem >= Stage1FrontEnd::kNumRegs * sizeof(uint32_t)) {
                    std::vector<uint32_t> m3d_regs(Stage1FrontEnd::kNumRegs);
                    const size_t reg_bytes = m3d_regs.size() * sizeof(uint32_t);
                    if (!z.ReadExact(m3d_regs.data(), reg_bytes)) break;
                    front.SelectChannel(st.channel);
                    // Stage 1 keeps one 3D register file: the first channel's (the title's main queue).
                    const bool first_3d = !res.maxwell3d_restored;
                    if (first_3d) front.RestoreMaxwell3DRegs(m3d_regs.data(), m3d_regs.size());
                    res.maxwell3d_restored = true;
                    if (out_gpu_mem) {
                        for (const auto& s : front.DiscoveredShaders()) {
                            out_gpu_mem->AddCaptureRegionForGpuVa(s.gpu_va);
                        }
                    }
                    // Layout after the registers: shadow registers (same size), bound constant buffers
                    // (5 stages x 18 x {u64 address, u32 size, u8 enabled, pad}), root tables, the channel's
                    // macro data RAM (0xC00 words) and one flag word.
                    constexpr size_t kDramWords = 0xC00u;
                    constexpr size_t kCbStateBytes = 5u * 18u * 16u;
                    const size_t tail = (kDramWords + 1u) * sizeof(uint32_t);
                    if (rem >= 2u * reg_bytes + kCbStateBytes + tail) {
                        std::vector<uint32_t> shadow_regs(Stage1FrontEnd::kNumRegs);
                        std::vector<uint8_t> cbs(kCbStateBytes);
                        std::vector<uint32_t> dram(kDramWords);
                        if (!z.ReadExact(shadow_regs.data(), reg_bytes) || !z.ReadExact(cbs.data(), cbs.size()) ||
                            !z.Skip(rem - 2u * reg_bytes - kCbStateBytes - tail) ||
                            !z.ReadExact(dram.data(), kDramWords * sizeof(uint32_t)) || !z.Skip(sizeof(uint32_t))) {
                            break;
                        }
                        if (first_3d) front.RestoreMaxwell3DShadowRegs(shadow_regs.data(), shadow_regs.size());
                        front.RestoreMacroDataRam(dram.data(), dram.size());
                        for (uint32_t i = 0; first_3d && i < 5u * 18u; ++i) {
                            uint64_t va = 0;
                            uint32_t sz = 0;
                            std::memcpy(&va, cbs.data() + i * 16u, 8);
                            std::memcpy(&sz, cbs.data() + i * 16u + 8u, 4);
                            front.RestoreConstBuffer(i / 18u, i % 18u, va, sz, cbs[i * 16u + 12u] != 0);
                        }
                    } else if (rem > reg_bytes && !z.Skip(rem - reg_bytes)) {
                        break;
                    }
                    continue;
                }

                // Layout: legacy regs (0xCF8 words), launch description (0x40), then the native register
                // file the Switch 2 compute macros read and write.
                constexpr size_t kComputeNativeOff = (0xCF8u + 0x40u) * sizeof(uint32_t);
                if (st.kind == kStateKindKeplerCompute && rem >= kComputeNativeOff + 0x800u * sizeof(uint32_t)) {
                    std::vector<uint32_t> regs(0x800u);
                    if (!z.Skip(kComputeNativeOff) || !z.ReadExact(regs.data(), regs.size() * sizeof(uint32_t))) break;
                    front.SelectChannel(st.channel);
                    // The native file is 0x1000 words; the "uploaded own macros" flag follows it.
                    uint32_t uploaded = 0;
                    size_t left = rem - kComputeNativeOff - regs.size() * sizeof(uint32_t);
                    if (left >= 0x800u * sizeof(uint32_t) + sizeof(uint32_t)) {
                        if (!z.Skip(0x800u * sizeof(uint32_t)) || !z.ReadExact(&uploaded, sizeof(uploaded))) break;
                        left -= 0x800u * sizeof(uint32_t) + sizeof(uint32_t);
                    }
                    front.RestoreComputeState(regs.data(), regs.size(), uploaded != 0);
                    if (left > 0 && !z.Skip(left)) break;
                    continue;
                }

                constexpr size_t kCodeWords = 0x8000;
                constexpr size_t kPosSlots = 0x80;
                constexpr size_t kGfxPartBytes = (kCodeWords + 2 + kPosSlots) * sizeof(uint32_t);
                if (st.kind == kStateKindMacroContext && rem >= kGfxPartBytes) {
                    std::vector<uint32_t> code(kCodeWords);
                    uint32_t meta[2]{};
                    uint32_t positions[kPosSlots]{};
                    if (!z.ReadExact(code.data(), kCodeWords * sizeof(uint32_t)) ||
                        !z.ReadExact(meta, sizeof(meta)) ||
                        !z.ReadExact(positions, sizeof(positions))) {
                        break;
                    }
                    res.macro_slots_loaded =
                        front.Mme64().LoadSharedMacroBank(code.data(), kCodeWords, positions, kPosSlots);
                    front.RestoreGraphicsMacros(code.data(), kCodeWords, positions, kPosSlots);
                    res.macro_context_restored = (res.macro_slots_loaded > 0);
                    size_t left = rem - kGfxPartBytes;
                    if (left >= kGfxPartBytes) { // the compute engine's bank follows in the same layout
                        if (!z.ReadExact(code.data(), kCodeWords * sizeof(uint32_t)) ||
                            !z.ReadExact(meta, sizeof(meta)) ||
                            !z.ReadExact(positions, sizeof(positions))) {
                            break;
                        }
                        front.RestoreComputeMacros(code.data(), kCodeWords, positions, kPosSlots);
                        left -= kGfxPartBytes;
                    }
                    if (left > 0 && !z.Skip(left)) break;
                    continue;
                }

                ++res.snapshot_records_skipped;
                if (rem > 0 && !z.Skip(rem)) break;
                continue;
            }

            if (out_gpu_mem && rh.type == kRecBlob && rh.size >= sizeof(LxBlobRecord)) {
                LxBlobRecord br{};
                if (!z.ReadExact(&br, sizeof(br))) break;
                const size_t data_len = static_cast<size_t>(rh.size) - sizeof(br);
                if (data_len > 0 && data_len <= 65536) {
                    last_blob_hash[0] = br.hash[0];
                    last_blob_hash[1] = br.hash[1];
                    last_blob_bytes.resize(data_len);
                    if (!z.ReadExact(last_blob_bytes.data(), data_len)) break;
                } else {
                    last_blob_hash[0] = last_blob_hash[1] = 0;
                    last_blob_bytes.clear();
                    if (data_len > 0 && !z.Skip(data_len)) break;
                }
                continue;
            }

            if (out_gpu_mem && rh.type == kRecMemory && rh.size >= sizeof(LxMemoryRecord)) {
                LxMemoryRecord mr{};
                if (!z.ReadExact(&mr, sizeof(mr))) break;
                if (rh.size > sizeof(mr) && !z.Skip(rh.size - sizeof(mr))) break;
                if (mr.size > 0 && mr.size == last_blob_bytes.size() &&
                    mr.hash[0] == last_blob_hash[0] && mr.hash[1] == last_blob_hash[1] &&
                    out_gpu_mem->captured_bytes < (128ull << 20)) {
                    const bool is_shader = LooksLikeSm86ShaderPage(last_blob_bytes.data(), last_blob_bytes.size());
                    if (is_shader) {
                        trail_pages = 7; // Capture up to 32 KiB following any SPH/EXIT page
                    }
                    if (is_shader || trail_pages > 0 ||
                        out_gpu_mem->ShouldCapturePhys(mr.physical_address, mr.size)) {
                        if (!is_shader && trail_pages > 0) --trail_pages;
                        // Store 4 KiB pages into out_gpu_mem->pages
                        size_t off = 0;
                        while (off < mr.size) {
                            const uint64_t addr = mr.physical_address + off;
                            const uint64_t pbase = addr & ~0xFFFull;
                            const size_t poff = static_cast<size_t>(addr & 0xFFFu);
                            const size_t take = (mr.size - off) < (4096 - poff) ? (mr.size - off) : (4096 - poff);
                            auto& pg = out_gpu_mem->pages[pbase];
                            if (pg.empty()) {
                                pg.resize(4096, 0);
                                out_gpu_mem->captured_bytes += 4096;
                            }
                            std::memcpy(pg.data() + poff, last_blob_bytes.data() + off, take);
                            off += take;
                        }
                    }
                }
                continue;
            }

            ++res.snapshot_records_skipped;
            if (rh.size > 0 && !z.Skip(rh.size)) break;
            continue;
        }

        if (rh.type == kRecSubmit && rh.size >= sizeof(LxSubmitRecord)) {
            LxSubmitRecord sr{};
            if (!z.ReadExact(&sr, sizeof(sr))) break;

            const size_t skip_prefix = static_cast<size_t>(sr.entry_count) * 8 +
                                       static_cast<size_t>(sr.prefetch_count) * 4 +
                                       static_cast<size_t>(sr.offset_count) * 4;
            const size_t words_bytes = static_cast<size_t>(sr.word_count) * 4;
            if (full) full->deferred_entries += sr.deferred_count;
            const size_t consumed = sizeof(sr) + skip_prefix + words_bytes;
            if (consumed <= rh.size && sr.word_count > 0 && sr.word_count <= 4 * 1024 * 1024) {
                scratch_entries.resize(sr.entry_count);
                scratch_offsets.resize(sr.offset_count);
                scratch_words.resize(static_cast<size_t>(sr.word_count));
                if (!z.ReadExact(scratch_entries.data(), scratch_entries.size() * 8) ||
                    !z.Skip(static_cast<size_t>(sr.prefetch_count) * 4) ||
                    !z.ReadExact(scratch_offsets.data(), scratch_offsets.size() * 4) ||
                    !z.ReadExact(scratch_words.data(), words_bytes)) {
                    break;
                }
                // One call per GPFIFO entry with its GPU address, as the live path does: Stage 1 tells a
                // macro parameter that lives in GPU-written memory by its entry boundary.
                front.SelectChannel(sr.channel);
                bool per_entry = sr.entry_count > 0 && sr.offset_count == sr.entry_count;
                for (uint32_t e = 0; per_entry && e < sr.entry_count; ++e) {
                    per_entry = scratch_offsets[e] + ((scratch_entries[e] >> 42) & 0x1FFFFFull) <= sr.word_count;
                }
                if (per_entry) {
                    for (uint32_t e = 0; e < sr.entry_count; ++e) {
                        front.ProcessPushbuffer(scratch_words.data() + scratch_offsets[e],
                                                static_cast<size_t>((scratch_entries[e] >> 42) & 0x1FFFFFull),
                                                scratch_entries[e] & 0xFFFFFFFFFFull);
                    }
                } else {
                    front.ProcessPushbuffer(scratch_words.data(), scratch_words.size());
                }
                if (rh.size > consumed && !z.Skip(rh.size - consumed)) break;
            } else {
                if (!z.Skip(rh.size - sizeof(sr))) break;
            }
            continue;
        }
        if (rh.type == kRecPresent) {
            if (rh.size > 0 && !z.Skip(rh.size)) break;
            front.EndFrame();
            if (on_present) {
                on_present(res.frames_replayed, front, user);
            }
            ++res.frames_replayed;
            if (res.frames_replayed >= max_frames) break;
            front.BeginFrame();
            continue;
        }
        if (rh.size > 0 && !z.Skip(rh.size)) break;
    }

    std::fclose(fp);
    return res;
}

} // namespace mariachii::gpu
