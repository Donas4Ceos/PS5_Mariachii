// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "loader/nup_archive.h"
#include "loader/zstd_seek.h"

#include <zstd.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

int g_failures = 0;

void CheckImpl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL line %d: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(cond) CheckImpl((cond), #cond, __LINE__)

std::vector<uint8_t> MakeSyntheticPayload(size_t size, uint64_t seed) {
    std::vector<uint8_t> data(size);
    uint64_t rng = seed;
    auto next_u32 = [&]() -> uint32_t {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        return static_cast<uint32_t>((rng * 2685821657736338717ull) >> 32);
    };
    for (size_t off = 0; off < size;) {
        const size_t blk = std::min<size_t>(65536u, size - off);
        const uint32_t mode = static_cast<uint32_t>((off >> 16) % 4u);
        if (mode == 0u) {
            std::memset(data.data() + off, static_cast<int>((off >> 16) & 0xFFu), blk);
        } else if (mode == 1u) {
            for (size_t j = 0; j < blk; ++j) {
                data[off + j] = static_cast<uint8_t>(((j * 17u + (off >> 12)) ^ (j >> 3)) & 0x7Fu);
            }
        } else if (mode == 2u && off >= 1048576u) {
            std::memcpy(data.data() + off, data.data() + (off - 900000u), blk);
            data[off + 9] ^= 0x3Cu;
        } else {
            for (size_t j = 0; j < blk; ++j) {
                data[off + j] = static_cast<uint8_t>(next_u32() & 0xFFu);
            }
        }
        off += blk;
    }
    return data;
}

std::vector<uint8_t> CompressZstd(const std::vector<uint8_t>& plain, int window_log, int level) {
    ZSTD_CCtx* cctx = ZSTD_createCCtx();
    CHECK(cctx != nullptr);
    if (!cctx) return {};
    ZSTD_CCtx_setParameter(cctx, ZSTD_c_compressionLevel, level);
    ZSTD_CCtx_setParameter(cctx, ZSTD_c_windowLog, window_log);
    ZSTD_CCtx_setParameter(cctx, ZSTD_c_checksumFlag, 1);
    std::vector<uint8_t> comp(ZSTD_compressBound(plain.size()));
    const size_t csz = ZSTD_compress2(cctx, comp.data(), comp.size(), plain.data(), plain.size());
    ZSTD_freeCCtx(cctx);
    CHECK(!ZSTD_isError(csz));
    if (ZSTD_isError(csz)) return {};
    comp.resize(csz);
    return comp;
}

std::vector<uint8_t> MakeMinimalNpdm(uint64_t program_id) {
    std::vector<uint8_t> npdm(0x80u + 0x20u, 0u);
    std::memcpy(npdm.data(), "META", 4);
    const uint32_t aci_off = 0x80u;
    const uint32_t aci_sz = 0x20u;
    std::memcpy(npdm.data() + 0x70u, &aci_off, 4);
    std::memcpy(npdm.data() + 0x74u, &aci_sz, 4);
    std::memcpy(npdm.data() + aci_off, "ACI0", 4);
    std::memcpy(npdm.data() + aci_off + 0x10u, &program_id, 8);
    return npdm;
}

bool WriteSingleFileNup(const char* out_path, uint64_t program_id, const char* romfs_name,
                        uint64_t raw_size, const std::vector<uint8_t>& blob, uint8_t codec) {
    const std::vector<uint8_t> f_main = {0x00, 0x00, 0x00, 0x00};
    const std::vector<uint8_t> npdm = MakeMinimalNpdm(program_id);

    std::string pool;
    auto add_str = [&](const char* s) -> std::pair<uint32_t, uint32_t> {
        const uint32_t off = static_cast<uint32_t>(pool.size());
        const uint32_t len = static_cast<uint32_t>(std::strlen(s));
        pool.append(s, len);
        return {off, len};
    };
    const auto s_empty = add_str("");
    const auto s_exe = add_str("exefs");
    const auto s_rom = add_str("romfs");
    const auto s_main = add_str("main");
    const auto s_npdm = add_str("main.npdm");
    const auto s_data = add_str(romfs_name);

    const uint32_t kids[5] = {1u, 2u, 3u, 4u, 5u};
    const uint64_t pool_off = 0x30u + 0x40u + 3u * 0x18u + 3u * 0x50u + sizeof(kids);
    const uint64_t toc_sz = pool_off + pool.size();
    const uint64_t blob_off = (0x80u + toc_sz + 15ull) & ~15ull;
    const uint64_t e0 = blob_off;
    const uint64_t e1 = (e0 + f_main.size() + 15ull) & ~15ull;
    const uint64_t e2 = (e1 + npdm.size() + 15ull) & ~15ull;
    const uint64_t file_sz = e2 + blob.size();

    std::vector<uint8_t> img(static_cast<size_t>(file_sz), 0u);
    std::memcpy(img.data(), "NUP\x01", 4);
    const uint16_t hsz = 0x80u, hver = 1u;
    const uint64_t toc_off = 0x80u;
    const uint32_t pkg_cnt = 1u;
    std::memcpy(img.data() + 0x04, &hsz, 2);
    std::memcpy(img.data() + 0x06, &hver, 2);
    std::memcpy(img.data() + 0x08, &toc_off, 8);
    std::memcpy(img.data() + 0x10, &toc_sz, 8);
    std::memcpy(img.data() + 0x38, &blob_off, 8);
    std::memcpy(img.data() + 0x40, &file_sz, 8);
    std::memcpy(img.data() + 0x48, &pkg_cnt, 4);

    uint8_t* t = img.data() + toc_off;
    const uint32_t tmag = 0x01434F54u;
    const uint64_t dirc = 3u, filec = 3u, psz = pool.size();
    std::memcpy(t + 0x00, &tmag, 4);
    std::memcpy(t + 0x04, &pkg_cnt, 4);
    std::memcpy(t + 0x08, &dirc, 8);
    std::memcpy(t + 0x10, &filec, 8);
    std::memcpy(t + 0x18, &pool_off, 8);
    std::memcpy(t + 0x20, &psz, 8);

    size_t p = 0x30u;
    const uint32_t root = 0u, exe = 1u, rom = 2u, ver = 0u;
    std::memcpy(t + p + 0x00, &program_id, 8);
    std::memcpy(t + p + 0x08, &root, 4);
    std::memcpy(t + p + 0x0C, &exe, 4);
    std::memcpy(t + p + 0x10, &rom, 4);
    std::memcpy(t + p + 0x14, &ver, 4);
    t[p + 0x18] = mariachii::loader::NupArchive::kPkgBase;
    p += 0x40u;

    auto put_dir = [&](std::pair<uint32_t, uint32_t> nm, uint32_t fc, uint32_t cc) {
        std::memcpy(t + p + 0x00, &nm.first, 4);
        std::memcpy(t + p + 0x04, &nm.second, 4);
        std::memcpy(t + p + 0x08, &fc, 4);
        std::memcpy(t + p + 0x0C, &cc, 4);
        p += 0x18u;
    };
    put_dir(s_empty, 0u, 2u);
    put_dir(s_exe, 2u, 2u);
    put_dir(s_rom, 4u, 1u);

    auto put_file = [&](std::pair<uint32_t, uint32_t> nm, uint64_t sz, uint64_t eo, uint64_t esz, uint8_t c) {
        std::memcpy(t + p + 0x00, &nm.first, 4);
        std::memcpy(t + p + 0x04, &nm.second, 4);
        std::memcpy(t + p + 0x08, &sz, 8);
        std::memcpy(t + p + 0x10, &eo, 8);
        std::memcpy(t + p + 0x18, &esz, 8);
        t[p + 0x40] = c;
        p += 0x50u;
    };
    put_file(s_main, f_main.size(), e0, f_main.size(), mariachii::loader::NupArchive::kCodecRaw);
    put_file(s_npdm, npdm.size(), e1, npdm.size(), mariachii::loader::NupArchive::kCodecRaw);
    put_file(s_data, raw_size, e2, blob.size(), codec);

    std::memcpy(t + p, kids, sizeof(kids));
    std::memcpy(t + pool_off, pool.data(), pool.size());
    std::memcpy(img.data() + e0, f_main.data(), f_main.size());
    std::memcpy(img.data() + e1, npdm.data(), npdm.size());
    std::memcpy(img.data() + e2, blob.data(), blob.size());

    FILE* fp = std::fopen(out_path, "wb");
    if (!fp) return false;
    const bool ok = std::fwrite(img.data(), 1, img.size(), fp) == img.size();
    std::fclose(fp);
    return ok;
}

void TestZstdSeekAdaptiveStrideAndCheckpointLru() {
    std::printf("[zstd_seek_test] adaptive 4 MiB stride + checkpoint RAM LRU...\n");
    const size_t raw_sz = (28u * 1024u * 1024u) + 3333u;
    const auto plain = MakeSyntheticPayload(raw_sz, 0xA1B2C3D4E5F60718ull);
    const auto comp = CompressZstd(plain, 21, 3);
    CHECK(!comp.empty());

    const char* src_path = "/tmp/mariachii_zseek_unit_src.bin";
    const char* zidx_path = "/tmp/mariachii_zseek_unit.zidx";
    ::unlink(src_path);
    ::unlink(zidx_path);
    {
        FILE* fp = std::fopen(src_path, "wb");
        CHECK(fp != nullptr);
        if (!fp) return;
        std::fwrite(comp.data(), 1, comp.size(), fp);
        std::fclose(fp);
    }

    const int fd = ::open(src_path, O_RDONLY);
    CHECK(fd >= 0);

    // stride_override = 0 must select 4 MiB adaptive stride (not old 12 MiB), yielding >= 7 checkpoints.
    mariachii::loader::ZstdSeekIndex zidx;
    CHECK(zidx.BuildAndOpen(zidx_path, "unit_28m.bin", fd, 0ull, comp.size(), raw_sz));
    CHECK(zidx.CheckpointCount() >= 7u);

    // Force repeated backward/forward seeks across the same checkpoints to hit the RAM LRU.
    const uint64_t offsets[] = {
        (9u * 1024u * 1024u) + 123u,
        (21u * 1024u * 1024u) + 456u,
        (13u * 1024u * 1024u) + 789u,
        (25u * 1024u * 1024u) + 111u,
    };
    std::vector<uint8_t> buf(4096u, 0u);
    for (int round = 0; round < 20; ++round) {
        const uint64_t off = offsets[round % 4];
        const size_t n = zidx.ReadRange(off, buf.data(), buf.size());
        CHECK(n == buf.size());
        CHECK(std::memcmp(buf.data(), plain.data() + off, buf.size()) == 0);
    }
    CHECK(zidx.CheckpointCacheMisses() > 0u);
    CHECK(zidx.CheckpointCacheHits() > 0u);

    // 4-thread concurrent random seeks must return bit-exact bytes under shared LRU cache.
    std::atomic<bool> thread_ok{true};
    std::vector<std::thread> workers;
    for (int tid = 0; tid < 4; ++tid) {
        workers.emplace_back([&, tid]() {
            uint64_t rng = 0x123456789ABCDEF0ull ^ (static_cast<uint64_t>(tid) * 0x9E3779B97F4A7C15ull);
            std::vector<uint8_t> local(32768u, 0u);
            for (int iter = 0; iter < 32; ++iter) {
                rng ^= rng >> 12;
                rng ^= rng << 25;
                rng ^= rng >> 27;
                const uint64_t off = rng % (raw_sz - local.size());
                const size_t got = zidx.ReadRange(off, local.data(), local.size());
                if (got != local.size() || std::memcmp(local.data(), plain.data() + off, local.size()) != 0) {
                    thread_ok.store(false, std::memory_order_relaxed);
                    return;
                }
            }
        });
    }
    for (auto& t : workers) t.join();
    CHECK(thread_ok.load());

    zidx.Close();
    ::close(fd);
    ::unlink(zidx_path);
    ::unlink(src_path);
}

void TestNupSingleflightAndPrewarmAlignment() {
    std::printf("[zstd_seek_test] NupArchive singleflight dedup + prewarm threshold alignment...\n");
    const char* nup_path = "/tmp/mariachii_nup_sf_unit.nup";
    const char* cache_dir = "/tmp/mariachii_nup_sf_cache";
    ::unlink(nup_path);

    // Part A: 12 MiB zstd member (<= kSpillThreshold) read concurrently by 6 threads.
    const size_t sf_sz = 12u * 1024u * 1024u;
    const auto sf_plain = MakeSyntheticPayload(sf_sz, 0xCAFEBABE13579BDFull);
    const auto sf_comp = CompressZstd(sf_plain, 21, 1);
    CHECK(!sf_comp.empty());
    CHECK(WriteSingleFileNup(nup_path, 0x0400999900001000ull, "shared_pack.bin",
                             sf_sz, sf_comp, mariachii::loader::NupArchive::kCodecZstd));

    mariachii::loader::NupArchive nup;
    CHECK(nup.Open(nup_path, cache_dir));
    const uint32_t fidx = nup.FindChildFile(nup.Selected().base_romfs_dir, "shared_pack.bin");
    CHECK(fidx != UINT32_MAX);

    constexpr int kThreads = 6;
    std::atomic<int> ready{0};
    std::atomic<bool> go{false};
    std::atomic<bool> all_ok{true};
    std::vector<std::thread> threads;
    for (int i = 0; i < kThreads; ++i) {
        threads.emplace_back([&, i]() {
            const uint64_t off = static_cast<uint64_t>(i) * 1024u * 1024u + 17u;
            std::vector<uint8_t> out(65536u, 0u);
            ready.fetch_add(1, std::memory_order_release);
            while (!go.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
            const size_t got = nup.ReadFileRange(fidx, off, out.data(), out.size());
            if (got != out.size() || std::memcmp(out.data(), sf_plain.data() + off, out.size()) != 0) {
                all_ok.store(false, std::memory_order_relaxed);
            }
        });
    }
    while (ready.load(std::memory_order_acquire) < kThreads) {
        std::this_thread::yield();
    }
    go.store(true, std::memory_order_release);
    for (auto& t : threads) t.join();
    CHECK(all_ok.load());

    nup.Close();
    ::unlink(nup_path);

    // Part B: 26 MiB zstd member (between 24 MiB kSpillThreshold and old 48 MiB kPrewarmThreshold)
    // must be pre-warmed into a .zidx file by PrewarmLargeZstd().
    const size_t pw_sz = 26u * 1024u * 1024u;
    const auto pw_plain = MakeSyntheticPayload(pw_sz, 0x0F1E2D3C4B5A6978ull);
    const auto pw_comp = CompressZstd(pw_plain, 21, 1);
    CHECK(!pw_comp.empty());
    constexpr uint64_t kPwTid = 0x0400999900002000ull;
    CHECK(WriteSingleFileNup(nup_path, kPwTid, "mid_archive.bin",
                             pw_sz, pw_comp, mariachii::loader::NupArchive::kCodecZstd));

    char zidx_expected[512]{};
    std::snprintf(zidx_expected, sizeof(zidx_expected), "%s/nup_%016llX_2_%llu.zidx",
                  cache_dir, static_cast<unsigned long long>(kPwTid),
                  static_cast<unsigned long long>(pw_sz));
    ::unlink(zidx_expected);

    CHECK(nup.Open(nup_path, cache_dir));
    CHECK(nup.PrewarmLargeZstd());
    struct stat st{};
    CHECK(::stat(zidx_expected, &st) == 0 && st.st_size >= 64);

    const uint32_t pw_idx = nup.FindChildFile(nup.Selected().base_romfs_dir, "mid_archive.bin");
    CHECK(pw_idx != UINT32_MAX);
    std::vector<uint8_t> sample(8192u, 0u);
    const uint64_t sample_off = 19u * 1024u * 1024u + 555u;
    CHECK(nup.ReadFileRange(pw_idx, sample_off, sample.data(), sample.size()) == sample.size());
    CHECK(std::memcmp(sample.data(), pw_plain.data() + sample_off, sample.size()) == 0);

    nup.Close();
    ::unlink(zidx_expected);
    ::rmdir(cache_dir);
    ::unlink(nup_path);
}

void TestZstdSeekV2CompressedAndSharedLru() {
    std::printf("[zstd_seek_test] v2 compressed checkpoints + 2 MiB stride (1 MiB win) + shared 64 MiB LRU...\n");
    const size_t raw_sz = (26u * 1024u * 1024u) + 777u;
    const auto plain = MakeSyntheticPayload(raw_sz, 0x55AA123456789ABCull);
    const auto comp = CompressZstd(plain, 20, 3); // 1 MiB window
    CHECK(!comp.empty());

    const char* src_path = "/tmp/mariachii_zseek_v2_src.bin";
    const char* zidx_a_path = "/tmp/mariachii_zseek_v2_a.zidx";
    const char* zidx_b_path = "/tmp/mariachii_zseek_v2_b.zidx";
    ::unlink(src_path);
    ::unlink(zidx_a_path);
    ::unlink(zidx_b_path);
    {
        FILE* fp = std::fopen(src_path, "wb");
        CHECK(fp != nullptr);
        if (!fp) return;
        std::fwrite(comp.data(), 1, comp.size(), fp);
        std::fclose(fp);
    }
    // Write a fake v1 header and confirm OpenExisting rejects it (version bump guard).
    {
        uint8_t v1_hdr[64]{};
        std::memcpy(v1_hdr, "ZIDX\x01\x00\x00\x00", 8);
        FILE* fp = std::fopen(zidx_a_path, "wb");
        CHECK(fp != nullptr);
        if (fp) {
            std::fwrite(v1_hdr, 1, sizeof(v1_hdr), fp);
            std::fclose(fp);
        }
    }
    const int fd = ::open(src_path, O_RDONLY);
    CHECK(fd >= 0);

    mariachii::loader::ZstdSeekIndex za, zb;
    CHECK(!za.OpenExisting(zidx_a_path, fd, 0ull, comp.size(), raw_sz));
    CHECK(za.BuildAndOpen(zidx_a_path, "unit_v2_a.bin", fd, 0ull, comp.size(), raw_sz));
    // 1 MiB window selects kMinStride = 2 MiB -> >= 12 checkpoints for 26 MiB.
    CHECK(za.CheckpointCount() >= 12u);

    // Verify compressed checkpoint .zidx is significantly smaller than uncompressed (12 * 1 MiB = 12 MiB).
    struct stat st{};
    CHECK(::stat(zidx_a_path, &st) == 0);
    const uint64_t approx_uncomp = static_cast<uint64_t>(za.CheckpointCount()) * (1024ull * 1024ull);
    CHECK(static_cast<uint64_t>(st.st_size) < approx_uncomp);

    CHECK(zb.BuildAndOpen(zidx_b_path, "unit_v2_b.bin", fd, 0ull, comp.size(), raw_sz));
    CHECK(mariachii::loader::ZstdSeekIndex::SharedCacheCapBytes() == 64ull * 1024ull * 1024ull);

    std::vector<uint8_t> buf(16384u, 0u);
    const uint64_t base_before = mariachii::loader::ZstdSeekIndex::SharedCacheBytes();
    const uint64_t test_offs[] = {
        (5u * 1024u * 1024u) + 33u,
        (11u * 1024u * 1024u) + 4097u,
        (19u * 1024u * 1024u) + 99u,
        (25u * 1024u * 1024u) + 5u,
    };
    for (uint64_t off : test_offs) {
        CHECK(za.ReadRange(off, buf.data(), buf.size()) == buf.size());
        CHECK(std::memcmp(buf.data(), plain.data() + off, buf.size()) == 0);
        CHECK(zb.ReadRange(off, buf.data(), buf.size()) == buf.size());
        CHECK(std::memcmp(buf.data(), plain.data() + off, buf.size()) == 0);
    }
    const uint64_t bytes_both = mariachii::loader::ZstdSeekIndex::SharedCacheBytes();
    CHECK(bytes_both > base_before);
    CHECK(bytes_both <= mariachii::loader::ZstdSeekIndex::SharedCacheCapBytes());

    // Closing archive A must release A's cached checkpoints while keeping B's alive.
    za.Close();
    const uint64_t bytes_after_a = mariachii::loader::ZstdSeekIndex::SharedCacheBytes();
    CHECK(bytes_after_a < bytes_both);
    CHECK(bytes_after_a > base_before);

    // Closing archive B must release B's cached checkpoints cleanly (no leaks).
    zb.Close();
    CHECK(mariachii::loader::ZstdSeekIndex::SharedCacheBytes() == base_before);

    ::close(fd);
    ::unlink(zidx_a_path);
    ::unlink(zidx_b_path);
    ::unlink(src_path);
}

} // namespace

int main() {
    TestZstdSeekAdaptiveStrideAndCheckpointLru();
    TestZstdSeekV2CompressedAndSharedLru();
    TestNupSingleflightAndPrewarmAlignment();
    if (g_failures == 0) {
        std::printf("[zstd_seek_test] PASS\n");
        return 0;
    }
    std::fprintf(stderr, "[zstd_seek_test] FAIL (%d checks)\n", g_failures);
    return 1;
}
