// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "platform/hot_abi.h"
#include "platform/hot_config.h"
#include "platform/hot_loader.h"

#include <atomic>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

#define CHECK(expr)                                                               \
    do {                                                                          \
        if (!(expr)) {                                                            \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr);  \
            return false;                                                         \
        }                                                                         \
    } while (0)

namespace {

using namespace mariachii::hot;

struct SampleSemInput {
    uint32_t kind;
    uint32_t payload;
};

struct SampleSemResult {
    uint32_t decision;
    uint32_t reload_gen;
    uint32_t call_count;
    uint32_t payload_echo;
    uint64_t timestamp_ns;
};

// Track host API invocations & allocation balance across reloads and detach.
std::atomic<uint64_t> g_allocs{0};
std::atomic<uint64_t> g_frees{0};
std::atomic<uint64_t> g_now_calls{0};
std::atomic<uint64_t> g_memcpy_calls{0};
std::atomic<uint64_t> g_frame_counter{42};

uint64_t TestNowNs() {
    return 1'000'000ull + g_now_calls.fetch_add(1u, std::memory_order_relaxed);
}

uint64_t TestCurrentFrame() {
    return g_frame_counter.load(std::memory_order_relaxed);
}

void* TestAlloc(size_t sz, size_t align) {
    g_allocs.fetch_add(1u, std::memory_order_relaxed);
    size_t a = align < sizeof(void*) ? sizeof(void*) : align;
    void* p = nullptr;
    if (posix_memalign(&p, a, sz ? sz : 1u) != 0) return nullptr;
    std::memset(p, 0, sz);
    return p;
}

void TestFree(void* p) {
    if (p) g_frees.fetch_add(1u, std::memory_order_relaxed);
    std::free(p);
}

void* TestMemcpy(void* dst, const void* src, size_t n) {
    g_memcpy_calls.fetch_add(1u, std::memory_order_relaxed);
    return std::memcpy(dst, src, n);
}

HotHostApi MakeInstrumentedHostApi() {
    HotHostApi api{};
    api.abi_version = kHotAbiVersion;
    api.struct_size = static_cast<uint32_t>(sizeof(HotHostApi));
    api.now_ns = &TestNowNs;
    api.alloc_bytes = &TestAlloc;
    api.free_bytes = &TestFree;
    api.mem_copy = &TestMemcpy;
    api.current_frame = &TestCurrentFrame;
    return api;
}

bool ReadFileBytes(const char* path, std::vector<uint8_t>& out) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return false;
    const std::streamsize sz = f.tellg();
    if (sz <= 0) return false;
    out.resize(static_cast<size_t>(sz));
    f.seekg(0, std::ios::beg);
    return static_cast<bool>(f.read(reinterpret_cast<char*>(out.data()), sz));
}

std::string RepoRootDir() {
    std::string file = __FILE__;
    const size_t pos = file.rfind("/host/hot_loader_test.cpp");
    if (pos != std::string::npos) {
        return file.substr(0, pos);
    }
    return ".";
}

bool CompileHotModuleToBytes(const std::string& repo_root, const std::string& rel_src,
                             const std::string& extra_flags, const std::string& tmp_dir,
                             const std::string& out_name, std::vector<uint8_t>& out_bytes) {
    const std::string src_path = repo_root + "/" + rel_src;
    const std::string obj_path = tmp_dir + "/" + out_name;
    const std::string cmd =
        "g++ -std=c++20 -O3 -fPIC -fno-exceptions -fno-rtti -fno-stack-protector "
        "-Wall -Wextra -Werror -Wno-unused-parameter " + extra_flags +
        " -I\"" + repo_root + "\" -c \"" + src_path + "\" -o \"" + obj_path + "\"";
    const int rc = std::system(cmd.c_str());
    if (rc != 0) {
        std::fprintf(stderr, "Failed to compile %s (rc=%d)\n", src_path.c_str(), rc);
        return false;
    }
    const bool ok = ReadFileBytes(obj_path.c_str(), out_bytes);
    (void)std::remove(obj_path.c_str());
    return ok;
}

// Build a minimal synthetic ELF64 ET_REL x86-64 .o in memory for negative validation tests.
struct SynthElf64Ehdr {
    uint8_t e_ident[16];
    uint16_t e_type;
    uint16_t e_machine;
    uint32_t e_version;
    uint64_t e_entry;
    uint64_t e_phoff;
    uint64_t e_shoff;
    uint32_t e_flags;
    uint16_t e_ehsize;
    uint16_t e_phentsize;
    uint16_t e_phnum;
    uint16_t e_shentsize;
    uint16_t e_shnum;
    uint16_t e_shstrndx;
};
struct SynthElf64Shdr {
    uint32_t sh_name;
    uint32_t sh_type;
    uint64_t sh_flags;
    uint64_t sh_addr;
    uint64_t sh_offset;
    uint64_t sh_size;
    uint32_t sh_link;
    uint32_t sh_info;
    uint64_t sh_addralign;
    uint64_t sh_entsize;
};
struct SynthElf64Sym {
    uint32_t st_name;
    uint8_t st_info;
    uint8_t st_other;
    uint16_t st_shndx;
    uint64_t st_value;
    uint64_t st_size;
};
struct SynthElf64Rela {
    uint64_t r_offset;
    uint64_t r_info;
    int64_t r_addend;
};

// Mode 0: unresolved external symbol "forbidden_libc_open"
// Mode 1: mariachii_hot_init returns bad ops_size (writes *out_ops_size = 4, returns 0)
std::vector<uint8_t> BuildSyntheticObject(int mode) {
    std::vector<uint8_t> text;
    if (mode == 0) {
        text = {0xE8u, 0x00u, 0x00u, 0x00u, 0x00u, 0xC3u};
    } else {
        text = {
            0x41u, 0xC7u, 0x01u, 0x04u, 0x00u, 0x00u, 0x00u,
            0x4Du, 0x89u, 0x08u,
            0x31u, 0xC0u,
            0xC3u,
        };
    }

    std::string strtab;
    strtab.push_back('\0');
    const uint32_t off_init = static_cast<uint32_t>(strtab.size());
    strtab += "mariachii_hot_init";
    strtab.push_back('\0');
    const uint32_t off_undef = static_cast<uint32_t>(strtab.size());
    strtab += "forbidden_libc_open";
    strtab.push_back('\0');

    std::vector<SynthElf64Sym> syms(3);
    std::memset(syms.data(), 0, syms.size() * sizeof(SynthElf64Sym));
    syms[1].st_name = off_init;
    syms[1].st_info = (1u << 4) | 2u;
    syms[1].st_shndx = 1u;
    syms[1].st_value = 0u;
    syms[1].st_size = text.size();

    syms[2].st_name = off_undef;
    syms[2].st_info = (1u << 4) | 2u;
    syms[2].st_shndx = 0u;

    std::vector<SynthElf64Rela> relas;
    if (mode == 0) {
        SynthElf64Rela r{};
        r.r_offset = 1u;
        r.r_info = (2ull << 32) | 4ull;
        r.r_addend = -4;
        relas.push_back(r);
    }

    std::vector<uint8_t> img(sizeof(SynthElf64Ehdr), 0u);
    auto append = [&](const void* p, size_t n) -> size_t {
        while ((img.size() & 7u) != 0u) img.push_back(0u);
        const size_t off = img.size();
        img.resize(off + n);
        if (n > 0u) std::memcpy(img.data() + off, p, n);
        return off;
    };

    const size_t text_off = append(text.data(), text.size());
    const size_t rela_off = relas.empty() ? 0u : append(relas.data(), relas.size() * sizeof(SynthElf64Rela));
    const size_t sym_off = append(syms.data(), syms.size() * sizeof(SynthElf64Sym));
    const size_t str_off = append(strtab.data(), strtab.size());

    SynthElf64Shdr sh[5]{};
    sh[1].sh_type = 1u;
    sh[1].sh_flags = 0x2u | 0x4u;
    sh[1].sh_offset = text_off;
    sh[1].sh_size = text.size();
    sh[1].sh_addralign = 16u;
    sh[2].sh_type = 4u;
    sh[2].sh_offset = rela_off;
    sh[2].sh_size = relas.size() * sizeof(SynthElf64Rela);
    sh[2].sh_link = 3u;
    sh[2].sh_info = 1u;
    sh[2].sh_addralign = 8u;
    sh[2].sh_entsize = sizeof(SynthElf64Rela);
    sh[3].sh_type = 2u;
    sh[3].sh_offset = sym_off;
    sh[3].sh_size = syms.size() * sizeof(SynthElf64Sym);
    sh[3].sh_link = 4u;
    sh[3].sh_info = 1u;
    sh[3].sh_addralign = 8u;
    sh[3].sh_entsize = sizeof(SynthElf64Sym);
    sh[4].sh_type = 3u;
    sh[4].sh_offset = str_off;
    sh[4].sh_size = strtab.size();
    sh[4].sh_addralign = 1u;

    const size_t sh_off = append(sh, sizeof(sh));
    SynthElf64Ehdr eh{};
    eh.e_ident[0] = 0x7Fu; eh.e_ident[1] = 'E'; eh.e_ident[2] = 'L'; eh.e_ident[3] = 'F';
    eh.e_ident[4] = 2u; eh.e_ident[5] = 1u; eh.e_ident[6] = 1u;
    eh.e_type = 1u;
    eh.e_machine = 62u;
    eh.e_version = 1u;
    eh.e_shoff = sh_off;
    eh.e_ehsize = sizeof(SynthElf64Ehdr);
    eh.e_shentsize = sizeof(SynthElf64Shdr);
    eh.e_shnum = 5u;
    eh.e_shstrndx = 4u;
    std::memcpy(img.data(), &eh, sizeof(eh));
    return img;
}

bool TestRealLoadAndStateHandoff(const std::vector<uint8_t>& obj) {
    g_allocs.store(0);
    g_frees.store(0);
    g_now_calls.store(0);
    g_memcpy_calls.store(0);

    HotLoader loader;
    const HotHostApi api = MakeInstrumentedHostApi();
    loader.Init(&api);

    // Slot parsing checks for all 7 slots.
    HotSlot parsed = HotSlot::Count;
    CHECK(ParseHotSlot("sync_policy", &parsed) && parsed == HotSlot::SyncPolicy);
    CHECK(ParseHotSlot("JitTier2Emit", &parsed) && parsed == HotSlot::JitTier2Emit);
    CHECK(ParseHotSlot("shader_policy", &parsed) && parsed == HotSlot::ShaderPolicy);
    CHECK(ParseHotSlot("6", &parsed) && parsed == HotSlot::ShaderPolicy);
    CHECK(ParseHotSlot("resolve_policy", &parsed) && parsed == HotSlot::ResolvePolicy);
    CHECK(ParseHotSlot("7", &parsed) && parsed == HotSlot::ResolvePolicy);
    CHECK(!ParseHotSlot("bogus_slot", &parsed));
    CHECK(loader.HostApi().abi_version == 2u);
    CHECK(loader.HostApi().current_frame != nullptr && loader.HostApi().current_frame() == 42ull);

    std::string json;
    CHECK(loader.LoadModule(HotSlot::SyncPolicy, obj.data(), obj.size(), &json));
    CHECK(json.find("\"ok\":true") != std::string::npos);
    CHECK(json.find("\"gen\":1") != std::string::npos);
    CHECK(loader.HasPending(HotSlot::SyncPolicy));
    CHECK(loader.PendingGen(HotSlot::SyncPolicy) == 1u);
    CHECK(!loader.HasActive(HotSlot::SyncPolicy));

    loader.CommitPendingAtFrameBoundary(100u);
    CHECK(!loader.HasPending(HotSlot::SyncPolicy));
    CHECK(loader.CommitSeq() == 1ull);
    CHECK(loader.CurrentFrame() == 100ull);
    CHECK(loader.ActiveGen(HotSlot::SyncPolicy) == 1u);
    CHECK(loader.HasActive(HotSlot::SyncPolicy));

    SampleSemInput in{2u, 0x1234u};
    SampleSemResult res{};
    {
        HotActiveGuard<HotSyncOps> guard(HotSlot::SyncPolicy, HotReaderId::Stage1GpuThread, &loader);
        CHECK(static_cast<bool>(guard));
        CHECK(guard.gen == 1u);
        bool handled = false;
        CHECK(guard.Call(&HotSyncOps::classify_sem, &handled,
                         static_cast<const void*>(&in), static_cast<void*>(nullptr),
                         static_cast<void*>(nullptr), static_cast<void*>(&res)));
        CHECK(handled);
    }
    CHECK(res.decision == 0x33u);
    CHECK(res.reload_gen == 1u);
    CHECK(res.call_count == 1u);
    CHECK(res.payload_echo == (0x1234u ^ 0xA5A5u));
    CHECK(res.timestamp_ns >= 1'000'000ull);
    CHECK(loader.Invocations(HotSlot::SyncPolicy) == 1ull);
    CHECK(g_now_calls.load() >= 1u);
    CHECK(g_memcpy_calls.load() >= 2u);
    CHECK(g_allocs.load() == 1u);

    // Reload gen 1 -> gen 2: verify prev_state -> out_state migration!
    CHECK(loader.LoadModule(HotSlot::SyncPolicy, obj.data(), obj.size(), &json));
    CHECK(json.find("\"gen\":2") != std::string::npos);
    loader.CommitPendingAtFrameBoundary(101u);

    SampleSemInput in2{3u, 0xCAFEu};
    SampleSemResult res2{};
    {
        HotActiveGuard<HotSyncOps> guard(HotSlot::SyncPolicy, HotReaderId::Stage1GpuThread, &loader);
        CHECK(static_cast<bool>(guard));
        CHECK(guard.gen == 2u);
        bool handled = false;
        CHECK(guard.Call(&HotSyncOps::classify_sem, &handled,
                         static_cast<const void*>(&in2), static_cast<void*>(nullptr),
                         static_cast<void*>(nullptr), static_cast<void*>(&res2)));
        CHECK(handled);
    }
    CHECK(res2.decision == 0x44u);
    CHECK(res2.reload_gen == 2u);
    CHECK(res2.call_count == 2u);
    CHECK(res2.payload_echo == (0xCAFEu ^ 0xA5A5u));

    const std::string status = loader.FormatStatusJson();
    CHECK(status.find("\"slot\":\"sync_policy\"") != std::string::npos);
    CHECK(status.find("\"slot\":\"shader_policy\"") != std::string::npos);
    CHECK(status.find("\"slot\":\"resolve_policy\"") != std::string::npos);
    CHECK(status.find("\"gen\":2") != std::string::npos);
    CHECK(status.find("\"applied_frame\":101") != std::string::npos);
    CHECK(status.find("\"invocations\":1") != std::string::npos);
    CHECK(status.find("\"first_exec_frame\":101") != std::string::npos);
    CHECK(status.find("\"last_exec_frame\":101") != std::string::npos);
    CHECK(status.find("\"rollback_depth\":1") != std::string::npos);
    CHECK(status.find("\"faulted\":false") != std::string::npos);

    loader.Shutdown();
    CHECK(g_allocs.load() == g_frees.load());
    return true;
}

bool TestValidationAndConfigTelemetry(const std::vector<uint8_t>& valid_obj) {
    HotLoader loader;
    const HotHostApi api = MakeInstrumentedHostApi();
    loader.Init(&api);
    std::string json;

    const uint8_t tiny[8] = {0x7Fu, 'E', 'L', 'F', 2, 1, 1, 0};
    CHECK(!loader.LoadModule(HotSlot::SyncPolicy, tiny, sizeof(tiny), &json));
    CHECK(json.find("\"ok\":false") != std::string::npos);

    auto bad_magic = valid_obj;
    bad_magic[0] = 0x00u;
    CHECK(!loader.LoadModule(HotSlot::SyncPolicy, bad_magic.data(), bad_magic.size(), &json));

    auto bad_arch = valid_obj;
    const uint16_t em_aarch64 = 183u;
    std::memcpy(bad_arch.data() + 18, &em_aarch64, sizeof(em_aarch64));
    CHECK(!loader.LoadModule(HotSlot::SyncPolicy, bad_arch.data(), bad_arch.size(), &json));
    CHECK(json.find("EM_X86_64") != std::string::npos);

    auto bad_type = valid_obj;
    const uint16_t et_exec = 2u;
    std::memcpy(bad_type.data() + 16, &et_exec, sizeof(et_exec));
    CHECK(!loader.LoadModule(HotSlot::SyncPolicy, bad_type.data(), bad_type.size(), &json));
    CHECK(json.find("ET_REL") != std::string::npos);

    const auto undef_obj = BuildSyntheticObject(0);
    CHECK(!loader.LoadModule(HotSlot::SyncPolicy, undef_obj.data(), undef_obj.size(), &json));
    CHECK(json.find("forbidden_libc_open") != std::string::npos);

    const auto bad_ops_obj = BuildSyntheticObject(1);
    CHECK(!loader.LoadModule(HotSlot::SyncPolicy, bad_ops_obj.data(), bad_ops_obj.size(), &json));
    CHECK(json.find("invalid ops table") != std::string::npos);

    CHECK(!loader.LoadModule(HotSlot::Stage2Sched, valid_obj.data(), valid_obj.size(), &json));
    CHECK(json.find("returned error -2") != std::string::npos);
    loader.Shutdown();

    // HotConfigManager: ActiveSnapshot, StageRestoreBaseline, IsKnownKey, and telemetry!
    HotConfigManager cfg;
    CHECK(HotConfigManager::IsKnownKey("stage2_chunk_draws"));
    CHECK(HotConfigManager::IsKnownKey("readback_event"));
    CHECK(HotConfigManager::IsKnownKey("readback_parallel"));
    CHECK(HotConfigManager::IsKnownKey("readback_preempt"));
    CHECK(HotConfigManager::IsKnownKey("readback_hash_min_kib"));
    CHECK(!HotConfigManager::IsKnownKey("not_a_real_key"));
    std::string cerr;
    CHECK(!cfg.StageTransaction({{"readback_event", "2"}}, &cerr));
    CHECK(!cfg.StageTransaction({{"readback_preempt", "2"}}, &cerr));
    CHECK(!cfg.StageTransaction({{"readback_hash_min_kib", "4097"}}, &cerr));
    CHECK(cfg.StageTransaction({{"stage2_chunk_draws", "128"}, {"pacing_headroom_us", "-500"},
                                {"readback_event", "0"}, {"readback_parallel", "0"},
                                {"readback_preempt", "0"}, {"readback_hash_min_kib", "64"}}, &cerr));
    bool aff = false;
    CHECK(cfg.CommitAtFrameBoundary(50u, &aff));
    const HotConfig snap = cfg.ActiveSnapshot();
    CHECK(snap.stage2_chunk_draws == 128u);
    CHECK(snap.pacing_headroom_us == -500);
    CHECK(!snap.readback_event && !snap.readback_parallel && snap.readback_hash_min_kib == 64u);
    CHECK(!snap.readback_preempt && kDefaultHotConfig.readback_preempt);
    CHECK(snap.pso_zero_omission);

    cfg.RecordAffinityApplied();
    cfg.RecordJitInvalidate(2u, 77ull, 4096ull);
    cfg.RecordShaderInvalidate(0x80001000ull, 3u);
    cfg.RecordFsReadahead(true);
    cfg.RecordFsReadahead(false);
    cfg.RecordBindingPlan(true);
    cfg.RecordBindingPlan(false);
    cfg.RecordJitTier2Promotion();
    cfg.RecordHleHookCall();
    cfg.RecordPacingAdjust();

    const HotRuntimeTelemetry tel = cfg.TelemetrySnapshot();
    CHECK(tel.affinity_applied_gen == 1ull);
    CHECK(tel.jit_invalidate_count == 1ull && tel.jit_invalidate_last_scope == 2u &&
          tel.jit_invalidate_last_epoch == 77ull && tel.jit_invalidate_last_freed_bytes == 4096ull);
    CHECK(tel.shader_invalidate_count == 1ull && tel.shader_invalidate_last_va == 0x80001000ull &&
          tel.shader_invalidate_last_evicted == 3u);
    CHECK(tel.fs_readahead_hits == 1ull && tel.fs_readahead_misses == 1ull);
    CHECK(tel.binding_plan_hits == 1ull && tel.binding_plan_bypasses == 1ull);
    CHECK(tel.jit_tier2_promotions == 1ull && tel.hle_hook_calls == 1ull && tel.pacing_adjustments == 1ull);

    const std::string cjson = cfg.FormatJson();
    CHECK(cjson.find("\"telemetry\":{") != std::string::npos);
    CHECK(cjson.find("\"jit_invalidate_last_epoch\":77") != std::string::npos);
    CHECK(cjson.find("\"shader_invalidate_last_va\":\"0x80001000\"") != std::string::npos);
    CHECK(cjson.find("\"pacing_adjustments\":1") != std::string::npos);

    CHECK(cfg.StageRestoreBaseline());
    CHECK(cfg.CommitAtFrameBoundary(51u, &aff));
    CHECK(cfg.ActiveSnapshot().stage2_chunk_draws == kDefaultHotConfig.stage2_chunk_draws);
    CHECK(cfg.RollbackDepth() == 0u);
    return true;
}

bool TestRollbackAndBaseline(const std::vector<uint8_t>& obj) {
    g_allocs.store(0);
    g_frees.store(0);

    HotLoader loader;
    const HotHostApi api = MakeInstrumentedHostApi();
    loader.Init(&api);
    std::string json;

    // 1. Single-gen rollback: gen 1 -> built-in (gen 0), then second rollback fails!
    CHECK(loader.LoadModule(HotSlot::SyncPolicy, obj.data(), obj.size(), &json));
    loader.CommitPendingAtFrameBoundary(1u);
    CHECK(loader.ActiveGen(HotSlot::SyncPolicy) == 1u);

    CHECK(loader.RollbackSlot(HotSlot::SyncPolicy, &json));
    CHECK(json.find("\"action\":\"rollback_to_builtin\"") != std::string::npos);
    CHECK(json.find("\"target_gen\":0") != std::string::npos);
    loader.CommitPendingAtFrameBoundary(2u);
    CHECK(loader.ActiveGen(HotSlot::SyncPolicy) == 0u);
    CHECK(!loader.HasActive(HotSlot::SyncPolicy));
    CHECK(!loader.RollbackSlot(HotSlot::SyncPolicy, &json));
    CHECK(json.find("already at built-in default") != std::string::npos);
    CHECK(g_allocs.load() == 1u && g_frees.load() == 1u);

    // 2. Multi-gen rollback: load 5 gens -> 5 -> 4 -> 3 -> 2 -> 1 -> 0 (built-in)!
    g_allocs.store(0);
    g_frees.store(0);
    for (uint32_t g = 1u; g <= 5u; ++g) {
        CHECK(loader.LoadModule(HotSlot::SyncPolicy, obj.data(), obj.size(), &json));
        loader.CommitPendingAtFrameBoundary(10u + g);
    }
    CHECK(g_allocs.load() == 5u && g_frees.load() == 0u);

    // Hold BOTH a QSBR epoch on reader 3 AND an inflight guard across gen 6 evicting oldest!
    loader.EnterReadEpoch(3u);
    CHECK(loader.LoadModule(HotSlot::SyncPolicy, obj.data(), obj.size(), &json));
    loader.CommitPendingAtFrameBoundary(16u);
    CHECK(g_frees.load() == 0u); // blocked by reader 3 QSBR epoch!
    loader.ExitReadEpoch(3u);
    loader.TryReclaimRetired();
    CHECK(g_frees.load() == 1u); // evicted oldest gen freed!

    // Now test exact 5 -> 4 -> 3 -> 2 -> 1 -> 0 on a fresh loader (no eviction).
    loader.Shutdown();
    CHECK(g_allocs.load() == g_frees.load());

    g_allocs.store(0);
    g_frees.store(0);
    HotLoader loader2;
    loader2.Init(&api);
    for (uint32_t g = 1u; g <= 5u; ++g) {
        CHECK(loader2.LoadModule(HotSlot::SyncPolicy, obj.data(), obj.size(), &json));
        loader2.CommitPendingAtFrameBoundary(20u + g);
    }
    const uint64_t allocs_before_rb = g_allocs.load();
    const uint32_t expected_gens[4] = {4u, 3u, 2u, 1u};
    for (uint32_t step = 0u; step < 4u; ++step) {
        CHECK(loader2.RollbackSlot(HotSlot::SyncPolicy, &json));
        loader2.CommitPendingAtFrameBoundary(30u + step);
        CHECK(loader2.ActiveGen(HotSlot::SyncPolicy) == expected_gens[step]);
        HotActiveGuard<HotSyncOps> guard(HotSlot::SyncPolicy, HotReaderId::Stage1GpuThread, &loader2);
        CHECK(static_cast<bool>(guard));
        SampleSemInput in{0u, 1u};
        SampleSemResult res{};
        bool handled = false;
        CHECK(guard.Call(&HotSyncOps::classify_sem, &handled,
                         static_cast<const void*>(&in), static_cast<void*>(nullptr),
                         static_cast<void*>(nullptr), static_cast<void*>(&res)));
        CHECK(handled && res.reload_gen == expected_gens[step]);
    }
    // 5th rollback moves gen 1 -> built-in (gen 0)!
    CHECK(loader2.RollbackSlot(HotSlot::SyncPolicy, &json));
    CHECK(json.find("\"rollback_to_builtin\"") != std::string::npos);
    loader2.CommitPendingAtFrameBoundary(35u);
    CHECK(loader2.ActiveGen(HotSlot::SyncPolicy) == 0u);
    CHECK(g_allocs.load() == allocs_before_rb); // 0 new allocations!
    CHECK(!loader2.RollbackSlot(HotSlot::SyncPolicy, &json)); // already built-in!

    // 3. StageRestoreBaseline clears active + history in one quiescent frame!
    CHECK(loader2.LoadModule(HotSlot::SyncPolicy, obj.data(), obj.size(), &json));
    loader2.CommitPendingAtFrameBoundary(40u);
    CHECK(loader2.LoadModule(HotSlot::SyncPolicy, obj.data(), obj.size(), &json));
    loader2.CommitPendingAtFrameBoundary(41u);
    CHECK(loader2.ActiveGen(HotSlot::SyncPolicy) > 0u);

    CHECK(loader2.StageRestoreBaseline(&json));
    CHECK(json.find("\"restore_baseline\"") != std::string::npos);
    loader2.CommitPendingAtFrameBoundary(42u);
    CHECK(loader2.ActiveGen(HotSlot::SyncPolicy) == 0u);
    CHECK(!loader2.RollbackSlot(HotSlot::SyncPolicy, &json));

    loader2.Shutdown();
    CHECK(g_allocs.load() == g_frees.load());
    return true;
}

bool TestAllSevenSlots(const std::vector<uint8_t>& sync_obj, const std::string& repo_root,
                       const std::string& tmp_dir) {
    std::vector<uint8_t> s1_obj, s2_obj, res_obj, hle_obj, jit_obj, shd_obj, rslv_obj;
    CHECK(CompileHotModuleToBytes(repo_root, "hot_modules/live_stage1_prep.cpp", "", tmp_dir, "s1.o", s1_obj));
    CHECK(CompileHotModuleToBytes(repo_root, "hot_modules/live_stage2_sched.cpp", "", tmp_dir, "s2.o", s2_obj));
    CHECK(CompileHotModuleToBytes(repo_root, "hot_modules/live_residency_policy.cpp", "", tmp_dir, "res.o", res_obj));
    CHECK(CompileHotModuleToBytes(repo_root, "hot_modules/live_hle_hook.cpp", "", tmp_dir, "hle.o", hle_obj));
    CHECK(CompileHotModuleToBytes(repo_root, "hot_modules/live_jit_policy.cpp", "", tmp_dir, "jit.o", jit_obj));
    CHECK(CompileHotModuleToBytes(repo_root, "hot_modules/live_shader_policy.cpp", "", tmp_dir, "shd.o", shd_obj));
    CHECK(CompileHotModuleToBytes(repo_root, "hot_modules/live_resolve_policy.cpp", "", tmp_dir, "rslv.o", rslv_obj));

    auto& loader = GlobalHotLoader();
    loader.Shutdown();
    const HotHostApi api = MakeInstrumentedHostApi();
    loader.Init(&api);

    std::string json;
    CHECK(loader.LoadModule(HotSlot::SyncPolicy, sync_obj.data(), sync_obj.size(), &json));
    CHECK(loader.LoadModule(HotSlot::Stage1Prep, s1_obj.data(), s1_obj.size(), &json));
    CHECK(loader.LoadModule(HotSlot::Stage2Sched, s2_obj.data(), s2_obj.size(), &json));
    CHECK(loader.LoadModule(HotSlot::ResidencyPolicy, res_obj.data(), res_obj.size(), &json));
    CHECK(loader.LoadModule(HotSlot::HleServiceHook, hle_obj.data(), hle_obj.size(), &json));
    CHECK(loader.LoadModule(HotSlot::JitTier2Emit, jit_obj.data(), jit_obj.size(), &json));
    CHECK(loader.LoadModule(HotSlot::ShaderPolicy, shd_obj.data(), shd_obj.size(), &json));
    CHECK(loader.LoadModule(HotSlot::ResolvePolicy, rslv_obj.data(), rslv_obj.size(), &json));
    loader.CommitPendingAtFrameBoundary(200u);

    // 0. SyncPolicy via MARIACHII_HOT_CALL_GUARDED
    {
        SampleSemInput in{1u, 0x5555u};
        SampleSemResult res{};
        bool ok = false, handled = false;
        MARIACHII_HOT_CALL_GUARDED(HotSlot::SyncPolicy, HotSyncOps, HotReaderId::Stage1GpuThread,
                                   classify_sem, ok, handled,
                                   static_cast<const void*>(&in), static_cast<void*>(nullptr),
                                   static_cast<void*>(nullptr), static_cast<void*>(&res));
        CHECK(ok && handled && res.decision == 0x22u);
    }
    // 1. Stage1Prep
    {
        bool ok = false, fb_ret = false;
        MARIACHII_HOT_CALL_GUARDED(HotSlot::Stage1Prep, HotStage1Ops, HotReaderId::Stage1GpuThread,
                                   on_frame_begin, ok, fb_ret, 0u, 200ull);
        CHECK(ok && fb_ret);
        int32_t pref = -1;
        MARIACHII_HOT_CALL_GUARDED(HotSlot::Stage1Prep, HotStage1Ops, HotReaderId::Stage1GpuThread,
                                   should_prepare_prefix, ok, pref, 200u, 64u);
        CHECK(ok && pref == 1);
        bool mme_handled = true;
        MARIACHII_HOT_CALL_GUARDED(HotSlot::Stage1Prep, HotStage1Ops, HotReaderId::Stage1GpuThread,
                                   on_mme64_macro, ok, mme_handled, 0x100u, 4u, 0u);
        CHECK(ok && !mme_handled);
    }
    // 2. Stage2Sched
    {
        bool ok = false;
        uint32_t chunk = 0u, workers = 0u;
        MARIACHII_HOT_CALL_GUARDED(HotSlot::Stage2Sched, HotStage2Ops, HotReaderId::RenderThread,
                                   pick_chunk_draws, ok, chunk, 1200u, 4u);
        CHECK(ok && chunk == 64u);
        MARIACHII_HOT_CALL_GUARDED(HotSlot::Stage2Sched, HotStage2Ops, HotReaderId::RenderThread,
                                   pick_worker_count, ok, workers, 80u, 4u);
        CHECK(ok && workers == 1u);
    }
    // 3. ResidencyPolicy
    {
        bool ok = false;
        uint32_t evict_mib = 0u, stale_age = 0u;
        MARIACHII_HOT_CALL_GUARDED(HotSlot::ResidencyPolicy, HotResidencyOps, HotReaderId::RenderThread,
                                   score_evict_budget, ok, evict_mib, 400ull << 20, 2000u);
        CHECK(ok && evict_mib == 256u);
        MARIACHII_HOT_CALL_GUARDED(HotSlot::ResidencyPolicy, HotResidencyOps, HotReaderId::RenderThread,
                                   pick_stale_age, ok, stale_age, 2500ull << 20, 1800u, 1800u);
        CHECK(ok && stale_age == 2400u);
    }
    // 4. HleServiceHook
    {
        bool ok = false, handled = false;
        uint32_t args4[4] = {41u, 0u, 0u, 0u};
        int32_t rc = 0;
        MARIACHII_HOT_CALL_GUARDED(HotSlot::HleServiceHook, HotHleOps, HotReaderId::GuestCore0,
                                   on_service_call, ok, handled, "probe", 0x7FFF0001u, 0u, args4, &rc);
        CHECK(ok && handled && rc == 42);
    }
    // 5. JitTier2Emit
    {
        bool ok = false, promote = false;
        uint32_t thr = 0u;
        MARIACHII_HOT_CALL_GUARDED(HotSlot::JitTier2Emit, HotJitOps, HotReaderId::GuestCore0,
                                   should_promote_tier2, ok, promote, 0x80001000ull, 256u, 32u);
        CHECK(ok && promote);
        MARIACHII_HOT_CALL_GUARDED(HotSlot::JitTier2Emit, HotJitOps, HotReaderId::GuestCore0,
                                   pick_reclaim_threshold_mib, ok, thr, 800ull << 20, 300u);
        CHECK(ok && thr == 256u);
    }
    // 6. ShaderPolicy
    {
        bool ok = false;
        uint32_t decision = 0u;
        MARIACHII_HOT_CALL_GUARDED(HotSlot::ShaderPolicy, HotShaderOps, HotReaderId::AsyncCompile0,
                                   should_defer_bg_aco, ok, decision,
                                   0x1000ull, 0x2000ull, 2u, kHotShaderFlagGplReady);
        CHECK(ok && decision == 2u);
        MARIACHII_HOT_CALL_GUARDED(HotSlot::ShaderPolicy, HotShaderOps, HotReaderId::AsyncCompile0,
                                   should_defer_bg_aco, ok, decision,
                                   0x1000ull, 0x2000ull, 1u, kHotShaderFlagHasSsboWrite);
        CHECK(ok && decision == 1u);
    }
    // 7. ResolvePolicy
    {
        bool ok = false, ov = false;
        uint32_t dec = 0u;
        MARIACHII_HOT_CALL_GUARDED(HotSlot::ResolvePolicy, HotResolveOps, HotReaderId::RenderThread,
                                   check_2d_array_promo, ok, dec,
                                   0x137f637000ull, 128u, 128u, 64u, 4u, 9u, 0u,
                                   kHotResolveFlagEligibility);
        CHECK(ok && dec == 1u);
        MARIACHII_HOT_CALL_GUARDED(HotSlot::ResolvePolicy, HotResolveOps, HotReaderId::RenderThread,
                                   check_2d_array_promo, ok, dec,
                                   0x137f637000ull, 128u, 128u, 64u, 4u, 9u, 1u,
                                   kHotResolveFlagFromVol | kHotResolveFlagHitLayer0Mip0 | kHotResolveFlagVolIsType5);
        CHECK(ok && dec == 1u);
        MARIACHII_HOT_CALL_GUARDED(HotSlot::ResolvePolicy, HotResolveOps, HotReaderId::RenderThread,
                                   should_route_vol_subslice, ok, dec,
                                   0x137f63d000ull, 0x137f637000ull, 128u, 128u, 1u, 0u, 4u, 1u);
        CHECK(ok && dec == 1u);
        float rgba[4] = {0.f, 0.f, 0.f, 1.f};
        MARIACHII_HOT_CALL_GUARDED(HotSlot::ResolvePolicy, HotResolveOps, HotReaderId::RenderThread,
                                   pick_vol_clear_rgba, ok, ov,
                                   0x137f637000ull, 128u, 128u, 64u, 9u, rgba);
        CHECK(ok && !ov);
    }

    // Verify every single slot recorded invocations > 0 and first_exec_frame == 200!
    for (uint32_t si = 0; si < kHotSlotCount; ++si) {
        const auto sl = static_cast<HotSlot>(si);
        CHECK(loader.ActiveGen(sl) == 1u);
        CHECK(loader.Invocations(sl) > 0ull);
    }
    const std::string status = loader.FormatStatusJson();
    CHECK(status.find("\"first_exec_frame\":200") != std::string::npos);

    loader.Shutdown();
    return true;
}

bool TestGenuineFaultRecovery(const std::vector<uint8_t>& good_sync_obj, const std::string& repo_root,
                              const std::string& tmp_dir) {
    std::vector<uint8_t> fault_segv_obj, fault_ill_obj, fault_init_obj;
    CHECK(CompileHotModuleToBytes(repo_root, "hot_modules/fault_probe_module.cpp", "-DFAULT_MODE=0",
                                  tmp_dir, "fault_segv.o", fault_segv_obj));
    CHECK(CompileHotModuleToBytes(repo_root, "hot_modules/fault_probe_module.cpp", "-DFAULT_MODE=1",
                                  tmp_dir, "fault_ill.o", fault_ill_obj));
    CHECK(CompileHotModuleToBytes(repo_root, "hot_modules/fault_probe_module.cpp", "-DFAULT_MODE=2",
                                  tmp_dir, "fault_init.o", fault_init_obj));

    auto& loader = GlobalHotLoader();
    loader.Shutdown();
    const HotHostApi api = MakeInstrumentedHostApi();
    loader.Init(&api);
    loader.InstallSignalHandlersForTests();

    std::string json;
    // 1. SIGSEGV during call -> recovers cleanly, disables slot, fallback runs, good reload succeeds!
    CHECK(loader.LoadModule(HotSlot::SyncPolicy, fault_segv_obj.data(), fault_segv_obj.size(), &json));
    loader.CommitPendingAtFrameBoundary(300u);
    {
        bool ok = true, handled = true;
        MARIACHII_HOT_CALL_GUARDED(HotSlot::SyncPolicy, HotSyncOps, HotReaderId::Stage1GpuThread,
                                   classify_sem, ok, handled,
                                   static_cast<const void*>(nullptr), static_cast<void*>(nullptr),
                                   static_cast<void*>(nullptr), static_cast<void*>(nullptr));
        CHECK(!ok); // recovered from SIGSEGV!
    }
    CHECK(loader.IsFaulted(HotSlot::SyncPolicy));
    CHECK(loader.FaultRecovered(HotSlot::SyncPolicy));
    CHECK(loader.FaultCount(HotSlot::SyncPolicy) >= 1u);
    CHECK(loader.ActiveGen(HotSlot::SyncPolicy) == 0u);
    CHECK(!loader.HasActive(HotSlot::SyncPolicy));
    const std::string st1 = loader.FormatStatusJson();
    CHECK(st1.find("\"faulted\":true") != std::string::npos);
    CHECK(st1.find("\"recovered\":true") != std::string::npos);

    // Sweeping quarantined bad module on next frame boundary must not crash.
    loader.CommitPendingAtFrameBoundary(301u);

    // 2. SIGILL (__builtin_trap) during call -> recovers cleanly!
    CHECK(loader.LoadModule(HotSlot::SyncPolicy, fault_ill_obj.data(), fault_ill_obj.size(), &json));
    loader.CommitPendingAtFrameBoundary(302u);
    CHECK(!loader.IsFaulted(HotSlot::SyncPolicy));
    {
        bool ok = true, handled = true;
        MARIACHII_HOT_CALL_GUARDED(HotSlot::SyncPolicy, HotSyncOps, HotReaderId::Stage1GpuThread,
                                   classify_sem, ok, handled,
                                   static_cast<const void*>(nullptr), static_cast<void*>(nullptr),
                                   static_cast<void*>(nullptr), static_cast<void*>(nullptr));
        CHECK(!ok); // recovered from SIGILL!
    }
    CHECK(loader.IsFaulted(HotSlot::SyncPolicy));
    CHECK(loader.FaultRecovered(HotSlot::SyncPolicy));
    CHECK(loader.FaultCount(HotSlot::SyncPolicy) >= 2u);
    loader.CommitPendingAtFrameBoundary(303u);

    // 3. Load healthy good module -> verify slot works again!
    CHECK(loader.LoadModule(HotSlot::SyncPolicy, good_sync_obj.data(), good_sync_obj.size(), &json));
    loader.CommitPendingAtFrameBoundary(304u);
    CHECK(!loader.IsFaulted(HotSlot::SyncPolicy));
    const uint32_t healthy_gen = loader.ActiveGen(HotSlot::SyncPolicy);
    CHECK(healthy_gen > 0u);

    // 4. SIGSEGV inside mariachii_hot_init -> rejected cleanly, healthy gen stays ACTIVE & working!
    CHECK(!loader.LoadModule(HotSlot::SyncPolicy, fault_init_obj.data(), fault_init_obj.size(), &json));
    CHECK(json.find("mariachii_hot_init faulted") != std::string::npos);
    CHECK(!loader.IsFaulted(HotSlot::SyncPolicy));
    CHECK(loader.ActiveGen(HotSlot::SyncPolicy) == healthy_gen);
    {
        SampleSemInput in{2u, 0x1111u};
        SampleSemResult res{};
        bool ok = false, handled = false;
        MARIACHII_HOT_CALL_GUARDED(HotSlot::SyncPolicy, HotSyncOps, HotReaderId::Stage1GpuThread,
                                   classify_sem, ok, handled,
                                   static_cast<const void*>(&in), static_cast<void*>(nullptr),
                                   static_cast<void*>(nullptr), static_cast<void*>(&res));
        CHECK(ok && handled && res.decision == 0x33u);
    }

    loader.Shutdown();
    return true;
}

bool TestContainsCodeAddress(const std::vector<uint8_t>& obj) {
    HotLoader loader;
    const HotHostApi api = MakeInstrumentedHostApi();
    loader.Init(&api);

    CHECK(loader.LoadModule(HotSlot::SyncPolicy, obj.data(), obj.size()));
    loader.CommitPendingAtFrameBoundary(50u);

    void* st = nullptr;
    const auto* ops = static_cast<const HotSyncOps*>(loader.AcquireActive(HotSlot::SyncPolicy, &st));
    CHECK(ops != nullptr && ops->classify_sem != nullptr);

    const uintptr_t fn_rip = reinterpret_cast<uintptr_t>(ops->classify_sem);
    HotFaultInfo info{};
    CHECK(loader.ContainsCodeAddress(fn_rip, &info));
    CHECK(info.slot == HotSlot::SyncPolicy);
    CHECK(info.gen == 1u);
    CHECK(info.code_bytes >= 4096u);
    CHECK(info.rx_base <= fn_rip && fn_rip < info.rx_base + info.code_bytes);
    CHECK(info.offset == static_cast<size_t>(fn_rip - info.rx_base));

    CHECK(!loader.ContainsCodeAddress(info.rx_base - 1u, &info));
    CHECK(!loader.ContainsCodeAddress(info.rx_base + info.code_bytes, &info));
    CHECK(!loader.ContainsCodeAddress(reinterpret_cast<uintptr_t>(&TestContainsCodeAddress), &info));

    loader.MarkSlotFaulted(HotSlot::SyncPolicy);
    CHECK(loader.AcquireActive(HotSlot::SyncPolicy) == nullptr);
    CHECK(!loader.HasActive(HotSlot::SyncPolicy));
    CHECK(loader.FormatStatusJson().find("\"faulted\":true") != std::string::npos);

    loader.Shutdown();
    CHECK(!loader.ContainsCodeAddress(fn_rip, &info));
    return true;
}

bool TestConcurrentQsbrGuardStress(const std::vector<uint8_t>& obj) {
    g_allocs.store(0);
    g_frees.store(0);

    HotLoader loader;
    const HotHostApi api = MakeInstrumentedHostApi();
    loader.Init(&api);

    CHECK(loader.LoadModule(HotSlot::SyncPolicy, obj.data(), obj.size()));
    loader.CommitPendingAtFrameBoundary(1u);
    CHECK(loader.LoadModule(HotSlot::SyncPolicy, obj.data(), obj.size()));
    loader.CommitPendingAtFrameBoundary(2u);

    std::atomic<bool> stop{false};
    std::atomic<bool> ok{true};
    std::atomic<uint64_t> total_calls{0};

    constexpr uint32_t kReaders = 6u;
    std::thread readers[kReaders];
    for (uint32_t t = 0u; t < kReaders; ++t) {
        readers[t] = std::thread([&, t] {
            uint64_t local_calls = 0;
            // Mix fixed reader IDs (0..3) and dynamic reader IDs (UINT32_MAX) across threads!
            const uint32_t rid = (t < 4u) ? t : UINT32_MAX;
            while (!stop.load(std::memory_order_acquire)) {
                HotActiveGuard<HotSyncOps> guard(HotSlot::SyncPolicy, rid, &loader);
                if (guard) {
                    if (guard.state == nullptr || guard.ops->struct_size != sizeof(HotSyncOps) ||
                        !guard.ops->classify_sem) {
                        ok.store(false, std::memory_order_release);
                        return;
                    }
                    SampleSemInput in{t & 3u, static_cast<uint32_t>(local_calls)};
                    SampleSemResult res{};
                    bool handled = false;
                    if (!guard.Call(&HotSyncOps::classify_sem, &handled,
                                    static_cast<const void*>(&in), static_cast<void*>(nullptr),
                                    static_cast<void*>(nullptr), static_cast<void*>(&res)) ||
                        !handled ||
                        res.payload_echo != (static_cast<uint32_t>(local_calls) ^ 0xA5A5u)) {
                        ok.store(false, std::memory_order_release);
                        return;
                    }
                    ++local_calls;
                }
            }
            total_calls.fetch_add(local_calls, std::memory_order_relaxed);
        });
    }

    for (uint64_t iter = 0; iter < 10'000ull; ++iter) {
        if ((iter % 40u) == 0u) {
            if (!loader.LoadModule(HotSlot::SyncPolicy, obj.data(), obj.size())) {
                ok.store(false, std::memory_order_release);
                break;
            }
        } else if ((iter % 40u) == 20u) {
            (void)loader.RollbackSlot(HotSlot::SyncPolicy);
        }
        loader.CommitPendingAtFrameBoundary(10u + iter);
    }

    stop.store(true, std::memory_order_release);
    for (auto& r : readers) r.join();
    CHECK(ok.load(std::memory_order_acquire));
    CHECK(total_calls.load() > 0u);

    loader.Shutdown();
    CHECK(g_allocs.load() == g_frees.load());
    return true;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: %s <path/to/sample_sync_policy.o>\n", argv[0]);
        return 2;
    }
    std::vector<uint8_t> obj;
    if (!ReadFileBytes(argv[1], obj)) {
        std::fprintf(stderr, "Failed to read ELF object: %s\n", argv[1]);
        return 2;
    }

    const char* env_tmp = std::getenv("TMPDIR");
    const std::string base_tmp = (env_tmp && env_tmp[0] != '\0') ? env_tmp : "/tmp";
    const std::string tmp_dir = base_tmp + "/hot_loader_test_" + std::to_string(static_cast<long>(getpid()));
    (void)mkdir(tmp_dir.c_str(), 0700);
    const std::string repo_root = RepoRootDir();

    int exit_code = 0;
    if (!TestRealLoadAndStateHandoff(obj)) exit_code = 1;
    else if (!TestValidationAndConfigTelemetry(obj)) exit_code = 1;
    else if (!TestRollbackAndBaseline(obj)) exit_code = 1;
    else if (!TestAllSevenSlots(obj, repo_root, tmp_dir)) exit_code = 1;
    else if (!TestGenuineFaultRecovery(obj, repo_root, tmp_dir)) exit_code = 1;
    else if (!TestContainsCodeAddress(obj)) exit_code = 1;
    else if (!TestConcurrentQsbrGuardStress(obj)) exit_code = 1;

    (void)rmdir(tmp_dir.c_str());
    if (exit_code == 0) {
        std::printf("hot_loader_test: ALL 7 SUITES PASSED!\n");
    }
    return exit_code;
}
