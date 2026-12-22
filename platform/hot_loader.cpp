// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "platform/hot_loader.h"

#ifndef MARIACHII_PUBLIC_BUILD

#include "platform/hot_config.h"
#include "platform/ps5/log.h"

#include <algorithm>
#include <cinttypes>
#include <climits>
#include <csignal>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <sys/mman.h>
#include <ucontext.h>
#include <unistd.h>

namespace mariachii::hot {

namespace {

// -----------------------------------------------------------------------------
// Self-contained FIPS 180-4 SHA-256 (zero external dependencies)
// -----------------------------------------------------------------------------
void ComputeSha256Hex(const uint8_t* data, size_t len, char out_hex[65]) {
    static constexpr uint32_t kK[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90beffafu, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
    };
    uint32_t h[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
    };
    auto rotr = [](uint32_t x, uint32_t n) -> uint32_t { return (x >> n) | (x << (32u - n)); };
    auto compress = [&](const uint8_t blk[64]) {
        uint32_t w[64];
        for (uint32_t i = 0; i < 16u; ++i) {
            w[i] = (static_cast<uint32_t>(blk[i * 4u + 0u]) << 24) |
                   (static_cast<uint32_t>(blk[i * 4u + 1u]) << 16) |
                   (static_cast<uint32_t>(blk[i * 4u + 2u]) << 8) |
                   static_cast<uint32_t>(blk[i * 4u + 3u]);
        }
        for (uint32_t i = 16u; i < 64u; ++i) {
            const uint32_t s0 = rotr(w[i - 15u], 7u) ^ rotr(w[i - 15u], 18u) ^ (w[i - 15u] >> 3);
            const uint32_t s1 = rotr(w[i - 2u], 17u) ^ rotr(w[i - 2u], 19u) ^ (w[i - 2u] >> 10);
            w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (uint32_t i = 0; i < 64u; ++i) {
            const uint32_t S1 = rotr(e, 6u) ^ rotr(e, 11u) ^ rotr(e, 25u);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = hh + S1 + ch + kK[i] + w[i];
            const uint32_t S0 = rotr(a, 2u) ^ rotr(a, 13u) ^ rotr(a, 22u);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    };

    size_t pos = 0;
    while (pos + 64u <= len) {
        compress(data + pos);
        pos += 64u;
    }
    uint8_t tail[128]{};
    const size_t rem = len - pos;
    if (rem > 0u) std::memcpy(tail, data + pos, rem);
    tail[rem] = 0x80u;
    const size_t total_blks = (rem + 9u <= 64u) ? 1u : 2u;
    const uint64_t bit_len = static_cast<uint64_t>(len) * 8ull;
    const size_t len_off = total_blks * 64u - 8u;
    for (size_t i = 0; i < 8u; ++i) {
        tail[len_off + i] = static_cast<uint8_t>((bit_len >> (56u - i * 8u)) & 0xFFu);
    }
    compress(tail);
    if (total_blks == 2u) compress(tail + 64u);

    static constexpr char kHex[] = "0123456789abcdef";
    for (uint32_t i = 0; i < 8u; ++i) {
        for (uint32_t j = 0; j < 8u; ++j) {
            out_hex[i * 8u + j] = kHex[(h[i] >> (28u - j * 4u)) & 0xFu];
        }
    }
    out_hex[64] = '\0';
}

// -----------------------------------------------------------------------------
// Self-contained SysV ELF64 x86-64 definitions (identical across Linux & PS5 SDK)
// -----------------------------------------------------------------------------
constexpr uint16_t kEtRel = 1u;
constexpr uint16_t kEmX86_64 = 62u;

constexpr uint32_t kShtNull = 0u;
constexpr uint32_t kShtProgbits = 1u;
constexpr uint32_t kShtSymtab = 2u;
constexpr uint32_t kShtStrtab = 3u;
constexpr uint32_t kShtRela = 4u;
constexpr uint32_t kShtNobits = 8u;

constexpr uint64_t kShfWrite = 0x1ull;
constexpr uint64_t kShfAlloc = 0x2ull;
constexpr uint64_t kShfExecinstr = 0x4ull;

constexpr uint16_t kShnUndef = 0u;
constexpr uint16_t kShnAbs = 0xFFF1u;
constexpr uint16_t kShnCommon = 0xFFF2u;

constexpr uint32_t kRx86_64_None = 0u;
constexpr uint32_t kRx86_64_64 = 1u;
constexpr uint32_t kRx86_64_PC32 = 2u;
constexpr uint32_t kRx86_64_PLT32 = 4u;
constexpr uint32_t kRx86_64_GOTPCREL = 9u;
constexpr uint32_t kRx86_64_32 = 10u;
constexpr uint32_t kRx86_64_32S = 11u;
constexpr uint32_t kRx86_64_PC64 = 24u;
constexpr uint32_t kRx86_64_GOTPCRELX = 41u;
constexpr uint32_t kRx86_64_REX_GOTPCRELX = 42u;

struct Elf64Ehdr {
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
static_assert(sizeof(Elf64Ehdr) == 64);

struct Elf64Shdr {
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
static_assert(sizeof(Elf64Shdr) == 64);

struct Elf64Sym {
    uint32_t st_name;
    uint8_t st_info;
    uint8_t st_other;
    uint16_t st_shndx;
    uint64_t st_value;
    uint64_t st_size;
};
static_assert(sizeof(Elf64Sym) == 24);

struct Elf64Rela {
    uint64_t r_offset;
    uint64_t r_info;
    int64_t r_addend;
};
static_assert(sizeof(Elf64Rela) == 24);

constexpr size_t kSlabPageBytes =
#ifdef MARIACHII_HOST_BUILD
    4096u;
#else
    16384u;
#endif

size_t AlignUp(size_t val, size_t align) {
    if (align <= 1u) return val;
    const size_t rem = val % align;
    return rem == 0u ? val : (val + (align - rem));
}

bool RangeInBounds(size_t off, size_t sz, size_t total) {
    return off <= total && sz <= total - off;
}

bool CheckSigned32(int64_t v) {
    return v >= static_cast<int64_t>(INT32_MIN) && v <= static_cast<int64_t>(INT32_MAX);
}

std::string JsonEscape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8u);
    for (char c : s) {
        if (c == '"' || c == '\\') {
            out.push_back('\\');
            out.push_back(c);
        } else if (c == '\n') {
            out += "\\n";
        } else if (c == '\r') {
            out += "\\r";
        } else if (static_cast<unsigned char>(c) >= 0x20u) {
            out.push_back(c);
        }
    }
    return out;
}

std::string MakeErrorJson(HotSlot slot, const std::string& msg) {
    char buf[512];
    std::snprintf(buf, sizeof(buf), "{\"ok\":false,\"slot\":\"%s\",\"error\":\"%s\"}",
                  HotSlotName(slot), JsonEscape(msg).c_str());
    return std::string(buf);
}

// Default HotHostApi implementations.
void DefaultLogMsg(const char* fmt, ...) {
    if (!fmt) return;
    char buf[512];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    platform::Log("hot_mod: %s", buf);
}

uint64_t DefaultNowNs() {
    return platform::NowNs();
}

const void* DefaultGetHotConfig() {
    return &GlobalHotConfig().Active();
}

uint64_t DefaultCurrentFrame() {
    return GlobalHotLoader().CurrentFrame();
}

void* DefaultAllocBytes(size_t size, size_t align) {
    if (size == 0u) size = 1u;
    size_t eff_align = align < sizeof(void*) ? sizeof(void*) : align;
    if ((eff_align & (eff_align - 1u)) != 0u) {
        size_t p = sizeof(void*);
        while (p < eff_align && p < 4096u) p <<= 1;
        eff_align = p;
    }
    void* ptr = nullptr;
    if (posix_memalign(&ptr, eff_align, size) != 0 || ptr == nullptr) {
        return nullptr;
    }
    std::memset(ptr, 0, size);
    return ptr;
}

void DefaultFreeBytes(void* ptr) {
    std::free(ptr);
}

void* DefaultMemCopy(void* dst, const void* src, size_t n) {
    return std::memcpy(dst, src, n);
}

void* DefaultMemSet(void* dst, int v, size_t n) {
    return std::memset(dst, v, n);
}

int DefaultMemCmp(const void* a, const void* b, size_t n) {
    return std::memcmp(a, b, n);
}

void EmitAbsJumpTrampoline(uint8_t dst[16], uintptr_t target) {
    // movabs rax, target; jmp rax; int3 x 4
    dst[0] = 0x48u;
    dst[1] = 0xB8u;
    std::memcpy(dst + 2, &target, sizeof(target));
    dst[10] = 0xFFu;
    dst[11] = 0xE0u;
    dst[12] = 0xCCu;
    dst[13] = 0xCCu;
    dst[14] = 0xCCu;
    dst[15] = 0xCCu;
}

std::atomic<HotLoader*> g_test_sig_loader{nullptr};

void TestHotSignalHandler(int sig, siginfo_t* info, void* uctx) {
    uintptr_t rip = 0u;
    uintptr_t faddr = info ? reinterpret_cast<uintptr_t>(info->si_addr) : 0u;
    if (uctx != nullptr) {
        const auto* uc = static_cast<const ucontext_t*>(uctx);
#ifdef __linux__
        rip = static_cast<uintptr_t>(uc->uc_mcontext.gregs[REG_RIP]);
#else
        rip = static_cast<uintptr_t>(uc->uc_mcontext.mc_rip);
#endif
    }
    if (HotLoader* loader = g_test_sig_loader.load(std::memory_order_acquire)) {
        (void)loader->TryRecoverFault(rip, faddr, sig);
    }
    (void)GlobalHotLoader().TryRecoverFault(rip, faddr, sig);
    std::signal(sig, SIG_DFL);
    std::raise(sig);
}

} // namespace

HotHostApi HotLoader::DefaultHostApi() {
    HotHostApi api{};
    api.abi_version = kHotAbiVersion;
    api.struct_size = static_cast<uint32_t>(sizeof(HotHostApi));
    api.log_msg = &DefaultLogMsg;
    api.now_ns = &DefaultNowNs;
    api.get_hot_config = &DefaultGetHotConfig;
    api.alloc_bytes = &DefaultAllocBytes;
    api.free_bytes = &DefaultFreeBytes;
    api.mem_copy = &DefaultMemCopy;
    api.mem_set = &DefaultMemSet;
    api.mem_cmp = &DefaultMemCmp;
    api.current_frame = &DefaultCurrentFrame;
    return api;
}

HotLoader::HotLoader() {
    pthread_mutexattr_t mattr{};
    pthread_mutexattr_init(&mattr);
    pthread_mutexattr_setprotocol(&mattr, PTHREAD_PRIO_INHERIT);
    pthread_mutex_init(&mtx_, &mattr);
    pthread_mutexattr_destroy(&mattr);
    host_api_ = DefaultHostApi();
}

HotLoader::~HotLoader() {
    Shutdown();
    pthread_mutex_destroy(&mtx_);
}

void HotLoader::Init(const HotHostApi* host_api) {
    pthread_mutex_lock(&mtx_);
    host_api_ = DefaultHostApi();
    if (host_api != nullptr) {
        if (host_api->log_msg) host_api_.log_msg = host_api->log_msg;
        if (host_api->now_ns) host_api_.now_ns = host_api->now_ns;
        if (host_api->get_hot_config) host_api_.get_hot_config = host_api->get_hot_config;
        if (host_api->alloc_bytes) host_api_.alloc_bytes = host_api->alloc_bytes;
        if (host_api->free_bytes) host_api_.free_bytes = host_api->free_bytes;
        if (host_api->mem_copy) host_api_.mem_copy = host_api->mem_copy;
        if (host_api->mem_set) host_api_.mem_set = host_api->mem_set;
        if (host_api->mem_cmp) host_api_.mem_cmp = host_api->mem_cmp;
        if (host_api->struct_size >= sizeof(HotHostApi) && host_api->current_frame) {
            host_api_.current_frame = host_api->current_frame;
        }
    }
    initialized_ = true;
    pthread_mutex_unlock(&mtx_);
}

void HotLoader::Shutdown() {
    pthread_mutex_lock(&mtx_);
    SweepFaultQuarantineLocked();
    for (uint32_t si = 0; si < kHotSlotCount; ++si) {
        LoadedModule* cur = active_[si].exchange(nullptr, std::memory_order_acq_rel);
        faulted_[si].store(false, std::memory_order_release);
        has_pending_atomic_[si].store(false, std::memory_order_release);
        pending_gen_atomic_[si].store(0u, std::memory_order_release);
        if (cur != nullptr) {
            FreeModule(cur);
        }
        DestroyPendingLocked(si);
        for (uint32_t h = 0; h < history_count_[si]; ++h) {
            if (history_[si][h] != nullptr) {
                FreeModule(history_[si][h]);
                history_[si][h] = nullptr;
            }
        }
        history_count_[si] = 0u;
    }
    for (LoadedModule* m : retired_) {
        if (m != nullptr) FreeModule(m);
    }
    retired_.clear();
    if (g_test_sig_loader.load(std::memory_order_relaxed) == this) {
        g_test_sig_loader.store(nullptr, std::memory_order_release);
    }
    initialized_ = false;
    pthread_mutex_unlock(&mtx_);
}

bool HotLoader::AllocateSlab(size_t rx_bytes, size_t total_bytes, LoadedModule* mod, std::string* err) {
    if (!mod || rx_bytes == 0u || total_bytes < rx_bytes) {
        if (err) *err = "invalid slab dimensions";
        return false;
    }
#ifdef MARIACHII_HOST_BUILD
    void* p = mmap(nullptr, total_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED || p == nullptr) {
        if (err) *err = "host mmap(RW) failed";
        return false;
    }
    mod->exec_base = p;
    mod->write_base = p;
    mod->rx_bytes = rx_bytes;
    mod->total_bytes = total_bytes;
    return true;
#else
    const bool has_rw_data = (total_bytes > rx_bytes);
    ps5_exec_request req{};
    req.bytes = total_bytes;
    req.flags = has_rw_data ? PS5_EXEC_TOGGLED : PS5_EXEC_DUAL_VIEW;
    ps5_exec_region reg{};
    int rc = ps5_exec_alloc(&req, &reg);
    if (rc != 0 && has_rw_data) {
        req.flags = 0u;
        reg = {};
        rc = ps5_exec_alloc(&req, &reg);
    }
    if (rc != 0 || reg.base == nullptr || reg.write_view == nullptr) {
        char buf[128];
        std::snprintf(buf, sizeof(buf), "ps5_exec_alloc(%zu) failed: 0x%x", total_bytes, rc);
        if (err) *err = buf;
        return false;
    }
    mod->ps5_region = reg;
    mod->ps5_region_valid = true;
    mod->exec_base = reg.base;
    mod->write_base = reg.write_view;
    mod->rx_bytes = rx_bytes;
    mod->total_bytes = reg.bytes;
    return true;
#endif
}

bool HotLoader::FinalizeSlabProtection(LoadedModule* mod, std::string* err) {
    if (!mod || !mod->exec_base) return false;
#ifdef MARIACHII_HOST_BUILD
    if (mprotect(mod->exec_base, mod->rx_bytes, PROT_READ | PROT_EXEC) != 0) {
        if (err) *err = "host mprotect(RX) failed";
        return false;
    }
#else
    if (mod->ps5_region_valid && (mod->ps5_region.flags & PS5_EXEC_TOGGLED) != 0u) {
        const int rc = ps5_exec_protect(&mod->ps5_region, 0u, mod->rx_bytes, /*writable=*/false);
        if (rc != 0) {
            char buf[128];
            std::snprintf(buf, sizeof(buf), "ps5_exec_protect(RX) failed: 0x%x", rc);
            if (err) *err = buf;
            return false;
        }
    }
#endif
    char* p = static_cast<char*>(mod->exec_base);
    __builtin___clear_cache(p, p + mod->rx_bytes);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    return true;
}

int32_t HotLoader::RegisterLiveSlab(const LoadedModule* mod) {
    if (!mod || !mod->exec_base || mod->rx_bytes == 0u) return -1;
    for (size_t i = 0; i < kMaxLiveSlabs; ++i) {
        auto& e = live_slabs_[i];
        if (e.rx_base.load(std::memory_order_relaxed) == 0u) {
            const uint64_t s = e.seq.load(std::memory_order_relaxed);
            e.seq.store(s + 1u, std::memory_order_release);
            e.rx_base.store(reinterpret_cast<uintptr_t>(mod->exec_base), std::memory_order_relaxed);
            e.rx_bytes.store(mod->rx_bytes, std::memory_order_relaxed);
            e.slot.store(static_cast<uint32_t>(mod->slot), std::memory_order_relaxed);
            e.gen.store(mod->gen, std::memory_order_relaxed);
            e.seq.store(s + 2u, std::memory_order_release);
            return static_cast<int32_t>(i);
        }
    }
    return -1;
}

void HotLoader::UnregisterLiveSlab(int32_t idx) {
    if (idx < 0 || static_cast<size_t>(idx) >= kMaxLiveSlabs) return;
    auto& e = live_slabs_[static_cast<size_t>(idx)];
    const uint64_t s = e.seq.load(std::memory_order_relaxed);
    e.seq.store(s + 1u, std::memory_order_release);
    e.rx_base.store(0u, std::memory_order_relaxed);
    e.rx_bytes.store(0u, std::memory_order_relaxed);
    e.slot.store(0u, std::memory_order_relaxed);
    e.gen.store(0u, std::memory_order_relaxed);
    e.seq.store(s + 2u, std::memory_order_release);
}

void HotLoader::FreeModule(LoadedModule* mod) {
    if (!mod) return;
    if (mod->initialized && mod->detach_fn != nullptr) {
        struct DetachCtx {
            HotModuleDetachFn fn;
            void* st;
        } dctx{mod->detach_fn, mod->mod_state};
        (void)InvokeGuardedRaw(
            static_cast<uint32_t>(HotReaderId::DebugThread), mod->slot, mod->gen,
            [](void* p) {
                auto* c = static_cast<DetachCtx*>(p);
                c->fn(c->st);
            },
            &dctx, /*is_lifecycle=*/true);
        mod->mod_state = nullptr;
        mod->initialized = false;
    }
    UnregisterLiveSlab(mod->slab_index);
    mod->slab_index = -1;
#ifdef MARIACHII_HOST_BUILD
    if (mod->exec_base != nullptr && mod->total_bytes > 0u) {
        munmap(mod->exec_base, mod->total_bytes);
    }
#else
    if (mod->ps5_region_valid) {
        ps5_exec_free(&mod->ps5_region);
        mod->ps5_region_valid = false;
    }
#endif
    mod->exec_base = nullptr;
    mod->write_base = nullptr;
    delete mod;
}

void HotLoader::DestroyPendingLocked(uint32_t si) {
    auto& pend = pending_[si];
    if (pend.has_pending && pend.mod != nullptr) {
        if (pend.is_rollback) {
            if (history_count_[si] < kRollbackDepth) {
                history_[si][history_count_[si]++] = pend.mod;
            } else {
                FreeModule(pend.mod);
            }
        } else {
            FreeModule(pend.mod);
        }
    }
    pend = {};
    has_pending_atomic_[si].store(false, std::memory_order_release);
    pending_gen_atomic_[si].store(0u, std::memory_order_release);
}

bool HotLoader::IsModuleQuiescent(const LoadedModule* mod) const noexcept {
    if (!mod) return true;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (mod->inflight.load(std::memory_order_acquire) != 0u) {
        return false;
    }
    for (uint32_t c = 0; c < kMaxQsbrCores; ++c) {
        const uint64_t ep = qsbr_[c].epoch.load(std::memory_order_acquire);
        if (ep != 0ull && ep <= mod->retire_epoch) return false;
    }
    return true;
}

void HotLoader::SweepFaultQuarantineLocked() {
    uint64_t ep = 0ull;
    for (uint32_t si = 0; si < kHotSlotCount; ++si) {
        LoadedModule* q = fault_quarantine_[si].exchange(nullptr, std::memory_order_acq_rel);
        if (q != nullptr) {
            if (ep == 0ull) ep = global_epoch_.fetch_add(1u, std::memory_order_acq_rel);
            q->retire_epoch = ep;
            retired_.push_back(q);
        }
    }
}

void HotLoader::ReclaimRetiredLocked() {
    SweepFaultQuarantineLocked();
    size_t w = 0;
    for (size_t i = 0; i < retired_.size(); ++i) {
        LoadedModule* m = retired_[i];
        if (m == nullptr) continue;
        if (IsModuleQuiescent(m)) {
            FreeModule(m);
        } else {
            retired_[w++] = m;
        }
    }
    retired_.resize(w);
}

uint32_t HotLoader::AcquireDynamicReaderId() noexcept {
    constexpr uint32_t kBase = static_cast<uint32_t>(HotReaderId::DynamicBase);
    constexpr uint32_t kCount = kMaxQsbrCores - kBase;
    uint32_t mask = dynamic_reader_mask_.load(std::memory_order_relaxed);
    for (;;) {
        uint32_t bit = kCount;
        for (uint32_t i = 0; i < kCount; ++i) {
            if ((mask & (1u << i)) == 0u) {
                bit = i;
                break;
            }
        }
        if (bit >= kCount) return UINT32_MAX;
        const uint32_t next = mask | (1u << bit);
        if (dynamic_reader_mask_.compare_exchange_weak(mask, next, std::memory_order_acq_rel,
                                                       std::memory_order_relaxed)) {
            return kBase + bit;
        }
    }
}

void HotLoader::ReleaseDynamicReaderId(uint32_t reader_id) noexcept {
    constexpr uint32_t kBase = static_cast<uint32_t>(HotReaderId::DynamicBase);
    if (reader_id < kBase || reader_id >= kMaxQsbrCores) return;
    const uint32_t bit = reader_id - kBase;
    dynamic_reader_mask_.fetch_and(~(1u << bit), std::memory_order_release);
}

HotLoader::LoadedModule* HotLoader::AcquireModuleGuarded(HotSlot slot, uint32_t reader_id,
                                                         const void** out_ops, void** out_state,
                                                         uint32_t* out_gen) noexcept {
    if (out_ops) *out_ops = nullptr;
    if (out_state) *out_state = nullptr;
    if (out_gen) *out_gen = 0u;
    if (!HasActive(slot)) return nullptr;

    EnterReadEpoch(reader_id);
    const uint32_t si = static_cast<uint32_t>(slot);
    LoadedModule* m = active_[si].load(std::memory_order_acquire);
    if (m == nullptr || faulted_[si].load(std::memory_order_acquire)) {
        ExitReadEpoch(reader_id);
        return nullptr;
    }
    m->inflight.fetch_add(1u, std::memory_order_acq_rel);
    m->invocations.fetch_add(1ull, std::memory_order_relaxed);
    const uint64_t fnow = current_frame_.load(std::memory_order_relaxed);
    const uint64_t eff_frame = (fnow > 0ull) ? fnow : 1ull;
    uint64_t expected_first = 0ull;
    (void)m->first_exec_frame.compare_exchange_strong(expected_first, eff_frame, std::memory_order_relaxed);
    m->last_exec_frame.store(eff_frame, std::memory_order_relaxed);

    if (out_ops) *out_ops = m->ops;
    if (out_state) *out_state = m->mod_state;
    if (out_gen) *out_gen = m->gen;
    return m;
}

void HotLoader::ReleaseModuleGuarded(LoadedModule* mod, uint32_t reader_id) noexcept {
    if (mod != nullptr) {
        mod->inflight.fetch_sub(1u, std::memory_order_release);
    }
    ExitReadEpoch(reader_id);
}

HotLoader::HotFaultFrame* HotLoader::ArmFaultFrame(uint32_t reader_id, HotSlot slot, uint32_t gen,
                                                   bool is_lifecycle) noexcept {
    if (reader_id >= kMaxQsbrCores) return nullptr;
    HotFaultFrame& ff = fault_frames_[reader_id];
    ff.slot = slot;
    ff.gen = gen;
    ff.is_lifecycle = is_lifecycle;
    ff.fault_rip = 0u;
    ff.fault_addr = 0u;
    ff.fault_sig = 0;
    ff.thread_id.store(reinterpret_cast<uintptr_t>(pthread_self()), std::memory_order_relaxed);
    ff.armed.store(1u, std::memory_order_release);
    std::atomic_signal_fence(std::memory_order_seq_cst);
    return &ff;
}

void HotLoader::DisarmFaultFrame(uint32_t reader_id) noexcept {
    if (reader_id >= kMaxQsbrCores) return;
    std::atomic_signal_fence(std::memory_order_seq_cst);
    fault_frames_[reader_id].armed.store(0u, std::memory_order_release);
}

__attribute__((noinline))
bool HotLoader::InvokeGuardedRaw(uint32_t reader_id, HotSlot slot, uint32_t gen,
                                 void (*fn)(void* ctx), void* ctx,
                                 bool is_lifecycle, int* out_fault_sig) noexcept {
    if (out_fault_sig) *out_fault_sig = 0;
    if (!fn) return false;
    HotFaultFrame* volatile ff = ArmFaultFrame(reader_id, slot, gen, is_lifecycle);
    if (ff == nullptr) {
        fn(ctx);
        return true;
    }
    if (sigsetjmp(ff->env, 0) == 0) {
        fn(ctx);
        DisarmFaultFrame(reader_id);
        return true;
    }
    // Recovered cleanly via siglongjmp from signal handler (now back in normal thread context!).
    DisarmFaultFrame(reader_id);
    const int fsig = ff->fault_sig;
    const uintptr_t frip = ff->fault_rip;
    const uintptr_t faddr = ff->fault_addr;
    if (out_fault_sig) *out_fault_sig = fsig;
    platform::Log("hot_loader: RECOVERED fault slot=%s gen=%u lifecycle=%u sig=%d rip=0x%" PRIxPTR
                  " addr=0x%" PRIxPTR " (built-in fallback active)",
                  HotSlotName(slot), gen, is_lifecycle ? 1u : 0u, fsig, frip, faddr);
    return false;
}

bool HotLoader::TryRecoverFault(uintptr_t rip, uintptr_t fault_addr, int sig) noexcept {
    const uintptr_t self_tid = reinterpret_cast<uintptr_t>(pthread_self());
    for (uint32_t i = 0; i < kMaxQsbrCores; ++i) {
        HotFaultFrame& ff = fault_frames_[i];
        if (ff.armed.load(std::memory_order_acquire) != 1u) continue;
        if (ff.thread_id.load(std::memory_order_relaxed) != self_tid) continue;

        // Disarm first so any unexpected fault during unwind cannot loop.
        ff.armed.store(0u, std::memory_order_release);
        ff.fault_sig = sig;
        ff.fault_rip = rip;
        ff.fault_addr = fault_addr;

        const uint32_t si = static_cast<uint32_t>(ff.slot);
        if (si < kHotSlotCount) {
            fault_count_[si].fetch_add(1u, std::memory_order_relaxed);
            fault_sig_[si].store(sig, std::memory_order_relaxed);
            fault_rip_[si].store(rip, std::memory_order_relaxed);
            fault_addr_[si].store(fault_addr, std::memory_order_relaxed);
            fault_gen_[si].store(ff.gen, std::memory_order_relaxed);
            fault_recovered_[si].store(true, std::memory_order_release);
            if (!ff.is_lifecycle) {
                faulted_[si].store(true, std::memory_order_release);
                LoadedModule* bad = active_[si].exchange(nullptr, std::memory_order_acq_rel);
                if (bad != nullptr) {
                    LoadedModule* expected = nullptr;
                    (void)fault_quarantine_[si].compare_exchange_strong(
                        expected, bad, std::memory_order_acq_rel, std::memory_order_relaxed);
                }
            }
        }

        sigset_t unblock;
        sigemptyset(&unblock);
        sigaddset(&unblock, sig);
        (void)pthread_sigmask(SIG_UNBLOCK, &unblock, nullptr);
        siglongjmp(ff.env, 1);
    }

    HotFaultInfo hinfo{};
    if (ContainsCodeAddress(rip, &hinfo)) {
        const uint32_t si = static_cast<uint32_t>(hinfo.slot);
        if (si < kHotSlotCount) {
            faulted_[si].store(true, std::memory_order_release);
            fault_count_[si].fetch_add(1u, std::memory_order_relaxed);
            fault_sig_[si].store(sig, std::memory_order_relaxed);
            fault_rip_[si].store(rip, std::memory_order_relaxed);
            fault_addr_[si].store(fault_addr, std::memory_order_relaxed);
            fault_gen_[si].store(hinfo.gen, std::memory_order_relaxed);
            fault_recovered_[si].store(false, std::memory_order_release);
        }
    }
    return false;
}

void HotLoader::InstallSignalHandlersForTests() {
    g_test_sig_loader.store(this, std::memory_order_release);
    struct sigaction sa {};
    sa.sa_sigaction = TestHotSignalHandler;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = SA_SIGINFO;
    (void)sigaction(SIGSEGV, &sa, nullptr);
    (void)sigaction(SIGILL, &sa, nullptr);
    (void)sigaction(SIGBUS, &sa, nullptr);
    (void)sigaction(SIGFPE, &sa, nullptr);
}

bool HotLoader::LoadModule(HotSlot slot, const uint8_t* elf, size_t len, std::string* out_json) {
    const uint32_t si = static_cast<uint32_t>(slot);
    if (si >= kHotSlotCount) {
        if (out_json) *out_json = MakeErrorJson(HotSlot::SyncPolicy, "invalid slot index");
        return false;
    }
    auto fail = [&](const std::string& msg) -> bool {
        if (out_json) *out_json = MakeErrorJson(slot, msg);
        return false;
    };
    if (!elf || len < sizeof(Elf64Ehdr)) {
        return fail("ELF buffer truncated (< 64 bytes)");
    }

    Elf64Ehdr eh{};
    std::memcpy(&eh, elf, sizeof(eh));
    if (eh.e_ident[0] != 0x7Fu || eh.e_ident[1] != 'E' || eh.e_ident[2] != 'L' || eh.e_ident[3] != 'F') {
        return fail("bad ELF magic");
    }
    if (eh.e_ident[4] != 2u || eh.e_ident[5] != 1u || eh.e_ident[6] != 1u) {
        return fail("unsupported ELF class/endianness/version (need ELF64 LSB v1)");
    }
    if (eh.e_type != kEtRel) {
        return fail("unsupported ELF type (expected ET_REL relocatable .o)");
    }
    if (eh.e_machine != kEmX86_64) {
        return fail("unsupported ELF machine (expected EM_X86_64)");
    }
    if (eh.e_shnum == 0u || eh.e_shentsize < sizeof(Elf64Shdr)) {
        return fail("missing or invalid section header table");
    }
    const size_t sh_table_bytes = static_cast<size_t>(eh.e_shnum) * static_cast<size_t>(eh.e_shentsize);
    if (sh_table_bytes / eh.e_shentsize != eh.e_shnum ||
        !RangeInBounds(static_cast<size_t>(eh.e_shoff), sh_table_bytes, len)) {
        return fail("section header table out of bounds");
    }

    std::vector<Elf64Shdr> shdrs(eh.e_shnum);
    for (uint32_t i = 0; i < eh.e_shnum; ++i) {
        std::memcpy(&shdrs[i], elf + eh.e_shoff + static_cast<size_t>(i) * eh.e_shentsize, sizeof(Elf64Shdr));
        if (shdrs[i].sh_type != kShtNobits && shdrs[i].sh_type != kShtNull &&
            !RangeInBounds(static_cast<size_t>(shdrs[i].sh_offset), static_cast<size_t>(shdrs[i].sh_size), len)) {
            return fail("section payload out of bounds");
        }
    }

    int32_t symtab_idx = -1;
    for (uint32_t i = 0; i < eh.e_shnum; ++i) {
        if (shdrs[i].sh_type == kShtSymtab) {
            symtab_idx = static_cast<int32_t>(i);
            break;
        }
    }
    if (symtab_idx < 0) {
        return fail("missing SHT_SYMTAB");
    }
    const auto& sym_sh = shdrs[static_cast<size_t>(symtab_idx)];
    if (sym_sh.sh_entsize != sizeof(Elf64Sym) || (sym_sh.sh_size % sizeof(Elf64Sym)) != 0u) {
        return fail("invalid SHT_SYMTAB entry size");
    }
    if (sym_sh.sh_link >= eh.e_shnum || shdrs[sym_sh.sh_link].sh_type != kShtStrtab) {
        return fail("invalid SHT_STRTAB link");
    }
    const auto& str_sh = shdrs[sym_sh.sh_link];
    const char* strtab = reinterpret_cast<const char*>(elf + str_sh.sh_offset);
    const size_t strtab_sz = static_cast<size_t>(str_sh.sh_size);
    const size_t num_syms = static_cast<size_t>(sym_sh.sh_size / sizeof(Elf64Sym));
    std::vector<Elf64Sym> syms(num_syms);
    if (num_syms > 0u) {
        std::memcpy(syms.data(), elf + sym_sh.sh_offset, num_syms * sizeof(Elf64Sym));
    }

    auto sym_name = [&](uint32_t off) -> const char* {
        if (off >= strtab_sz) return nullptr;
        const void* nul = std::memchr(strtab + off, '\0', strtab_sz - off);
        return nul ? (strtab + off) : nullptr;
    };

    size_t max_got_entries = 0u;
    for (uint32_t i = 0; i < eh.e_shnum; ++i) {
        if (shdrs[i].sh_type != kShtRela) continue;
        if (shdrs[i].sh_info >= eh.e_shnum) return fail("RELA sh_info out of bounds");
        if ((shdrs[shdrs[i].sh_info].sh_flags & kShfAlloc) == 0ull) continue;
        if (shdrs[i].sh_entsize != sizeof(Elf64Rela) || (shdrs[i].sh_size % sizeof(Elf64Rela)) != 0u) {
            return fail("invalid SHT_RELA entry size");
        }
        const size_t nrel = static_cast<size_t>(shdrs[i].sh_size / sizeof(Elf64Rela));
        for (size_t r = 0; r < nrel; ++r) {
            Elf64Rela rel{};
            std::memcpy(&rel, elf + shdrs[i].sh_offset + r * sizeof(Elf64Rela), sizeof(rel));
            const uint32_t rtype = static_cast<uint32_t>(rel.r_info & 0xFFFFFFFFu);
            if (rtype == kRx86_64_GOTPCREL || rtype == kRx86_64_GOTPCRELX || rtype == kRx86_64_REX_GOTPCRELX) {
                ++max_got_entries;
            }
        }
    }

    std::vector<size_t> sec_off(eh.e_shnum, SIZE_MAX);
    size_t rx_cursor = 0u;
    for (uint32_t i = 0; i < eh.e_shnum; ++i) {
        const auto& sh = shdrs[i];
        if ((sh.sh_flags & kShfAlloc) == 0ull || (sh.sh_flags & kShfWrite) != 0ull) continue;
        const size_t align = sh.sh_addralign > 1u ? static_cast<size_t>(sh.sh_addralign) : 1u;
        rx_cursor = AlignUp(rx_cursor, align);
        sec_off[i] = rx_cursor;
        rx_cursor += static_cast<size_t>(sh.sh_size);
    }

    rx_cursor = AlignUp(rx_cursor, 16u);
    const size_t tramp_base_off = rx_cursor;
    rx_cursor += 4u * 16u;

    rx_cursor = AlignUp(rx_cursor, 8u);
    const size_t got_base_off = rx_cursor;
    rx_cursor += max_got_entries * sizeof(uint64_t);

    const size_t rx_bytes = AlignUp(rx_cursor == 0u ? kSlabPageBytes : rx_cursor, kSlabPageBytes);
    size_t rw_cursor = rx_bytes;
    bool has_rw = false;
    for (uint32_t i = 0; i < eh.e_shnum; ++i) {
        const auto& sh = shdrs[i];
        if ((sh.sh_flags & kShfAlloc) == 0ull || (sh.sh_flags & kShfWrite) == 0ull) continue;
        const size_t align = sh.sh_addralign > 1u ? static_cast<size_t>(sh.sh_addralign) : 1u;
        rw_cursor = AlignUp(rw_cursor, align);
        sec_off[i] = rw_cursor;
        rw_cursor += static_cast<size_t>(sh.sh_size);
        if (sh.sh_size > 0u) has_rw = true;
    }
    std::vector<size_t> common_off(num_syms, SIZE_MAX);
    for (size_t i = 0; i < num_syms; ++i) {
        if (syms[i].st_shndx == kShnCommon && syms[i].st_size > 0u) {
            const size_t align = syms[i].st_value > 1u ? static_cast<size_t>(syms[i].st_value) : 1u;
            rw_cursor = AlignUp(rw_cursor, align);
            common_off[i] = rw_cursor;
            rw_cursor += static_cast<size_t>(syms[i].st_size);
            has_rw = true;
        }
    }
    const size_t total_bytes = has_rw ? AlignUp(rw_cursor, kSlabPageBytes) : rx_bytes;
    if (total_bytes > (32ull << 20)) {
        return fail("module exceeds 32 MiB slab safety cap");
    }

    LoadedModule* mod = new (std::nothrow) LoadedModule();
    if (!mod) return fail("out of host memory for LoadedModule");
    mod->slot = slot;
    ComputeSha256Hex(elf, len, mod->sha256);

    std::string slab_err;
    if (!AllocateSlab(rx_bytes, total_bytes, mod, &slab_err)) {
        delete mod;
        return fail(slab_err);
    }

    auto* wbase = static_cast<uint8_t*>(mod->write_base);
    const uintptr_t ebase = reinterpret_cast<uintptr_t>(mod->exec_base);
    std::memset(wbase, 0, total_bytes);

    for (uint32_t i = 0; i < eh.e_shnum; ++i) {
        if (sec_off[i] == SIZE_MAX) continue;
        if (shdrs[i].sh_type == kShtProgbits && shdrs[i].sh_size > 0u) {
            std::memcpy(wbase + sec_off[i], elf + shdrs[i].sh_offset, static_cast<size_t>(shdrs[i].sh_size));
        }
    }

    const uintptr_t intrinsic_addrs[4] = {
        reinterpret_cast<uintptr_t>(static_cast<void* (*)(void*, const void*, size_t)>(&std::memcpy)),
        reinterpret_cast<uintptr_t>(static_cast<void* (*)(void*, int, size_t)>(&std::memset)),
        reinterpret_cast<uintptr_t>(static_cast<void* (*)(void*, const void*, size_t)>(&std::memmove)),
        reinterpret_cast<uintptr_t>(static_cast<int (*)(const void*, const void*, size_t)>(&std::memcmp)),
    };
    static constexpr const char* kIntrinsicNames[4] = {"memcpy", "memset", "memmove", "memcmp"};
    for (uint32_t k = 0; k < 4u; ++k) {
        EmitAbsJumpTrampoline(wbase + tramp_base_off + k * 16u, intrinsic_addrs[k]);
    }

    auto resolve_sym = [&](uint32_t sym_idx, uintptr_t* out_addr, std::string* err) -> bool {
        if (sym_idx >= num_syms) {
            *err = "relocation symbol index out of bounds";
            return false;
        }
        const auto& s = syms[sym_idx];
        if (s.st_shndx == kShnUndef) {
            const char* nm = sym_name(s.st_name);
            if (!nm || nm[0] == '\0') {
                *out_addr = 0u;
                return true;
            }
            for (uint32_t k = 0; k < 4u; ++k) {
                if (std::strcmp(nm, kIntrinsicNames[k]) == 0) {
                    *out_addr = ebase + tramp_base_off + k * 16u;
                    return true;
                }
            }
            *err = std::string("unresolved external symbol: ") + nm;
            return false;
        }
        if (s.st_shndx == kShnAbs) {
            *out_addr = static_cast<uintptr_t>(s.st_value);
            return true;
        }
        if (s.st_shndx == kShnCommon) {
            if (common_off[sym_idx] == SIZE_MAX) {
                *err = "unallocated SHN_COMMON symbol";
                return false;
            }
            *out_addr = ebase + common_off[sym_idx];
            return true;
        }
        if (s.st_shndx >= eh.e_shnum || sec_off[s.st_shndx] == SIZE_MAX) {
            *err = "symbol references non-allocated section";
            return false;
        }
        *out_addr = ebase + sec_off[s.st_shndx] + static_cast<uintptr_t>(s.st_value);
        return true;
    };

    std::vector<uint64_t> got_targets;
    got_targets.reserve(max_got_entries);
    auto alloc_got_slot = [&](uintptr_t target) -> uintptr_t {
        for (size_t gi = 0; gi < got_targets.size(); ++gi) {
            if (got_targets[gi] == static_cast<uint64_t>(target)) {
                return ebase + got_base_off + gi * sizeof(uint64_t);
            }
        }
        const size_t gi = got_targets.size();
        const uint64_t val = static_cast<uint64_t>(target);
        got_targets.push_back(val);
        std::memcpy(wbase + got_base_off + gi * sizeof(uint64_t), &val, sizeof(val));
        return ebase + got_base_off + gi * sizeof(uint64_t);
    };

    for (uint32_t i = 0; i < eh.e_shnum; ++i) {
        if (shdrs[i].sh_type != kShtRela) continue;
        const uint32_t target_sec = shdrs[i].sh_info;
        if (target_sec >= eh.e_shnum || sec_off[target_sec] == SIZE_MAX) continue;
        const size_t target_sz = static_cast<size_t>(shdrs[target_sec].sh_size);
        const size_t nrel = static_cast<size_t>(shdrs[i].sh_size / sizeof(Elf64Rela));
        for (size_t r = 0; r < nrel; ++r) {
            Elf64Rela rel{};
            std::memcpy(&rel, elf + shdrs[i].sh_offset + r * sizeof(Elf64Rela), sizeof(rel));
            const uint32_t rtype = static_cast<uint32_t>(rel.r_info & 0xFFFFFFFFu);
            const uint32_t sym_idx = static_cast<uint32_t>(rel.r_info >> 32);
            if (rtype == kRx86_64_None) continue;

            uintptr_t sym_addr = 0u;
            std::string sym_err;
            if (!resolve_sym(sym_idx, &sym_addr, &sym_err)) {
                FreeModule(mod);
                return fail(sym_err);
            }

            const size_t width = (rtype == kRx86_64_64 || rtype == kRx86_64_PC64) ? 8u : 4u;
            if (!RangeInBounds(static_cast<size_t>(rel.r_offset), width, target_sz)) {
                FreeModule(mod);
                return fail("relocation offset out of section bounds");
            }
            const size_t dst_off = sec_off[target_sec] + static_cast<size_t>(rel.r_offset);
            const uintptr_t P = ebase + dst_off;
            const int64_t S = static_cast<int64_t>(sym_addr);
            const int64_t A = rel.r_addend;

            switch (rtype) {
                case kRx86_64_64: {
                    const uint64_t val = static_cast<uint64_t>(S + A);
                    std::memcpy(wbase + dst_off, &val, 8u);
                    break;
                }
                case kRx86_64_PC64: {
                    const int64_t val = S + A - static_cast<int64_t>(P);
                    std::memcpy(wbase + dst_off, &val, 8u);
                    break;
                }
                case kRx86_64_PC32:
                case kRx86_64_PLT32: {
                    const int64_t val = S + A - static_cast<int64_t>(P);
                    if (!CheckSigned32(val)) {
                        FreeModule(mod);
                        return fail("PC32/PLT32 relocation overflow");
                    }
                    const int32_t v32 = static_cast<int32_t>(val);
                    std::memcpy(wbase + dst_off, &v32, 4u);
                    break;
                }
                case kRx86_64_GOTPCREL:
                case kRx86_64_GOTPCRELX:
                case kRx86_64_REX_GOTPCRELX: {
                    const uintptr_t got_slot = alloc_got_slot(sym_addr);
                    const int64_t val = static_cast<int64_t>(got_slot) + A - static_cast<int64_t>(P);
                    if (!CheckSigned32(val)) {
                        FreeModule(mod);
                        return fail("GOTPCREL relocation overflow");
                    }
                    const int32_t v32 = static_cast<int32_t>(val);
                    std::memcpy(wbase + dst_off, &v32, 4u);
                    break;
                }
                case kRx86_64_32: {
                    const uint64_t val = static_cast<uint64_t>(S + A);
                    if (val > UINT32_MAX) {
                        FreeModule(mod);
                        return fail("R_X86_64_32 unsigned 32-bit overflow");
                    }
                    const uint32_t v32 = static_cast<uint32_t>(val);
                    std::memcpy(wbase + dst_off, &v32, 4u);
                    break;
                }
                case kRx86_64_32S: {
                    const int64_t val = S + A;
                    if (!CheckSigned32(val)) {
                        FreeModule(mod);
                        return fail("R_X86_64_32S signed 32-bit overflow");
                    }
                    const int32_t v32 = static_cast<int32_t>(val);
                    std::memcpy(wbase + dst_off, &v32, 4u);
                    break;
                }
                default: {
                    char buf[96];
                    std::snprintf(buf, sizeof(buf), "unsupported x86-64 relocation type %u", rtype);
                    FreeModule(mod);
                    return fail(buf);
                }
            }
        }
    }

    for (size_t i = 0; i < num_syms; ++i) {
        const auto& s = syms[i];
        if (s.st_shndx == kShnUndef || s.st_shndx >= eh.e_shnum) continue;
        if (sec_off[s.st_shndx] == SIZE_MAX) continue;
        if ((shdrs[s.st_shndx].sh_flags & kShfExecinstr) == 0ull) continue;
        const char* nm = sym_name(s.st_name);
        if (!nm) continue;
        const uintptr_t addr = ebase + sec_off[s.st_shndx] + static_cast<uintptr_t>(s.st_value);
        if (std::strcmp(nm, "mariachii_hot_init") == 0) {
            mod->init_fn = reinterpret_cast<HotModuleInitFn>(addr);
        } else if (std::strcmp(nm, "mariachii_hot_detach") == 0) {
            mod->detach_fn = reinterpret_cast<HotModuleDetachFn>(addr);
        }
    }
    if (mod->init_fn == nullptr) {
        FreeModule(mod);
        return fail("missing required executable symbol mariachii_hot_init");
    }

    if (!FinalizeSlabProtection(mod, &slab_err)) {
        FreeModule(mod);
        return fail(slab_err);
    }

    pthread_mutex_lock(&mtx_);
    SweepFaultQuarantineLocked();
    if (!initialized_) {
        host_api_ = DefaultHostApi();
        initialized_ = true;
    }
    LoadedModule* prev = pending_[si].has_pending && !pending_[si].is_unload
                             ? pending_[si].mod
                             : active_[si].load(std::memory_order_acquire);
    void* prev_state = prev ? prev->mod_state : nullptr;

    const uint32_t candidate_gen = next_gen_[si] + 1u;
    mod->gen = candidate_gen;
    mod->slab_index = RegisterLiveSlab(mod);

    struct InitCtx {
        HotModuleInitFn fn;
        const HotHostApi* host;
        uint32_t slot_idx;
        void* prev_st;
        void* new_st;
        const void* new_ops;
        uint32_t ops_sz;
        int rc;
    } ictx{mod->init_fn, &host_api_, si, prev_state, nullptr, nullptr, 0u, -1};

    int init_fault_sig = 0;
    const bool init_ok = InvokeGuardedRaw(
        static_cast<uint32_t>(HotReaderId::DebugThread), slot, candidate_gen,
        [](void* p) {
            auto* c = static_cast<InitCtx*>(p);
            c->rc = c->fn(c->host, c->slot_idx, c->prev_st, &c->new_st, &c->new_ops, &c->ops_sz);
        },
        &ictx, /*is_lifecycle=*/true, &init_fault_sig);
    if (!init_ok) {
        pthread_mutex_unlock(&mtx_);
        FreeModule(mod);
        char buf[128];
        std::snprintf(buf, sizeof(buf), "mariachii_hot_init faulted (sig=%d)", init_fault_sig);
        return fail(buf);
    }

    const uint32_t expected_ops_size = HotSlotExpectedOpsSize(slot);
    if (ictx.rc != 0) {
        pthread_mutex_unlock(&mtx_);
        FreeModule(mod);
        char buf[96];
        std::snprintf(buf, sizeof(buf), "mariachii_hot_init returned error %d", ictx.rc);
        return fail(buf);
    }
    if (ictx.new_ops == nullptr || ictx.ops_sz != expected_ops_size) {
        mod->mod_state = ictx.new_st;
        mod->initialized = true;
        pthread_mutex_unlock(&mtx_);
        FreeModule(mod);
        char buf[128];
        std::snprintf(buf, sizeof(buf), "invalid ops table (got %u bytes, expected %u)",
                      ictx.ops_sz, expected_ops_size);
        return fail(buf);
    }
    uint32_t header_size = 0u;
    std::memcpy(&header_size, ictx.new_ops, sizeof(header_size));
    if (header_size != expected_ops_size) {
        mod->mod_state = ictx.new_st;
        mod->initialized = true;
        pthread_mutex_unlock(&mtx_);
        FreeModule(mod);
        char buf[128];
        std::snprintf(buf, sizeof(buf), "ops struct_size mismatch (header=%u expected=%u)",
                      header_size, expected_ops_size);
        return fail(buf);
    }

    mod->mod_state = ictx.new_st;
    mod->ops = ictx.new_ops;
    mod->ops_size = ictx.ops_sz;
    mod->initialized = true;
    next_gen_[si] = candidate_gen;

    DestroyPendingLocked(si);
    pending_[si] = {mod, /*has_pending=*/true, /*is_rollback=*/false, /*is_unload=*/false};
    has_pending_atomic_[si].store(true, std::memory_order_release);
    pending_gen_atomic_[si].store(mod->gen, std::memory_order_release);
    faulted_[si].store(false, std::memory_order_release);

    char ok_buf[320];
    std::snprintf(ok_buf, sizeof(ok_buf),
                  "{\"ok\":true,\"slot\":\"%s\",\"gen\":%u,\"sha256\":\"%s\","
                  "\"rx_base\":\"0x%" PRIxPTR "\",\"code_bytes\":%zu,\"pending\":true}",
                  HotSlotName(slot), mod->gen, mod->sha256,
                  reinterpret_cast<uintptr_t>(mod->exec_base), mod->rx_bytes);
    pthread_mutex_unlock(&mtx_);
    if (out_json) *out_json = ok_buf;
    return true;
}

bool HotLoader::UnloadSlot(HotSlot slot, std::string* out_json) {
    const uint32_t si = static_cast<uint32_t>(slot);
    if (si >= kHotSlotCount) {
        if (out_json) *out_json = MakeErrorJson(HotSlot::SyncPolicy, "invalid slot index");
        return false;
    }
    pthread_mutex_lock(&mtx_);
    SweepFaultQuarantineLocked();
    DestroyPendingLocked(si);
    pending_[si] = {nullptr, /*has_pending=*/true, /*is_rollback=*/false, /*is_unload=*/true};
    has_pending_atomic_[si].store(true, std::memory_order_release);
    pending_gen_atomic_[si].store(0u, std::memory_order_release);
    faulted_[si].store(false, std::memory_order_release);
    pthread_mutex_unlock(&mtx_);
    if (out_json) {
        char buf[128];
        std::snprintf(buf, sizeof(buf), "{\"ok\":true,\"slot\":\"%s\",\"action\":\"unload\",\"pending\":true}",
                      HotSlotName(slot));
        *out_json = buf;
    }
    return true;
}

bool HotLoader::RollbackSlot(HotSlot slot, std::string* out_json) {
    const uint32_t si = static_cast<uint32_t>(slot);
    if (si >= kHotSlotCount) {
        if (out_json) *out_json = MakeErrorJson(HotSlot::SyncPolicy, "invalid slot index");
        return false;
    }
    pthread_mutex_lock(&mtx_);
    SweepFaultQuarantineLocked();

    if (history_count_[si] > 0u) {
        DestroyPendingLocked(si);
        LoadedModule* target = history_[si][--history_count_[si]];
        history_[si][history_count_[si]] = nullptr;
        pending_[si] = {target, /*has_pending=*/true, /*is_rollback=*/true, /*is_unload=*/false};
        has_pending_atomic_[si].store(true, std::memory_order_release);
        pending_gen_atomic_[si].store(target ? target->gen : 0u, std::memory_order_release);
        faulted_[si].store(false, std::memory_order_release);

        char buf[256];
        std::snprintf(buf, sizeof(buf),
                      "{\"ok\":true,\"slot\":\"%s\",\"action\":\"rollback\",\"target_gen\":%u,"
                      "\"rollback_depth\":%u,\"pending\":true}",
                      HotSlotName(slot), target ? target->gen : 0u, history_count_[si]);
        pthread_mutex_unlock(&mtx_);
        if (out_json) *out_json = buf;
        return true;
    }

    const bool have_active = (active_[si].load(std::memory_order_acquire) != nullptr);
    const bool have_pending_mod = (pending_[si].has_pending && !pending_[si].is_unload);
    if (have_active || have_pending_mod) {
        DestroyPendingLocked(si);
        pending_[si] = {nullptr, /*has_pending=*/true, /*is_rollback=*/true, /*is_unload=*/true};
        has_pending_atomic_[si].store(true, std::memory_order_release);
        pending_gen_atomic_[si].store(0u, std::memory_order_release);
        faulted_[si].store(false, std::memory_order_release);

        char buf[256];
        std::snprintf(buf, sizeof(buf),
                      "{\"ok\":true,\"slot\":\"%s\",\"action\":\"rollback_to_builtin\","
                      "\"target_gen\":0,\"rollback_depth\":0,\"pending\":true}",
                      HotSlotName(slot));
        pthread_mutex_unlock(&mtx_);
        if (out_json) *out_json = buf;
        return true;
    }

    pthread_mutex_unlock(&mtx_);
    if (out_json) *out_json = MakeErrorJson(slot, "slot already at built-in default");
    return false;
}

bool HotLoader::StageRestoreBaseline(std::string* out_json) {
    pthread_mutex_lock(&mtx_);
    SweepFaultQuarantineLocked();
    const uint64_t ep = global_epoch_.fetch_add(1u, std::memory_order_acq_rel);
    uint32_t unloaded_slots = 0u;
    for (uint32_t si = 0; si < kHotSlotCount; ++si) {
        DestroyPendingLocked(si);
        faulted_[si].store(false, std::memory_order_release);
        for (uint32_t h = 0; h < history_count_[si]; ++h) {
            if (history_[si][h] != nullptr) {
                history_[si][h]->retire_epoch = ep;
                retired_.push_back(history_[si][h]);
                history_[si][h] = nullptr;
            }
        }
        history_count_[si] = 0u;
        if (active_[si].load(std::memory_order_acquire) != nullptr) {
            pending_[si] = {nullptr, /*has_pending=*/true, /*is_rollback=*/true, /*is_unload=*/true};
            has_pending_atomic_[si].store(true, std::memory_order_release);
            pending_gen_atomic_[si].store(0u, std::memory_order_release);
            ++unloaded_slots;
        }
    }
    ReclaimRetiredLocked();
    pthread_mutex_unlock(&mtx_);
    if (out_json) {
        char buf[160];
        std::snprintf(buf, sizeof(buf),
                      "{\"ok\":true,\"action\":\"restore_baseline\",\"slots_to_unload\":%u,\"pending\":%s}",
                      unloaded_slots, unloaded_slots > 0u ? "true" : "false");
        *out_json = buf;
    }
    return true;
}

void HotLoader::CommitPendingAtFrameBoundary(uint64_t frame_seq) {
    current_frame_.store(frame_seq, std::memory_order_release);
    pthread_mutex_lock(&mtx_);
    SweepFaultQuarantineLocked();

    bool swapped_any = false;
    uint64_t retire_ep = 0ull;
    auto ensure_epoch = [&]() -> uint64_t {
        if (!swapped_any) {
            retire_ep = global_epoch_.fetch_add(1u, std::memory_order_acq_rel);
            swapped_any = true;
        }
        return retire_ep;
    };

    for (uint32_t si = 0; si < kHotSlotCount; ++si) {
        auto& pend = pending_[si];
        if (!pend.has_pending) continue;

        LoadedModule* next_mod = pend.is_unload ? nullptr : pend.mod;
        const bool is_rb = pend.is_rollback;
        pend = {};
        has_pending_atomic_[si].store(false, std::memory_order_release);
        pending_gen_atomic_[si].store(0u, std::memory_order_release);

        if (next_mod != nullptr) {
            next_mod->applied_frame = frame_seq;
        }
        LoadedModule* old_mod = active_[si].exchange(next_mod, std::memory_order_acq_rel);
        const uint64_t ep = ensure_epoch();

        if (old_mod != nullptr) {
            if (is_rb) {
                old_mod->retire_epoch = ep;
                retired_.push_back(old_mod);
            } else {
                if (history_count_[si] == kRollbackDepth) {
                    LoadedModule* evicted = history_[si][0];
                    for (uint32_t h = 1u; h < kRollbackDepth; ++h) {
                        history_[si][h - 1u] = history_[si][h];
                    }
                    history_[si][kRollbackDepth - 1u] = old_mod;
                    if (evicted != nullptr) {
                        evicted->retire_epoch = ep;
                        retired_.push_back(evicted);
                    }
                } else {
                    history_[si][history_count_[si]++] = old_mod;
                }
            }
        }
    }

    if (swapped_any) {
        commit_seq_.fetch_add(1ull, std::memory_order_release);
    }
    if (!retired_.empty()) {
        ReclaimRetiredLocked();
    }
    pthread_mutex_unlock(&mtx_);
}

void HotLoader::TryReclaimRetired() {
    pthread_mutex_lock(&mtx_);
    SweepFaultQuarantineLocked();
    if (!retired_.empty()) {
        ReclaimRetiredLocked();
    }
    pthread_mutex_unlock(&mtx_);
}

const void* HotLoader::AcquireActive(HotSlot slot, void** out_state) const noexcept {
    const uint32_t si = static_cast<uint32_t>(slot);
    if (si >= kHotSlotCount || faulted_[si].load(std::memory_order_acquire)) {
        if (out_state) *out_state = nullptr;
        return nullptr;
    }
    const LoadedModule* m = active_[si].load(std::memory_order_acquire);
    if (!m) {
        if (out_state) *out_state = nullptr;
        return nullptr;
    }
    if (out_state) *out_state = m->mod_state;
    return m->ops;
}

bool HotLoader::ContainsCodeAddress(uintptr_t rip, HotFaultInfo* out) const noexcept {
    if (rip == 0u) return false;
    for (size_t i = 0; i < kMaxLiveSlabs; ++i) {
        const auto& e = live_slabs_[i];
        for (uint32_t tries = 0; tries < 4u; ++tries) {
            const uint64_t s1 = e.seq.load(std::memory_order_acquire);
            if ((s1 & 1u) != 0u) continue;
            const uintptr_t base = e.rx_base.load(std::memory_order_relaxed);
            const size_t bytes = e.rx_bytes.load(std::memory_order_relaxed);
            const uint32_t sl = e.slot.load(std::memory_order_relaxed);
            const uint32_t gn = e.gen.load(std::memory_order_relaxed);
            const uint64_t s2 = e.seq.load(std::memory_order_acquire);
            if (s1 != s2) continue;
            if (base != 0u && rip >= base && rip < base + bytes) {
                if (out) {
                    out->slot = static_cast<HotSlot>(sl);
                    out->gen = gn;
                    out->rx_base = base;
                    out->code_bytes = bytes;
                    out->offset = static_cast<size_t>(rip - base);
                }
                return true;
            }
            break;
        }
    }
    return false;
}

void HotLoader::MarkSlotFaulted(HotSlot slot) noexcept {
    const uint32_t si = static_cast<uint32_t>(slot);
    if (si >= kHotSlotCount) return;
    faulted_[si].store(true, std::memory_order_release);
}

uint32_t HotLoader::ActiveGen(HotSlot slot) const noexcept {
    const uint32_t si = static_cast<uint32_t>(slot);
    if (si >= kHotSlotCount) return 0u;
    const LoadedModule* m = active_[si].load(std::memory_order_acquire);
    return m ? m->gen : 0u;
}

uint32_t HotLoader::PendingGen(HotSlot slot) const noexcept {
    const uint32_t si = static_cast<uint32_t>(slot);
    if (si >= kHotSlotCount) return 0u;
    return pending_gen_atomic_[si].load(std::memory_order_acquire);
}

bool HotLoader::HasPending(HotSlot slot) const noexcept {
    const uint32_t si = static_cast<uint32_t>(slot);
    if (si >= kHotSlotCount) return false;
    return has_pending_atomic_[si].load(std::memory_order_acquire);
}

uint64_t HotLoader::Invocations(HotSlot slot) const noexcept {
    const uint32_t si = static_cast<uint32_t>(slot);
    if (si >= kHotSlotCount) return 0ull;
    const LoadedModule* m = active_[si].load(std::memory_order_acquire);
    return m ? m->invocations.load(std::memory_order_relaxed) : 0ull;
}

bool HotLoader::IsFaulted(HotSlot slot) const noexcept {
    const uint32_t si = static_cast<uint32_t>(slot);
    if (si >= kHotSlotCount) return false;
    return faulted_[si].load(std::memory_order_acquire);
}

uint32_t HotLoader::FaultCount(HotSlot slot) const noexcept {
    const uint32_t si = static_cast<uint32_t>(slot);
    if (si >= kHotSlotCount) return 0u;
    return fault_count_[si].load(std::memory_order_acquire);
}

bool HotLoader::FaultRecovered(HotSlot slot) const noexcept {
    const uint32_t si = static_cast<uint32_t>(slot);
    if (si >= kHotSlotCount) return false;
    return fault_recovered_[si].load(std::memory_order_acquire);
}

std::string HotLoader::FormatStatusJson() const {
    pthread_mutex_lock(&mtx_);
    std::string out = "[";
    for (uint32_t si = 0; si < kHotSlotCount; ++si) {
        if (si > 0u) out.push_back(',');
        const LoadedModule* m = active_[si].load(std::memory_order_acquire);
        const bool is_faulted = faulted_[si].load(std::memory_order_acquire);
        const bool has_pend = pending_[si].has_pending;
        const uint32_t pend_gen =
            (has_pend && !pending_[si].is_unload && pending_[si].mod) ? pending_[si].mod->gen : 0u;
        const uint32_t fcount = fault_count_[si].load(std::memory_order_relaxed);
        const int fsig = fault_sig_[si].load(std::memory_order_relaxed);
        const uintptr_t frip = fault_rip_[si].load(std::memory_order_relaxed);
        const uintptr_t faddr = fault_addr_[si].load(std::memory_order_relaxed);
        const uint32_t fgen = fault_gen_[si].load(std::memory_order_relaxed);
        const bool frecov = fault_recovered_[si].load(std::memory_order_relaxed);
        char buf[640];
        std::snprintf(buf, sizeof(buf),
                      "{\"slot\":\"%s\",\"gen\":%u,\"pending_gen\":%u,\"has_pending\":%s,"
                      "\"sha256\":\"%s\",\"rx_base\":\"0x%" PRIxPTR "\",\"code_bytes\":%zu,"
                      "\"applied_frame\":%" PRIu64 ",\"invocations\":%" PRIu64 ","
                      "\"first_exec_frame\":%" PRIu64 ",\"last_exec_frame\":%" PRIu64 ","
                      "\"inflight\":%u,\"rollback_depth\":%u,\"faulted\":%s,"
                      "\"fault_count\":%u,\"fault_sig\":%d,\"fault_rip\":\"0x%" PRIxPTR "\","
                      "\"fault_addr\":\"0x%" PRIxPTR "\",\"fault_gen\":%u,\"recovered\":%s}",
                      HotSlotName(static_cast<HotSlot>(si)),
                      m ? m->gen : 0u,
                      pend_gen,
                      has_pend ? "true" : "false",
                      m ? m->sha256 : "",
                      m ? reinterpret_cast<uintptr_t>(m->exec_base) : static_cast<uintptr_t>(0u),
                      m ? m->rx_bytes : static_cast<size_t>(0u),
                      m ? m->applied_frame : static_cast<uint64_t>(0u),
                      m ? m->invocations.load(std::memory_order_relaxed) : static_cast<uint64_t>(0u),
                      m ? m->first_exec_frame.load(std::memory_order_relaxed) : static_cast<uint64_t>(0u),
                      m ? m->last_exec_frame.load(std::memory_order_relaxed) : static_cast<uint64_t>(0u),
                      m ? m->inflight.load(std::memory_order_relaxed) : 0u,
                      history_count_[si],
                      is_faulted ? "true" : "false",
                      fcount, fsig, frip, faddr, fgen,
                      frecov ? "true" : "false");
        out += buf;
    }
    out.push_back(']');
    pthread_mutex_unlock(&mtx_);
    return out;
}

HotLoader& GlobalHotLoader() {
    static HotLoader inst;
    return inst;
}

} // namespace mariachii::hot

#endif // !MARIACHII_PUBLIC_BUILD
