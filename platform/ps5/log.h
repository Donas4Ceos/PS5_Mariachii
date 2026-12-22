// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>

namespace mariachii::platform {

void Init(const char* title_name);
void Log(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
uint64_t NowNs();
double NowSeconds();

// Monotonic in-memory log ring for live TCP debug server (zero /data I/O).
uint64_t CurrentLogSeq();
size_t CopyLogTail(uint64_t after_seq, std::string* out, uint64_t* out_last_seq = nullptr,
                   size_t max_lines = 256, const char* substr_filter = nullptr);

// Lock-free cached PS5 Direct Memory stats refreshed by background packer thread
// so GPU/Present hot paths never incur ~8 ms kernel DM walks.
void UpdateCachedDmStats(uint64_t total_bytes, uint64_t free_bytes, uint64_t largest_bytes);
bool GetCachedDmStats(uint64_t* out_free_bytes, uint64_t* out_largest_bytes = nullptr,
                      uint64_t* out_total_bytes = nullptr);
inline std::atomic<uint64_t>& GlobalUnpackFaultCounter() {
    static std::atomic<uint64_t> c{0};
    return c;
}


using GuestParallelForFn = void (*)(uint32_t count,
                                    void (*fn)(uint32_t begin, uint32_t end, uint32_t wid, void* u),
                                    void* u, void* pctx);
using GuestRangeReaderFn = const uint8_t* (*)(const uint8_t* fastmem_ptr, size_t len,
                                              uint8_t* dst_buf, size_t dst_cap,
                                              GuestParallelForFn pfor, void* pctx, void* rctx);
struct GuestRangeReaderReg {
    std::atomic<GuestRangeReaderFn> fn{nullptr};
    std::atomic<void*> ctx{nullptr};
};
inline GuestRangeReaderReg& GlobalGuestRangeReader() {
    static GuestRangeReaderReg reg{};
    return reg;
}
inline void RegisterGuestRangeReader(GuestRangeReaderFn fn, void* ctx) {
    GlobalGuestRangeReader().ctx.store(ctx, std::memory_order_relaxed);
    GlobalGuestRangeReader().fn.store(fn, std::memory_order_release);
}
inline const uint8_t* ReadGuestRangeNoUnpack(const uint8_t* fastmem_ptr, size_t len,
                                             uint8_t* dst_buf, size_t dst_cap,
                                             GuestParallelForFn pfor = nullptr, void* pctx = nullptr) {
    auto fn = GlobalGuestRangeReader().fn.load(std::memory_order_acquire);
    if (fn == nullptr) return fastmem_ptr;
    return fn(fastmem_ptr, len, dst_buf, dst_cap, pfor, pctx,
              GlobalGuestRangeReader().ctx.load(std::memory_order_relaxed));
}

using GuestColdHintFn = void (*)(const uint8_t* fastmem_ptr, size_t len, void* ctx);
struct GuestColdHintReg {
    std::atomic<GuestColdHintFn> fn{nullptr};
    std::atomic<void*> ctx{nullptr};
};
inline GuestColdHintReg& GlobalGuestColdHint() {
    static GuestColdHintReg reg{};
    return reg;
}
inline void RegisterGuestColdHint(GuestColdHintFn fn, void* ctx) {
    GlobalGuestColdHint().ctx.store(ctx, std::memory_order_relaxed);
    GlobalGuestColdHint().fn.store(fn, std::memory_order_release);
}
inline void HintGuestRangeCold(const uint8_t* fastmem_ptr, size_t len) {
    auto fn = GlobalGuestColdHint().fn.load(std::memory_order_acquire);
    if (fn != nullptr) {
        fn(fastmem_ptr, len, GlobalGuestColdHint().ctx.load(std::memory_order_relaxed));
    }
}

} // namespace mariachii::platform
