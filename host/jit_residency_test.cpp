// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "cpu/a64_jit.h"

#include <chrono>
#include <cstdio>
#include <memory>
#include <sys/mman.h>

using namespace mariachii::cpu;

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); return 1; } } while (0)

// Exercise thunks at distinct guest addresses, including a mismatched native
// return stack, an indirect call that resumes locally and a chain across epochs.
int main() {
    constexpr size_t count = 8192, stride = 16;
    constexpr size_t bytes = 2u << 20;
    constexpr uint64_t base = 0x08000000;
    constexpr uint32_t svc = 0xd4000001, ret = 0xd65f03c0;
    auto* code = static_cast<uint32_t*>(mmap(nullptr, bytes, PROT_READ | PROT_WRITE,
                                              MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    CHECK(code != MAP_FAILED);
    auto jit = std::make_unique<A64Jit>();
    auto* fast = reinterpret_cast<uint8_t*>(reinterpret_cast<uintptr_t>(code) - base);
    CHECK(jit->Init(fast, 16u << 20, base + bytes));
    const uint64_t prefix = jit->GetStats().code_bytes;
    for (unsigned epoch = 0; epoch < 3; ++epoch) {
        for (size_t i = 0; i < count; ++i) {
            auto* p = code + i * stride;
            p[0] = 0x91000400u; // add x0, x0, #1
            switch ((i + epoch) % 6) {
            case 0: p[1] = ret; break;
            case 1: p[1] = 0xd61f00c0; break; // br x6
            case 2: p[1] = 0x14000007; break; // b +28
            case 3: p[1] = 0xd63f00c0; break; // blr x6
            case 4: p[1] = 0x94000007; break; // bl +28
            default: p[1] = svc; break;
            }
            p[2] = 0x91000800u; // add x0, x0, #2
            p[3] = svc;
            p[8] = (i + epoch) % 6 == 4 ? 0x910013deu : 0x91001000u; // add x30,#4 or x0,#4
            p[9] = (i + epoch) % 6 >= 3 ? ret : svc;
        }
        const auto start = std::chrono::steady_clock::now();
        for (unsigned pass = 0; pass < 3; ++pass) {
            for (size_t i = 0; i < count; ++i) {
                const size_t n = (pass == 1) ? count - i - 1 : i;
                const uint64_t pc = base + n * stride * sizeof(uint32_t);
                CpuState state{};
                jit->InitState(state, n & 3u, pc, base + bytes);
                state.x[6] = pc + 32;
                state.x[30] = pc + 8;
                state.x[0] = n;
                CHECK(jit->RunUntilHalt(state) == HaltReason::Svc);
                constexpr uint64_t adds[] = {3, 5, 5, 7, 1, 1};
                CHECK(state.x[0] == n + adds[(n + epoch) % 6]);
            }
        }
        const auto used = jit->GetStats().code_bytes - prefix;
        const auto elapsed = std::chrono::steady_clock::now() - start;
        std::printf("JIT epoch %u, %zu sites, %llu bytes, %.2f ms\n", epoch, count,
                    static_cast<unsigned long long>(used), std::chrono::duration<double, std::milli>(elapsed).count());
        CHECK(used > 0 && used < count * 256u);
        CHECK(jit->ReclaimColdCacheNow() == used);
        CHECK(jit->GetStats().code_bytes == prefix);
    }
    jit->Shutdown();
    CHECK(munmap(code, bytes) == 0);
    return 0;
}
