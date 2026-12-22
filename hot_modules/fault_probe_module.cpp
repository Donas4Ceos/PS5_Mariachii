// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

// Intentional fault-injection probe module for testing HotLoader async-signal-safe recovery.
// Build modes (-DFAULT_MODE=N):
//   0 = SIGSEGV (null dereference) inside classify_sem()
//   1 = SIGILL  (__builtin_trap()) inside classify_sem()
//   2 = SIGSEGV (null dereference) inside mariachii_hot_init()

#include "platform/hot_abi.h"

#include <cstdint>

#ifndef FAULT_MODE
#define FAULT_MODE 0
#endif

namespace {

#if FAULT_MODE == 1
__attribute__((noinline))
void TriggerIll() {
    __builtin_trap();
}
#else
volatile uint32_t g_sink = 0u;
volatile uintptr_t g_bad_addr = 0x10u;

__attribute__((noinline))
void TriggerSegv() {
    const uintptr_t addr = g_bad_addr;
    g_sink = *reinterpret_cast<volatile uint32_t*>(addr);
}
#endif

bool FaultingClassifySem(const void* /*input_pod*/, void* /*order_obj*/, void* /*shadow_order_obj*/,
                         void* /*out_result*/, void* /*mod_state*/) {
#if FAULT_MODE == 1
    TriggerIll();
#else
    TriggerSegv();
#endif
    return false;
}

const mariachii::hot::HotSyncOps kFaultOps = {
    static_cast<uint32_t>(sizeof(mariachii::hot::HotSyncOps)),
    0u,
    &FaultingClassifySem,
};

} // namespace

extern "C" int mariachii_hot_init(const mariachii::hot::HotHostApi* host, uint32_t slot,
                                  void* /*prev_state*/, void** out_state,
                                  const void** out_ops, uint32_t* out_ops_size) {
    if (!host || host->abi_version != mariachii::hot::kHotAbiVersion ||
        host->struct_size < sizeof(mariachii::hot::HotHostApi)) {
        return -1;
    }
    if (slot != static_cast<uint32_t>(mariachii::hot::HotSlot::SyncPolicy)) return -2;
#if FAULT_MODE == 2
    TriggerSegv();
#endif
    *out_state = nullptr;
    *out_ops = &kFaultOps;
    *out_ops_size = static_cast<uint32_t>(sizeof(mariachii::hot::HotSyncOps));
    return 0;
}

extern "C" void mariachii_hot_detach(void* /*state*/) {}
