// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

// Linux host stand-in for PS5 Payload SDK <ps5platform/kernel.h>
#pragma once

#include <pthread.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define PS5_KERNEL_PROT_CPU_READ  0x01
#define PS5_KERNEL_PROT_CPU_WRITE 0x02
#define PS5_KERNEL_PROT_CPU_EXEC  0x04
#define PS5_KERNEL_PROT_GPU_READ  0x10
#define PS5_KERNEL_PROT_GPU_WRITE 0x20

#define PS5_KERNEL_MAP_FIXED 0x10
#define PS5_KERNEL_DIRECT_TYPE_CPU 12
#define PS5_KERNEL_PAGE_SIZE ((size_t)0x4000)
#define PS5_KERNEL_DIRECT_ALIGNMENT ((size_t)0x10000)

int32_t sceKernelAllocateDirectMemory(int64_t search_start, int64_t search_end, size_t length,
                                      size_t alignment, int memory_type, int64_t* physical_start);
int32_t sceKernelAllocateDirectMemoryForApp(int64_t search_start, int64_t search_end, size_t length,
                                            size_t alignment, int memory_type, int64_t* physical_start);
int32_t sceKernelReleaseDirectMemory(int64_t start, size_t length);
int32_t sceKernelMapDirectMemory(void** address, size_t length, int protection, int flags,
                                 int64_t direct_start, size_t alignment);
int64_t sceKernelGetDirectMemorySize(void);
int32_t sceKernelAvailableDirectMemorySize(int64_t search_start, int64_t search_end, size_t alignment,
                                           int64_t* physical_start, size_t* available);

int32_t sceKernelMprotect(const void* address, size_t length, int protection);
int32_t sceKernelReserveVirtualRange(void** address, size_t length, int flags, size_t alignment);
int32_t sceKernelMunmap(void* address, size_t length);
int32_t sceKernelQueryMemoryProtection(void* address, void** start, void** end, uint32_t* protection);

int32_t sceKernelAvailableFlexibleMemorySize(size_t* available);
int32_t sceKernelConfiguredFlexibleMemorySize(size_t* configured);

int32_t sceKernelJitCreateSharedMemory(const char* name, size_t length, int max_protection, int* fd);
int32_t sceKernelJitCreateAliasOfSharedMemory(int fd, int max_protection, int* alias_fd);
int32_t sceKernelJitMapSharedMemory(int fd, int protection, void** address);

uint64_t sceKernelReadTsc(void);
int32_t sceKernelGetCurrentCpu(void);
int32_t scePthreadGetaffinity(pthread_t thread, uint64_t* mask);
int32_t scePthreadSetaffinity(pthread_t thread, uint64_t mask);
int32_t scePthreadSetprio(pthread_t thread, int prio);
int32_t sceKernelUsleep(uint32_t microseconds);

static inline uint64_t sceKernelGetTscFrequency(void) {
    return 0; // 0: guest counter runs at calibrated host monotonic clock rate
}

// Host test control for simulated PS5 Direct Memory pool capacity.
void mariachii_host_set_dm_pool_bytes(uint64_t bytes);
void mariachii_host_set_flex_available(size_t bytes);
void mariachii_host_fail_next_map_at(void* address);

#ifdef __cplusplus
}
#endif
