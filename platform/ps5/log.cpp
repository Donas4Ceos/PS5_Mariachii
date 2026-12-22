// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "log.h"
#include "platform/memory_account.h"

#ifndef MARIACHII_HOST_BUILD
#include <ps5platform/klog.h>
#endif

#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <pthread.h>

#ifndef MARIACHII_HOST_BUILD
extern "C" {
int sceSystemServiceHideSplashScreen(void);
int sceSystemServiceLoadExec(const char* path, const char* const* argv);
int sceKernelUsleep(uint32_t microseconds);

// Called by app_crt.cpp after main() returns; cleanly requests shell exit
// so the console does not flag a normal return as a crash.
void catchReturnFromMain(int status) {
    mariachii::platform::Log("exit status %d: asking shell to close title", status);
    std::fflush(nullptr);
    sceKernelUsleep(300000); // Allow stderr->klog pipe thread to drain before LoadExec kills process
    (void)sceSystemServiceLoadExec("exit", nullptr);
    for (;;) {
        sceKernelUsleep(100000);
    }
}
} // extern "C"
#endif

namespace mariachii::platform {

namespace {
constexpr size_t kLogRingLines = 1024;
constexpr size_t kLogLineCap = 384;

struct LogRingEntry {
    uint64_t seq = 0;
    char text[kLogLineCap]{};
};

pthread_mutex_t g_log_mtx = PTHREAD_MUTEX_INITIALIZER;
LogRingEntry g_log_ring[kLogRingLines]{};
uint64_t g_log_seq = 0;
} // namespace

void Init(const char* title_name) {
    pthread_mutexattr_t attr;
    pthread_mutexattr_init(&attr);
    pthread_mutexattr_setprotocol(&attr, PTHREAD_PRIO_INHERIT);
    if (pthread_mutex_init(&g_log_mtx, &attr) != 0) {
        pthread_mutex_init(&g_log_mtx, nullptr);
    }
    pthread_mutexattr_destroy(&attr);
#ifndef MARIACHII_HOST_BUILD
    static char prefix[64];
    std::snprintf(prefix, sizeof(prefix), "[%s] ", title_name);
    const int captured = ps5_klog_capture_stderr(prefix);
    Log("init (stderr->klog: %s)", captured == 0 ? "yes" : "no");
    Log("splash dismissed: %d", sceSystemServiceHideSplashScreen());
#else
    Log("init host (%s)", title_name ? title_name : "host");
#endif
}

void Log(const char* fmt, ...) {
    char buf[kLogLineCap];
    va_list args;
    va_start(args, fmt);
    va_list args_full;
    va_copy(args_full, args);
    const int n = std::vsnprintf(buf, sizeof(buf), fmt, args);
    va_end(args);
    if (n < 0) {
        va_end(args_full);
        return;
    }
    // Keep 383 chars in the in-memory ring, but send full lines up to 2047 chars to stderr (klog)
    // using a stack buffer (zero heap allocation, safe even if Log() is called from a crash handler).
    char full_buf[2048];
    const char* out_line = buf;
    if (static_cast<size_t>(n) >= sizeof(buf)) {
        std::vsnprintf(full_buf, sizeof(full_buf), fmt, args_full);
        out_line = full_buf;
    }
    va_end(args_full);

    pthread_mutex_lock(&g_log_mtx);
    const uint64_t seq = ++g_log_seq;
    auto& e = g_log_ring[seq & (kLogRingLines - 1u)];
    e.seq = seq;
    std::memcpy(e.text, buf, sizeof(buf));
    std::fputs(out_line, stderr);
    std::fputc('\n', stderr);
    std::fflush(stderr);
    pthread_mutex_unlock(&g_log_mtx);
}

uint64_t CurrentLogSeq() {
    pthread_mutex_lock(&g_log_mtx);
    const uint64_t s = g_log_seq;
    pthread_mutex_unlock(&g_log_mtx);
    return s;
}

size_t CopyLogTail(uint64_t after_seq, std::string* out, uint64_t* out_last_seq,
                   size_t max_lines, const char* substr_filter) {
    if (!out) return 0;
    out->clear();
    pthread_mutex_lock(&g_log_mtx);
    const uint64_t cur = g_log_seq;
    if (out_last_seq) *out_last_seq = cur;
    if (cur == 0) {
        pthread_mutex_unlock(&g_log_mtx);
        return 0;
    }
    const uint64_t oldest = (cur > kLogRingLines) ? (cur - kLogRingLines + 1u) : 1u;
    uint64_t start = (after_seq + 1u > oldest) ? (after_seq + 1u) : oldest;
    const bool has_filter = substr_filter && substr_filter[0] != '\0';
    if (after_seq == 0 && max_lines > 0 && cur >= start + max_lines && !has_filter) {
        start = cur - max_lines + 1u;
    } else if (after_seq == 0 && max_lines > 0 && has_filter) {
        size_t matched = 0;
        for (uint64_t s = cur; s >= start; --s) {
            const auto& e = g_log_ring[s & (kLogRingLines - 1u)];
            if (e.seq == s && std::strstr(e.text, substr_filter) != nullptr && ++matched == max_lines) {
                start = s;
                break;
            }
        }
    }
    size_t count = 0;
    for (uint64_t s = start; s <= cur; ++s) {
        const auto& e = g_log_ring[s & (kLogRingLines - 1u)];
        if (e.seq != s) continue;
        if (has_filter && std::strstr(e.text, substr_filter) == nullptr) {
            continue;
        }
        out->append(e.text);
        out->push_back('\n');
        ++count;
        if (max_lines > 0 && count >= max_lines) break;
    }
    pthread_mutex_unlock(&g_log_mtx);
    return count;
}

uint64_t NowNs() {
    struct timespec t {};
    clock_gettime(CLOCK_MONOTONIC, &t);
    return static_cast<uint64_t>(t.tv_sec) * 1'000'000'000ull + static_cast<uint64_t>(t.tv_nsec);
}

double NowSeconds() {
    return static_cast<double>(NowNs()) * 1e-9;
}

static uint64_t g_dm_total_bytes = 0;
static uint64_t g_dm_free_bytes = 0;
static uint64_t g_dm_largest_bytes = 0;
static uint32_t g_dm_valid = 0;

void UpdateCachedDmStats(uint64_t total_bytes, uint64_t free_bytes, uint64_t largest_bytes) {
    __atomic_store_n(&g_dm_total_bytes, total_bytes, __ATOMIC_RELAXED);
    __atomic_store_n(&g_dm_free_bytes, free_bytes, __ATOMIC_RELAXED);
    __atomic_store_n(&g_dm_largest_bytes, largest_bytes, __ATOMIC_RELAXED);
    __atomic_store_n(&g_dm_valid, 1u, __ATOMIC_RELEASE);
    MemoryAccount::OnDmStatsRefreshed(total_bytes, free_bytes, largest_bytes);
}

bool GetCachedDmStats(uint64_t* out_free_bytes, uint64_t* out_largest_bytes,
                      uint64_t* out_total_bytes) {
    if (__atomic_load_n(&g_dm_valid, __ATOMIC_ACQUIRE) == 0u) return false;
    if (out_free_bytes) *out_free_bytes = __atomic_load_n(&g_dm_free_bytes, __ATOMIC_RELAXED);
    if (out_largest_bytes) *out_largest_bytes = __atomic_load_n(&g_dm_largest_bytes, __ATOMIC_RELAXED);
    if (out_total_bytes) *out_total_bytes = __atomic_load_n(&g_dm_total_bytes, __ATOMIC_RELAXED);
    return true;
}

} // namespace mariachii::platform
