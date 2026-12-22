// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

// Minimal host shim providing the Common symbols referenced by Lichii's
// shader_recompiler, sirit, and video_core/textures/{astc,workers}.cpp without pulling in
// libcommon.a (Boost::filesystem/context, OpenSSL, httplib, xbyak).

#include "common/assert.h"
#include "common/logging.h"
#ifdef MARIACHII_HOST_BUILD
#include "common/thread.h"
#else
namespace Common { enum class ThreadPriority : unsigned int; }
#endif

#include <cstdio>
#include <cstdlib>
#include <fmt/format.h>
#include <pthread.h>

// Assert handlers
void AssertFailSoftImpl() {
    std::fprintf(stderr, "[lichii_shim] ASSERT soft fail\n");
}

void AssertFatalImpl() {
    std::fprintf(stderr, "[lichii_shim] ASSERT fatal fail\n");
    std::abort();
}

namespace Common::Log {

void FmtLogMessageImpl(Class log_class, Level log_level, const char* filename,
                       unsigned int line_num, const char* function,
                       fmt::string_view format, const fmt::format_args& args) {
    if (log_level < Level::Warning) return;
    std::string msg = fmt::vformat(format, args);
    std::fprintf(stderr, "[lichii:%u/%u] %s:%u (%s): %s\n",
                 static_cast<unsigned>(log_class), static_cast<unsigned>(log_level),
                 filename ? filename : "?", line_num, function ? function : "?", msg.c_str());
}

} // namespace Common::Log

namespace Common {

void SetCurrentThreadName(const char* name) {
#ifdef __linux__
    if (name) {
        char trunc[16]{};
        std::snprintf(trunc, sizeof(trunc), "%.15s", name);
        pthread_setname_np(pthread_self(), trunc);
    }
#else
    (void)name;
#endif
}

void SetCurrentThreadPriority(ThreadPriority) {}
void SetCurrentThreadToAllCores() {}
void SetCurrentThreadToBackgroundWork() {}
void SetCurrentThreadToEfficiencyCores() {}

} // namespace Common
