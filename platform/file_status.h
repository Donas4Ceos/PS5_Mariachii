// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <cerrno>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace mariachii::platform {

// The console denies lstat even on readable player files. Inspect an opened
// descriptor so we never follow a final symlink, and preserve ENOENT for
// callers that must distinguish a new player from unreadable data.
inline int StatNoFollow(const char* path, struct stat* st) {
    const int fd = ::open(path, O_RDONLY | O_NONBLOCK | O_NOFOLLOW);
    if (fd < 0) return -1;
    const int result = ::fstat(fd, st);
    const int error = errno;
    if (::close(fd) != 0 && result == 0) return -1;
    if (result != 0) errno = error;
    return result;
}

} // namespace mariachii::platform
