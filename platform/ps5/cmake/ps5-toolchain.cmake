# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only

set(CMAKE_SYSTEM_NAME FreeBSD)
set(CMAKE_SYSTEM_PROCESSOR x86_64)

if(NOT DEFINED ENV{PS5_PAYLOAD_SDK} OR "$ENV{PS5_PAYLOAD_SDK}" STREQUAL "")
    message(FATAL_ERROR "PS5_PAYLOAD_SDK must be set in the environment")
endif()

set(PS5_SDK "$ENV{PS5_PAYLOAD_SDK}")

set(CMAKE_C_COMPILER "${PS5_SDK}/bin/prospero-clang")
set(CMAKE_CXX_COMPILER "${PS5_SDK}/bin/prospero-clang++")
set(CMAKE_AR "${PS5_SDK}/bin/llvm-ar" CACHE FILEPATH "" FORCE)
set(CMAKE_RANLIB "${PS5_SDK}/bin/llvm-ranlib" CACHE FILEPATH "" FORCE)
set(CMAKE_NM "${PS5_SDK}/bin/llvm-nm" CACHE FILEPATH "" FORCE)
set(CMAKE_STRIP "${PS5_SDK}/bin/llvm-strip" CACHE FILEPATH "" FORCE)

set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)
set(CMAKE_FIND_ROOT_PATH "${PS5_SDK}/target")
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)

set(CMAKE_C_FLAGS_INIT "-march=znver2 -ffunction-sections -fdata-sections")
set(CMAKE_CXX_FLAGS_INIT "-march=znver2 -ffunction-sections -fdata-sections")
