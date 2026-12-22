# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only

function(mariachii_overlay_version)
    set(root "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/..")
    set(packager "${root}/tools/package_homebrew.py")
    # Reconfigure incremental builds on a version bump or added/edited notes.
    file(GLOB notes CONFIGURE_DEPENDS "${root}/docs/releases/*.md")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
        "${root}/platform/ps5/sce_sys/param.json" "${packager}" ${notes})
    execute_process(COMMAND python3 -B "${packager}" --display-version
                    OUTPUT_VARIABLE version OUTPUT_STRIP_TRAILING_WHITESPACE
                    COMMAND_ERROR_IS_FATAL ANY)

    set_property(SOURCE "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/perf_overlay.cpp" APPEND PROPERTY
                 COMPILE_DEFINITIONS "MARIACHII_DISPLAY_VERSION=\"${version}\"")
endfunction()

mariachii_overlay_version()
