# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only

# The remaining recompiler objects have no dependency on Settings::values.
set(shader_config_sources
    "${LICHII_DIR}/src/shader_recompiler/backend/spirv/emit_spirv.cpp"
    "${LICHII_DIR}/src/shader_recompiler/backend/spirv/emit_spirv_image.cpp"
    "${LICHII_DIR}/src/shader_recompiler/frontend/maxwell/translate_program.cpp"
    "${LICHII_DIR}/src/shader_recompiler/ir_opt/rescaling_pass.cpp"
    "${LICHII_DIR}/src/shader_recompiler/ir_opt/texture_pass.cpp")
set_source_files_properties(${shader_config_sources} PROPERTIES
    INCLUDE_DIRECTORIES "${CMAKE_CURRENT_LIST_DIR}")
