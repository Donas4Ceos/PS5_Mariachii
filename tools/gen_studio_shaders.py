#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
"""Compile and validate native controller shaders for the open Vulkan backend."""
from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory
from struct import unpack

root = Path(__file__).resolve().parent.parent / 'ui'
out = ['#pragma once', '#include <cstdint>', 'namespace mariachii::ui::gen {']
with TemporaryDirectory() as tmp:
    for key, shader in [('StudioVS','studio.vert'), ('StudioFS','studio.frag'), ('StudioBackFS','studio_bg.frag')]:
        file = Path(tmp) / 'ui.spv'
        run(['glslangValidator','-V','--target-env','vulkan1.2',str(root / 'shaders' / shader),'-o',str(file)],check=True)
        run(['spirv-val','--target-env','vulkan1.2',str(file)],check=True)
        raw = file.read_bytes()
        words = unpack('<%dI' % (len(raw)//4),raw)
        out.append('inline constexpr uint32_t k'+key+'[] = {')
        for i in range(0,len(words),8):
            out.append('    '+', '.join('0x%08xu'%v for v in words[i:i+8])+',')
        out.append('};')
out.append('} // namespace mariachii::ui::gen')
(root / 'generated' / 'studio_shaders.h').write_text('\n'.join(out)+'\n')
