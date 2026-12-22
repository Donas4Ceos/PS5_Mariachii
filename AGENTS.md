# AGENTS.md — PS5_Mariachii Contributor & Agent Guide

Welcome to **PS5_Mariachii**, a ground-up NX2 (Switch 2) emulator engineered specifically for **PlayStation 5 / PS5 Pro** using the open **PS5 Payload SDK** and our open-source **PS5_Mesa (RADV)** and **PS5_Vulkan** repositories to achieve **100% graphics accuracy at locked native 60 FPS (≤ 16.7 ms)**.

Read this file completely before modifying code, running benchmarks, or debugging graphics on the console.

---

## 1. Documentation Map (Read Before Designing Changes)

Every architectural decision and hardware measurement is documented in `docs/`:

| Document | Read this when working on… |
|---|---|
| [README.md](README.md) | High-level project overview, live PS5 Pro status, and quick-start commands |
| [docs/README.md](docs/README.md) | Master documentation index and the 5 Core Design Laws |
| [docs/platform-facts.md](docs/platform-facts.md) | PS5 Pro hardware (13 logical Zen 2 CPUs, 13.19 GiB stock / 12.81 GiB configured Direct Memory, PT/flex pools, VA map, kernel syscall timings, `clflushopt`, FTP/toolchain quirks) |
| [docs/architecture.md](docs/architecture.md) | System architecture, actual directory layout, measured 60 FPS frame budget, thread priority bands, and Lichii reuse boundaries |
| [docs/gpu-architecture.md](docs/gpu-architecture.md) | 3-stage batch-parallel GPU pipeline, 4-pillar Tegra semantics, ring/pool sizing (`ubo_ring_`, `vtx_ring_`, `desc_buf_`, `rt_pool_`, `tex_cache_`), push constants, and sync invariants |
| [docs/memory-architecture.md](docs/memory-architecture.md) | 256 GiB fastmem (`0xa0_0000_0000`), 16 GiB backing (`0x82_0000_0000`), 16 KiB alignment, 64 KiB units, and lock-free dirty tracking |
| [docs/cpu-jit.md](docs/cpu-jit.md) | Shared `512 MiB` RX/RW A64→x64 JIT cache, 6-reg pinning, `CMP`/`B.cond` fusion, inline `CNTVCT_EL0`, and Phase 10 Tier-2/AOT plans |
| [docs/kernel-and-threading.md](docs/kernel-and-threading.md) | 6-core Switch 2 microkernel, lockless bucketed SVCs (`0x34`/`0x35`), `rdtsc` clocks, and `nx2:*` HLE services |
| [docs/lessons-from-lichii.md](docs/lessons-from-lichii.md) | **Mandatory reading before optimizing:** proven dead ends from `PS5_Lichii` and hard-won graphics bug root causes from `PS5_Mariachii` |
| [docs/dev-tools.md](docs/dev-tools.md) | **Default dev workflow (Hot-Swap Dev Loop + 6 Velocity Tools):** live TCP debug server (`:6546`), `HotConfig` + native PS5 ELF64 `.o` hot-reloading (`tools/hot_lab.py`), in-process `hot_soft_restart`, `.mframe` Linux host Vulkan replay, sub-second headless Linux `.nro` runner (`mariachii-run-nro` + `ounce-devkit`), CTest unit/SPIR-V/NRO suite, 6-TU `ParallelRecorder` split, and overlapped console runs |
| [docs/roadmap.md](docs/roadmap.md) | Completed phases (0–16, Milestones 3–4: locked 60.0 FPS across Workload A & Workload B) and Phase 17 roadmap |

---

## 2. Golden Rules (Non-Negotiable Laws)

1. **Open-Source Stack Only:** Every PS5 API, runtime stub, and driver MUST come from the open **PS5 Payload SDK** (`../PS5_Lichii/.deps/native/ps5-payload-sdk`) and our own open-source **PS5_Mesa (RADV)** (`../PS5_Mesa` / `../PS5_Lichii/.deps/radv-release`) and **PS5_Vulkan** (`../PS5_Vulkan`) repositories. Never use proprietary Sony SDKs, firmware dumps, or decryption keys.
2. **No Quality Compromises & No Per-Title Hacks:** Fix root causes in Tegra register semantics, shader lowering, texture decoding, or GPU/CPU synchronization. Never lower resolution, skip passes, or hardcode title-specific workarounds.
3. **Preserve the 60 FPS Parallel Architecture:** Never replace Mariachii's Stage 1 POD arenas, 4-worker Stage 2 secondary command buffers, `VK_EXT_descriptor_buffer`, `VK_KHR_dynamic_rendering`, GPU compute ASTC→BC3, native sparse 2D-arrays, or shared-cache Zen 2 JITs with single-threaded mutable caches.
4. **Reuse `PS5_Lichii` Pure Semantics, Not Its Single-Threaded Runtime:**
   - Companion reference repo: `../PS5_Lichii` (e.g., `/home/cachyos/Desktop/PS5_Homebrews/PS5_Lichii`).
   - Always verify Maxwell3D register indices, bitfields, formats, and SPIR-V push-constant/ABI contracts directly against `../PS5_Lichii/src/video_core/engines/maxwell_3d.h`, `maxwell_3d.cpp`, `vk_graphics_pipeline.cpp`, `vk_rasterizer.cpp`, `vk_swapchain.cpp`, and `src/shader_recompiler/`.
   - Remember: `ASSERT_REG_POSITION(field, byte_offset)` in `maxwell_3d.h` is in **bytes**; the Maxwell3D **method index** is `byte_offset / 4`.
5. **PS5 Kernel & Memory Laws:**
   - **Map freely (~2 µs), unmap rarely (~40–54 µs), never `mprotect` (~26–43 µs) on a hot path.**
   - **Flush host-written direct memory (`FlushWritten()` / `clflushopt` + `mfence`)** before GPU reads; PS5 direct memory is CPU-cached WB and not automatically GPU-coherent.
   - **Respect VA boundaries:** Never overlap RADV's 32-bit window (`0x2_0000_0000`, 4 GiB) or `RADV_PS5_REGION_BASE` (`0x40_0000_0000`, 256 GiB). Guest backing lives at `0x82_0000_0000` (16 GiB) and fastmem at `0xa0_0000_0000` (256 GiB).
6. **Zero Compiler Warnings & Clean Commits:** Every build via `./tools/build.sh` must compile with zero warnings. Keep comments concise and relevant. Never commit temporary debug logs.
7. **ALWAYS Run Dev Tests & Benchmarks Under Simulated PS5 Fat/Slim Hardware (Never Native PS5 Pro Alone):** Desktop estimates do not transfer to PS5 Zen 2 + FreeBSD + RADV, and native PS5 Pro hides non-Pro memory/GPU regressions (`+2 GiB` extra Direct Memory, `60` vs `36` CUs, `576` vs `448 GB/s` GDDR6). Every automated console test, profiling session, and A/B run MUST engage the built-in **PS5 Fat/Slim Hardware Simulator** immediately at boot (`python3 tools/hot_lab.py ps5-fat on` / `ab --ps5-fat`: real `2,048 MiB` unmapped kernel DM ballast `sim_dm_ballast_mib=2048` + closed-loop `145%` GDDR6/GPU ballast `sim_gpu_scale_pct=145`; dev builds display a live `PS5 FAT/SLIM -2G 145%` vs `PS5 PRO` badge in the performance overlay). Verify visual accuracy (consecutive-frame bursts), steady-state 60 FPS (`<= 16.67 ms`), and Direct Memory headroom under Fat/Slim simulation, and only turn `ps5-fat off` (or `restore-baseline`) when handing the console back idle.
8. **Mandatory Cold-Cache Fat/Slim Acceptance Gate (True First-Time User Experience):** Keep warm-cache runs strictly for isolated live hot-swap steady-state A/B comparisons (`hot_lab.py ab`, where one-time shader compiles would add noise). Every feature, bug fix, optimization, and release acceptance verification MUST pass a **Cold-Cache Fat/Slim Acceptance Gate** under `ps5-fat on` (`-2G 145%`) after wiping persistent emulator caches on `/data/mariachii/` via `python3 tools/hot_lab.py clear-caches` (or `soft-restart --cold-cache --ps5-fat`, which wipes `spirv_cache/sw2_spirv_v6.{bin,idx}`, `spirv_cache/reads_*_v6.idx`, `spirv_cache/radv_pso*_v4.bin`, `jit_plan_*.idx`, and `romfs_cache_*.idx` while strictly preserving `save/` and `config.ini`). Always capture and report full cold-cache compile telemetry (`python3 tools/hot_lab.py cold-report`: `compile_stall_ms`, `sass_gfx_ms`, `gpl_vs_ms`, `gpl_fs_ms`, `aco_cs_ms`, `aco_mesh_ms`, `async_deferred_draws`, cold peak DM pressure, and cold-to-steady-state consecutive-frame visual stability with zero flicker or missing draws) so first-time cold-start performance is continuously pushed faster alongside steady-state 60 FPS.
9. **Mandatory 4-Layer Anti-Whack-a-Mole Verification Gate:** Every emulator change MUST pass the applicable layers below before console deployment or closing a task — never rely on a single workload or ad-hoc spot check:
   - **Layer 1 (Unit, Differential & Private SM86 Shader-Corpus Sweep):** Run `ctest --test-dir build-host` + `python3 tools/shader_corpus.py sweep [--vk-compile]` (Linux GPU 1 + Khronos validation) before any shader/compiler/GPU deploy; **0 new `spirv-val` or VUID failures** allowed. Includes dev-build runtime invariant assertions (`#ifndef MARIACHII_PUBLIC_BUILD`) and `A64Jit` differential tests.
   - **Layer 2 (Hardware-Verified `ounce-devkit` `.nro` NX2 Conformance Suite):** Local open-source Switch 2 devkit: `$HOME/Desktop/Switch2_Tools/ounce-devkit-main/` (`libounce` + `OunceVK` + `libkaihen` — clean-room only; never touch proprietary firmware dumps). Every root-cause emulator bug fixed MUST add a permanent `< 1 s` open-source `.nro` regression test under `tests/ounce/` (registered in `host/CMakeLists.txt` with `VK_LAYER_KHRONOS_validation`) or a Layer 3 `.mframe` regression entry before closing the task. Whenever Horizon OS, NVN2, or SM86 GPU semantics are ambiguous (e.g., timestamp queries, barrier/syncpoint ordering, memory aliasing, arbiter/condvar edge cases), author a self-contained open-source `.nro` under `tests/ounce/` intended as a **real Switch 2 hardware ground-truth oracle** and flag any unverified oracle `.nro` for the user to run once on real hardware to lock in golden expected results rather than guessing.
   - **Layer 3 (Upgraded Local Golden `.mframe`/`.mseq` Visual, Stage-1 & Multi-Frame Regression Bank — Linux GPU 1):** Before deploying `eboot.bin` for ANY graphics, Stage-1 parser, MME64, recorder, resolve, or sync change, run `python3 tools/mframe_bank.py run` on Linux GPU 1 (`VK_LOADER_LAYERS_DISABLE=VK_LAYER_DUAL3080_offload MESA_VK_DEVICE_SELECT="pci:0000:2e:00.0" VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation`, serialized via `flock /tmp/mariachii_heavy.lock`):
     - **Golden Triad Locked Into `fast_smoke`:** `workload_a_race24`, `workload_b_dive`, and `workload_c_forest` MUST stay tagged `fast_smoke` so inner-loop `--tag fast_smoke` runs always exercise the Golden Triad; full-bank runs (`python3 tools/mframe_bank.py run`) remain mandatory before every PS5 deploy.
     - **Zero-Tolerance Full-Frame Vetting & Metrics:** Never bank a capture with any visual defect into `mframe_bank/golden/` (broken/repro captures belong strictly in `bug_repros/`). Before promoting any golden, visually inspect BOTH the full 1080p PS5 screenshot AND the Linux GPU 1 replay PNG at `high` resolution (never rely on tiny crops alone). Every `mframe_bank.py run` gates **0 Khronos VUID errors**, **0 NaNs**, **0 silent RT shrinks**, and full-frame pixel metrics (`MAE`, `max_channel_diff`, `diff_pct`, `PSNR`, `p99_diff`, `diff_gt20_pct`, and `white_gt245_pct` / `white_delta_pct` to catch concentrated glitches and whiteout flashes).
     - **Pre-Stage-1 Pushbuffer Verification (`--from-stage1`):** Captures embed a `SectionType::Stage1` start-of-frame `Stage1FrontEnd` snapshot + raw GPFIFO pushbuffers; run `mframe_bank.py run --from-stage1-if-present` (or `mariachii-replay --from-stage1`) to replay through current `Stage1FrontEnd` + `Mme64Jit` and verify both packet invariants and final 1080p pixels.
     - **Multi-Frame `.mseq` Sequences (`MSEQ01`):** Capture consecutive frame sequences (`debug_client.py capture_mseq --frames N [--trigger-pass-delta]` / `mframe_bank.py capture-seq`) — including periodic multi-pass/cubemap transitions — and replay them via `mariachii-replay --seq` **without `ResetReplayState()`** between frames, gating per-frame golden accuracy + inter-frame flicker metrics (`luma_range`, `even_odd`, `tMAE`, `alt_px`) + 0 VUIDs + 0 NaNs.
     - **Zero-Recapture Live & Aliasing Torture Gates:** Run `mframe_bank.py run --tag fast_smoke --repeat-live 3 --torture-aliasing` against existing goldens to exercise multi-frame live pool persistence (no `ResetReplayState()` between iterations) and synthetic zombie RT-over-depth / stale `gpu_written` SSBO-over-VB aliasing injection.
     - **Lockstep Shader Corpus Harvest:** Immediately run `python3 tools/shader_corpus.py harvest --from-bank` (and refresh the baseline sweep once verified) whenever new vetted goldens are added so Layer 1B grows in lockstep with Layer 3.
   - **Layer 4 (Unattended PS5 Fat/Slim Hardware Matrix & Multi-Minute Soak):** Single-frame `.mframe` replays and shader sweeps do not catch multi-frame runtime dynamics; pre-release acceptance runs `python3 tools/console_matrix.py` across the full installed workload matrix under `PS5 FAT/SLIM -2G 145%` (warm + cold-cache + 16-frame consecutive bursts + full native RT resolution check) AND includes **multi-minute sustained gameplay & area/course-transition soak runs** verifying Direct Memory fragmentation/reclamation stability (`dm_free_mib` non-drifting, zero OOMs), audio/streaming continuity, cold-cache recovery, and multi-frame timing/sync race immunity.
10. **Mihawk Authorship, SPDX Copyright Headers & Source Packaging:**
    - Every original PS5_Mariachii source, header, assembly, GLSL shader, CMake, and script file MUST carry Mihawk's standard SPDX header at the top (after any `#!` shebang):
      - `SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>`
      - `SPDX-License-Identifier: GPL-3.0-only`
    - **Preserve upstream & adapted notices:** Never overwrite existing permissive/compatible SPDX licenses (`MIT`, `GPL-3.0-or-later`) or upstream copyright attributions on adapted/third-party files (e.g., `gpu/shaders/astc_decoder.comp`, `gpu/shaders/bc_encoder.comp`, `gpu/astc_gpu_shaders.h`, `video/host1x_{cdma,nvdec,vic}.{h,cpp}`, generated headers `*_spv.h`, `ui/generated/*`, `ui/locales/*`).
    - **Release & source packaging hygiene:** Whenever adding tracked files or modifying embedded GPU shaders, update `tools/release-inputs.tsv` and verify `python3 tools/build_gpu_shaders.py --check` and `python3 -B tools/test_package_source.py` pass cleanly.

---

## 3. What NEVER To Do (Strict Anti-Patterns)

### Architecture & Platform
- **NEVER use `thread_local` on any hot path.** On PS5 Payload SDK it lowers to emulated `__emutls_get_address` function calls. Pass explicit context pointers instead.
- **NEVER assign spread-out PS5 `SCHED_FIFO` priorities across guest threads (`256..767`):** PS5 priorities are strict non-timesharing real-time FIFO. Keep all guest threads at one uniform host priority (`600`, below GPU/WSI `340..384` and above background packers `720..730`) while letting `Microkernel::CoreSched` enforce Horizon's exact 0..63 per-core preemption, and initialize all kernel/IPC/log mutexes with `PTHREAD_PRIO_INHERIT`.
- **NEVER poll condition variables with 5 ms `pthread_cond_timedwait` loops in hot SVCs (`0x34`/`0x1c`/`0x1a`):** use pure `pthread_cond_wait` on infinite waits (woken via broadcast on `Shutdown()`), and always retry on CAS failure in `AcquireGuestMutex` before sleeping.
- **NEVER perform write + rename on `/data` during active gameplay.** It stalls file I/O across *every* thread for ~2 seconds. Flush caches/saves only at session end.
- **NEVER enable global Full LTO (`CMAKE_INTERPROCEDURAL_OPTIMIZATION`)** without automated console boot tests (broke boot in `PS5_Lichii`).
- **NEVER use system `memcmp` on hot paths** (byte-at-a-time on PS5); Mariachii links a 32-byte AVX2 `memcmp`/`bcmp` (`~59 GB/s`).
- **NEVER add per-draw heap allocations or cross-thread hand-offs** inside Stage 1 or Stage 2 workers.
- **NEVER run concurrent heavy host replays/builds or `-j$(nproc)` compiles (Host Anti-OOM Law):** The dev host has limited free RAM (~17–19 GiB available) and OOM kills the entire IDE cgroup. ALWAYS serialize every `mariachii-replay`, `mariachii-shader-sweep`, `mframe_bank.py`, `gdb`, `ctest` Vulkan run, and C++/PS5 build with `flock /tmp/mariachii_heavy.lock`, cap all builds to `-j4`, never overlap `VK_LAYER_KHRONOS_validation` across subagents, and keep at most 2 concurrent heavy subagents.
- **NEVER use `edit_file` on source files `> 450 KiB`** (`kernel/ipc_hle.cpp`, `gpu/parallel_recorder_resolve.cpp`, `gpu/parallel_recorder_frame.cpp`, `gpu/stage1_front.cpp`, `cpu/a64_jit.cpp`): IDE diff previews can truncate files past `512 KiB` with `... [truncated for diff preview]`. Always edit files `> 450 KiB` via a targeted Python script instead.

### Graphics & Vulkan (Hard-Won Traps)
- **NEVER select `VK_FORMAT_B8G8R8A8_SRGB` or `VK_FORMAT_R8G8B8A8_SRGB` for the WSI swapchain.** Switch 2 tonemapping shaders already output sRGB-encoded color to a `UNORM` swapchain; an `_SRGB` swapchain causes double-gamma washout. Always pick `VK_FORMAT_B8G8R8A8_UNORM` (`fmt=44`).
- **NEVER omit `RenderAreaLayout` / `RescalingLayout` push constants** on graphics, compute, or mesh-emulation pipelines. Lichii's `BlitConstantsPass` reads `{width, height, 0, 0}` at push-constant offset `0`; omitting it breaks SMAA and fullscreen blits into solid `(0,0)` color smears and 1px H/V lines.
- **NEVER ignore Maxwell3D `render_enable` (`0x556`) / `render_enable_override` (`0x651`)** on `ClearSurface` (`0x674`), and never forget to initialize `regs_[0x556] = 1` (`True`) at startup.
- **NEVER retire `rt_pool_` slots aggressively (e.g. 45 frames)** — frozen menu/transition snapshot RTs (e.g., `0x811e04d000`) are sampled 150–300+ frames later. Keep `600`-frame (10 s) retention so frozen snapshots survive without causing Course Load OOMs.
- **NEVER cap `tex_cache_` non-sparse VRAM too low (1.4–2.25 GiB thrashes during racing) or too high (3.5 GiB can OOM Course Load on 12 GiB Direct Memory).** Keep it balanced at `2.75–3.20 GiB` (`2750 / 2950 / 3200 MiB`) with paced `ReapRetired()` (`24–48` textures/frame).
- **NEVER wait only on `COLOR_ATTACHMENT_OUTPUT_BIT` when blitting to the WSI swapchain** or share 2 `render_done_sems_` across 5 swapchain images. Always wait on `TRANSFER_BIT | COLOR_ATTACHMENT_OUTPUT_BIT` and index `render_done_sems_[swap_idx % kMaxSwapImages]`.
- **NEVER submit `upload_cb_` as a separate `vkQueueSubmit` before `primary_cb_` on `PS5_Mesa`:** two submits per frame explodes `radv/ps5` `suspend_ms` 65× (`27 ms` → `1,966 ms`). Always batch `{upload_cb_, primary_cb_}` into one `vkQueueSubmit`.
- **NEVER let `PresentClientBuffer` return before dynamic guest VBs/IBs/UBOs/SSBOs/compute-UBOs are snapshotted** (causes live texture/HUD flicker), and never hold `PresentClientBuffer` across `RunWorkerResolveTextures` + `RenderFrameParallel`: wake `gpu_present_snapped_` via `on_guest_snap_done` right after `ResolveComputeDispatches` while flushing deferred GPU semaphores after `ResolveDrawTextures()` completes.
- **NEVER run `zstd1_packer` in urgent (`pack_age = 6s`) mode during active racing:** boot/course-load reclaim runs through `t = 85s` (`urgent < 448 MiB`), while active racing (`t >= 85s`) stays asleep above `320 MiB` (`urgent < 224 MiB`, `pack_age = 50s`) to prevent SMP TLB shootdowns and live `SIGSEGV` zstd unpack storms.
- **NEVER disable RADV DCC (`RADV_DEBUG=nodcc`)** as a guess. Prove the first incorrect pass before touching driver flags.
- **NEVER trust 1-FPS screenshots alone to declare "zero flickering."** 1-FPS captures sample 1 in 60 frames and can easily miss 60 Hz alternating-frame or 1-frame sync flickers. Always inspect **consecutive-frame burst captures** when debugging flicker.

### Git, Privacy & Console Hygiene
- **NEVER omit Mihawk's SPDX copyright/license header on new original files, and NEVER overwrite upstream/third-party copyright or license notices** on adapted files (see Rule #10).
- **NEVER push to git remotes** unless the user explicitly asks. Commit locally on `main` only after real PS5 Pro hardware verification passes.
- **NEVER include commercial title names, commercial Program IDs, or key/decryption instructions** in code, comments, documentation, or commit messages. Describe workloads generically by rendering/system characteristics (e.g., `Workload A`, `Workload B`, `Workload C`).
- **NEVER commit private binary captures** (application packages, `.lxtrace`, `.spv` shader dumps, `.ppm`/`.png` captures, `.rdc` files). Keep temporary captures strictly outside the repo (e.g., scratch dir or `/tmp`).
- **NEVER run `NLST` against the PS5 FTP server** (`port 2121`) — it returns `502 Command not recognized`. Always use exact paths with `RETR` / `STOR` / `DELE`.
- **NEVER leave temporary flags or dumps on the PS5 Pro** (`/data/mariachii/capture.flag`, `pass_dump.flag`, `burst.flag`, `script.txt`, `shot_*.ppm`, `crop_*.ppm`, `*.spv`) after finishing a task.

---

## 4. Build, Deploy, Test & Capture Workflows

### Building
CMake builds in `build/ps5` (not `build/`). Always build through `./tools/build.sh`:
```bash
cd /home/cachyos/Desktop/PS5_Homebrews/PS5_Mariachii
./tools/build.sh
```
Output: `dist/PPSA99021/eboot.bin` (must compile with **0 warnings**).

### Running on PS5 Pro (`192.168.50.115`)
```bash
PS5_HOST=192.168.50.115 ./tools/run.sh <run_name> <timeout_seconds>
```
Logs are saved to `build/runs/<run_name>.log` (full klog) and `build/runs/<run_name>.out`.

### Reference Benchmark Profiles
| Profile | Workload Characteristics |
|---|---|
| **Workload A** | Multi-pass 3D vehicle/racing benchmark (`128–134` passes, `2,400–3,200` draws) |
| **Workload B** | Heavy GPU-indirect voxel benchmark (`77–126` passes, `6,126–7,018` draws) |
| **Workload C** | Large open-world streaming & area-transition stress workload |

### Default Developer Velocity Workflow (Hot-Swap Loop + 6 Velocity Tools — see [docs/dev-tools.md](docs/dev-tools.md))
Always use the **Hardened Hot-Swappable Dev Iteration Loop** and these tools by default instead of slow rebuild → FTP → reboot loops (~140 s → ~20–192 ms live):
0. **Hot-Swappable PS5 Pro Dev Loop (`platform/hot_config.h`, `platform/hot_abi.h` ABI v2, `platform/hot_loader.{h,cpp}`, `tools/hot_lab.py` — dev builds only, 0 overhead in `MARIACHII_PUBLIC_BUILD=1`):**
   - **Live parameter tuning (median `15.1 ms` cmd / `20.5 ms` verified activation, p95 `36.1 ms`, no restart):** `python3 tools/hot_lab.py set <key=val ...>` / `rollback config` / `restore-baseline` / `reset` / `status` (all 32 `HotConfig` parameters wired end-to-end across sync, Stage-1/Stage-2, residency/DM, PSO, JIT Tier-2, 13-CPU affinities, and HLE knobs; unknown keys and invariant violations rejected explicitly; reads via `HOT_PARAM(field)`, which folds to `constexpr` in public builds).
   - **Live invalidation consumers:** `python3 tools/hot_lab.py jit-invalidate [tier2|all]` and `shader-invalidate <va>` execute at the next quiescent frame boundary and verify execution telemetry (`jit_epoch`, `freed_bytes`, `evicted`).
   - **Genuine native Zen 2 `.o` hot-reloading (median `191.9 ms`, p95 `196.6 ms` full C++ edit → compile → upload → activation → first live execution, zero `/data` writes):** Compile any of the **8** strategy modules (`sync_policy`, `stage1_prep`, `stage2_sched`, `residency_policy`, `hle_service_hook`, `jit_tier2_emit`, `shader_policy`, `resolve_policy` under `hot_modules/`) with `python3 tools/hot_lab.py build-mod <src.cpp> --target ps5` (~`74–149 ms`), stream live over TCP `:6546` with `python3 tools/hot_lab.py load <slot> <mod.o>` (`~25 ms` upload / `39 ms` to first live execution into `ps5_exec_alloc(PS5_EXEC_DUAL_VIEW)`). Every dispatch site is protected by 32-reader QSBR + `inflight` refcount + `MARIACHII_HOT_CALL_GUARDED` `sigsetjmp`/`siglongjmp` fault recovery (`SIGSEGV`/`SIGILL`/`SIGBUS`/`SIGFPE` quarantine faulty modules and restore built-in execution without crashing). Verified rollback `gen N → N-1` takes `26.6 ms` median, `gen 1 → 0` (built-in) takes `18.8 ms` median, and single-command `restore-baseline` takes `19.9 ms` median.
   - **Scientifically gated live A/B/A & parameter sweeps:** `python3 tools/hot_lab.py ab --name <id> (--set k=v ... | --mod slot:file.cpp) --aba [--input-script <file>]` measures real hardware `MRFRAME1` flip-observer metrics (displayed FPS, 1%/0.1% lows, p50/p95/p99/p99.9/max, missed deadlines, max consecutive misses, GPU/CPU util, `dm_free_mib`, `nan_producers`, 16-frame visual burst stability), rejects incomplete/drifting runs (`INVALID`), and auto-rolls back any regression. Use `sweep` for multi-value parameter sweeps and `bench-latency` for repeated console timing audits.
   - **In-process guest soft-restart (median `10.41 s`, p95 `11.45 s` to first new title present; no `PPSA99021` exit or `eboot.bin` redeploy):** `python3 tools/hot_lab.py soft-restart` recycles the guest while keeping `VkContext`, `UiRenderer`, `HotConfig`, and loaded native hot modules resident.
   - **Dev-Only PS5 Fat/Slim Hardware Simulator (`sim_dm_ballast_mib`, `sim_gpu_scale_pct`, `tools/hot_lab.py ps5-fat on|off|status`, `--ps5-fat` on `ab`/`sweep` — 0 overhead in `MARIACHII_PUBLIC_BUILD=1`):** Simulates non-Pro Fat/Slim PS5 constraints live on a PS5 Pro without restarting: `sim_dm_ballast_mib=2048` reserves **real unmapped kernel Direct Memory** via `sceKernelAllocateDirectMemory` (so `ps5_memory_query()`, RADV, `TextureCache`, `RtMemoryArena`, and `zstd1_packer` hit the exact `~10.8 GiB` Fat/Slim DM wall), while `sim_gpu_scale_pct=145` injects a closed-loop, hardware-timestamp-calibrated rotating-`16 MiB` GDDR6 bandwidth ballast inside the single `primary_cb_` (before `guest_writes_event_` — zero extra `vkQueueSubmit`) to model Fat/Slim's `~45%` slower GPU/GDDR6 throughput and readback timing. Combine `python3 tools/hot_lab.py ps5-fat on && python3 tools/hot_lab.py soft-restart` to test cold Fat/Slim boot & scene loads, or pass `--ps5-fat` to `hot_lab.py ab` / `sweep` for auto-restoring Fat/Slim A/B gates.
   - **Rule:** Keep all persistent guest state, Vulkan handles, and memory tables host-owned (`eboot.bin`); hot modules own only pure code + small private scratch via versioned `HotHostApi` (`platform/hot_abi.h`, ABI v2). Bake final winning policies into static `eboot.bin` and verify `PS5_PGO=use` + `MARIACHII_PUBLIC_BUILD=1` (0 warnings, 0 hot symbols) before shipping.
1. **Live TCP Debug Server (port `6546`) + `tools/debug_client.py`:** Query a running console live before rebuilding or uploading flags (`ping`, `status`, `screenshot --scale {1,2,3} --out /tmp/shot.png`, `pass_dump`, `pass_draws <idx>`, `profile`, `reject <va>` / `unreject <va>` / `clear_rejected`, `flag <vtx_static|hle_dp_skip|sync_mode|profile_once> <val>`, `sync_trace [ms] --out /tmp/s.sync`, `hot_status`/`hot_set`/`hot_load`/`hot_rollback`/`hot_unload`/`hot_restore_baseline`/`hot_jit_invalidate`/`hot_shader_invalidate`/`hot_soft_restart`, `log [lines] [filter]`, `capture_mframe --out /tmp/scene.mframe`). Always run `hot_lab.py restore-baseline` and `clear_rejected` when done.
2. **Host `.mframe` Capture & Linux Vulkan Replay (`build-host/mariachii-replay`):** Configure once with `cmake -S host -B build-host -G Ninja && flock /tmp/mariachii_heavy.lock cmake --build build-host -j4`. Capture a live frame via `debug_client.py capture_mframe --out /tmp/bug.mframe` (or a consecutive sequence via `debug_client.py capture_mseq --frames 4 --out /tmp/bug.mseq`), then replay locally on Linux Vulkan/RenderDoc in `< 0.5 s` (`flock /tmp/mariachii_heavy.lock ./build-host/mariachii-replay /tmp/bug.mframe --out /tmp/replay.png [--pass-dump] [--from-stage1] [--repeat-live 3] [--torture-aliasing] [--sw]`).
3. **Sub-Second Headless Linux `.nro` Reproducer Loop (`tools/build_ounce_roms.sh` + `build-host/mariachii-run-nro`):** When debugging an SM86 GPU pass/indirect-draw issue, multi-core kernel/JIT race, or Direct Memory / scene-transition purge bottleneck, distill it into a small open-source Switch 2 `.nro` under `tests/ounce/` (`libounce` + `OunceVK` / EGL), build all `.nro` targets reproducibly via `./tools/build_ounce_roms.sh`, and run end-to-end through Mariachii's real `GuestMemory` + `A64Jit` + `Microkernel` + `IpcHle` + `Stage1Front` + `ParallelRecorder` on Linux Vulkan in `< 1 s`:
   ```bash
   ./tools/build_ounce_roms.sh
   VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation ./build-host/mariachii-run-nro \
       ./build-host/ounce_roms/dm_scene_transition.nro \
       --arg "dm_scene_transition.nro --ctest" --dm-mib 1024 --frames 63 \
       --expect-exit --expect-scene-transition --expect-nonblack \
       --expect-rgb 960,540,25,175,235,10 --out /tmp/repro.png
   ```
   Register every permanent `.nro` regression test in `host/CMakeLists.txt` so `ctest` guards it automatically.
4. **Native Linux Unit, SPIR-V & `.nro` CTest Suite (`build-host` / CTest):** Run `flock /tmp/mariachii_heavy.lock cmake --build build-host -j4 && flock /tmp/mariachii_heavy.lock ctest --test-dir build-host --output-on-failure` before every console deploy. Pass a `.mframe` (`./build-host/mariachii-host-tests /tmp/bug.mframe`) to `spirv-val`-sweep up to 64 unique captured Switch 2 `(VS, FS)` pairs locally.
5. **6-TU `ParallelRecorder` Split:** Keep edits scoped to the right file (`gpu/parallel_recorder_{init,rt,ssbo,resolve,draws,frame}.cpp` + `parallel_recorder_internal.h`) so incremental PS5 (`PGO=use` / `PS5_PGO=off`) and host rebuilds stay at ~5–8 seconds.
6. **Overlapped Console Runs & Parallel Subagents:** Launch 60–165 s PS5 `./tools/run.sh` sessions in the background and use that window productively (live `:6546` queries, host `ctest`/`.mframe`/`.nro` runs, log analysis, or read-only research subagents) rather than sitting idle. Keep clean benchmark runs untouched by live polling or `/data/mariachii/*.flag` files.

### 4-Layer Anti-Whack-a-Mole Verification Commands
Private QA artifacts live outside git and `/tmp/` under `${MARIACHII_QA_DIR:-$HOME/.local/share/mariachii-qa/}` (`mframe_bank/`, `shader_corpus/`, `matrix_manifest.json`, `matrix_runs/`).
```bash
# Layer 1: Unit/differential CTest + private SM86 shader-corpus sweep (Linux GPU 1 + Khronos validation)
ctest --test-dir build-host --output-on-failure
VK_LOADER_LAYERS_DISABLE=VK_LAYER_DUAL3080_offload MESA_VK_DEVICE_SELECT="pci:0000:2e:00.0" \
    VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation python3 tools/shader_corpus.py sweep --vk-compile

# Layer 2: Rebuild & run open-source ounce-devkit .nro conformance tests (< 1 s each via CTest)
./tools/build_ounce_roms.sh && ctest --test-dir build-host -R mariachii_nro_ --output-on-failure

# Layer 3: Local golden .mframe/.mseq visual, Stage-1 & torture regression bank (Linux GPU 1, serialized)
flock /tmp/mariachii_heavy.lock env VK_LOADER_LAYERS_DISABLE=VK_LAYER_DUAL3080_offload \
    MESA_VK_DEVICE_SELECT="pci:0000:2e:00.0" VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation \
    python3 tools/mframe_bank.py run --tag fast_smoke --jobs 1 --repeat-live 3 --torture-aliasing --from-stage1-if-present
flock /tmp/mariachii_heavy.lock env VK_LOADER_LAYERS_DISABLE=VK_LAYER_DUAL3080_offload \
    MESA_VK_DEVICE_SELECT="pci:0000:2e:00.0" VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation \
    python3 tools/mframe_bank.py run --jobs 1 --from-stage1-if-present
python3 tools/shader_corpus.py harvest --from-bank   # run after every mframe_bank.py add/capture/capture-seq

# Layer 4: Unattended PS5 Fat/Slim hardware matrix (warm + cold-cache + optional Layer 3 auto-capture)
python3 tools/console_matrix.py init-manifest
python3 tools/console_matrix.py run [--tag triad] [--cold-cache] [--capture-bank]
python3 tools/console_matrix.py report "${MARIACHII_QA_DIR:-$HOME/.local/share/mariachii-qa}/matrix_runs/<run>/matrix_report.json"
```

### Picking the Application (`/data/mariachii/launch.txt`)
First line = a folder or `.nup` name under the active `roms/` root (e.g. `my_homebrew_app`) or an absolute `.nro` / `.nup` / `exefs` path. Without the file, the interactive RADV Library UI launches (or selects the first discovered entry in headless test runs). Program ID, main-thread priority, and the save directory (`/data/mariachii/save/<ProgramId>`) are read from `exefs/main.npdm`; the RomFS index cache is keyed per application path (`/data/mariachii/romfs_cache_<hash>.idx`).

### Automated Gameplay Input Script (`/data/mariachii/script.txt`)
Upload a present-indexed input script to `/data/mariachii/script.txt` via FTP (`192.168.50.115:2121`) to drive deterministic boot → menus → race runs without manual controller input. Delete `script.txt` when done so interactive DualSense play is unaffected.

### Continuous 1-FPS Screenshots (`/data/mariachii/capture.flag`)
1. Upload `/data/mariachii/capture.flag` via FTP (`STOR /data/mariachii/capture.flag`).
2. Run `PS5_HOST=192.168.50.115 ./tools/run.sh <name> 135`.
3. Pull and convert all PPMs + generate `contact_sheet.png`:
   ```bash
   python3 tools/pull_shots.py build/runs/<name>.log /path/to/out_dir
   ```
   > **Note:** `tools/pull_shots.py` automatically deletes the pulled `shot_*.ppm` files AND deletes `/data/mariachii/capture.flag` from the PS5 Pro after downloading! Re-upload `capture.flag` before your next capture run.

### Consecutive-Frame Burst Captures (`/data/mariachii/burst.flag`)
Upload `/data/mariachii/burst.flag` with up to 8 `<start_frame> <count>` lines (e.g. `480 12`, `3150 24`) to dump every single consecutive frame in those ranges without 1-FPS subsampling. Pull with `tools/pull_shots.py` and delete `/data/mariachii/burst.flag` when finished.

### Pass-by-Pass GPU Frame Scan (`/data/mariachii/pass_dump.flag`)
Upload `/data/mariachii/pass_dump.flag` to log per-pass render target stats (`gpu_scan: PASS[i:r]`, `nan`/`inf`/`min`/`max`, top/mid/bot RGB samples, shader VAs, bindings, viewports, scissors, blend/stencil state) and compute dispatch outputs. Remove `pass_dump.flag` before normal runs.

---

## 5. Graphics Debugging & Bisection Playbook

For multi-subsystem visual regressions, flicker, or OOM bugs where the root cause is not immediately obvious, follow the structured out-of-tree binary-bisect workflow in [docs/bisection-playbook.md](docs/bisection-playbook.md) (baseline proof → detached `/tmp/` worktree → coarse-to-fine subsystem/file/feature split → adjacent PASS/FAIL klog diff → single-hunk confirmation → final-tree parity check against `PS5_PGO=use`).

When investigating **any** visual bug or flickering:
1. **Inspect Live First (`:6546`) & Capture `.mframe` for Local Replay:**
   - Start with `tools/debug_client.py` (`status`, `screenshot --scale 1`, `pass_dump`, `pass_draws <idx>`, `reject`/`unreject`) on the live console before rebuilding or uploading FTP flags.
   - Capture an affected frame via `debug_client.py capture_mframe --out /tmp/bug.mframe`, validate its shaders locally with `./build-host/mariachii-host-tests /tmp/bug.mframe`, and iterate offline in `< 0.5 s` with `./build-host/mariachii-replay /tmp/bug.mframe --pass-dump` (or under RenderDoc).
   - **For 60 Hz flickering / tearing / flashing**, capture **consecutive back-to-back frames** (`burst.flag` or rapid live captures) so you can diff frame `N` vs `N+1` vs `N+2` pixel-by-pixel and inspect the exact flickering element!
2. **Isolate the First Failing Pass:**
   - Use live `debug_client.py pass_dump` / `pass_draws <idx>` (or `mariachii-replay --pass-dump` / `pass_dump.flag`) to find the **first pass** whose output diverges from expected pixels, then inspect its inputs (`rt_pool_`, `vol_pool_`, `depth_pool_`, `tex_cache_`), state flags, UBOs, and shader pair.
3. **Inspect Translated SPIR-V Before Guessing:**
   - Dump the suspect VS/FS/CS SPIR-V to scratch (never commit!) — e.g. `MARIACHII_DUMP_SPIRV=/tmp/spv ./build-host/mariachii-run-nro ... --pass-dump` on host — and run `spirv-dis` to verify exact bindings, push constants, constant-folding behavior, vertex inputs, and math.
4. **Cross-Check Lichii's Behavioral Reference:**
   - Compare register decoding, barrier/sync rules, format mapping, and shader environment callbacks against `../PS5_Lichii/src/video_core/` and `../PS5_Lichii/src/shader_recompiler/`.
5. **Check Synchronization & Lifetime Invariants for Flickering:**
   - Does `SubmitGpfifo` signal guest syncpoints *before* `Present` reads guest `tic_pool` / dynamic VBs / dynamic SSBOs?
   - Does `kFramesInFlight` (`2`) conflict with the 3-image WSI swapchain or reuse `ubo_ring_` / `vtx_ring_` / `desc_buf_` halves while a frame is still on the GPU?
   - Is a render target, depth buffer, or shadow map cleared, aliased, or missing a `VkImageMemoryBarrier` / `VkMemoryBarrier` between passes or frames?
   - Are `render_enable` / conditional rendering / occlusion queries / scissor / viewport / stencil / depth bias / blend constants changing between frames?
6. **Verify Fix Visually AND Measure 60 FPS:**
   - Confirm the flicker/bug is **100% gone** in consecutive-frame captures + full-run 1-FPS captures, remove all temporary debug logs & PS5 flags, and confirm steady-state `<= 16.67 ms` with `0` crashes/faults/overflows.

---

## 6. Source Code Map

| Directory / File | Responsibility |
|---|---|
| `gpu/tegra_regs.h` | Pure Maxwell3D register indices, RT/depth/blend/stencil/cull/topology → Vulkan mappings |
| `gpu/stage1_front.{h,cpp}` | GPFIFO parser, MME64 dispatch, Maxwell3D register file, `ClearSurface` / `RenderEnable`, Stage 1 UBO ring snapshots, `PassBatch` / `DrawPacket` emission |
| `gpu/mme64.{h,cpp}`, `gpu/mme64_jit.{h,cpp}` | 96-bit NX2 MME64 interpreter + Zen 2 x86-64 JIT compiler |
| `gpu/parallel_recorder.{h,_init.cpp,_rt.cpp,_ssbo.cpp,_resolve.cpp,_draws.cpp,_frame.cpp}` | Split 6-TU Resolve & Stage 2/3 engine (`VBs`, `TIC`/`TSC`, `SSBOs`, pipelines, `rt_pool_`/`vol_pool_`/`depth_pool_`, 4 CCX-1 workers with VK 1.3 dynamic state + `VK_EXT_vertex_input_dynamic_state`, WSI blit) |
| `gpu/debug_server.{h,cpp}`, `gpu/mframe.{h,cpp}` | Live TCP debug server (`:6546`), transactional `HotConfig`/ELF64 hot-load control plane, and standalone `.mframe` capture/replay format |
| `platform/hot_config.h`, `platform/hot_abi.h`, `platform/hot_loader.{h,cpp}`, `hot_modules/` | Zero-public-overhead `HotConfig` (`HOT_PARAM`), versioned C-ABI `HotHostApi` (`MARIACHII_HOT_ACTIVE_HANDLE`), and PS5 `ps5_exec_alloc` / Linux in-process ELF64 `.o` hot-loader with 4-gen rollback & QSBR |
| `gpu/texture_cache.{h,cpp}`, `gpu/tegra_swizzle.{h,cpp}`, `gpu/astc_gpu_shaders.h` | Tegra GOB block-linear deswizzle, GPU compute ASTC→BC3, native RADV sparse 2D-arrays, TSC sampler cache, VRAM LRU |
| `gpu/vk_context.{h,cpp}`, `gpu/ubo_ring.{h,cpp}` | Open PS5 RADV device init, zero-copy UNORM `VK_KHR_swapchain`, `DeviceBumpBuffer` with `clflushopt` flush |
| `shader/lichii_sass_bridge.{h,cpp}`, `shader/pipeline_cache.{h,cpp}` | Lichii SM86 SASS → SPIR-V 1.5 bridge (graphics/compute/mesh), `RenderArea`/`Rescaling` flags, RADV ACO pipeline cache |
| `cpu/a64_jit.{h,cpp}`, `cpu/x64_emitter.{h,cpp}`, `cpu/jit_memory.{h,cpp}` | Shared `512 MiB` RX/RW A64→x64 JIT with 6-reg pinning and inline `CNTVCT_EL0` |
| `kernel/microkernel.{h,cpp}`, `kernel/ipc_hle.{h,cpp}` | 6-core Switch 2 microkernel, lockless SVCs, `nx2:vi2`/`gpu`/`gsv`/`syncpt`/`vdec`/`fs`/`hid`/`audio` HLE |
| `memory/guest_memory.{h,cpp}` | `256 GiB` fastmem + `16 GiB` backing store + fastmem SIGSEGV fault recovery |
| `src/live_bringup.cpp`, `src/main.cpp` | Retail title bring-up loop, script injection, console startup |
| `host/` (`CMakeLists.txt`, `tests_main.cpp`, `mariachii_replay.cpp`) | Native Linux CTest unit/SPIR-V validation suite (`mariachii-host-tests`) & offline `.mframe` Vulkan replayer (`mariachii-replay`) |
| `tools/build.sh`, `tools/run.sh`, `tools/pull_shots.py`, `tools/debug_client.py`, `tools/hot_lab.py` | Build, deploy/run, screenshot retrieval, live `:6546` TCP debug CLI, and automated live hot-swap A/B lab |
