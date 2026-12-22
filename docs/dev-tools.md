# Developer Velocity Tools & Workflows

**PS5_Mariachii** includes a **Hot-Swappable PS5 Pro Development Loop** plus six integrated developer-velocity tools so shader, GPU, Direct Memory, HLE, and kernel work does not require blind rebuild → FTP → 2-minute console reboot loops. Future contributor and agent sessions should default to this hot-swap loop and these tools automatically.

---

## 0. Hot-Swappable PS5 Pro Development Loop (`tools/hot_lab.py`)

In developer builds (`MARIACHII_PUBLIC_BUILD=OFF`), Mariachii supports **live parameter tuning (all 32 `HotConfig` parameters + JIT/shader invalidation), genuine native Zen 2 `.o` hot-reloading across 7 strategy slots with QSBR + signal fault recovery, scientifically gated flip-observer A/B/A testing & sweeps with verified instant rollback, and in-process guest soft-restart** while a title keeps running on the PS5 Pro — with **zero overhead in public builds** (`MARIACHII_PUBLIC_BUILD=1` folds `HOT_PARAM` to `constexpr`, folds `MARIACHII_HOT_CALL_GUARDED` to a no-op, compiles `platform/hot_loader.cpp` to an empty stub, and exports zero hot-dev symbols).

### Architecture & Boundaries
- **Tier A — Live Hot-Swap (game keeps running, verified on PS5 Pro):**
  - **Runtime Parameters (`platform/hot_config.h`, `HOT_PARAM(field)`):** Double-buffered POD `HotConfig` with **all 32 parameters** wired end-to-end (sync/pacing, Stage-1 incremental prep & `BindingPlanCache`, Stage-2 worker count/chunking/spin, texture/DM watermarks & reap pacing, prefetch & RT retirement, PSO zero-omission/async promotion, JIT Tier-2 & cold reclamation, all 5 13-CPU affinity masks with live `scePthreadSetaffinity` re-pinning, and HLE log/readahead/audio latency), committed atomically at quiescent frame boundaries with frame-consistent `ActiveSnapshot()` across workers, explicit rejection of unknown keys and invariant violations, and a 4-deep rollback ring.
  - **Invalidation Consumers (`hot_jit_invalidate [tier2|all]`, `hot_shader_invalidate <va>`):** Consumed at quiescent frame boundaries in `kernel/ipc_hle_gpu.cpp`, updating `jit_->InvalidateCache(scope)` / `recorder_->InvalidateShaderByVa(va)` + `preflight_->pipelines` and reporting execution counters (`jit_epoch`, `freed_bytes`, `evicted`) via `hot_status`.
  - **Native Zen 2 `.o` Strategy Modules (`platform/hot_abi.h` ABI v2, `platform/hot_loader.{h,cpp}`, `hot_modules/`):** Standalone C++ TUs compiled with `prospero-clang++ -O3 -march=znver2 -fPIC -fno-exceptions -fno-rtti -fno-stack-protector -c` (median `149.5 ms`) are streamed directly over TCP `:6546` (`~25 ms`, **zero `/data` writes**), relocated into `ps5_exec_alloc(PS5_EXEC_DUAL_VIEW)` Direct Memory outside RADV's VA windows, bound to `HotHostApi` v2, and atomically swapped at quiescent frame boundaries. All **7** slots are wired with 32-reader QSBR (`HotReaderId`, zero `thread_local`) + `inflight` refcount + `MARIACHII_HOT_CALL_GUARDED` `sigsetjmp`/`siglongjmp` fault recovery (`SIGSEGV`/`SIGILL`/`SIGBUS`/`SIGFPE` quarantine the faulty generation and fall back to built-in execution without crashing Mariachii):
    - `sync_policy` (`HotSyncOps`: semaphore classification)
    - `stage1_prep` (`HotStage1Ops`: Stage-1 early-prefix eligibility & MME64 dispatch hook)
    - `stage2_sched` (`HotStage2Ops`: Stage-2 worker count, pass/draw chunking, and spin-mode policy)
    - `residency_policy` (`HotResidencyOps`: texture VRAM budget & DM pressure eviction policy)
    - `hle_service_hook` (`HotHleOps`: IPC/HLE command hook & dynamic logging)
    - `jit_tier2_emit` (`HotJitOps`: Tier-2 promotion & cold-code reclamation policy)
    - `shader_policy` (`HotShaderOps`: async vs synchronous PSO policy)
    - `resolve_policy` (`HotResolveOps`: live 2D-Array promotion, compute sub-slice routing, and volume clear overrides with automatic descriptor cache epoch invalidation)
  - **Verified Rollback & Single-Command Baseline Restore:** Supports `gen N → N-1`, `gen 1 → 0` (built-in fallback), `hot_unload <slot>`, and transactional `hot_restore_baseline` (restores default `HotConfig` and unloads all 7 slots atomically). `tools/hot_lab.py` verifies requested generation activation, live execution (`invocations` / `first_exec_frame`), and rollback completion, and wraps all experiments in `_AtomicExperimentGuard` (`SIGINT`/`SIGTERM` + exception cleanup).
  - **State Ownership Law:** All persistent guest memory, Vulkan handles, `MemoryVersionTable`, `GuestMemory`, `JitMemory`, and `Microkernel` objects remain host-owned (`eboot.bin`); hot modules own only pure code + small private scratch migrated across reloads via `mariachii_hot_init(..., prev_state, &out_state, ...)`.
- **Tier B — In-Process Guest Soft-Restart (median `10.41 s`, p95 `11.45 s` to first new title present; no `PPSA99021` exit or `eboot.bin` redeploy):** `hot_lab.py soft-restart` recycles `Microkernel` + `ParallelRecorder` + `A64Jit` + `GuestMemory` while keeping `VkContext`, `UiRenderer`, `HotConfig`, and loaded native hot modules resident.
- **Tier C — Full `eboot.bin` Rebuild & Redeploy (~90–140 s, rare):** Only required when changing host struct layouts, `VkContext`/VA-map/signal-handler core, `HotHostApi` ABI version, static sibling archives, or when baking final winning strategies into `PS5_PGO=use` / `MARIACHII_PUBLIC_BUILD=1`.

### Measured PS5 Pro Iteration Timings (Repeated Hardware Trials)
| Operation | Trials | Median | p95 | Notes |
|---|---:|---:|---:|---|
| `hot_set` (command RTT / verified activation) | 7 | `15.05 ms` / `20.52 ms` | `26.83 ms` / `36.13 ms` | Atomic frame-boundary commit |
| Native module compile (`prospero-clang++` `.cpp → .o`) | 7 | `149.45 ms` | `152.51 ms` | Freestanding Zen 2 PIC |
| `hot_load` (upload+reloc / activation / first live exec) | 7 | `25.01 ms` / `32.64 ms` / `39.05 ms` | `32.47 ms` / `38.23 ms` / `45.78 ms` | Zero `/data` writes |
| **Full C++ edit → compile → load → activate → first exec** | 7 | **`191.94 ms`** | **`196.57 ms`** | Live inside running 3D gameplay |
| Verified rollback (`gen 2 → gen 1` / `gen 1 → gen 0` built-in) | 7 | `26.55 ms` / `18.75 ms` | `31.00 ms` / `27.63 ms` | Verified active generation |
| `hot_restore_baseline` (command RTT / verified total) | 7 | `12.12 ms` / `19.85 ms` | `29.06 ms` / `35.01 ms` | Single-command full reset |
| `hot_soft_restart` (to first new title present) | 5 | `10.41 s` | `11.45 s` | Keeps `VkContext` + hot state resident |
| Complete live `ab` / `ab --aba` experiment (no restart) | 2 / 1 | `25.09 s` / `30.01 s` | `25.22 s` / `30.01 s` | Includes flip observer, pass dump & 16-frame bursts |

### Quick Commands (`tools/hot_lab.py`)
```bash
export PS5_HOST=192.168.50.115

# Inspect active HotConfig JSON, runtime telemetry counters, and all 7 native hot-module slots
python3 tools/hot_lab.py status

# Transactional live parameter update (1-frame verified commit), rollback, and full baseline restore
python3 tools/hot_lab.py set stage2_chunk_draws=64 dm_pressure_low_mib=1536
python3 tools/hot_lab.py rollback config
python3 tools/hot_lab.py restore-baseline

# Live JIT and shader cache invalidation (verified execution telemetry)
python3 tools/hot_lab.py jit-invalidate tier2
python3 tools/hot_lab.py shader-invalidate 0x1493ed800

# Cross-compile a native PS5 Zen 2 .o (~149 ms), stream live (~39 ms to first exec), and roll back (including gen 1 -> built-in)
python3 tools/hot_lab.py build-mod hot_modules/live_sync_policy.cpp --target ps5 --out /tmp/sync.o
python3 tools/hot_lab.py load sync_policy /tmp/sync.o
python3 tools/hot_lab.py rollback sync_policy
python3 tools/hot_lab.py unload sync_policy

# Scientifically gated live A/B/A test (flip-observer MRFRAME1 + 1%/0.1% lows + missed deadlines + 16-frame burst + auto-rollback)
python3 tools/hot_lab.py ab --name exp_chunk64 --set stage2_chunk_draws=64 --aba --loops 2 --warmup-loops 1
python3 tools/hot_lab.py ab --name exp_sync_mod --mod sync_policy:hot_modules/live_sync_policy.cpp --aba --input-script /tmp/route.inp

# Dev-only PS5 Fat/Slim Hardware Simulator (-2048 MiB real kernel DM + 145% GDDR6/GPU ballast; 0 overhead in public builds)
python3 tools/hot_lab.py ps5-fat on          # live-reserves 2048 MiB kernel DM + enables 145% GDDR6 bandwidth ballast
python3 tools/hot_lab.py ps5-fat status      # inspects sim_dm_ballast_actual_mib & sim_gpu_ballast_actual_us/target_us
python3 tools/hot_lab.py ps5-fat off         # releases all DM ballast & frees the 16 MiB GPU scratch buffer
python3 tools/hot_lab.py ab --name exp_fat --set dm_park_under_mib=5120 --ps5-fat --aba --loops 2
python3 tools/hot_lab.py soft-restart --cold-cache --ps5-fat   # mandatory Cold-Cache Fat/Slim Acceptance Gate restart

# Cold-Cache Acceptance Gate helpers (wipes shader/PSO/JIT/RomFS caches via FTP LIST while preserving save/ & config.ini)
python3 tools/hot_lab.py clear-caches --dry-run
python3 tools/hot_lab.py clear-caches
python3 tools/hot_lab.py cold-report         # dumps compile_stall_ms, sass/gpl/aco breakdown, async_deferred_draws, DM & FPS

# Automated multi-value parameter sweep & repeated PS5 Pro speedup benchmark
python3 tools/hot_lab.py sweep --name sweep_chunk --param stage2_chunk_draws --values 48,64,96 --loops 2
python3 tools/hot_lab.py bench-latency --trials 7 --mod sync_policy:hot_modules/live_sync_policy.cpp --include-soft-restart

# In-process guest soft-restart (preserves HotConfig & loaded hot modules)
python3 tools/hot_lab.py soft-restart
```

Host unit, rollback, fault-recovery (`SIGSEGV`/`SIGILL`/init fault), and 6-thread QSBR stress tests run automatically in CTest as `mariachii_hot_loader` (`host/hot_loader_test.cpp`).

---

## Build and verify the PS5 package

For the public PS5 package, use the [standalone source build and release checks](releasing.md). The steps below build a local developer copy with debug services and development library paths. Keep developer builds private.

Use only authorized test material. Developer recordings may contain user input, on-screen information, application resources or shader code. Keep recordings outside Git and release packages. Inspect logs for private paths and identifiers before sharing. The standalone build ignores developer screen, input and pass recording flags, and omits menu test captures. The one-time Home shortcut still works. The build does not delete any existing files on your console.

Start with the [contributor guide](../AGENTS.md). The Linux build uses the open PS5 Payload SDK, the PS5_Mesa RADV archive and the PS5_Vulkan tools. The default paths are in [build.sh](../tools/build.sh) and [CMakeLists.txt](../CMakeLists.txt). Run these commands from the repository root with the [homebrew test applications](#building-all-open-source-nro-targets-toolsbuild_ounce_romssh) available.

```bash
cmake -S host -B build-host -G Ninja
cmake --build build-host -j"$(nproc)"
ctest --test-dir build-host --output-on-failure
./tools/build.sh
python3 -B tools/package_homebrew.py --check
```

For driver development, run `./tools/build-dev-radv.sh` after changing the sibling `PS5_Mesa` checkout, then `PS5_PGO=use ./tools/build.sh`. The driver script uses tracked files including working edits, the open SDK, the local Vulkan compiler tools and the existing RADV profile (override with `RADV_PGO_PROFILE`). It builds under `.deps/radv-pgo-use`. A development PGO build prefers that local archive over the sibling archive. Set `MARIACHII_RADV_ARCHIVE` to an absolute archive path for a controlled comparison. Driver changes require a fresh executable. Public builds ignore the development cache and reject this override.

The build stages the complete title in `dist/PPSA99021/` and writes `dist/Mariachii-PS5.zip`. The [launcher guide](../ui/README.md#build-and-validation) describes which resources ship. The console reads the tile from `sce_sys/icon0.png`, the selection background from `sce_sys/pic0.dds` and the launch screen from `sce_sys/pic1.dds`. The packager refreshes all three from `platform/ps5/sce_sys/` even when the executable is unchanged.

Run `bash ../PS5_Vulkan/tools/validate-assets.sh dist/PPSA99021/sce_sys` to check the 512 × 512 icon and both 3840 × 2160 BC7 images. When replacing artwork, pass `--always sce_sys/icon0.png --always sce_sys/pic0.dds --always sce_sys/pic1.dds` to the companion `deploy-title-folder.py` tool. Its default size check can miss artwork changes when the file size stays the same.

For a timed hardware run, set `PS5_HOST` to the idle console and run `./tools/run.sh my_run 135`. Logs go to `build/runs/my_run.log` and `build/runs/my_run.out`. If a capture was requested, use `python3 tools/pull_shots.py build/runs/my_run.log /tmp/mariachii_shots`. Keep captures out of Git.

## 1. Live TCP Debug Server (`:6546`) & `tools/debug_client.py`

The standalone release build does not start this listener. In a developer build with Offline mode off, a lightweight POSIX TCP server (`gpu/debug_server.{h,cpp}`) runs inside `PPSA99021` on port **`6546`** at idle priority (`720`, pinned to background cores `0x0550`, `0%` CPU when idle). Use `tools/debug_client.py` from Linux while a title is running on PS5 Pro—no rebuild, reboot, or FTP flag upload needed.

```bash
# Override console IP once via env var (default: 192.168.50.115)
export PS5_HOST=192.168.50.115

# Connectivity & live per-frame JSON telemetry (present, passes, draws, CPU/GPU ms, VRAM, DM free)
python3 tools/debug_client.py ping
python3 tools/debug_client.py status

# Grab an instant live screenshot (scale: 1=1920x1080, 2=960x540 [default], 3=640x360)
# Saves PNG (via Pillow) or raw PPM depending on extension
python3 tools/debug_client.py screenshot --scale 1 --out /tmp/live_shot.png

# Inspect the GPU frame live (per-pass RT stats + individual draw list for pass N)
python3 tools/debug_client.py pass_dump
python3 tools/debug_client.py pass_draws 42

# Trigger a one-shot PROF_LIVE breakdown or tail the in-memory log ring
python3 tools/debug_client.py profile
python3 tools/debug_client.py log 120 "gpu_scan:"

# Live shader A/B rejection (0 overhead when empty; always clear when finished)
python3 tools/debug_client.py reject 0x8012345600
python3 tools/debug_client.py list_rejected
python3 tools/debug_client.py unreject 0x8012345600
python3 tools/debug_client.py clear_rejected

# Live runtime A/B flags (supported: vtx_static, hle_dp_skip, profile_once)
python3 tools/debug_client.py flag vtx_static 0
python3 tools/debug_client.py flag vtx_static 1

# Capture a self-contained single-frame GPU snapshot for offline Linux replay
umask 077
export MARIACHII_RUN_DIR="${XDG_STATE_HOME:-$HOME/.local/state}/mariachii/runs"
python3 tools/debug_client.py burst 16
python3 tools/debug_client.py capture_mframe

# Full-resolution float image of one pass target (writes OUT.npy + preview OUT.png); --nth picks a repeat use
python3 tools/debug_client.py pass_image 8126a71000 --nth 0 --out /tmp/gbuf

# One compute dispatch's bindings (buffers, textures, uniform words) by shader VA
python3 tools/debug_client.py cs_info 1429dc900

# Guest memory: read, write, and search resident heap pages for a float (optional r1 r2 ratios to the next two words)
python3 tools/debug_client.py peek 132f8f78d8 64
python3 tools/debug_client.py poke 132f8f78d8 3f800000
python3 tools/debug_client.py scan_f32 1.70 1.73

# Eight int64 runtime switches for temporary experiments (read them in code via the debug state; never ship a reader)
python3 tools/debug_client.py exp 0 1

# End the title now, so tools/run.sh returns without waiting for its timeout
python3 tools/debug_client.py quit
```

`tools/pass_diff.py` turns these into a pass-by-pass comparison against a Lichii `EDEN_NX2_FRAME_DUMP`
(`pull` the dump over FTP, `grab` every pass target and first-draw uniforms of a live frame, then `diff` mean
levels or `ubo` words). `pass_dump` min/max come from 16 sampled pixels per target: use `pass_image` before
concluding that a target is empty.

**Rules for live inspection:**
- Keep requests sequential (one at a time) while measuring frame times; `status`, `log`, and `reject` are lightweight, whereas `screenshot`, `pass_dump`, and `capture_mframe` synchronize on the next present.
- Always run `clear_rejected` (and restore any toggled `flag`) before ending a session or recording clean benchmarks.
- Keep captured `.png`, `.ppm`, and `.mframe` files strictly outside the repository (e.g., `/tmp/`), as they contain guest shaders and framebuffers.

---

With no output argument, `burst` and `capture_mframe` use `$XDG_STATE_HOME/mariachii/captures` (default `~/.local/state/mariachii/captures`). The live burst sends 1–16 numbered 640×360 RGB frames over TCP. The client checks that IDs are consecutive. It needs no console flag or FTP cleanup. Use full-resolution captures for fine detail. Capture work changes timing, so leave a separate measurement interval untouched. Set `MARIACHII_RUN_DIR` as above before invoking `tools/run.sh` for private runs. Summarize a continuous interval with `python3 tools/present_windows.py "$MARIACHII_RUN_DIR/run.log" 3000 6000`. The endpoints must be logged present numbers divisible by 30. Add `--min-draws 8500` for a second summary of heavy samples. These samples may be discontinuous. The draw count is measured at each window boundary. See the [measurement caveats](performance-audit.md).

For a numbered host burst, compare all adjacent frames and the even/odd averages. The example excludes the upper-left diagnostic overlay. The optional region takes x, y, width and height. This tool requires Pillow and NumPy. Motion also changes pixels.

```bash
python3 tools/compare_burst.py "$burst_dir" --exclude 0 0 170 95
python3 tools/compare_burst.py "$burst_dir" --region 0 115 165 165 --threshold 32
```

## 2. `.mframe` Capture & Linux Host Vulkan Replay (`mariachii-replay`)

When diagnosing a rendering bug, shader miscompile, or pass-level artifact, capture one frame from the PS5 Pro over TCP and iterate locally on Linux Vulkan (`RTX` / `RADV` / `llvmpipe` / **RenderDoc**). Time warm iterations separately from device creation and shader compilation.

### One-Time Host Configure & Build
The Linux host build (`host/CMakeLists.txt`) reuses `PS5_Lichii`'s local CPM cache (`sirit`, `fmt`, `boost`, `spirv-headers`) with zero downloads:

```bash
cmake -S host -B build-host -G Ninja
cmake --build build-host -j$(nproc)
```

### Capture & Replay Workflow
```bash
# 1. Capture live frame from PS5 Pro
python3 tools/debug_client.py capture_mframe --out /tmp/bug.mframe

# 2. Replay locally on Linux hardware Vulkan (writes /tmp/replay.png)
./build-host/mariachii-replay /tmp/bug.mframe --out /tmp/replay.png

# 3. Dump per-pass stats or force software llvmpipe (for deterministic driver A/B)
./build-host/mariachii-replay /tmp/bug.mframe --out /tmp/replay_sw.png --pass-dump --sw
```

### Repeated measurements

For moving gameplay on the console, enter the scene first. Run `python3 tools/debug_client.py motion --cycles 13` for about 104 seconds of walking, strafing and reversing camera yaw. Each step holds both sticks for 1.9 seconds on a two-second schedule. Save the acknowledgments and the surrounding klog. Inspect framing before and after the interval and keep capture traffic outside it. Input is timed on the host. Differences in simulation speed, collisions or physical controller input can change the path.

```bash
./build-host/mariachii-replay /tmp/bug.mframe --repeat 5 --out /tmp/last.png
./build-host/mariachii-replay /tmp/bug.mframe --repeat 3 --expect-nonblack --expect-stable --out /tmp/check.png
./build-host/mariachii-replay --self-test
./build-host/mariachii-replay --vk-self-test
```

The first iteration initializes recorder state. Each subsequent iteration restores captured pages, stage packets and uniform data. Device objects, vertex uploads, render targets and caches stay warm. The iteration time includes restoration and synchronous readback. Total time also includes startup, loading and initial pipeline creation. Neither includes writing the final PNG.

Use `--expect-complete` to reject version 1, truncation flags and unmapped buffer bytes before creating a Vulkan device. Passing this check covers known gaps only. Compare against the live image.

The strict `--expect-stable` path requires at least two iterations. It drains both slots, resets image and storage state, discards private guest writes, then restores the same input. It compares every RGB pixel to the first output. The first mismatch fails the test even if the image looks correct. `--expect-nonblack` checks visibility separately.

For a version 4 capture, use `--restored --repeat 2 --compare-targets --pass-compare` to compare intermediate outputs as well. This includes 2D color outputs, compute image outputs, and the depth and stencil planes of pooled attachments. It excludes 3D volumes and the fallback depth surface. The first differing byte is reported with its pass, plane, mip and array layer. The check reserves 512 MiB of additional host readback space. An incomplete transfer fails the check. The extra barriers, copies and CPU comparisons affect timings. Keep them outside performance measurements.

The frame timeline preserves `ForcedResumes` for earlier tools. This counts attempts. `ExternalResumes`, `WatchdogResumes` and `SealResumes` count actual bypasses of unsatisfied waits during external pacing, watchdog recovery and frame completion respectively. Older exports lack these fields.

New captures tag the binding section with lookup version 1. Its 40-byte records add a fingerprint of the shader's lookup expression to the original 32-byte slot record. The final field in each draw or compute manifest row contains that fingerprint. A zero means the source is unavailable. The reader accepts captures with the older untagged section. Earlier readers may reject the tagged section. A permutation with matching fingerprints is diagnostic evidence only. The strict comparison still fails when the slot order changes.

To narrow a depth mismatch on Linux, add `--depth-window PASS FIRST STEP COUNT`. PASS is the zero-based pass index. FIRST is the number of draws to execute in that pass before the first depth copy. The tool inserts up to 32 readbacks spaced STEP draws apart, without removing draws. The last readback must precede the final draw. This requires a writable pooled depth attachment. Each checkpoint ends and resumes dynamic rendering, so repeat the ordinary comparison separately.

The target comparison also checks the group count of indirect mesh draws whose storage descriptor starts at the indirect argument address. It fails on a count above the allocation. For draws at the selected checkpoints it compares the entire matching descriptor range before dispatch. The Linux-only `--mesh-reserve` experiment uses spare output capacity to restore the initial per-list reservation where it fits. Check all passes for remaining overflows, including repeated consumers of the same list. This experiment does not guarantee enough space for all work and can reduce shared task output headroom.

Version 1 omits texture payloads and some geometry. Version 2 adds texture sources, fenced storage buffers, inline writes and query records. Version 3 also restores recorded vertex and index slices at their actual offsets. Capture sends a single zstd frame as it is compressed. Use the matching client for the STREAM response, length-prefixed 1 MiB chunks and END marker. It still accepts older single BIN responses. An interrupted stream fails before the client opens the output file. The console caps guest pages at 512 MiB, buffer patches at 192 MiB or 65,536 records and streamed output at 768 MiB. The raw file limit is 1 GiB. Buffered host capture retains a 192 MiB compressed limit. Inspect flags and unmapped byte counts. History images and some guest inputs can still be missing. This is single-frame recorder replay. It cannot reproduce guest execution or the complete preceding sequence of submissions.

## 3. Native Linux Unit & Shader Validation Suite (`mariachii-host-tests` / CTest)

Run the host test suite before every console deploy. The full suite includes the Vulkan and homebrew runners and took about 8–12 seconds on the audit host.

```bash
cmake --build build-host -j$(nproc) && ctest --test-dir build-host --output-on-failure
```

For a second pass with Vulkan validation, run the following on a host with the Khronos layer installed. CTest rejects validation errors even when an executable returns success.

```bash
VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation ctest --test-dir build-host --output-on-failure
```

On the audit desktop the implicit `VK_LAYER_DUAL3080_offload` layer requested swapchain support without a surface in headless tests. Prefix the validation command with `VK_LOADER_LAYERS_DISABLE=VK_LAYER_DUAL3080_offload` to isolate the direct GPU path on that machine. Keep the validation layer enabled.

**Built-in test coverage (`host/tests_main.cpp`):**
- `TestGmmuTable`: 64 KiB / 4 KiB GPU virtual-address translation and TLB epoch invalidation.
- `TestMme64JitParity`: x86-64 Zen 2 MME64 JIT vs. reference MME64 interpreter parity.
- `RunA64JitTests` (`host/a64_jit_tests.cpp`): runs small A64 programs through the real A64→x64 JIT on Linux (scalar and SIMD FP arithmetic, rounding and conversion forms, literal loads) against host-computed results.
- `TestTegraSwizzle`: Tegra block-linear GOB deswizzle round-trip and stride/height edge cases.
- `TestSpirvBuilderValidation`: In-process `SPIRV-Tools` (`spirv-val`) validation of built SPIR-V shaders.
- `TestMframeShaderSweep` (optional argument): Pass any `.mframe` file directly to compile and `spirv-val`-validate up to 64 unique captured Switch 2 `(VS, FS)` pairs locally in seconds:
  ```bash
  ./build-host/mariachii-host-tests /tmp/bug.mframe
  ```

When fixing a bug in `gmmu_table.h`, `mme64*`, `tegra_swizzle*`, or `shader/`, add a regression check in `host/tests_main.cpp` so it runs on every future change.

---

## 3b. Headless Linux `.nro` Runner & `ounce-devkit` Suite (`mariachii-run-nro`)

`host/run_nro_main.cpp` (`./build-host/mariachii-run-nro`) executes real compiled Switch 2 AArch64 + SM86 `.nro` binaries end-to-end on Linux Vulkan through Mariachii's production `GuestMemory`, `A64Jit`, `Microkernel`, `IpcHle`, `Stage1FrontEnd`, and `ParallelRecorder` with sample-pixel assertions, Direct Memory budget caps (`--dm-mib`), scene-transition purge assertions (`--expect-scene-transition`), virtual SD card assertions (`--expect-sdmc-file`), and `VK_LAYER_KHRONOS_validation`.

Use `--shared-dm` to charge explicit desktop Vulkan device allocations to the same simulated Direct Memory pool as guest pages. The stress test `mariachii_nro_shared_dm` checks compaction, swap, output pixels and teardown under a 3072 MiB budget. Desktop allocation sizes and mapping behavior differ from the console. Driver-private allocations and the full console heap are outside this model.

Use `--capture-first /tmp/first.mframe` with the runner to record the first frame. The `mariachii_capture_replay` CTest compares live conformance output to three replays and checks exact RGB repeatability.

### Building All Open-Source `.nro` Targets (`tools/build_ounce_roms.sh`)
```bash
# Compiles ounce-devkit examples + all tests/ounce/* projects via Docker (ounce-devkit:latest)
# into build-host/ounce_roms/*.nro in seconds
./tools/build_ounce_roms.sh
```

### Running & Debugging `.nro` Reproducers Locally on Linux
```bash
# Run any Switch 2 .nro headlessly on Linux Vulkan and save the rendered 1920x1080 PNG
./build-host/mariachii-run-nro ./build-host/ounce_roms/MariachiiBench.nro \
    --arg "MariachiiBench.nro --ctest" --frames 8 --expect-exit \
    --out /tmp/bench.png --expect-nonblack --expect-varies \
    --expect-sdmc-file mariachii_bench.txt:BENCH_PASS

# Inspect per-pass draw/UBO/SSBO bindings and dump translated SPIR-V to /tmp/spv (host-only)
MARIACHII_DUMP_SPIRV=/tmp/spv ./build-host/mariachii-run-nro \
    ./build-host/ounce_roms/MariachiiBench.nro \
    --arg "MariachiiBench.nro --ctest" --frames 2 --pass-dump --out /tmp/bench_debug.png

# Stress Direct Memory scene-transition eviction & zstd1 reclaim (including 64-draw UI loading screens via --ui-load)
./build-host/mariachii-run-nro ./build-host/ounce_roms/dm_scene_transition.nro \
    --arg "dm_scene_transition.nro --ctest --ui-load" --dm-mib 1024 --frames 63 \
    --expect-exit --expect-scene-transition --out /tmp/transition.png \
    --expect-nonblack --expect-rgb 960,540,25,175,235,10 \
    --expect-sdmc-file transition_result.txt:PASS

# Validate full GPU compute -> SSBO -> indirect draw + offscreen RT chain under Khronos validation
VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation \
./build-host/mariachii-run-nro ./build-host/ounce_roms/gpu_conformance.nro \
    --arg "gpu_conformance.nro --ctest" --frames 4 --expect-exit \
    --expect-nonblack --expect-varies \
    --expect-rgb 480,270,230,30,30,8 --expect-rgb 1440,270,30,230,50,8 \
    --expect-rgb 480,810,30,70,235,8 --expect-rgb 1440,810,235,200,30,8 \
    --expect-sdmc-file gpu_conformance.txt:GPU_CONFORMANCE_PASS
```

### Included Open-Source Switch 2 `.nro` Suite (`tests/ounce/`)
| Target | Coverage |
|---|---|
| `vulkan-clear.nro` / `gles-triangle.nro` | `OunceVK` Vulkan 1.3 WSI swapchain clear and `EGL` + `GLES3` (Mesa Zink -> NVK) vertex/fragment pipeline |
| `tests/ounce/gpu_conformance` | SM86 compute dispatch -> SSBO -> `vkCmdDrawIndirect` + vertex attributes + 2D texture upload + offscreen render-target pass chain |
| `tests/ounce/kernel_jit_torture` | 4-core A64 `LDXR`/`STXR` + ARMv8.1 LSE atomics + `LDAPR` + `SVC 0x34`/`0x35` (`WaitForAddress`/`SignalToAddress`, including 64-bit `WaitIfEqual64`) + monotonic `CNTPCT_EL0` |
| `tests/ounce/dm_scene_transition` | Mixed compressible + high-entropy incompressible heap/texture allocation (`--ui-load`, `--heavy-frag` 3-hole `DmBlock` compaction) -> low-draw loading frames -> `PurgeForSceneTransition()`, `BeginSceneTransitionReclaim()`, `--expect-zero-swap`, & `--expect-min-compacted` validation |
| `tests/ounce/mariachii_bench` (`MariachiiBench.nro`) | Distributable 1080p60 open-source 3D + compute starfield + `hid` DualSense input + 48 kHz `audout:u` stereo benchmark with embedded `ASET` icon & `NACP` metadata |

**Workflow for fixing future console issues rapidly:**
1. Reproduce the failing pattern (shader instruction encoding, indirect draw/compute barrier, multi-thread SVC race, or Direct Memory map-transition pressure) in a focused `tests/ounce/<name>/` `.nro` program.
2. Iterate on the fix locally with `./build-host/mariachii-run-nro` and `VK_LAYER_KHRONOS_validation` until pixel/SDMC assertions pass with zero validation errors.
3. Add an `add_test(NAME mariachii_nro_<name> ...)` entry in `host/CMakeLists.txt`, then verify on PS5 Pro hardware.

---

## 4. Modular 6-TU `ParallelRecorder` Split (Fast Incremental Rebuilds)

The former monolithic 9,394-line `gpu/parallel_recorder.cpp` is split into **six focused translation units** sharing `gpu/parallel_recorder_internal.h`, keeping incremental PS5 (`PGO=use` or `PS5_PGO=off`) and Linux host rebuilds to **~5–8 seconds**:

| File | Responsibility |
|---|---|
| `gpu/parallel_recorder_internal.h` | Shared internal helpers, constants, and struct helpers |
| `gpu/parallel_recorder_init.cpp` | `Init` / `Shutdown`, Vulkan pools, rings, staging buffers, worker thread startup |
| `gpu/parallel_recorder_rt.cpp` | `rt_pool_`, `vol_pool_`, `depth_pool_`, layout transitions, retirement, self-sample scratch |
| `gpu/parallel_recorder_ssbo.cpp` | Persistent `ssbo_pool_` resolution, copy-on-change, compute UBO/SSBO binding |
| `gpu/parallel_recorder_resolve.cpp` | Parallel 4-worker VB/IB/pipeline & TIC/TSC texture resolution, ASTC→BC3 dispatch |
| `gpu/parallel_recorder_draws.cpp` | Stage 2 worker secondary CB recording (VK 1.3 dynamic state, `VK_EXT_vertex_input_dynamic_state`, descriptor buffer writes) |
| `gpu/parallel_recorder_frame.cpp` | Stage 3 primary CB submission, barriers, compute/mesh execution, WSI blit, debug server & `.mframe` hooks |

Keep edits scoped to the appropriate TU and avoid bloating `gpu/parallel_recorder.h` or `gpu/parallel_recorder_internal.h` with non-inline helpers so parallel ninja builds stay fast.

---

## 5. Overlapped Console Runs & Parallel Subagent Workflow

A PS5 Pro verification run (`./tools/run.sh <name> <seconds>`) takes 60–165 seconds of wall-clock time on the console while the Linux host sits idle. Overlap host work with console execution instead of blocking serially:

1. **Launch long console runs in the background**, then immediately use that window to:
   - Query the live session via `tools/debug_client.py` (`status`, `screenshot`, `pass_dump`, `capture_mframe`).
   - Run `ctest` (`build-host`) or replay an existing `.mframe` on Linux Vulkan.
   - Inspect `PS5_Lichii` reference semantics, analyze previous logs, or run read-only research subagents in parallel for independent subsystems.
2. **Batch builds and verification cleanly:** run host tests (`~0.06 s`) before deploying to PS5 Pro; verify `PS5_PGO=off ./tools/build.sh` and `./tools/build.sh` (`PGO=use`) both compile with **0 warnings** before committing.
3. **Never touch PS5 `/data/mariachii/` flags concurrently** while a benchmark run is active—keep clean `PGO=use` benchmark runs completely free of `capture.flag`, `burst.flag`, `pass_dump.flag`, and intrusive live debug polling.

---

## 6. Disciplined Regression Bisection

For multi-subsystem visual regressions, flicker, or OOM bugs, use the detached `/tmp/` worktree binary-bisect workflow documented in [docs/bisection-playbook.md](bisection-playbook.md) (baseline confirmation → subsystem split → single-file/feature split → adjacent PASS/FAIL klog diff → single-hunk confirmation → final-tree parity verification on `PS5_PGO=use`).

---

## 7. 4-Layer Anti-Whack-a-Mole Verification Suite

To prevent regressions from reappearing across workloads after local fixes, **PS5_Mariachii** enforces a four-layer verification gate (Golden Rule #9 in [AGENTS.md](../AGENTS.md)). Every layer isolates a different failure class — compiler/lowering bugs, core NX2 contract regressions, frame-level visual/RT regressions, and real PS5 Fat/Slim hardware pacing/memory issues.

### Private QA Layout & Linux GPU 1 Rule
Private captures, shader corpora, and matrix manifests are kept **strictly outside the repository and `/tmp/`** under `MARIACHII_QA_DIR` (default: `$HOME/.local/share/mariachii-qa/`):

```text
$HOME/.local/share/mariachii-qa/
├── mframe_bank/            # Layer 3 golden .mframe captures + baselines + manifests
├── shader_corpus/          # Layer 1 deduplicated private SM86 shader corpus
├── matrix_manifest.json    # Layer 4 unattended workload matrix manifest
└── matrix_runs/            # Layer 4 timestamped matrix_report.json + matrix_scorecard.md
```

On the multi-GPU Linux verification host, pin Layer 1 and Layer 3 Vulkan validation runs to **GPU 1** and disable the desktop offload layer so headless validation exercises the direct hardware driver cleanly:

```bash
export QA_VK_ENV='VK_LOADER_LAYERS_DISABLE=VK_LAYER_DUAL3080_offload MESA_VK_DEVICE_SELECT="pci:0000:2e:00.0" VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation'
```

### Layer 1 — Unit, Differential & Private SM86 Shader-Corpus Sweep (`tools/shader_corpus.py`)
Runs before any shader, compiler, or GPU deploy:
- Executes `ctest --test-dir build-host --output-on-failure` (including `A64Jit` differential tests and dev-build runtime invariant assertions guarded by `#ifndef MARIACHII_PUBLIC_BUILD`).
- Sweeps the private SM86 shader corpus through `mariachii-shader-sweep` with `spirv-val` and optional real Vulkan pipeline compilation (`--vk-compile`) under Khronos validation.
- **Gate:** **0 new `spirv-val` or VUID failures.**

```bash
ctest --test-dir build-host --output-on-failure
VK_LOADER_LAYERS_DISABLE=VK_LAYER_DUAL3080_offload MESA_VK_DEVICE_SELECT="pci:0000:2e:00.0" \
    VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation \
    python3 tools/shader_corpus.py sweep --vk-compile
```

### Layer 2 — Hardware-Verified `ounce-devkit` `.nro` Conformance Suite (`tests/ounce/`)
Every root-cause emulator bug fixed must land with either a permanent `< 1 s` open-source Switch 2 `.nro` regression test under `tests/ounce/` (registered in `host/CMakeLists.txt` with `VK_LAYER_KHRONOS_validation`) or a Layer 3 `.mframe` regression entry before closing the task.

```bash
./tools/build_ounce_roms.sh
ctest --test-dir build-host -R mariachii_nro_ --output-on-failure
```

### Layer 3 — Local Golden `.mframe` Visual Regression Bank (`tools/mframe_bank.py`, `< 30 s` on Linux GPU 1)
Replays the private bank of golden `.mframe` snapshots stored under `${MARIACHII_QA_DIR}/mframe_bank/` on Linux GPU 1 with Khronos validation enabled before deploying `eboot.bin` for any graphics, recorder, resolve, or sync change.
- **Gate:** **0 Khronos validation errors, 0 NaNs, 0 silent RT resolution drops, and 0 visual regressions.**

```bash
VK_LOADER_LAYERS_DISABLE=VK_LAYER_DUAL3080_offload MESA_VK_DEVICE_SELECT="pci:0000:2e:00.0" \
    VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation \
    python3 tools/mframe_bank.py run
```

### Layer 4 — Unattended PS5 Fat/Slim Hardware Matrix (`tools/console_matrix.py`)
Pre-release acceptance runner executing every selected entry in `${MARIACHII_QA_DIR}/matrix_manifest.json` on console hardware under simulated **PS5 Fat/Slim (`-2G 145%`)** constraints:
1. Uploads `/data/mariachii/launch.txt` over FTP `STOR` (never `NLST`).
2. Launches `PPSA99021` via `ps5vkctl` (TCP `:9111`) and waits for `:6546`.
3. Immediately engages `hot_lab.py ps5-fat on` (`sim_dm_ballast_mib=2048`, `sim_gpu_scale_pct=145`).
4. Optionally clears persistent caches (`--cold-cache`, preserving `save/` and `config.ini`) and soft-restarts before measuring cold compile telemetry via `cold-report`.
5. Drives deterministic `gameplay_inputs` via `debug_client.py pad` (or script files), collects `frame_stats` (`avg_fps`, `p99_ms`, `low_1pct_fps`, `drops`), `pass_dump` (main RT `WxH`, `nan_producers`), and a 16-frame consecutive burst (`luma_range`, `even_odd`, `tMAE` excluding the top-left diagnostic overlay).
6. Optionally captures a Layer 3 `.mframe` bank entry (`--capture-bank` for workloads defining `capture_mframe_id`).
7. Always quits cleanly and deletes `/data/mariachii/launch.txt` inside a `finally:` block, emits `matrix_report.json` + `matrix_scorecard.md`, and exits non-zero if any gate fails.

```bash
# Generate a generic template manifest under ${MARIACHII_QA_DIR}/matrix_manifest.json
python3 tools/console_matrix.py init-manifest

# Preview execution plan without touching the console
python3 tools/console_matrix.py run --tag triad --dry-run

# Run full warm or cold-cache Fat/Slim acceptance matrix
python3 tools/console_matrix.py run --tag triad
python3 tools/console_matrix.py run --cold-cache --capture-bank

# Re-render Markdown scorecard from any saved JSON report
python3 tools/console_matrix.py report $HOME/.local/share/mariachii-qa/matrix_runs/<run>/matrix_report.json
```
