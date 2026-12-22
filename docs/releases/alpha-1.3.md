![Mariachii](../artwork/mariachii.webp)

# Mariachii Alpha 1.3

**PS5 and PS5 Pro · Prerelease · 01.000.004** &nbsp; · &nbsp; [Français](#français) &nbsp; · &nbsp; [Previous release notes](alpha-1.2.md)

## ✨ Alpha 1.3 at a Glance

| Category | Highlights |
|---|---|
| ⌨️ **On-Screen Keyboard** | Brand-new **Jardin Keyboard** (`swkbd` HLE) built into Mariachii’s SDF UI engine — type character names, save labels, and in-game text directly with your DualSense over a live game backdrop. |
| 📊 **Upgraded Overlay** | Two selectable themes (**Jardin** & **Sol**), customizable **Overlay Size (`80%–130%`)**, **live internal resolution** readout beside frame time, 120-frame pacing graph, and real-time shader compilation HUD. |
| 🌍 **32 Languages & RTL** | Expanded Home UI from **20 → 32 languages** (adding Arabic, Dutch, Danish, Vietnamese, Indonesian, Finnish, Romanian, Norwegian, Greek, Bulgarian, English UK, French CA) with full **Right-to-Left (RTL)** layout & Arabic shaping. |
| ⚡ **13-Core & Streaming Speed** | **3-slice demand-sparse UBO overlap**, early guest-snapshot wake, **AVX2 SIMD** vertex/index scanning, CCX-1 L3 cache preservation, **Fat/Slim-safe Direct Memory ladder**, and seekable **`lz4b` / Zstd** fast archive loading. |
| 🎨 **Graphics & Video Accuracy** | Native **Sparse 3D Volumes**, **5-stage hardware tessellation**, **integer uniform texel buffers**, dual-mapped GPU→CPU readbacks (fixing black skies/LUTs), MSAA `0x574` scaling, `ForcePassBoundary` splits, and **Host1x NVDEC/VIC** video decoding. |
| 🛡️ **Crash & Hang Fixes** | Fixed RDNA2 wave32 **`WARPSYNC`/`BSYNC` GPU hang** (eliminating post-loading console panics), **`*IndirectCount` buffer bounds**, 64-bit Ampere puller semaphores, audio/network/AM HLE services, and `A64Jit` SIMD narrowing. |

---

## What’s New in Alpha 1.3

### ⌨️ On-Screen Jardin Keyboard (`swkbd` HLE)
- **Native in-game text entry:** Titles that invoke the Switch software keyboard applet (`LibraryApplet 0x11` / `swkbd`) now open Mariachii’s custom **Jardin Keyboard** directly over a live game backdrop — supporting character naming, save slots, search boxes, password masks, and strict length/input-mode limits without leaving gameplay. Special thanks to **[Donas4Ceos](https://github.com/Donas4Ceos)** ([PR #17](https://github.com/mihawk-99/PS5_Mariachii/pull/17)) for pioneering the initial `LibraryApplet 0x11` software keyboard implementation and IPC foundation.
- **DualSense-first ergonomics:** Responsive stick/D-pad grid navigation, crisp SDF vector typography, and seamless return to active rendering with zero frame-state leaks.

### 📊 Upgraded Performance Overlay & UI Polish
- **Themes & scaling (`Settings → Overlay`):** Pick between the **Jardin** and **Sol** visual themes and scale the overlay cleanly from **80% to 130%** in `5%` increments alongside position and opacity controls.
- **Live internal resolution readout:** Shows the game’s active internal render resolution (e.g., `1920x1080`, `2560x1440`) right next to frame time so dynamic resolution scaling is immediately visible.
- **Live telemetry & shader status:** 120-frame bar graph, CPU stage breakdown (`P`, `VB`, `T`, `4W`), GPU timing, draw/pass counts, VRAM, Direct Memory free headroom, and real-time shader compilation progress (`Ready` / `Compiling`, recent batch timing, and total cached shaders).
- **Refreshed artwork & localized LSFG 4 status:** Updated Mariachii Home branding/iconography (`icon0.png`, logo) and clearer localized status messages for LSFG 4 DLL verification.

### 🌍 32 Interface Languages & Right-to-Left (RTL) Support
- **12 new interface languages (32 total in a 4×8 grid):** Added **Dutch, Danish, Vietnamese, Indonesian, Arabic (العربية), Finnish, Romanian, Norwegian, Greek, Bulgarian, English (UK), and French (Canada)** with matching regional flags.
- **Full Arabic RTL support:** Added FriBidi bidirectional text shaping (`titles-arabic.zst`), mirrored Home/loading layouts, and direction-aware horizontal navigation while keeping physical controller remapping and key grids intuitive.

### ⚡ 13-Core Pipeline, Storage & Direct Memory Optimizations
- **13-Core pipeline overlap:** Decoupled guest `PresentClientBuffer` wake from texture resolution using independent double-buffered snapshot arenas, widened Stage-1 ↔ Stage-2 concurrency with a **3-slice demand-sparse UBO ring (`288 MiB`)**, and added lock-free SPSC shader constant hints across all 13 Zen 2 logical CPUs.
- **Stage-1 & Stage-2 CPU trimming:** Added 32-byte **AVX2 SIMD** max-index scanning (`16-bit` and `32-bit` with primitive-restart filtering), epoch-tagged vertex-buffer deduplication, worker-offloaded vertex presnap copies, and a lowered `4 KiB` non-temporal streaming threshold to preserve CCX-1’s 4 MiB L3 cache across `3,000+` draw scenes.
- **Universal PS5 Fat/Slim & PS5 Pro Direct Memory ladder:** Tuned tiered `GuestMemory` (`3.0–3.5 GiB`) and `TextureCache` (`2.56–2.82 GiB`) residency watermarks with in-RAM SIMD `IdlePage` cold-reserve compression, zero-write Clean-RO file-backed discard, whole-slab stale texture eviction with content-hash reuse tracking, 4-lane `StreamHash64` hashing, sparse backing rollback, and one-shot command-pool OOM recovery so dense streaming areas load safely on both **10.8 GiB PS5 Fat/Slim** and **12.8 GiB PS5 Pro** without OOM dips or texture reupload churn.
- **Fast NUP container streaming:** Added seekable **`lz4b`** block decompression, **`ZstdSeekIndex`** random-access streaming, and a **96 MiB singleflight-deduplicated LRU cache** to dramatically cut archive loading times on large titles.
- **Audio & heap resilience:** Improved PS5 `audio_out` pacing and heap fallback behavior for glitch-free audio across heavy area transitions.

### 🎨 Graphics, Shader & Video Accuracy Fixes
- **Sparse 3D volumes & volumetric lighting:** Implemented native Vulkan sparse 3D volume texture streaming and accurate TIC `z_block_depth` decoding, restoring missing volumetric lighting and 3D lookup tables.
- **5-stage hardware tessellation & SM86 compiler upgrades:** Enabled full tessellation control/evaluation (`TCS`/`TES`) shaders, **integer uniform texel buffers** (`is_integer`), Ampere `0xf66 .F16` lowering, packed-FP16 inline software HMMA matrix math, coherent workgroup `BAR.SYNC` memory semantics (`UniformMemory`/`ImageMemory`), and iterative trivial-Phi SSA cleanup.
- **Geometry, skybox, MSAA & pass fidelity:**
  - Dual-mapped GPU→CPU readbacks (with pitch-to-pitch RT copies, linear remap, sub-bpp scaling, and signed pitch support) fix black skies and missing CPU-read skybox/lighting buffers.
  - In-frame VB/IB overlap pre-snapshotting eliminates missing character bodies and corrupted skinned meshes.
  - Maxwell3D MSAA `0x574` logical RT & Fermi2D blit coordinate scaling eliminates offset/over-bright post-process passes.
  - `ForcePassBoundary` clears, passive-overlap classification for compact pitch-linear RTs, and truthful `sync_mode=1` exposure/occlusion query synchronization eliminate residual color-bleed backgrounds, false GPU stalls, and foliage/lighting flicker at full native resolution.
- **Host1x hardware video engine (`NVDEC` + `VIC`):** Integrated a self-contained Host1x CDMA, NVDEC (H.264 / VP9), and VIC compositing pipeline with accurate syncpoint progression to restore clean in-game cutscenes and FMV playback.

### 🛡️ Crash, Hang & System Stability Fixes
- **RDNA2 wave32 GPU hang fix (`WARPSYNC` / `BSYNC`):** Stopped lowering unpredicated `@PT` `WARPSYNC` and `BSYNC` instructions to `BAR.SYNC 0` (which could deadlock RDNA2 wave32 waves inside divergent control flow), replacing them with safe `MEMBAR.CTA` ordering — fixing post-loading AMDGPU hangs and PS5 kernel panics.
- **Indirect-count draw bounds safety:** Fixed `*IndirectCount` draws to resolve, copy, and capacity-clamp the full `max_draws × stride` indirect argument array instead of a single command, preventing out-of-bounds GPU faults.
- **Ampere GPFIFO & semaphore fixes:** Added 64-bit puller semaphores, Host DMA reduction operations, and MME64 indirect-count handling to eliminate infinite loading-screen GPU stalls.
- **Horizon OS HLE & JIT fixes:** Fixed `audout:u` (`ListAudioOuts`, `ListAudioOutsAuto`, `OpenAudioOut "DeviceOut"`), `auddev:s` bounds checks, `ssl` and `nifm` non-domain IPC, cached `am` event handles, GPU map tombstone compaction, and `A64Jit` inline saturating narrow SIMD (`SQXTUN`/`SQXTN`) instructions.

![](../artwork/tram-line.svg)

## Before installing

Back up each profile’s saves. This is experimental software. Performance and compatibility vary. No games are included. Use only software and additional content you are authorized to run and copy. Packages may combine local content automatically. Mariachii cannot verify purchases.

On a PS5 already configured for homebrew, extract **PPSA99021.zip** and copy the entire `PPSA99021` folder to `/data/homebrew/`. Keep `/data/mariachii/` intact so your saves, profiles, and shader caches stay in place. On a new profile, downloads are enabled by default. Providers can see your IP address and the files requested. An image request can identify a game you have never opened. See [Downloads and local data](../../DOWNLOADS.md).

## Français

### ✨ Alpha 1.3 en un coup d’œil

| Catégorie | Nouveautés principales |
|---|---|
| ⌨️ **Clavier virtuel** | Nouveau **Clavier Jardin** (`swkbd` HLE) intégré au moteur SDF de Mariachii — saisissez noms de personnages, sauvegardes et textes en jeu à la DualSense par-dessus l’image du jeu. |
| 📊 **Overlay enrichi** | Deux thèmes au choix (**Jardin** & **Sol**), taille réglable (**80 %–130 %**), affichage de la **résolution interne en direct**, graphique 120 images et état de compilation des shaders. |
| 🌍 **32 langues & RTL** | Interface d’accueil étendue de **20 à 32 langues** (dont l’arabe, le néerlandais, le danois, le vietnamien, le grec, le français canadien…) avec mise en page **droite-à-gauche (RTL)** complète pour l’arabe. |
| ⚡ **Pipeline 13 cœurs & chargement** | Chevauchement UBO **3 tranches sparse**, réveil anticipé du CPU invité, scan d’indices **AVX2 SIMD**, gestion mémoire directe sécurisée **PS5 Fat/Slim & Pro** et lecture rapide **`lz4b` / Zstd**. |
| 🎨 **Graphismes & vidéo** | **Volumes 3D sparse** natifs, **tessellation matérielle 5 étapes**, tampons texel entiers, relectures GPU→CPU corrigées (ciels noirs), MSAA `0x574`, et moteur vidéo **Host1x NVDEC/VIC**. |
| 🛡️ **Stabilité & correctifs** | Correction du blocage GPU RDNA2 wave32 **`WARPSYNC`/`BSYNC`** (fini les paniques noyau après chargement), bornage **`*IndirectCount`**, sémaphores Ampere 64 bits et services HLE audio/réseau. |

Sauvegardez les données de chaque profil avant l’installation. Copiez le dossier `PPSA99021` extrait dans `/data/homebrew/` sans effacer `/data/mariachii/`. Aucun jeu n’est fourni. Utilisez uniquement des logiciels et contenus que vous êtes autorisé à exécuter et à copier. Les téléchargements sont activés par défaut sur les nouveaux profils. Une demande d’image peut révéler un jeu de votre bibliothèque. Consultez le [guide des données locales](../../DOWNLOADS.md#français).

## Source and credits · Sources et crédits

Download **Mariachii-Source.tar.gz** beside **PPSA99021.zip** for the matching code and relinking instructions. Mariachii uses [FFmpeg](https://ffmpeg.org/), © 2000–2026 the FFmpeg developers, under the [GNU LGPL v2.1 or later](../../LICENSES/LGPL-2.1.txt). Its source and relinking instructions are included in [Mariachii-Source.tar.gz](https://github.com/mihawk-99/PS5_Mariachii/releases/download/01.000.004/Mariachii-Source.tar.gz).

Mariachii is an independent Switch 2 emulator for PS5 and PS5 Pro. Its high-level emulation provides system services without guest firmware, a BIOS or game decryption keys. The CPU translator, kernel, memory manager, parallel renderer, **Jardin Keyboard**, and built-in **PS5_MihawkGen** neural frame generator were built for this project. Special thanks to **[Donas4Ceos](https://github.com/Donas4Ceos)** ([PR #17](https://github.com/mihawk-99/PS5_Mariachii/pull/17)) for contributing the initial `LibraryApplet 0x11` software keyboard support. The shader compiler, texture helpers, video helpers, and related code include work by PS5_Lichii, Eden, the yuzu Emulator Project and other contributors.

The gamepad adapts [PS5 Controller](https://sketchfab.com/3d-models/ps5-controller-b7bb9c5102a04cb0b1966c6d02bad7d6) by [Taohid Animation](https://sketchfab.com/taohidanimation) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), with changes to geometry, materials, markings, articulation and lighting. Mariachii Sans extends Noto Sans Medium under the SIL Open Font License 1.1.

This product includes software developed by the University of California, Berkeley and its contributors. This product includes software developed by the NetBSD Foundation, Inc. and its contributors. This product includes software developed by Chris Provenzano. This product includes software developed by HD Associates, Inc and Jukka Antero Ukkonen.

## Downloads · Téléchargements

- [PPSA99021.zip](https://github.com/mihawk-99/PS5_Mariachii/releases/download/01.000.004/PPSA99021.zip) · PS5 / PS5 Pro
- [Mariachii-Source.tar.gz](https://github.com/mihawk-99/PS5_Mariachii/releases/download/01.000.004/Mariachii-Source.tar.gz) · Complete build source for this ZIP · Sources de cette version
- [SHA256SUMS](https://github.com/mihawk-99/PS5_Mariachii/releases/download/01.000.004/SHA256SUMS) · File checksums · Sommes de contrôle
- [Rebuild and relink · Recompiler et refaire l’édition de liens](../releasing.md) · [Credits · Crédits](../../NOTICE.md) · [Previous release (Alpha 1.2)](alpha-1.2.md)

**— [Mihawk](https://github.com/mihawk-99)** &nbsp; · &nbsp; [@Mihawk9_9](https://x.com/Mihawk9_9)

[GPL v3](../../LICENSE) · Independent of Sony Interactive Entertainment and Nintendo. Projet indépendant sans affiliation à Sony Interactive Entertainment ni à Nintendo.
