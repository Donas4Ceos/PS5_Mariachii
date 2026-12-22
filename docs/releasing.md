# Building the standalone PS5 package

If you downloaded the PS5 ZIP, get **Mariachii-Source.tar.gz** and **SHA256SUMS** from the same release. The source archive contains the project, editable shaders, selected library sources and the scripts used to build that release. It has no dependency on a developer’s checkout, personal profile, saved games or GPU captures.

## Build from a release

Use an x86-64 Linux host and a new directory with no spaces in its path. The build needs Bash, GNU core utilities, Git, tar, gzip, bzip2, xz, unzip, curl, wget, flock, Make, CMake, Meson, Ninja, NASM, pkg-config and Python 3.12 or newer. Install the C and C++ build tools, LLVM with Clang and LLD, compiler-rt, libclc, the LLVM SPIR-V translator, SPIRV-Tools, zlib and Python Mako, PyYAML and packaging. Keep the LLVM components on matching versions.

The reference host uses Clang and LLVM 23.1.5, CMake 4.5.1, Meson 1.12.1 and NASM 3.02. **Install glslangValidator 16.6.0, shaderc glslc 2026.4 and SPIRV-Tools 2026.4 before building.** The standalone build [checks every embedded shader](../gpu/shaders/README.md) against freshly compiled bytes. Other versions may produce different results. See the [component notices](../NOTICE.md) for terms and credits.

1. Put both archives and the checksum file in the same directory. Check the release, extract it and check the source files before editing.

   ```bash
   sha256sum --check SHA256SUMS
   tar -xzf Mariachii-Source.tar.gz
   cd PS5_Mariachii
   sha256sum --check --quiet SOURCE.sha256
   ```

2. Build the platform layer, runtime companion, graphics driver and libraries. The first command installs the open [PS5 Payload SDK v0.45](https://github.com/ps5-payload-dev/sdk/releases/tag/v0.45) inside the extracted directory. For an offline build, put the original [SDK archive](https://github.com/ps5-payload-dev/sdk/releases/download/v0.45/ps5-payload-sdk.zip) at `sources/ps5-payload-sdk.zip` first. The installer checks its SHA-256 digest. All remaining inputs are local.

   ```bash
   export JOBS=4
   ./tools/prepare-source.sh
   ./tools/build-media.sh --prepare
   ./tools/build-media.sh --build
   ```

3. Build the PS5 app and check the ZIP against the staged title, notices and original resources.

   ```bash
   ./tools/build.sh -j"$JOBS"
   python3 -B tools/package_homebrew.py --check
   ```

4. Extract `dist/Mariachii-PS5.zip`. Copy the entire `PPSA99021` directory to `/data/homebrew/` on a console configured for homebrew. Leave the notices and licenses in place. See [Getting started](../README.md#getting-started) for the library and save locations.

The source distribution selects the standalone build by default. It omits the developer listener and private performance profiles. With downloads enabled, each profile sees a notice before Home connects. Press **Circle** to stay offline for everyone or create `/data/mariachii/offline.mode` before startup. See [Downloads and local data](../DOWNLOADS.md).

## Modify and relink

The [release inventory](../tools/release-inputs.tsv) applies to the publisher’s export and pair checks. To build a personal modification, work in an extracted source tree using the commands above. The standalone build generates `build/ps5-public/hexkyz-zstd/zstd.c` from the editable sources in `sources/hexkyz-zstd/`. Modify the inputs and rebuild with `./tools/build.sh`. The sirit compiler sources are in `sources/PS5_Lichii/.cache/cpm/sirit/v1.0.5/`. See [component origins](component-origins.md) for their upstream revisions.

**FFmpeg** is statically linked under the [LGPL v2.1 or later](../LICENSES/LGPL-2.1.txt). Mariachii uses the unmodified FFmpeg 9.0.2 and dav1d 1.5.4 source archives. The [media build script](../tools/build-media.sh) contains the complete configuration. It disables GPL, version 3 and nonfree options by leaving them unset. The generated configuration is in `build/media/ffmpeg-build/config.h` and `build/media/ffmpeg-build/ffbuild/config.mak`.

After `--prepare`, edit `build/media/ffmpeg/` or `build/media/dav1d/`. The following commands rebuild the libraries and link a new application. You may make changes for your own use and reverse engineer the linked program to debug those changes.

```bash
./tools/build-media.sh --build
./tools/build.sh -j4
python3 -B tools/package_homebrew.py --check
```

To supply another compatible installation, use `MARIACHII_FFMPEG_PREFIX=/absolute/path/to/prefix ./tools/build.sh -j4`. That prefix must contain the headers under `include/` and static libavcodec, libavutil, libswscale and libdav1d under `lib/`. Check any changes to the license configuration before sharing your version.

**Graphics and system code** lives in `sources/PS5_Mesa/`, `sources/PS5_PayloadSDK/`, `sources/PS5_Vulkan/` and `sources/PS5_Lichii/`. The latter includes selected library sources under `.cache/cpm/`. The generated `.deps/` directories contain build results. For a clean rebuild with your changes, edit the source in a fresh extraction before step 2. To change a built-in shader, follow the [GLSL regeneration guide](../gpu/shaders/README.md). Update only its array and check the full set before relinking.

### Rebuild the LLVM runtimes

`SOURCE-INPUTS.txt` records the versions. The SDK installer applies the included platform layer to the standard SDK. The reference link uses the SDK’s static libc++, libc++abi and libunwind and four x86-64 compiler-rt objects from the host toolchain. Keep the [LLVM license](../LICENSES/LLVM.txt) and [component notices](../LICENSES/LLVM-runtimes.txt) with binaries.

The archive includes the [upstream SDK recipe](https://github.com/ps5-payload-dev/sdk/blob/a7685ce8e97ce1f8a4f38253a41d54241c9124f1/libcxx.sh) in `sources/PS5_PayloadSDK-base/`. For an offline rebuild, use the local script below. After step 2, you can edit `sources/llvm-project-18.1.8.src/` and `sources/llvm-project-23.1.5.src/compiler-rt/lib/builtins/`. Keep the interface compatible with the SDK headers.

```bash
./tools/build-runtimes.sh
MARIACHII_RUNTIME_PREFIX="$PWD/build/runtimes/install" ./tools/build.sh -j4
python3 -B tools/package_homebrew.py --check
```

The script installs all four libraries under `build/runtimes/install/lib/` and leaves the SDK intact. Check the selected paths in `build/ps5-public/bin/link/llvm-pie.map`. Run `./tools/build.sh` again without the prefix to return to the original libraries. A replacement built with a different compiler or flags can produce a different executable.

## Prepare a release from Git

Keep Mariachii's title ID and content ID stable. Before each release, raise `contentVersion` in [param.json](../platform/ps5/sce_sys/param.json) and commit it. Use the same `NN.NNN.NNN` number as the release tag. This lets the console recognize updates. The development build writes `dist/Mariachii-PS5.zip`. The pair builder names the standalone ZIP `PPSA99021.zip` with a single `PPSA99021/` folder at its root.

Use a reviewed revision of the application, the pinned companion repositories and the library source snapshots listed in [the source exporter](../tools/package_source.py). It reads the application at **HEAD** and the companion repositories at specific commits. Uncommitted work is excluded. The exporter copies selected dependency source files, omits version history, substitutes example machine paths in developer material and rejects compiled objects and captures.

The exporter applies the [shader compiler patch](../shader/config/recompiler.patch) from that same Mariachii revision to PS5_Lichii `e1965a896c635da36e8e59dc4b2bb1f863859ba5` in a temporary Git index. The source archive already contains those changes. For development with a separate, clean PS5_Lichii checkout at that revision, apply the patch once from Mariachii with `git -C ../PS5_Lichii apply "$PWD/shader/config/recompiler.patch"` before building the compiler. If the checkout already has changes, use `git -C ../PS5_Lichii apply --reverse --check "$PWD/shader/config/recompiler.patch"` to check whether they include the patch.

Run this in the development checkout. The exporter includes the original Noto Sans 2.015 Medium, Bold and Black fonts and Noto Sans Arabic UI 2.011 Medium from `/usr/share/fonts/noto/` or the supplied downloads directory. They retain the [SIL Open Font License](../ui/assets/LICENSE-GameDB.txt). The exporter works offline and verifies previously downloaded archives. It uses the existing media, HTTPS and zlib download caches. Supply other archives in the directory passed to `--downloads`. The five standalone port archives are [FriBidi 1.0.18](https://github.com/fribidi/fribidi/releases/download/v1.0.18/fribidi-1.0.18.tar.xz), [bzip2 1.0.8](https://sourceware.org/pub/bzip2/bzip2-1.0.8.tar.gz), [Expat 2.11.0](https://github.com/libexpat/libexpat/releases/download/R_2_11_0/expat-2.11.0.tar.xz), [FreeType 2.14.3](https://download.savannah.gnu.org/releases/freetype/freetype-2.14.3.tar.xz) and [libpng 1.6.59](https://downloads.sourceforge.net/project/libpng/libpng16/1.6.59/libpng-1.6.59.tar.xz).

The **publisher** also needs two original archives in the downloads directory. Keep their names as listed and verify the digests in [standalone_inputs.py](../tools/standalone_inputs.py). The selected sources and licenses travel in the release source archive. People rebuilding the release need neither extra download.

- [sirit-db1f1e8ab5e5c0ffd720f6d18f253978c37fb225.tar.gz](https://codeload.github.com/eden-emulator/sirit/tar.gz/db1f1e8ab5e5c0ffd720f6d18f253978c37fb225)
- [zstd-02a8f10c6f4acfcfba2e31e034fbae9f07938f96.tar.gz](https://codeload.github.com/hexkyz/zstd/tar.gz/02a8f10c6f4acfcfba2e31e034fbae9f07938f96)

For the **export only**, put [llvm-project-18.1.8.src.tar.xz](https://github.com/llvm/llvm-project/releases/download/llvmorg-18.1.8/llvm-project-18.1.8.src.tar.xz) and [llvm-project-23.1.5.src.tar.xz](https://github.com/llvm/llvm-project/releases/download/llvmorg-23.1.5/llvm-project-23.1.5.src.tar.xz) in that directory. The [selection script](../tools/runtime_sources.py) checks both archive hashes and the selected files. Recipients of the resulting source package already have the selected runtime sources.

```bash
python3 -B tools/test_package_source.py
python3 -B tools/package_source.py --downloads .deps/downloads
```

The [pair builder](../tools/package_release.py) checks the source against the publisher’s [inventory](../tools/release-inputs.tsv), verifies restored notices, builds in a fresh directory, and validates the link map, runtime inputs, media configuration and matching ZIP. The inventory covers packaged media, source dependencies, licenses, translations, shader sources and the project path list. Review each reported difference before updating the inventory in a new commit. The [origin guide](component-origins.md) describes the procedure.

The builder writes the ZIP, matching source and `SHA256SUMS` together to a new directory. Use only a trusted source archive, since the build runs its scripts.

```bash
python3 -B tools/package_release.py dist/Mariachii-Source.tar.gz dist/release
(cd dist/release && sha256sum --check SHA256SUMS)
```

To reuse an offline SDK download add `--sdk-archive /path/to/ps5-payload-sdk.zip`. Neither command publishes anything. Choose new paths for subsequent builds to preserve previous releases.

Before distribution, check the following.

- For [ProsperoStore](https://github.com/darkxex/ps5-homebrew-catalog/blob/main/docs/submitting.md), use the tagged ZIP, its lowercase SHA-256 digest and the tagged [512 px icon](../platform/ps5/sce_sys/icon0.png). Choose `app` and `emulators`. Start the release notes with short feature bullets. Publish a fresh version for each update and leave listed files unchanged.
- Test the extracted build, a modified-library relink and the actual package on compatible hardware. Record the version and any changes. Confirm the public build ignores developer screen and input recording flags. Keep developer ZIPs separate.
- Check the final link map in `build/ps5-public/bin/link/llvm-pie.map` against [NOTICE.md](../NOTICE.md). Keep upstream copyrights and license texts. Include any changed source, scripts and configuration in the corresponding archive.
- When updating dependencies, review each file’s history, license and any local modifications. The [credit ledger](../LICENSES/Lichii-history.txt) maps original notices to source paths. The exporter restores those lines in the selected dependency snapshot, without changing companion checkouts. It omits unused VPE22 ASIC, RKNPU and RPC service headers.
- Describe automatic requests and how to start offline on every download page. Provide a direct link to [the English and French guide](../DOWNLOADS.md) before first launch.
- Keep the advertising acknowledgments from [NOTICE.md](../NOTICE.md) with feature announcements and download pages. The [Alpha 1.1 notes](releases/alpha-1.1.md) carry all four. When a store limits descriptions, check that its release notes retain the credits and source directions before listing.
- Confirm permission for each asset and each online service used by your release. Confirm rights to any third-party material shown in promotional media separately. Keep user files, downloads, captures and signing material private.
- Place **Mariachii-Source.tar.gz** beside **PPSA99021.zip** on the same download page, at no extra charge, and maintain access for as long as required by [GPLv3 section 6](https://opensource.org/license/gpl-3-0). Link the actual matching archive. A Git snapshot of this repository alone omits required dependencies.
- Keep the [FFmpeg credit](https://ffmpeg.org/legal.html) prominent on the download page. For example, add “Mariachii uses [FFmpeg](https://ffmpeg.org/) under the [GNU LGPL v2.1 or later](https://opensource.org/license/lgpl-2-1). Its source and relinking instructions are included in Mariachii-Source.tar.gz.” Link the file name to that release’s archive.
