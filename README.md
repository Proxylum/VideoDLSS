# dlss-video

Offline DLSS video pipeline for Windows + NVIDIA RTX: a video file goes through
`decode → depth / motion vectors → upscale (DLSS SR; Real-ESRGAN via TensorRT; RealBasicVSR via a PyTorch worker; NIS / bicubic) → tonemap → DLSS 5 Neural
Rendering → DLSS Frame Generation → encode`, every intermediate **pass** (depth, motion
vectors, masks, colour stages) can be exported, imported and inspected in a viewport.

Version **0.4.0** ([CHANGELOG.md](CHANGELOG.md)): stages 0–9 are done — stage 9 is the operator UI
([docs/plans/09-ui-ux.md](docs/plans/09-ui-ux.md): start page, project screen, processing page, «До | После», pass fingerprints
and versions); release procedure in [docs/release.md](docs/release.md). Stage 8 — release (see [docs/plans/08-release.md](docs/plans/08-release.md); earlier:
[00-skeleton](docs/plans/00-skeleton.md), [01-passes](docs/plans/01-passes.md), [02-depth](docs/plans/02-depth.md),
[03-motion-vectors](docs/plans/03-motion-vectors.md), [04-viewport](docs/plans/04-viewport.md),
[05-upscale](docs/plans/05-upscale.md), [06-nr](docs/plans/06-nr.md), [07-fg](docs/plans/07-fg.md)). `dlssvid process` runs the
whole pipeline over the pass cache (scenes → depth → flow → upscale → nr → fg, complete passes are reused) and encodes the result
with the source audio; `dlssvid bench` prints ms/frame per stage; golden tests (`dlssvid_golden_tests`) check the pipeline
against stored reference frames, also on an installed copy; the package is built with CPack ([docs/release.md](docs/release.md)),
CI runs on a self-hosted RTX runner ([docs/ci.md](docs/ci.md)). Stage 7: `dlssvid fg` doubles (x2..x4) the frame rate into
`color_fg`: DLSS Frame Generation through the NGX API of the DLSS SDK (no swapchain, no Streamline — the current frame,
`depth_dlss` and `mv_dlss` go in as textures, the interpolated frame comes out), RIFE 4.9 through TensorRT as the
baseline, and a naive blend; the generated frames are scored against ground truth (a half-rate clip) in
[docs/benchmarks.md](docs/benchmarks.md). Stage 6: `dlssvid nr` runs DLSS 5 Neural Rendering (NGX Feature 18 through the
user-supplied `nvngx_dlssnr.dll`, patched for RTX 20/30/40 with `dlssvid nr-patch` / the GUI button) over `color_sr`
with depth / motion-vector guides and masks into `color_nr`, after a tonemap step; `dlssvid nr --check` prints the
GPU / driver / DLL / CreateFeature(18) diagnostics ([docs/dll-setup.md](docs/dll-setup.md)); verified on an RTX 4070 Ti SUPER
(driver 616.92, patched DLL): ~16 ms per 1440p frame on the GPU ([docs/benchmarks.md](docs/benchmarks.md)). Stage 5: `dlssvid upscale`
produces the `color_sr` pass through one `IUpscaler` interface: DLSS Super Resolution over NGX (with the jitter
emulation of ТЗ §3) as the default, open-source models through TensorRT (`trt`: Real-ESRGAN x2plus by default, the compact
general-x4v3 and x4plus; one ONNX per model with dynamic size, one engine per tile, tiles with 16 px of context — TASK-0022),
RealBasicVSR through the PyTorch worker `sr_worker/` (`worker`: temporal propagation over windows of frames, the temporally
consistent option — TASK-0023),
NVIDIA Image Scaling (always available, WARP-capable, the fallback) and a bicubic baseline (the RTX VSR stub was removed on
2026-09-24: the RTX Video SDK needs an NVIDIA developer account). `dlssvid compare` measures PSNR/SSIM for the A/B of
[docs/benchmarks.md](docs/benchmarks.md). Stage 4: `dlssvid-gui` is a Qt 6.8 shell around a D3D12 viewport
that shows the source video and every pass folder in single / overlay / 2x2 modes with colour maps, motion-vector
and mask displays, a wipe, a pixel probe and a timeline; the viewport state lives in a project file
(`*.dlssvid.json`) and everything the GUI shows can be rendered from the CLI (`dlssvid render`).
`dlssvid flow` estimates `mv_raw` (forward flow) with the NVIDIA Optical Flow Accelerator fed straight from NVDEC
frames, or with SEA-RAFT through TensorRT, converts to `mv_dlss` (backward, occlusions resolved with depth) and
reports the warp-PSNR test; `dlssvid depth` (stage 2) gives `depth_raw` / `depth_dlss` with Depth Anything 3 or Video
Depth Anything through TensorRT or the PyTorch worker, now with motion-compensated TAE (`--mv-dir`). Stage 1 gave
passes as file sequences + `manifest.json` and the raw ↔ DLSS conventions ([docs/conventions.md](docs/conventions.md)).

## Demo

Four short 480p clips through the whole pipeline — `dlssvid process -i in_480p.mp4 -o after.mp4 --scale 2`: depth →
motion vectors → **DLSS Super Resolution ×2** → **DLSS Neural Rendering** → **DLSS Frame Generation ×2** → encode. Each GIF
shows one region at 1:1 of the result: on the left the 480p input as a video player would display it (bicubic ×2), on the
right the result. The clips are public-domain films and a CC BY recording of an open-source game; credits, cut points and the
script that makes these files (`scripts/readme_media.py`) are in [docs/media/README.md](docs/media/README.md). GIFs are
256-colour approximations of the MP4 results.

**Steamboat Willie (1928)** — the whistling at the wheel, 576×480 → 1152×960

![Steamboat Willie: 480p input vs DLSS SR x2 + Neural Rendering](docs/media/willie_before_after.gif)

**Popeye the Sailor Meets Sindbad the Sailor (1936)** — cel animation, 640×480 → 1280×960

![Popeye: 480p input vs DLSS SR x2 + Neural Rendering](docs/media/popeye_before_after.gif)

**The Gold Rush (1925)** — Chaplin's dance of the bread rolls, live action, 640×480 → 1280×960

![The Gold Rush: 480p input vs DLSS SR x2 + Neural Rendering](docs/media/chaplin_before_after.gif)

**SuperTuxKart** — gameplay of the open-source kart game, 854×480 → 1708×960

![SuperTuxKart: 480p input vs DLSS SR x2 + Neural Rendering](docs/media/stk_before_after.gif)

### The passes

What every stage produces, as the viewport shows it (`dlssvid render`). The 2×2 grid on the SuperTuxKart clip at the source
resolution: the source, the depth pass (`depth_dlss`, Depth Anything 3, viridis colour map), the forward flow (`mv_raw`, HSV:
hue = direction, saturation = magnitude) and the result after SR + NR.

![Source, depth, motion vectors and the result in the viewport grid](docs/media/stk_passes_grid.gif)

| Pass | What it is |
|---|---|
| ![depth](docs/media/stk_depth.gif) | **Depth** (`dlssvid depth`): per-frame metric depth from Depth Anything 3 through TensorRT, temporally aligned (scale over a centred ±8-frame window, `--stabilize`); it guides DLSS SR, NR and FG; the raw ↔ DLSS conversion is described in [docs/conventions.md](docs/conventions.md). |
| ![motion vectors](docs/media/stk_mv.gif) | **Motion vectors** (`dlssvid flow`): forward flow from the NVIDIA Optical Flow Accelerator (or SEA-RAFT), converted to the backward DLSS convention (`mv_dlss`, drawn as arrows) with occlusions resolved by depth. |
| ![neural rendering](docs/media/chaplin_nr.gif) | **Neural Rendering** (`dlssvid nr`): the same region of the Chaplin clip after DLSS SR (`color_sr`) and after DLSS 5 Neural Rendering (`color_nr`, intensity 1.0) — micro-contrast and texture on skin and fabric on top of the upscaled frame. |
| ![frame generation](docs/media/stk_fg.gif) | **Frame Generation** (`dlssvid fg`): consecutive frames of `color_fg` at a quarter of the speed; every other frame (orange border) is generated by DLSS FG between two source frames. |

## Contents

- [Demo](#demo)
- [Quick start (binary package)](#quick-start-binary-package)
- [Requirements](#requirements)
- [Install](#install)
- [NVIDIA runtimes](#nvidia-runtimes)
- [Models](#models)
- [Build from source](#build-from-source)
- [Use](#use)
- [Layout](#layout)
- [Tests](#tests)
- [Licences and third-party components](#licences-and-third-party-components)

## Quick start (binary package)

1. Download `dlss-video-<version>-win64.zip` from the [releases page](https://github.com/Proxylum/VideoDLSS/releases) (or build it yourself: `scripts\package.cmd`,
   [Build from source](#build-from-source)) and unzip it into a folder you can write to — not `Program Files`: models
   and TensorRT engines are cached next to the executables (`models\cache\`, or wherever `DLSSVID_MODELS_DIR` points).
2. Install the [NVIDIA runtimes](#nvidia-runtimes): the NVIDIA driver and the CUDA 12 runtime (`cudart64_12.dll`, from the
   CUDA Toolkit 12.x installer) — every executable of the package imports both and does not start without them —, TensorRT
   10.16 for the neural stages (depth, motion vectors, Real-ESRGAN, RIFE), the DLSS DLLs in `bin\nvidia\` for DLSS Super
   Resolution, Frame Generation and Neural Rendering.
3. Create the Python environment ([Install → Python environment](#python-environment)): it exports the models to
   ONNX on first use and runs the PyTorch workers (RealBasicVSR, the depth reference path).
4. [Models](#models) download themselves on first use (`dlssvid models list` shows what is already there).
5. Check the machine and go:

```bat
bin\dlssvid.exe info clip.mp4                         :: streams, GPU, NVENC encoders, TensorRT
bin\dlssvid.exe nr --check                            :: Neural Rendering: driver >= 616.56, DLL, CreateFeature(18)
bin\dlssvid.exe fg --check                            :: Frame Generation: DLL, MultiFrameCountMax
bin\dlssvid-gui.exe                                   :: drop a video on the start page, «Обработать», «До | После»
bin\dlssvid.exe process -i clip.mp4 -o result.mp4     :: depth -> flow -> upscale x2 -> nr -> fg x2 -> encode (+ audio)
```

The executables (`dlssvid`, `dlssvid-gui`, the tests) import `nvcuda.dll`, which comes with the NVIDIA driver, and
`cudart64_12.dll`, the CUDA 12 runtime: without the NVIDIA driver, or without `cudart64_12.dll` on `PATH` or in `bin\`
(this package does not bundle it — the CUDA Toolkit 12.x installer or the full package does), Windows does not start them at
all. On a machine with the driver, the D3D12 software adapter (`--warp`) runs the non-NVIDIA backends: NIS / bicubic upscale,
the blend frame generator, the stub depth / NR backends — except for AV1 videos, which only NVDEC decodes in this build (see
«AV1 sources decode on the GPU» below).

## Requirements

### To run

| Component | Needed for | Notes |
|---|---|---|
| Windows 10/11 x64 | everything | the pipeline is D3D12 + CUDA, Windows only; paths with non-ASCII letters (Cyrillic and others) need Windows 10 version 1903 or newer |
| NVIDIA GPU | DLSS SR and NIS: RTX 20 and newer · DLSS Frame Generation: RTX 40 and newer (x3/x4 on RTX 50) · Neural Rendering: RTX 50 with the official DLL, RTX 20/30/40 with a patched copy · TensorRT models (depth, flow, Real-ESRGAN, RIFE): RTX 20 and newer | engines are built for your GPU on first use; the WARP software adapter (`--warp`, on a machine with the NVIDIA driver) runs the non-NVIDIA backends only |
| NVIDIA driver | starting any executable at all (they import its `nvcuda.dll`); ≥ 616.56 for Neural Rendering, any recent driver for the rest | `nvofapi64.dll` (Optical Flow) and NVDEC / NVENC come with the driver |
| A GPU whose NVDEC decodes AV1 | AV1 sources and results (8 / 10-bit 4:2:0): this build has no software AV1 decoder | for example, GeForce RTX 30 series and newer; `dlssvid info <file>` says whether this one does |
| CUDA 12 runtime (`cudart64_12.dll`) | starting any executable at all (they import it); NVDEC frames on the GPU, TensorRT | from the CUDA Toolkit 12.x installer (on `PATH`) or bundled in the full package; the regular package does not have it |
| TensorRT 10.16 runtime (`nvinfer_10.dll`, `nvonnxparser_10.dll`, `nvinfer_plugin_10.dll`, builder resources) | depth (DA3, VDA), SEA-RAFT flow, Real-ESRGAN, RIFE | the pip package `tensorrt-cu12==10.16.1.11` in the Python environment is found by itself; or `DLSSVID_TENSORRT_DIR`; or `bin\tensorrt\` of the full package |
| Python 3.12 + the venv of `models\export\requirements.txt` (PyTorch cu126) | ONNX export of every model on first use, `depth_worker` (DA3 / VDA in PyTorch), `sr_worker` (RealBasicVSR), `nr-patch` | found at `models\export\.venv\Scripts\python.exe` or `DLSSVID_PYTHON` |
| Disk | models and engines: ~5 GB of ONNX plus TensorRT engines per GPU; passes: EXR sequences, GBs per minute of 4K | `DLSSVID_MODELS_DIR` moves the cache; the passes folder is chosen per project |

### To build from source

| Component | Version | Notes |
|---|---|---|
| Windows | 10/11 x64 | |
| Visual Studio 2022 or newer | MSVC 14.4x+, Windows SDK 10.0.22621+ | Desktop C++ workload (includes Ninja). Use the same VS instance that vcpkg picks (the newest one) — mixing toolsets breaks linking |
| CMake | ≥ 3.28 | |
| vcpkg | any 2026 checkout | `VCPKG_ROOT` must be set; manifest mode, baseline pinned in `vcpkg.json` |
| CUDA Toolkit | 12.x | `CUDA_PATH_V12_4` (or pass `-DCUDAToolkit_ROOT`); optional — without it the build has no CUDA interop and no TensorRT backends |
| TensorRT | 10.16 headers (`TENSORRT_ROOT`, e.g. a checkout of [NVIDIA/TensorRT](https://github.com/NVIDIA/TensorRT) tag v10.16) | DLLs come from the `tensorrt-cu12` pip package in the venv and are loaded at runtime — no import libraries |
| Optical Flow SDK | headers (`NV_OPTICAL_FLOW_SDK_ROOT`, a checkout of [NVIDIA/NVIDIAOpticalFlowSDK](https://github.com/NVIDIA/NVIDIAOpticalFlowSDK)) | `nvofapi64.dll` ships with the driver (API 5.0); the public headers are API 2.0 and stay compatible |
| DLSS SDK | clone of [NVIDIA/DLSS](https://github.com/NVIDIA/DLSS) (`DLSS_SDK_ROOT`): NGX headers, `nvsdk_ngx_d.lib`, `nvngx_dlss.dll` | DLSS SR, NR and FG (`DLSSVID_WITH_DLSS`, default ON when found). The build copies `nvngx_dlss.dll` / `nvngx_dlssg.dll` into `build\<preset>\bin\nvidia\` for development |
| Qt | 6.8 (msvc2022_64), `QT_ROOT` = `.../Qt/6.8.x/msvc2022_64` | GUI only (`DLSSVID_BUILD_APP`, default ON; skipped with a warning when Qt is not found). `windeployqt` copies the runtime next to the executables |
| DXC | vcpkg `directx-dxc` (automatic) | the viewport shaders are compiled at build time into headers (SM 6.0, runs on WARP) |
| Python | 3.12 | the same venv as above (`models/export/README.md`); also used by the tests that need numpy |

No NVIDIA binaries or model weights are committed to this repository; the environment variables are listed in
[docs/dll-setup.md](docs/dll-setup.md).

## Install

### Binary package

`dlss-video-<version>-win64.zip` (what CI builds, [docs/release.md](docs/release.md)) unpacks to:

```
dlss-video-<version>-win64/
  bin/                  dlssvid.exe, dlssvid-gui.exe, dlssvid_golden_tests.exe, the vcpkg DLLs (FFmpeg, OpenEXR, PNG, TIFF, spdlog),
                        Qt 6 (Qt6*.dll, platforms/, imageformats/, ...), dxcompiler.dll, dxil.dll, nvngx.dll_dlssvid.dll (the NR forwarder)
  bin/nvidia/           README.md — your NVIDIA DLLs go here (nvngx_dlss.dll, nvngx_dlssg.dll, nvngx_dlssnr.dll)
  models/registry.json  the model registry; models/export/ — the ONNX export scripts and requirements.txt (make the venv here)
  depth_worker/         PyTorch depth backends (DA3, VDA) behind a JSON-lines protocol
  sr_worker/            PyTorch video super-resolution (RealBasicVSR)
  tests/golden/         data of the golden tests (expected.json, ref/) — run them on the installed copy
  docs/, README.md, CHANGELOG.md, LICENSE
```

Not inside, on purpose: NVIDIA binaries (`nvngx_*.dll`, TensorRT, cudart), model weights and ONNX files, TensorRT
engines — see the next two sections. Without `cudart64_12.dll` (the CUDA Toolkit 12.x on `PATH`) the executables of this
package do not start. `scripts\package.cmd full` builds a self-contained package (TensorRT runtime,
`cudart64_12.dll`, the ONNX models: several GB) for machines without CUDA / TensorRT / Python; it is not published.

1. Unzip into a writable folder (models and engines are cached in `models\cache\` next to `registry.json`; set
   `DLSSVID_MODELS_DIR` to keep them elsewhere). Paths longer than 260 characters are fine (`\\?\`).
2. [NVIDIA runtimes](#nvidia-runtimes): the NVIDIA driver and the CUDA 12 runtime on `PATH` (the executables do not start
   without them), TensorRT on `PATH` / in the venv, the DLSS DLLs in `bin\nvidia\`.
3. The [Python environment](#python-environment).
4. `bin\dlssvid.exe info clip.mp4` (streams, GPU, encoders, TensorRT), `bin\dlssvid.exe nr --check`, `bin\dlssvid.exe fg --check`.
5. Optional: the golden tests against the installed copy ([docs/release.md](docs/release.md)):

```bat
set DLSSVID_CLI=C:\dlss-video\bin\dlssvid.exe
set DLSSVID_GOLDEN_DIR=C:\dlss-video\tests\golden
C:\dlss-video\bin\dlssvid_golden_tests.exe "[golden]~[gpu]"   :: deterministic part (WARP); drop the filter for the GPU backends
```

### Python environment

One virtual environment serves the ONNX export, `depth_worker`, `sr_worker` and `nr-patch`. Make it inside
`models\export\` (the executables look there first; `DLSSVID_PYTHON` overrides):

```bat
cd models\export
python -m venv .venv
.venv\Scripts\pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
.venv\Scripts\pip install -r requirements.txt
```

`requirements.txt` pins `tensorrt-cu12==10.16.1.11`, so the TensorRT runtime DLLs land in the venv and the executables
find them there. Two depth models need their upstream code next to the venv: DA3 —
`pip install --no-deps -e <clone of ByteDance-Seed/Depth-Anything-3>`, VDA — a plain checkout of
`DepthAnything/Video-Depth-Anything` in `VDA_REPO` ([models/export/README.md](models/export/README.md)).

## NVIDIA runtimes

The application never redistributes NVIDIA binaries; every file below comes from NVIDIA under its own licence
(the DLSS SDK EULA for the SDK DLLs, the CUDA and TensorRT EULAs for the runtimes). Details and troubleshooting:
[docs/dll-setup.md](docs/dll-setup.md).

| Component | Where to get it | Where it goes | Used by |
|---|---|---|---|
| `cudart64_12.dll` (CUDA 12 runtime) | [CUDA Toolkit 12.x](https://developer.nvidia.com/cuda-downloads) — the installer puts it on `PATH` | `PATH`, or `bin\` (the full package bundles it) | every executable, to start at all (imported); NVDEC frames staying on the GPU, TensorRT |
| TensorRT 10.16: `nvinfer_10.dll`, `nvonnxparser_10.dll`, `nvinfer_plugin_10.dll`, `nvinfer_builder_resource_*.dll` | `pip install tensorrt-cu12==10.16.1.11` (part of `requirements.txt`) or the [TensorRT](https://developer.nvidia.com/tensorrt) zip | the venv (found automatically), or `DLSSVID_TENSORRT_DIR`, or `bin\tensorrt\` | depth (`depth --backend da3|vda`), SEA-RAFT (`flow --backend searaft`), Real-ESRGAN (`upscale --backend trt`), RIFE (`fg --backend rife`) |
| `nvngx_dlss.dll` | [NVIDIA/DLSS](https://github.com/NVIDIA/DLSS) → `lib/Windows_x86_64/rel/` | `bin\nvidia\` | DLSS Super Resolution (`upscale --backend dlss`, the default) |
| `nvngx_dlssg.dll` | the same DLSS SDK folder | `bin\nvidia\` | DLSS Frame Generation (`fg`, RTX 40 and newer) |
| `nvngx_dlssnr.dll` | your own copy from a driver or game with DLSS 5 — RTX 50: as is; RTX 20/30/40: patched on your machine with `dlssvid nr-patch` ([dlssnr-patcher](https://github.com/dev-camo/dlssnr-patcher) + the `ptxas` / `fatbinary` / `cuobjdump` tools of CUDA Toolkit 13.3) | `bin\nvidia\` (the patch leaves a sidecar `nvngx_dlssnr.dll.patch.json`) | Neural Rendering (`nr`; the GUI has a «Пропатчить DLL…» button) |
| `nvofapi64.dll` | ships with the driver | nothing to do | Optical Flow Accelerator (`flow --backend ofa`) |
| NVDEC / NVENC | ship with the driver | nothing to do | `--hwaccel cuda` decoding, every AV1 source (no software AV1 decoder in this build), `h264_nvenc` / `hevc_nvenc` / `av1_nvenc` encoding (10-bit HEVC Main 10 / 4:4:4 and AV1 on RTX 40 and newer) |

`DLSSVID_NVIDIA_DLL_DIR` or `--dll-dir` points at another folder of DLSS DLLs; `bin\dlssvid.exe nr --check` and
`fg --check` print which file was found, its SHA-256 and whether the feature can be created on this GPU / driver.

## Models

Weights are not in the repository. [models/registry.json](models/registry.json) lists every model with its stage,
source, licence, download location and parameters; the files land in `models\cache\` (git-ignored;
`DLSSVID_MODELS_DIR` moves the whole folder).

```bat
bin\dlssvid.exe models list                            :: what the registry knows and what is already cached
bin\dlssvid.exe models fetch realesrgan-x2plus         :: models with a plain download URL (Real-ESRGAN): download + sha256 check
models\export\.venv\Scripts\python models\export\fetch.py da3metric-large sea-raft-spring-m   :: HuggingFace models (needs the venv)
models\export\.venv\Scripts\python models\export\fetch.py --all
```

Nothing has to be fetched in advance: the first run of a stage downloads its model, exports the ONNX for the input
geometry (`models\export\export_*.py`, through the venv) and builds the TensorRT engine for your GPU — DA3 ≈ 2 min,
VDA Small ≈ 4 min, Base ≈ 6 min, Large ≈ 11–14 min (≈ 20 GB of RAM for the export, up to 14 GB of VRAM while building),
SEA-RAFT ≈ 2.5 min, Real-ESRGAN ≈ 1 min per tile size; the engines are cached next to the ONNX and rebuilt
only for another GPU or TensorRT version. RealBasicVSR is downloaded by `sr_worker` on first use.

| Model (registry id) | Stage, backend | Source | Licence |
|---|---|---|---|
| Depth Anything 3 metric / mono large (`da3metric-large`, `da3mono-large`) | depth, `da3` | HuggingFace `depth-anything/DA3METRIC-LARGE`, `DA3MONO-LARGE` | Apache-2.0 |
| Metric Video Depth Anything Small (`metric-vda-small`, the default of `vda`; relative `vda-small`) | depth, `vda` / `worker:vda` | HuggingFace `depth-anything/Metric-Video-Depth-Anything-Small` | Apache-2.0 |
| Metric Video Depth Anything Base (`metric-vda-base`) | depth, `vda` / `worker:vda` — «Глубина → VDA → Модель» in the GUI, `--model` in the CLI | HuggingFace `depth-anything/Metric-Video-Depth-Anything-Base`, revision and sha256 pinned | CC-BY-NC-4.0 — non-commercial only |
| Metric Video Depth Anything Large (`metric-vda-large`) | depth, `vda` / `worker:vda`, chosen the same way; window 32: ≈ 10 GB of VRAM at 1080p | HuggingFace `depth-anything/Metric-Video-Depth-Anything-Large`, revision and sha256 pinned | CC-BY-NC-4.0 — non-commercial only |
| SEA-RAFT Spring-M / S (`sea-raft-spring-m`, `-s`) | flow, `searaft` | HuggingFace mirror of the official weights | BSD-3-Clause code; confirm the weights' terms before commercial use |
| RIFE 4.9 / 4.8 / 4.7 (`rife49`, …) | frame generation, `rife` (the baseline) | ONNX export by yuvraj108c (ComfyUI-Rife-Tensorrt) | MIT |
| Real-ESRGAN x2plus, x4plus, general-x4v3 (`realesrgan-x2plus`, …) | upscale, `trt` | GitHub releases of xinntao/Real-ESRGAN, sha256-pinned | BSD-3-Clause |
| RealBasicVSR (`realbasicvsr`) | upscale, `worker` (temporally consistent) | HuggingFace mirror `akhaliq/RealBasicVSR_x4` of the official checkpoint, sha256-pinned | Apache-2.0 |

DLSS Super Resolution, Frame Generation and Neural Rendering need no model files: their networks live inside the
NVIDIA DLLs above.

## Build from source

```bat
:: Developer Command Prompt for VS 2022 (or call vcvars64.bat), with VCPKG_ROOT set
cmake --preset release
cmake --build --preset release
ctest --preset release
```

`scripts\build.cmd [debug|release]` does the three steps and sets up the MSVC environment itself.
The first configure builds FFmpeg and friends through vcpkg (10–30 minutes); results are cached
in `%LOCALAPPDATA%\vcpkg\archives`. The executables land in `build\release\bin\` with the Qt runtime deployed
next to them; put the DLSS DLLs into `build\release\bin\nvidia\` (the build copies `nvngx_dlss.dll` and
`nvngx_dlssg.dll` there when `DLSS_SDK_ROOT` is set). The package: `scripts\package.cmd` → `build\release\dlss-video-<version>-win64.zip`
(and an NSIS installer when `makensis` is on `PATH`); `scripts\package.cmd full` adds the TensorRT runtime, `cudart64_12.dll`
and the ONNX models from `models\cache\`. Release steps: [docs/release.md](docs/release.md); CI: [docs/ci.md](docs/ci.md).

## Use

```bat
build\release\bin\dlssvid info input.mp4
build\release\bin\dlssvid process --passthrough -i input.mp4 -o output.mp4 --codec hevc_nvenc
build\release\bin\dlssvid process --passthrough -i input.mp4 -o output.mkv --codec ffv1   :: lossless
```

`--hwaccel cuda` decodes with NVDEC; `--warp` runs on the D3D12 software adapter (tests, CI) — the executables still need the
NVIDIA driver and `cudart64_12.dll` to start.

**AV1 sources decode on the GPU.** This build of FFmpeg has no software AV1 decoder, so an AV1 video (phones, OBS, YouTube,
an `av1_nvenc` result) is always decoded by NVDEC — in the viewport, the stages, `process` and the passthrough, whatever
`--hwaccel` says. This build decodes AV1 only as 8 or 10-bit 4:2:0, on GPUs whose NVDEC has an AV1 decoder (for example,
GeForce RTX 30 series and newer; the driver is asked, the series is only an example). `dlssvid info` prints how a file
decodes (`decode:` line). The sample layout is checked from the file; the driver is asked (a definite answer once per process: CUDA, NVDEC, AV1 at that
depth, the frame size limits). A file this machine cannot decode is refused with the reason before the work starts —
`process` before its stages, a stage command before its model (`nr` reading its colour from `color_sr` from a frame past 0
decodes no video and is not refused), the GUI instead of the plan with «Обработать», Ctrl+Enter, the preview and the stage
runs off, the viewport cell reads «· не декодируется» (its tooltip says why), no proxy is built (`proxy --check` says so and
names a proxy built earlier, which stays in use), `render` and `render --bench` refuse with the reason when none of the requested
sources gives a frame (a refused source beside others is an empty cell, the reason in the log). A file whose sample layout the probe did not learn is checked on its first frame, once the decoder has learned it, as
above (a layout, a size, NVDEC not starting; a driver that could not be asked for a CUDA error is a start failure, as below). The GUI stops the runs as soon as its viewport or the background proxy build met such a
refusal (and remembers it while the file is the same, until it is closed); so is NVDEC refusing a later frame - `process` then
fails after the work started. A part of the video in other parameters (a new sequence header: size, bit depth) is checked
against the GPU as the file was: a part it does not take is refused with that reason (the GUI says it is a part of the video);
a part it takes gets an NVDEC decoder of its own (FFmpeg 7.1.1 would go on with the first part's, made for its size and depth),
and NVDEC refusing it is judged as for the file (on that decoder's first frame, a start failure as below). Frames smaller than
their sequence's declared maximum (a frame size override, a resize within one sequence) are refused: FFmpeg 7.1.1's NVDEC hands them
out at the maximum's size, a lower one also with its colours read from the wrong place (a narrower one of the full height is refused
out of caution - not seen on a GPU). Frames of an odd height are refused: their colours come a row off. An odd width is decoded: the frame NVDEC hands
out one column wider (its surface) is cut to the video's own size. With `--hwaccel cuda`, any codec of an odd width has no on-GPU
frames (the host path, OFA through ABGR), and one with a software decoder and an odd height (VP9 1920x803, H.264 320x191) decodes in software: NVDEC gives its colours wrong
(not HEVC 4:4:4 - of an odd height it stays on NVDEC, which gives it right)
(`dlssvid info` says so in its `decode:` line). `dlssvid scenes` re-derives the cuts from stored scores (or writes the pass off with
`--threshold 0`) also where the video does not decode here; it refuses only when it would decode. A gray (monochrome) AV1 is refused also when the probe
did not learn its layout or it starts in a later part. A driver too old for
FFmpeg's NVDEC is reported as the driver's video decoder being unavailable («nvcuvid.dll could not be loaded»; the GUI says to
reinstall or update the driver). NVDEC or its CUDA device failing to start
(out of GPU memory, a driver error; also a driver that could not be asked for such an error) is no verdict on the video: the
viewport cell reads «· видеокарта не начала декодировать», and those frames are asked for again on the next jump or step, when
other sources are shown, when a frame of that video decodes, and when the task is over (not on a pan, a zoom or the wipe); `process` and `render` report the failure. A scrubbing proxy built earlier still shows
such a source (one copied from another PC is used when the source kept its file times). The GUI's viewport decodes an AV1
video on NVDEC in its own process; while any task of its queue waits or runs (processing, a stage run alone, a pass export, an
NR preview) or a stage check is going on, it does not keep that decoder between frames and loads no frame of an AV1 video it decodes without a
proxy ahead: playing it then shows about a frame every 2 s (a frame not decoded in time is skipped), steps and scrubbing are slower; a
scrubbing proxy, or the end of the task, lifts it. A recent project's thumbnail that NVDEC could not decode now is made again the next time the start page is rebuilt. The decoder is CUDA device 0, as FFmpeg's NVDEC takes it: on a PC with several GPUs it may not be the one the stages
run on. `DLSSVID_FAKE_NVDEC_AV1=no-cuda|no-nvdec|no-av1|first-frame|query-fails|start-fails|device-fails|later-frame` stands in for the driver's answer
(tests, reproducing a support case).

**HDR and wide-gamut sources are recognised** (TASK-0078, the first step of HDR support): `dlssvid info` prints a `colour:`
line - the class (HDR PQ, HDR HLG, wide gamut SDR, log curve, SDR; for an IPT base «Dolby Vision IPT base», or «Dolby Vision,
taken for an IPT base» when the base is one FFmpeg 7.1.1 does not know - a reserved compatibility, a profile without a base, or an RPU of
an unknown profile without a record - and no matrix nor transfer is said; a record of compatibility 0 for a profile that has a base names
none and the class follows the tags) and each tag with the layer it was read from (`container`: MP4 /
MOV `colr`, Matroska Colour; `stream`: the codec parameters - an HEVC / H.264 VUI, an AV1 sequence header; `frame`: the first
frame where it differs - a ProRes frame header, an HEVC alternative transfer SEI that turns BT.2020 into HLG) - and, when present,
`mastering:`, `light level:` (MaxCLL / MaxFALL), `ambient:`, `dolby vision:` (profile, level, the base layer's compatibility:
an HDR10, SDR or HLG base keeps its picture and loses the RPU in every output; an IPT base - profiles 1, 3, 5 and 10.0, or the matrix ipt-c2 - is not
supported: its colours are wrong without the RPU) and `hdr10+:` lines, and notes (BT.2020 assumed for an untagged PQ / HLG, a transfer not converted, layers that disagree).
The GUI's source card shows a «Цвет» row for such a file. An SDR file with nothing to say (no Dolby Vision, no HDR record, no note)
prints as before and has no such row. The first frame is decoded for this only
for H.264 / HEVC / ProRes with a hint of HDR or BT.2020 (or a raw `.hevc` / `.h264`, an untagged 10-bit HEVC, a ProRes whose
container does not say all three tags - a ProRes frame header always does), and the first packet is read for PQ in Matroska / WebM
(HDR10+); once per file and modification time in a process.

**HDR sources: processing gives SDR BT.709, passthrough keeps the HDR** (TASK-0079, TASK-0082; ICtCp / BT.2020 CL: not processed in
later versions either). Processing (any stage, a stage command, `export --dynamic-range sdr`, the GUI's stage runs and preview) reads
an HDR PQ / HLG source under BT.2020 or BT.709 primaries as SDR BT.709 - the transfer `sdr1`: the light of the codes (HLG through its
OOTF for a 1000-nit display), the BT.2390 EETF by maxRGB from a 1000-nit master down to SDR white at 203 nits (brighter highlights are
clipped to white: the plan warns of a PQ source mastered above 1000 nits or with MaxCLL above 1000; HLG peaks at 1000), the gamut step
G1 from BT.2020 to BT.709 (BT.709 primaries skip it) and the inverse BT.1886. G1 keeps the intensity and the hue of ICtCp and
compresses only the chroma, above 0.8 of the BT.709 boundary, with knots on the edges of the BT.709 cube, so that pure blues and
bright yellows of BT.709 keep their chroma (the user's choice); its price is that colours outside BT.709 next to those edges change
steeply with the hue (the cube's geometry, not a jump). The frames are converted on the CPU by an AVX2 row kernel (its cost:
`docs/benchmarks.md`, «Перевод HDR→SDR на CPU»). The result is SDR BT.709, tagged bt709 - matrix, primaries and transfer - with the
source's range and no HDR records; into a container without colour tags (AVI, `.m4v`, MPEG-TS) it is written with a warning that
players take the matrix by the frame height (not with NVENC, whose stream says it). A wide gamut or log source - the BT.2020 matrix
under SDR primaries too - is processed as its codes under its own tags (the matrix by its tag, no conversion of gamut or curve), and
its result keeps those tags; into a container without colour tags it is refused before any stage. The guides read the same picture:
depth and the scene cuts see the SDR one, flow's OFA takes host frames as ABGR8 in it (no NVDEC frames for a source off the SDR path);
NR applies no input transfer (pq, hlg, linear) to frames that are SDR from HDR already (its manifest and the settings note say what
was asked). Notes in the plan (`process --plan`), the result and the GUI's output card say what processing gives (`convert.to_sdr`:
«Результат — SDR BT.709 из HDR PQ …»), a PQ source above 1000 nits, 12 bits or more (the EXR half passes keep about 11), a full range
kept, and - with stages on but no colour pass (guides only, or the colour stages skipped at run time) - that the source is written as
it is, with its HDR or its colour tags. The plan also says the result's colour on a line of its own: `process --plan` prints
`colour:` after `encode:` (`SDR BT.709 from HDR - matrix bt709, primaries bt709, transfer bt709, range tv`,
`the codes as they are, under the source's tags - …`, `the source as it is, with its HDR - …` or `… with its colour tags - …`: the
tags the encoder is given; its JSON has `colour` - `domain` `sdr_from_hdr` / `codes` / `as_is` and `tags`), the GUI's «Что
получится» a «Цвет» row («SDR BT.709 из HDR PQ», «коды как есть, под тегами источника», «как есть, с HDR» / «как есть, с его тегами
цвета»). It is the result's colour - `info`'s `colour:` line is the source's. A source on the SDR (legacy) path has neither, nor
does a plan that writes no result (`--no-encode`); a file whose layers disagree (SDR frames under HDR codec tags), which `info` calls
SDR, is off that path: written as it is, it gets both - `the source as it is, with its colour tags - …`, «как есть, с его тегами
цвета». The row is hidden only when no plan is built (the decode refused, the colour stopped, a parameter or container error); when a
stage of a built plan refuses to run (the depth or vectors pass of a stage off, below), it stays, as «Видео» and «Время» do, and
`process --plan` prints `colour:` too. Both are said before the run: when the colour stages are skipped at run time, an HDR source's still say
SDR BT.709 from HDR, as `convert.to_sdr` does, while the result is written as it is, with its HDR (its notes say so). Passes record
the reading in `source.format` (`yuv420p10+c.pq.sdr1`, a guide `yuv420p10+g.pq.sdr1`; wide gamut `+c.2020`, log `+c.log`), also
those of a standalone stage command: a pass of such a source made by an earlier version is recomputed, the old one kept as a version (a
pass labelled without a colour token - an earlier `process`'s, or an earlier `dlssvid scenes`' scene list, labelled as `process` labels
it: the stage card «пересчёт: изменилось чтение цвета HDR-источника», the versions panel «предыдущая · сделан до учёта цвета
HDR-источника»; one of the other earlier standalone stage commands - upscale, nr, fg, depth, flow - or an imported one carries no label:
«предыдущая · без метки цвета источника»); a
colour pass of another reading is refused by the stage that reads it ("<pass> was made before HDR and wide-gamut sources were read -
recompute it", or what it holds against what the source reads as); a depth or vectors pass of a stage off labelled with another
reading is a plan error, an unlabelled one and a scene list of another reading are noted (they may be the user's own). Frames that
turn another class part way (an SDR part joined to a PQ one) stop the processing of such a source at the first of them ("frame N and
on are SDR (...), the source is processed as HDR PQ: cut the video at frame N; passthrough (no stages) keeps both parts"); what the
stage wrote of its passes by then is removed (`process` and the stage commands alike: a later run would adopt a pass cut there), a pass
the run did not touch stays. The class is checked on frames read from the first one on: `process`, the stage commands, `export` and the
encode, and `nr --start` up to 48 frames in (it reads them through). A read that seeks to a later frame is not checked - `nr --start`
further in through the video, and so the GUI's NR preview there without `color_sr`: frames of another class past the seek are read with
the colour the source reads as, without a stop. Still refused before anything is hashed, saying what the source is and that `--passthrough` (the
GUI's «Обработать · только кодирование», every stage off) writes it as it is: PQ / HLG under other primaries (P3: with HDR results, a
later version), a matrix the reading has no Y'CbCr for (ICtCp / BT.2020 CL, YCgCo …), a file whose layers disagree (SDR frame headers
under a PQ `colr`). The viewport still shows an HDR source's codes without the transfer (the files are not affected); the codes
of an HDR (PQ, HLG), wide-gamut or log source it reads by the matrix of its tag (BT.2020; before by the frame height), as `info`
does - where its codes are read (PQ / HLG under any primaries, P3 too, wide gamut, log). A source whose codes are not read - a matrix
the reading has no Y'CbCr for, a Dolby Vision IPT base, RGB HDR, layers that disagree - is read as before: the codec parameters'
matrix, else by the frame height; layers that disagree are told by the first frame, which the viewport takes from the video's probe
(the source's and the result's). A recent project's thumbnail shows its file as the guide stages read it: HDR PQ / HLG under BT.2020
or BT.709 primaries as SDR BT.709 from HDR, wide gamut and log as their codes under their tags, and a source whose processing is
refused (P3, a matrix the reading has no Y'CbCr for, a Dolby Vision IPT base, RGB HDR, layers that disagree) as the viewport shows
it. The shown file (the result when there is one, else the video) is probed with the first look `info` takes, where it takes one,
before the PNG cache, so its class is the one `info` says - layers that disagree by the first frame too; that costs an open of the
file and that look once a session per card, the PNG cached or not. The reading is a part of the cache key: a thumbnail of an HDR,
wide-gamut, log or refused source that an earlier version cached is made again once, while an SDR video keeps its key and its PNG. A
file the probe cannot open has no thumbnail, cached or not.
Passthrough keeps its effective tags - the matrix BT.2020 kept, an unspecified matrix / primaries of PQ / HLG, wide gamut and a log
curve written as BT.2020 and a missing transfer of wide gamut as BT.709 (MP4 / MOV write `colr` only with all three) - and a PQ / HLG
source's mastering display, light level
and ambient viewing environment where the container has a field (another class's records - stale ones under an SDR grade - are noted
and not written) (MP4 / MOV: `mdcv`, `clli`, `amve`; Matroska: MasteringMetadata, MaxCLL / MaxFALL, no ambient viewing environment);
the result check reads them back. Notes in the plan, the result and the GUI's output card say what passthrough loses or assumes: Dolby
Vision's RPU, HDR10+, 8 bits of HDR (banding), a full range ProRes keeps in no container (FFmpeg's decoder says limited) and a MOV of
FFV1 cannot keep (NVENC keeps it in its VUI), an encoder outside the table (its result's colour is written as planned, not checked
back), a half mastering display MP4 / MOV cannot write, a mastering display or light level outside MP4 / MOV's fields (not written), a
mastering half or a light level with one value 0 Matroska's readers drop, an ambient viewing environment in Matroska. A Dolby Vision
IPT base and RGB HDR are refused in every mode; passthrough of a source whose effective tags (its frames') are HDR PQ / HLG, wide
gamut or a log curve into a container without colour tags (AVI, `.m4v`, MPEG-TS) is refused before the file is made (with every stage
off, before the passes' folder) - SDR frames under HDR codec parameters, and ICtCp / BT.2020 CL under SDR primaries, go there as any
SDR video. An SDR video whose frames turn another colour class part way (a PQ part joined to an SDR one) is warned of in the result
with the frame number; frames of another class from the first one (an HDR transfer in an SEI under SDR tags) are warned of as read
wrong. Not seen: an H.264 HLG part (by its VUI or an alternative transfer SEI) joined to SDR of the same primaries and matrix (BT.2020
or BT.709, a curve 1 / 6 / 14 / 15), decoded in software (FFmpeg 7.1.1's frame threads lose the SEI: such frames read as the same
HLG). The HDR10 records reach the container only: FFmpeg 7.1.1's NVENC writes no SEI. `dlssvid info` says it too: `processing:` (SDR
BT.709 from HDR, or the codes as they are under the source's tags; `not yet` - another gamut, with a later version; `not supported` -
a matrix, layers that disagree, or refused in every mode), the `video:` line of an HDR, wide-gamut or log source names the matrix by
its tag (`bt2020`, before `bt709` / `bt601` by the frame height; a source whose codes are not read - `not supported` - as before),
and `hdr note:` (the HDR10 records go to the container only).

**`export` and `compare` of an HDR source** (TASK-0082). `export` of a video writes an HDR source's PQ / HLG codes as they are by
default (the manifest's `colorspace` `pq` / `hlg` with its `primaries`, P3 too; wide gamut and log as their codes under their tags),
SDR BT.709 from HDR with `--dynamic-range sdr` or the comfyui preset, which takes SDR; `--dynamic-range hdr` insists on the codes and
is refused for an SDR, wide-gamut or log source (and with comfyui), `sdr` and comfyui where there is no transfer (other primaries,
wide gamut, log); a source whose processing stops (a matrix, layers that disagree) is refused in every mode.
`stage_params.dynamic_range` records the mode (not for an SDR source, whose manifest stays as it was); `--matrix bt2020` is taken. A
pass folder is exported as it is: a folder of pq / hlg codes is refused for SDR with the hint `export --input <video> --preset
comfyui` (under other primaries, P3, with the note that their SDR comes with HDR results). `compare` measures a video in its codes, so an HDR video and its exported codes agree; sides of different domains (an HDR
video against an SDR result) are warned of - PSNR then measures the difference of the domains -, a side of pq / hlg codes adds a line
that Y weighs them by BT.709, and `--json` names both domains (not for two sides of the SDR path - an SDR video or a pass without
`primaries` -, which keep the old warning and JSON; a pass of SDR BT.709 from HDR, `srgb` / `bt709`, is not one). A video whose codes
are not read (`not supported`: a matrix the reading has no Y'CbCr for, a Dolby Vision IPT base, RGB HDR, layers that disagree) is a
side of the SDR path as well: it is measured by the SDR reading as before, and against another side of the SDR path the warning and
JSON stay the old ones; against pq / hlg, wide-gamut or log codes or a pass `srgb` / `bt709` the JSON names the domains (this video's:
`srgb` without primaries), a domain that differs is warned of, and pq / hlg codes add the line of weights.

Paths may contain any letters: `dlssvid` and `dlssvid-gui` run with UTF-8 as their code page. The CLI prints UTF-8,
so in a console with the OEM code page (866 on Russian Windows) Cyrillic in its output reads wrong; `chcp 65001` first.

```bat
dlssvid export  -i input.mp4 -o passes\color --range 0-299            :: color_source as EXR half + manifest.json
dlssvid export  -i input.mp4 -o passes\comfy --preset comfyui           :: PNG16 (colour) / NPZ (depth, mv)
dlssvid export  -i hdr.mp4 -o passes\codes                              :: an HDR video's PQ / HLG codes as they are (colorspace pq, primaries bt2020)
dlssvid export  -i hdr.mp4 -o passes\sdr --dynamic-range sdr            :: SDR BT.709 from HDR, as the stages read it (the comfyui preset takes this)
dlssvid export  --from-dir passes\depth_raw -o passes\depth_npz --format npz
dlssvid export  -i input.mp4 -o passes\nuke --preset nuke --depth-dir passes\depth_raw --mv-dir passes\mv_raw
dlssvid import  -i passes\depth_raw --expect-size 1920x1080 --expect-frames 300
dlssvid convert -i passes\depth_raw -o passes\depth_dlss --to depth_dlss --near 0.1 --far 1000
dlssvid convert -i passes\mv_raw -o passes\mv_dlss --to mv_dlss --target 3840x2160 --depth-dir passes\depth_raw
dlssvid import  -i ext\mv --pass mv_raw --y-up --write-manifest     :: vectors from another tool with y up: read in the DLSS convention (y down)
dlssvid import  -i mask.png --pass mask_control --static -o passes  :: the control mask of NR: R the edit's share, G / B its low / high frequencies (PNG, TIFF, EXR)
dlssvid depth   -i input.mp4 -o passes --backend da3                     :: DA3METRIC-LARGE via TensorRT -> depth_raw + depth_dlss
dlssvid depth   -i input.mp4 -o passes --backend vda                     :: Metric VDA Small (default), window 32
dlssvid depth   -i input.mp4 -o passes --backend vda --model metric-vda-large   :: Large (CC-BY-NC-4.0), the registry's window
dlssvid depth   -i input.mp4 -o passes --backend vda --model metric-vda-base --window 16   :: a smaller window needs less VRAM
dlssvid depth   -i input.mp4 -o passes --backend worker:vda --model metric-vda-base       :: the same models through PyTorch
dlssvid process -i input.mp4 -o out.mp4 --param depth.backend=vda --param depth.model=metric-vda-large --plan  :: licence and VRAM advice
dlssvid depth   -i input.mp4 -o passes --backend worker:da3              :: PyTorch reference path (depth_worker)
dlssvid flow    -i input.mp4 -o passes --backend ofa                     :: NVDEC -> OFA, mv_raw + mv_dlss, warp PSNR
dlssvid flow    -i input.mp4 -o passes --backend searaft --depth-dir passes\depth_raw --target 3840x2160
dlssvid depth   -i input.mp4 -o passes --backend da3 --mv-dir passes\mv_dlss   :: TAE with motion compensation
dlssvid proxy   -i input.mp4 --passes passes                          :: scrubbing proxy (lossless intra copy in passes\.proxy): random jumps ≥ 30 fps on 1080p
dlssvid render  -i input.mp4 --passes passes --bench 120 --bench-mode random   :: jump latency, misses only (p50 / p90)
dlssvid models  list
```

Viewport (stage 4): the GUI and the CLI share one renderer, frame cache and project file.

```bat
build\release\bin\dlssvid-gui input.mp4                                    :: opens/creates input.dlssvid.json next to the video
build\release\bin\dlssvid-gui project.dlssvid.json
dlssvid project init -i input.mp4 --passes passes -o input.dlssvid.json       :: project file + discovered passes
dlssvid project show --project input.dlssvid.json
dlssvid render --project input.dlssvid.json --frame 42 -o frame.png           :: the saved viewport state (--frame counts at the base rate)
dlssvid render --project p.json --time 1.75 -o t.png                           :: by time: sources with other rates (a 48 fps FG result) show their own frame
dlssvid render --project p.json --frame 42 --source depth_raw --display turbo -o depth.png
dlssvid render --project p.json --frame 42 --mode grid --sources source,depth_raw,mv_raw,depth_dlss --size 1920x1080 -o grid.png
dlssvid render --project p.json --frame 42 --layers source,depth_raw:viridis:0.5:multiply --wipe v:0.5 -o overlay.png
dlssvid render --project p.json --frame 42 --source mv_raw --display mv_arrows --zoom 2 --center-x 960 --center-y 540 -o arrows.png
dlssvid render -i input.mp4 --passes passes --bench 60                         :: scrubbing benchmark (cold / warm / random jumps)
dlssvid render --project p.json --frame 10 --source depth_raw --save-state -o x.png   :: write the state back into the project
```

Scene cuts (PR-13): one pass over the source's luma on the CPU (~2-3 ms a 1080p frame, decoding included; AV1 is decoded on NVDEC) into
`passes\scenes` - the cut list and every frame's score, no frames. `process` runs it first; flow writes zero vectors at a cut,
DLSS SR and the RealBasicVSR worker start their history again, NR resets the model and the flicker filter, FG holds the last
frame of a shot instead of blending two. Another threshold is applied to the stored scores without decoding; the stages below
are recomputed only when the list changes.

```bat
dlssvid scenes -i input.mp4 -o passes                            :: the list at 0.24: the cuts with their time, the highest scores just below
dlssvid scenes -i input.mp4 -o passes --threshold 0.3            :: over the stored scores, no decoding; the old list stays as a version
dlssvid scenes -i input.mp4 -o passes --threshold 0              :: off: no stage resets at cuts
dlssvid process -i input.mp4 -o out.mp4 --param scenes.threshold=0.3 --plan   :: what changes below (the plan names the stages)
dlssvid flow    -i input.mp4 -o passes --no-scenes               :: without the list (default: <-o>\scenes when present; --scenes-dir <folder>)
```

Upscale (stage 5): `color_sr` at x1.5 / x2 / x3 (output capped at 3840x2160 by the long side: 2160x3840 for a portrait frame), depth/MV guides from pass folders or
from the same pipeline, jitter emulation for DLSS.

```bat
dlssvid upscale -i input.mp4 -o passes --backend nis --scale 2                         :: NVIDIA Image Scaling (any GPU, WARP)
dlssvid upscale -i input.mp4 -o passes --backend dlss --scale 2 --depth-dir passes\depth_dlss --mv-dir passes\mv_dlss --preset K
dlssvid upscale -i input.mp4 -o passes --scale 2                                       :: DLSS SR (default); --backend trt [--model realesrgan-x2plus | realesr-general-x4v3 | realesrgan-x4plus] | worker [--window 15 --overlap 3] | nis | bicubic
dlssvid upscale -i input.mp4 -o passes --backend nis --no-scaling                      :: x1: NVSharpen (dlss: DLAA); not a compression-artifact filter
dlssvid upscale -i input.mp4 -o passes --backend dlss --video sr.mp4 --codec hevc_nvenc  :: plus a preview video (no audio)
dlssvid compare --ref reference.mp4 --test passes\color_sr --json ab.json              :: PSNR Y/RGB, SSIM, MAE (mean |difference|) per frame
dlssvid compare --ref hdr.mp4 --test passes\codes                                     :: an HDR video is measured in its codes: against its exported codes, not its SDR (that warns)
dlssvid compare --ref tone0\color_nr --test base\color_nr --edit-from passes\color_sr --bands 4,8,16  :: where an NR edit lies: low-band share, PSNR of its low / high part (E10)
dlssvid compare --ref base\color_nr --test base\color_nr --offset 1 --warp-mv target\mv_dlss          :: one frame against the previous one warped by these vectors (of the frames' size): how well the output follows the motion (E3)
```

Neural Rendering (stage 6): `color_nr` from `color_sr` (or the video) with `depth_dlss` / `mv_dlss` guides and
`mask_ui` / `mask_ignore` / `mask_face` / `mask_skin` pass folders found under the pass root; the model runs through
`bin\nvidia\nvngx_dlssnr.dll` (RTX 50: official; RTX 20/30/40: your copy patched with `nr-patch`).

```bat
dlssvid nr --check                                                                    :: GPU, driver (>= 616.56), DLL + SHA-256, CreateFeature(18); init / create times and the feature's VRAM
dlssvid nr --check --check-repeat 100 --check-size 2560x1440 --json e8.json             :: the feature released and created again N times in one init (times, VRAM after each)
dlssvid nr --check --check-features 4 --check-size 3840x2160                            :: 1..4 features alive at once: VRAM per feature (passes 1..4)
dlssvid nr-patch --input C:\dlls\nvngx_dlssnr.dll --patcher <SDK>\dlssnr-patcher --cuda-bin "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.3\bin"
dlssvid nr -i input.mp4 -o passes                                                     :: color_sr + guides + masks under passes\ are picked up
dlssvid nr -i input.mp4 -o passes --intensity 1.2 --style cinematic --passes 2 --model-scale 0.75 --temporal 0.4
dlssvid nr -i input.mp4 -o passes --no-guides --video nr.mp4                          :: A/B without depth / MV, plus a preview video
dlssvid nr -i input.mp4 -o passes --backend stub --warp                               :: deterministic stand-in (tests, any GPU)
dlssvid nr -i input.mp4 -o ab\a --no-auto --color-dir passes\color_sr --depth-dir passes\depth_dlss --mv-dir passes\mv_dlss --masks-dir passes --start 240 --frames 12 --warmup 6   :: frames 240..251 only; 234..239 build the model's history
dlssvid nr -i input.mp4 -o ab\b ... --params-file tuned.json --intensity 1.4             :: the project's nr keys from a file; options on the command line win, even at their default
dlssvid nr -i input.mp4 -o ab\b ... --params-file "Мягкий портрет.json"                  :: a preset of the GUI (dlssvid-preset): its nr settings, checked when read
dlssvid nr -i input.mp4 -o ab\c ... --mv-scale auto --create-with-mv --no-depth-guide   :: A/B switches (not project settings): MV units, zero MVs at CreateFeature, no depth
python scripts\nr_ab.py --clip input.mp4 --passes passes --experiment E1 --start 48       :: NR A/B (docs/benchmarks.md): one range per variant + compare -> markdown tables; --list, --dry-run
```

`--start` counts frames as the pass folders and the viewport do, from 0. With `--color-dir` a range starting past frame 0 takes
its frames from the pass by index - the video is not decoded, any frame rate works (PR-10); through the video the seek goes by
pts at the stream's rate, and a variable-frame-rate source is refused (`--json` then carries `"code": "vfr"`; a `--start` past the
clip's end carries `"code": "past_end"`). A part of the clip carries `stage_params.range`, `process` never takes it for the clip's pass, and a
range is not written over a `color_nr` that `process` made. `--params-file` takes one JSON object of the project's keys
(`stages.nr.params`); a key the schema does not have is refused, so a typo cannot pass unnoticed. It also takes a
`dlssvid-preset` file (PR-9, `docs/conventions.md` «Пресеты»): a card preset of «Улучшение» gives its settings — its
engineer keys `backend` and `format` come from the options — and a pipeline preset gives its nr entry; a preset with a value
out of range, of a newer schema or without nr settings is refused whole. The A/B switches
(`--mv-scale`, `--create-with-mv`, `--no-depth-guide`) are options of the standalone run only, never settings: a pass written
with them carries `stage_params.ab`, and `process` never adopts or reuses it. `--intensity` is the edit strength after the
model (`out = in + s * (model - in)`); at 0 the model is not called, and the A/B switches of its guides are refused.

Frame Generation (stage 7): `color_fg` with `multiplier` x frames (real frame i at index i * multiplier), fps x multiplier;
colour from `color_nr` / `color_sr` / the video, guides from `depth_dlss` / `mv_dlss` under the pass root.

```bat
dlssvid fg --check                                                                    :: FrameGeneration.Available, MultiFrameCountMax, CreateFeature
dlssvid fg -i input.mp4 -o passes                                                     :: DLSS Frame Generation x2 (RTX 40+), nvngx_dlssg.dll in bin\nvidia
dlssvid fg -i input.mp4 -o passes --multiplier 3 --video fg.mp4                       :: x3 where Multi Frame Generation is available, plus a preview at 3x fps
dlssvid fg -i input.mp4 -o passes --backend rife --model rife49                       :: RIFE 4.9 through TensorRT (ONNX from the model registry)
dlssvid fg -i input.mp4 -o passes --backend blend --warp                              :: naive blend baseline (any GPU)
dlssvid compare --ref full_rate.mp4 --test passes\color_fg --start 1 --step 2         :: generated frames only, against the dropped originals
```

The whole pipeline (stage 8): stages run one after another over the pass cache, a complete pass is reused, the last
colour pass is encoded with the audio copied from the source. A colour stage switched off (an unticked card, a stage
`--stages` leaves out) is out of the result: its `color_sr` / `color_nr` / `color_fg` stays on disk but is neither read by
the stages below nor encoded, and counts again when the stage is on; depth, vectors and the scene list of a stage off are
still read as they are (external passes; of an HDR, wide-gamut or log source a depth or vectors pass labelled with another colour
reading is a plan error, an unlabelled one and a scene list of another reading are noted - «HDR sources» above). Stage parameters are the project's JSON keys. A pass is
reused only when its fingerprint matches (stage 9: source hash, canonical parameters, the fingerprints of the passes it
read, the tool — app version, backend, model, NVIDIA DLL hash); a changed parameter recomputes that stage and the ones
below it, the replaced folder is kept as a version in `<pass>.v/` and comes back without recomputing when the
parameters return. `process --plan` shows the decisions first; `passes list|use|gc` manage the versions
(`docs/architecture.md`, «Отпечатки и версии пассов»). Frame Generation runs in a process of its own (a child
`dlssvid fg`): if DLSS-G or the driver crashes there, `--disable-unavailable` (which the GUI always passes) marks the
stage `failed`, encodes the result from `color_nr` and prints a `warning:` line; without the flag the run fails.
With the flag, NR or FG that cannot run here (no DLL, a driver older than 616.56 for NR, no NVIDIA GPU, NGX refused the
feature) is skipped: the report has a `warning: nr disabled: …` / `fg disabled: …` line and the log
`process: nr disabled — …`; the GUI shows such a stage as «пропущена» with its reason and the run as
«Готово за … · без стадии «…»». If an earlier `color_nr` left in place cannot be moved aside (a file is busy), the result
is made with it: the log says `process: nr could not run — …; the earlier color_nr is used`, and the GUI shows the row
as «готово запасным способом». An upscale that fell back from DLSS to NIS (with or without the flag, unless
`upscale.no_fallback`) says `upscale: dlss … nis used instead`; the GUI shows its row as «готово запасным способом».
Before the run, the NR (ngx) and FG (dlssg) cards say whether the stage can run here and offer «Проверить»
(`dlssvid nr|fg --check` with the project's settings).

The result is written next to its place as `<name>.dlssvid-part<ext>` and replaces the previous result in one rename,
only when it is complete and reads back as what was encoded (the frame size, the frame count in MP4 and MOV, the audio):
a run that is cancelled or fails leaves the previous result as it was. Windows cannot replace a file that a player has
open: then the previous result stays, the new one stays as `.dlssvid-part` and the error says where - run again once
the player is closed (a run with stages reuses its passes), or close every program that shows the file (in dlssvid:
close the project, its viewer shows the old result again) and rename the new one over it. A read-only previous result
is refused before anything runs. The GUI lets its own viewer's copies of the file go while a run encodes - as the
result, or as the source of a project made from an earlier result; a run that is cancelled, crashes or is ended with
the window removes its unfinished file.

```bat
dlssvid process -i input.mp4 -o result.mp4                                            :: depth -> flow -> upscale x2 -> nr -> fg x2 -> encode (+ audio)
dlssvid process --project clip.dlssvid.json                                           :: the stages and parameters the GUI saved (button «Обработать → result»)
dlssvid process --project tuned.dlssvid.json -i other.mp4                            :: those settings for another video: its own hash, passes and result next to it
dlssvid process -i clip.mp4 --param-file anime.json                                   :: a pipeline preset of the GUI: every stage on/off with its settings, and the encoder
dlssvid process -i clip.mp4 --param-file anime.json --param-file nr=soft.json --param nr.intensity=0.9 --codec ffv1   :: the layers below
dlssvid process --project clip.dlssvid.json --param-file nr=tuned.json --plan          :: one stage's settings: a JSON object of its keys (merged) or a preset (its form keys)
dlssvid process -i input.mp4 -o result.mp4 --stages upscale,fg --scale 1.5 --multiplier 2 --param fg.backend=rife
dlssvid process -i input.mp4 -o result.mp4 --no-skip-existing --disable-unavailable   :: recompute everything; skip nr / fg without a DLL (or a crashed fg)
dlssvid process --project clip.dlssvid.json --plan [--json plan.json]                 :: what would run or be reused and why (fingerprints, versions) — nothing is processed
dlssvid process -i input.mp4 -o result.mp4 --param nr.intensity=1.4 --keep-versions 3 :: only nr, fg and the encode rerun; the old color_nr / color_fg stay as versions (default keep: 2)
dlssvid process --project clip.dlssvid.json --force nr,fg                            :: recompute these stages in place even when their passes match; parameters are validated first
dlssvid process --project clip.dlssvid.json --no-settings-note                      :: no settings note in the result (by default its comment tag says what made it: dlssvid info result.mp4)
dlssvid process --project clip.dlssvid.json --stages scenes,depth,flow,upscale --no-encode :: the passes only: the result is not written (the GUI's «Посчитать этапы до улучшения»)
dlssvid passes list --passes result_passes [--pass color_nr] [--json list.json]       :: every pass: the current version and the previous ones (fingerprint, parameters, size; the JSON adds a version's source label, `source_format`, when it holds a colour token)
dlssvid passes use color_nr 20260922-140200 --passes result_passes                   :: switch a pass (or a whole stage: nr) to a previous version; the current one is kept
dlssvid passes gc --project clip.dlssvid.json [--keep 2] [--dry-run]                  :: drop old versions beyond the newest N per pass (versions other passes list as inputs stay)
dlssvid bench -i input.mp4 --frames 30 --json bench.json                              :: ms/frame per stage (ТЗ §9)
dlssvid process -i input.mp4 -o out.mp4 --passthrough --codec ffv1                    :: stage 0: decode -> GPU -> encode
dlssvid process -i input10.mov -o out.mp4 --codec hevc_nvenc                          :: a 10-bit source -> 10-bit HEVC (Main 10, 4:2:0) by itself
dlssvid process -i input10.mov -o out.mp4 --codec hevc_nvenc --chroma 444             :: ... 4:4:4 10-bit (Rext), like a 4:4:4 source
dlssvid process -i input10.mov -o out.mov --codec prores_ks                           :: ProRes 422 HQ (4444 for a 4:4:4 source): 10-bit, .mov
dlssvid process -i input10.mov -o out.mkv --codec ffv1 --bit-depth 12                 :: lossless at a chosen depth
```

**Settings from files (`--param-file`, PR-9; also `bench`).** `--param-file <stage>=<file.json>` takes one stage's
settings: a JSON object of its keys (as `stages.<stage>.params` of a project, merged over them; a key the schema does not
have is refused) or a `dlssvid-preset` of either kind, whose settings of that stage replace the form's keys (a card preset keeps
the stage's engineer keys; a pipeline preset's entry also replaces its tuning keys — backend, pass format and the other fine
settings of the algorithm — and only the keys of the machine stay). `--param-file <file.json>` without `stage=` takes a preset only: a pipeline preset (the GUI's «Пресет
обработки») sets the stages it names — on or off, with their settings and the engineer keys of the algorithm — and the
encoder (codec, bit depth, chroma, bitrate) as a project would; a card preset goes to its stage. The layers, each over the
one before: the project (or the built-in defaults) < one pipeline preset, wherever it stands < `--stages` < the stage files
and card presets, in command-line order < `--depth-backend` … `--fg-backend`, `--scale`, `--multiplier` < `--param`; the
encoder: the project < the pipeline preset < `--codec` / `--bit-depth` / `--chroma` / `--codec-opt` (which replaces all the
options, the preset's bitrate too). A stage file switches its stage on, as `--param` does, also one `--stages` leaves out;
`--stages` wins over a pipeline preset's switches. The project's result takes the container of the codec that encodes it
(`--project` with a ProRes preset writes `.mov`, then `--codec h264_nvenc` writes `.mp4`); `process --codec` over a preset's bit
depth or chroma it cannot encode fails the run at the encode, after the stages (`--plan` does not check the pair) — give
`--bit-depth auto --chroma auto` with it; `bench` (no such options) takes auto itself when `--codec` replaces the preset's codec. `--plan` prints the
encoder the run would use (`encode:` line, `encode` in `--json`); the project file is never changed.

**Bit depth and chroma.** The decoder keeps a source's own layout — 8, 10, 12 or 16 bits, 4:2:0 / 4:2:2 / 4:4:4 (HEVC
Main 10 and Rext, AV1 10-bit, ProRes, FFV1, DNxHR …), with NVDEC and software decoding bit-exact to each other (AV1 has
only NVDEC here) — and
every stage converts it to RGBA16F without a stop at 8 bits; `dlssvid info` prints what a file decodes into. The
result's bit depth and chroma are «auto» unless `--bit-depth 8|10|12` / `--chroma 420|422|444` (or the encoder card of
the GUI, stored in the project) say otherwise: auto takes the source's bit depth within what the codec does and 4:2:0
for the NVENC codecs, 4:2:2 for ProRes (4:4:4 when the source is), the source's own subsampling for FFV1. The stream is
tagged with the matrix and range used (BT.709 / BT.601, limited / full) and the source's primaries and transfer (SDR BT.709 from HDR:
bt709 throughout with the source's range; wide gamut and log: the source's own tags); HEVC in
MP4 / MOV gets the `hvc1` sample entry. A phone video stored landscape with a display matrix (or the old `rotate` tag) is
processed as players show it: the decoder turns the frames (a 4:2:2 stream turned by 90 deg, or a subsampled one with an odd
side reversed, decodes as 4:4:4 of the same bit depth; the result's «auto» chroma stays the stream's), every stage and the
viewport see them upright (a depth or vectors pass of a stage that is off, made from the stored frame by an earlier build or a
standalone command, is not used: the plan refuses until that stage is switched on or the pass is deleted; a colour pass of a
stage that is off is never read anyway), and the result
is written upright without a matrix (`dlssvid info` prints an `orientation:` line for such a file). The 4K cap of the
upscale is by the long side: a portrait output goes up to 2160x3840. A source of non-square pixels (DVD 720x480 at 32:27,
PAL 64:45, HDV 1440x1080 at 4:3) is processed on its stored samples and shown stretched as in a player: the scale, the
target and the 4K cap are of the frame as shown (`--target 1920x1080` gives 1920x1080 as shown), the result of `process` is
stretched to square pixels when it is encoded (DVD x2: 1706x960; fit into 3840x2160 when the stretch would go beyond),
passthrough (and a `process` run with upscale, NR and frame generation all off) keeps the stored grid (not resampled) and
writes its pixel aspect; a pixel aspect that moves no pixel of the frame (14400:14399 of 1694x720) is taken as square; `dlssvid info` prints a `pixels:` line. HDR (PQ / HLG) sources are recognised (`dlssvid info`, the source card), processed into SDR BT.709 and passed through as they are («HDR sources» above). The NVIDIA
passes keep the 10-bit gradations too: a shallow 10-bit ramp comes out of DLSS SR, NR and Frame Generation with one-code
steps, no 8-bit staircase (measured, `docs/benchmarks.md`; the `[precision]` tests watch it).

| Encoder | Bit depth | Chroma | Container | Note |
|---|---|---|---|---|
| `h264_nvenc` | 8 | 4:2:0, 4:4:4 | .mp4 | NVENC encodes H.264 in 8-bit only: a 10-bit source is reduced |
| `hevc_nvenc` | 8, 10 | 4:2:0, 4:4:4 | .mp4 | Main 10 (`p010le`) / Rext 4:4:4 (`yuv444p16le`) |
| `av1_nvenc` | 8, 10 | 4:2:0 | .mp4 | RTX 40 and newer |
| `prores_ks` | 10 | 4:2:2, 4:4:4 | .mov | 422 HQ / 4444, the rate comes from the profile (no bitrate option) |
| `ffv1` | 8, 10, 12, 16 | 4:2:0, 4:2:2, 4:4:4 | .mkv | lossless |

**Presets (PR-9).** The NR card has «Пресет ▾» under its title: named presets of its settings (the form's keys; the
backend and the pass format stay the card's), «Сохранить текущие…», «Импорт…», «Экспорт ▸», «Удалить ▸», «Для новых
проектов ▸», «Открыть папку пресетов»; a preset's tooltip says what it would change («Изменит: Интенсивность 1,00 → 0,70»)
and the one that matches the current settings is checked. «Пресет обработки ▾» at the right of the «Стадии» header does
the same for the whole processing at once: every stage on or off with its settings and the engineer keys of the algorithm
(NIS sharpness, the DLSS preset, the RIFE model, the pass format …), and the encoder card (codec, bit depth, chroma,
bitrate); its tooltip lists the change per stage. Paths and the sizes for the GPU's memory (`models_dir`, `python`,
`max_res`, `input_size`, `tile`, `fp32`), the settings note and the encoder options other than the bitrate stay the
project's — the save dialog names the ones that are set («Не войдут в пресет: …»). Before a preset is applied or a card
is reset, the settings go into «Перед применением» / «Перед сбросом» (one step back, for every project of this machine);
a preset with a value out of range is refused whole with the reason in Russian. One preset — of either kind — can be
marked for new projects: a video opened without a project file next to it gets those settings. The files live in
`%APPDATA%\dlssvid\dlssvid\presets` (`docs/conventions.md` §8); the CLI reads them with `--param-file` and
`nr --params-file`.

GUI keys: `1`…`9` source, `Ctrl+1/2/3` single / overlay / grid, wheel = zoom to cursor (25–800 %), middle drag = pan,
`F` fit, `Ctrl+0` 1:1, `W` wipe (left drag moves it), click a 2x2 cell = expand, `Space` play, `,`/`.` step,
`L` loop playback, `Ctrl+Shift+S` PNG screenshot with cell labels, `Ctrl+S` save project. The timeline runs in seconds (stage 9): a 24 fps
source and a 48 fps FG result stay in step, `,`/`.` step by the base layer's frame, the rate switch next to the timecode
picks what the slider counts, and a cell whose frame is missing or still loading shows a plate and says so in its label.
While a frame is still decoding, the cell keeps the source's last loaded frame (its label says «загрузка…»), and playback
shows every frame at the source's exact rate (a 48 fps FG result plays at 48 Hz): a decode slower than real time plays
slower instead of skipping frames or flashing plates.
Comparison is one action (stage 9): the bar above the viewport switches «До | После» (a wipe between the source and the
result, `W`), «Только после» and «Сетка 2×2»; one chip per source with its human name («Исходник», «Глубина», «Апскейл»,
«Улучшение», «Генерация», «Результат»; technical names in tooltips) picks the «after» side, chips with a history open a
menu of previous versions (`<pass>@<id>`, also valid in `render --layers`); presets «Апскейл ↔ Улучшение» and
«Исходник ↔ Глубина» live in the «Вид» menu; «Инженерный режим» (`Ctrl+E`) reveals the layer stack and the inspector.
The project panel (stage 9) shows the source (frame, sound, passes, hash and whether the passes match it), «Что получится»
(the result's size and rate, for a source off the SDR path its colour - «Цвет», «HDR sources» above -, the time and disk of what
will run, one button «Обработать · N стадий», `Ctrl+Enter`), one
card per stage with a form built from the stage schema (backend list, scale / multiplier toggles, sliders; the rows in
groups, the less used ones under a collapsed «Ещё настройки» that names what was changed, ↺ per row and «Сбросить» for
the card under its title, changed values in accent; the advanced keys in the JSON editor of the engineer mode) and what the plan does
with it («переиспользуется», «пересчёт: Интенсивность 1 → 1.4», «будет посчитано», a warning when NR / FG would run
without depth and vectors, and for the stages that read the scene list what the cuts do to them). The first card,
«Склейки» (PR-13), holds the threshold (0.24, 0 = off), «Найдено N склеек» with up to eight chips of their time (a click
shows the cut frame, Alt+click the one before it), the highest scores just below the threshold, and what a new threshold
changes («без декодирования · станет 9 склеек (было 12)», the stages it recomputes); then the encoder
card (stored in the project: the codec — H.264 / HEVC / AV1 NVENC, ProRes, FFV1 — the bit depth and chroma, «Авто» = the
source's within the codec, and the bitrate, «Авто» — chosen from the result's size, rate and codec, see
`core/io/EncodeDefaults` — or a preset in Mbit/s or a custom value, with the rough file size; the result's extension
follows the codec: .mp4, .mov for ProRes, .mkv for FFV1) and the pass versions on disk
(«Сравнить» / «Вернуть» / «Удалить» / «Очистить старые»; a version names its values other than the default, the basic
ones first; a version of a stage's pass made from another reading of the colour of a source the stages process off the SDR path - HDR
PQ / HLG, wide gamut, log - says so after its state: «предыдущая · сделан до учёта цвета HDR-источника» (wide gamut, log: «… цвета
источника»), «сделан при другом чтении цвета источника», «без метки цвета источника»; the current one too, as a warning (a stage that
is off does not recompute it) and then never «совпадает» - a restore says the card's «вернётся версия …»; not a version of another
layout or turn, of another file at the source's path (the stage card's «другой исходник»), a mask or a folder of your own). The NR card shows every
DLSS 5 setting (TASK-0046): style (natural, cinematic, default - the numbers of
Visual Enhancer's «Style N»; styles 3..6 and the render preset left the schema after PR-2 measured them: 3..6 = cinematic,
the preset changed nothing), intensity (our edit strength after the model: 0 = the upscaled frame without the model, no
DLL needed; 1 = the model's picture; above 1 extrapolates - brighter, possible clipped highlights and noise; the model
always gets 1), passes (1..4: each pass is a model of its own that reworks the last one's output - its time and VRAM, about
0.5 GB at 1440p and 0.9 GB at 4K; the plan notes 3 and 4 as markedly synthetic), local tone and structure, the flicker filter,
the automatic skin mask, the skin structure (enabled with the mask; «отдельно» off = as the local structure), the control mask
(PR-8: «Загрузить…» one image - PNG, TIFF or EXR - over the edit: R its share, G / B its low / high frequencies, grey weakens it
v times; «Показать» puts it on the viewport, «Убрать» moves it into the history; while it is loaded the automatic mask is off) and the
strength on skin (shown when the plan has face / skin masks), and under «Ещё настройки» the flicker
filter's threshold (with the filter on), the guides, the tonemap / input transfer (not applied to an HDR video: its frames come
as SDR BT.709 already) / exposure in EV and the model
resolution with the transfer strength and the ratio limit (at a resolution ≠ 1). A changed value whose row its
condition hides is named on «Ещё настройки» as «не действует». The look follows the mockups of `docs/ux-guidelines.md`
(`app/Theme`: dark palette, control sizes and paddings, the accent for the one primary action).
Without a project the window shows the start page (stage 9, laid out as the mockup «1 · Стартовый экран»): drop a video on it,
«Открыть видео…» / «Открыть проект…», the GPU / driver / DLL readiness card and, on the right, the recent files as cards
with a preview frame, their state («результат готов», «глубина и NR посчитаны») and «1920×800 24 fps → 3840×1600 48 fps ·
вчера»; the window remembers its size, the dock
layout and the dialog folders (QSettings), opens maximised the first time, brings a closed panel back from «Вид», marks
unsaved changes with «*» in the title and saves the project next to the video on close. Stages are started from the project panel
(`dlssvid depth|flow|upscale|nr` as a task with progress) and their passes appear in the viewport when finished; the
`nr` stage has a «Пропатчить DLL…» button that runs `dlssvid nr-patch` over your `nvngx_dlssnr.dll`.
«Обработать» (stage 9) opens the processing page: elapsed time and the time left (the plan's estimates until each
stage has measured its own rate), one row per stage (reused ones are ticked at once), «Отменить» (the child process is
killed; finished passes keep their manifests and are reused next time), «Свернуть в фон» (a system notification tells
when the run ends, clicking it brings the window back), the tail of the log and «Показать полный лог»; a finished run
switches the viewport to «До | После» by itself, a cancelled or failed one explains itself and leads back to the project.
The result line above the viewport (size, rate, frames, sound, when it was written, how long the run took) offers
«Сохранить как…» (a copy of the result video), «Открыть папку», «Экспорт пассов…» (one `dlssvid export … --format exr`
task per pass into a chosen folder) and «Другое видео» (= «Файл → Закрыть проект», `Ctrl+W`, back to the start page);
keys `1`…`9` follow the chips of the compare bar. The passes folder can be changed from the project panel («Пассы ·
изменить…», the project remembers it); cell labels carry the source size («Исходник · 1920×800  #123 · 00:05.12»).

The NR preview (PR-10, the card «Улучшение», `P`): «Превью кадра» computes the frame under the cursor with the card's settings
(without the model's history, or «Кадр с историей» after 6 frames of it), «Превью отрезка ▾» 1, 3, 5 or 10 s from the cursor; it
runs `dlssvid nr` in its own process into `<passes>/.preview/nr/<key>` (no pass, no version: the plan and the versions do not
change) and shows it as «Улучшение · превью» on the «after» side, the current «Улучшение» (or «Апскейл»; with the upscale off
«Исходник», what NR reads then) on the «before» side.
A preview computed before shows at once; «обновлять при изменении» recomputes the last frame preview 0.6 s after a change (a
slider: after it is released); «Обработать» cancels a running preview. The inputs are the passes on disk only: when a stage
before NR would have to run, «Посчитать этапы до улучшения» runs `dlssvid process --stages … --no-encode` (the result is not
touched). The cache keeps 16 previews and 4 GB, «Очистить превью» empties it; «Сохранить кадр…» writes the frame as PNG 16-bit
or EXR.

## Layout

```
core/       gpu/ (D3D12, CUDA interop, frame cache) · io/ (decode, encode) · pipeline/ (IStage, Pipeline)
            passes/ (PassImage, Manifest, PassSequence, formats/: EXR, PNG, TIFF, NPZ, raw)
            convert/ (depth raw ↔ reverse-Z, mv forward ↔ backward, YUV → RGB; ColorPlan — how a source's colour is read, HdrTransfer / HdrGamut — HDR → SDR BT.709)
            ml/ (TrtLoader: runtime-loaded TensorRT, TrtEngine, ModelRegistry) · util/ (Subprocess, Sha256, Half)
            stages/passthrough · stages/depth (IDepthEstimator, DA3/VDA via TensorRT, worker client, pre/post-processing, DepthStage)
            stages/flow (IFlowEstimator, OfaFlowEstimator via nvofapi, TrtFlowEstimator for SEA-RAFT, FlowStage) · convert/Warp (warp-PSNR, warped TAE)
            viewport/ (ViewportState, ViewportRenderer + shaders/, FrameStore, Project)
            stages/upscale (IUpscaler, DlssUpscaler — NGX, NisUpscaler, BicubicUpscaler / Resampler, TrtUpscaler — ONNX models through TensorRT, Tiling, WorkerUpscaler — RealBasicVSR through sr_worker/, Jitter, UpscaleStage)
            gpu/ComputeKernel (compute PSO + descriptor rings) · passes/ImageMetrics (PSNR, SSIM) · gpu/Ngx (NGX core, shared by DLSS SR and NR)
            pipeline/ProcessRunner (the whole pipeline over the pass cache + encode with audio; `process`, `bench`; `PlanProcess` = `process --plan`)
            pipeline/PassFingerprint (canonical JSON, tool identity, the fingerprint a pass is reused by) · pipeline/PassVersions (`<pass>.v/` history: retire, use, list, gc; `passes`)
            stages/tonemap (Tonemapper: passthrough / ACES / Reinhard, sRGB / linear / PQ / HLG in)
            stages/nr (INrBackend, NgxNrBackend — NGX Feature 18 + forwarder/ nvngx.dll_dlssvid.dll, StubNrBackend, NrCompose — resolve / masks / temporal, NrStage, NrPatch)
            stages/fg (IFrameGenerator, DlssgFrameGenerator — NGX Frame Generation, RifeFrameGenerator — TensorRT, BlendFrameGenerator, FgStage)
cli/        dlssvid (+ ViewportCommands: project, render; UpscaleCommands: upscale, compare; NrCommands: nr, nr-patch; FgCommands: fg; ProcessCommands: process, bench)
app/        dlssvid-gui — Qt 6.8 Widgets shell (AppModel, ViewportWindow, panels, TaskQueue)
tests/      unit/ (Catch2, WARP-capable) · integration/ (synthetic clips, CLI as a process) · app/ (Qt offscreen; the cases that measure text — app.real_fonts — on the windows platform, off screen) · golden/ (the pipeline vs stored references, also for an installed copy) · check_ninja_deps.cmake (build hygiene)
docs/       architecture.md · conventions.md · dll-setup.md · benchmarks.md · release.md · ci.md · plans/
scripts/    nr_ab.py (A/B of the NR settings, experiments E1-E11 -> markdown tables), ci-build.cmd (configure, build, tests), package.cmd (CPack ZIP / NSIS; `package.cmd full` bundles the TensorRT runtime, cudart and the ONNX models)
third_party/nis/  NVIDIA Image Scaling 1.0.3 (MIT, vendored headers)
models/     registry.json (models, URLs, hashes, licences) · export/ (ONNX export scripts)
depth_worker/ worker.py — PyTorch reference backends (da3, vda), icdepth placeholder, stub for tests
models/     registry.json · export/ (fetch.py, export_da3.py, export_vda.py, loaders) · cache/ (weights, ONNX, engines; git-ignored)
tests/scripts/ test_nr_ab.py (nr_ab.py helpers and an A/B on the stub backend and WARP; `ctest -L scripts`)
tests/data/ fetch.py (the 5 acceptance clips from open sources, sha256-checked; cache/ and clips/ are git-ignored) · bench_clips.py (measurements on them) · README.md (licences)
fg_worker/  README only: why there is no worker executable (DLSS-G runs through NGX inside `dlssvid fg`)
bin/nvidia/ user-supplied NVIDIA DLLs (git-ignored)
```

## Tests

`ctest --preset release` (or run `dlssvid_unit_tests` / `dlssvid_integration_tests` directly;
Catch2 tags: `[gpu]`, `[cuda]`, `[integration]`, `[cli]`, `[nvdec]`, `[passes]`, `[formats]`, `[convert]`, `[preview]` for the NR preview). The NPZ ↔ numpy test needs `python` with numpy on PATH and skips otherwise. GPU-specific tests skip themselves when no NVIDIA GPU is present.

## Licences and third-party components

- This project is released under the MIT License ([LICENSE](LICENSE)); the package ships the file next to
  README and CHANGELOG.
- The models are downloaded from their authors' releases and mirrors under their own licences (the table in
  [Models](#models); `models/registry.json` is the source of truth) — check them before commercial use.
- NVIDIA components (DLSS SDK DLLs, `nvngx_dlssnr.dll`, TensorRT, CUDA, the driver's NVDEC / NVENC / Optical Flow)
  are not part of this repository or its packages and are used under NVIDIA's licences.
- Vendored: [NVIDIA Image Scaling 1.0.3](third_party/nis/) (MIT). Build-time dependencies come from vcpkg
  (FFmpeg, OpenEXR, libpng, libtiff, spdlog, nlohmann-json, CLI11, Catch2, DirectX Shader Compiler) and Qt 6 (LGPL 3,
  dynamically linked, redeployed as is).
