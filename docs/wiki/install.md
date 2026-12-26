---
title: Installation
page_type: guide
source_files:
  - README.md
  - vendor/llama.cpp/docs/build.md
  - vendor/llama.cpp/docs/backend/
last_updated: 2026-12-06
author: JamePeng
version_target: "latest"
---

# Installation

## Overview

This page explains how to install `llama-cpp-python` from source, with or
without hardware acceleration.

`llama-cpp-python` builds the native `llama.cpp` libraries during installation
and installs them inside the Python package. The exact build depends on your
Python version, compiler, CMake version, operating system, and selected
`llama.cpp` backend.

The requirements below apply to source installs. Prebuilt wheel availability
depends on the Python version, platform, and backend of each published asset.
For example, the Windows and Ubuntu `cu132` workflows build with CUDA 13.2.1
and package wheels for Python 3.10–3.14. Check the
[GitHub releases](https://github.com/JamePeng/llama-cpp-python/releases) for
available wheels.

For most users, the safest installation path is:

1. Create a clean Python virtual environment.
2. Upgrade `pip`.
3. Install from the GitHub repository.
4. Pass `CMAKE_ARGS` only when you need a specific backend.

---

## Requirements

| Requirement | Notes |
|---|---|
| Python | Python 3.9 or newer. The package metadata currently lists Python 3.9 through 3.14. |
| CMake | CMake 3.22.1 or newer. |
| C/C++ compiler | Required because the package builds `llama.cpp` native libraries. |
| Git | Required when installing from the GitHub repository or cloning recursively. |
| Backend SDKs | Required only for GPU or accelerator builds, such as CUDA, Vulkan, OpenVINO, ROCm/HIP, or SYCL. |

Platform compiler guidance:

| Platform | Typical compiler setup |
|---|---|
| Linux | `gcc` or `clang` plus Python development headers if required by your distribution. |
| Windows | Visual Studio 2022 Build Tools or MinGW. For most native builds, Visual Studio Build Tools is recommended. |
| macOS | Xcode Command Line Tools. Metal is enabled by default on supported macOS builds. |

---

## Use a Virtual Environment

Using a virtual environment avoids mixing build artifacts and dependencies from
different Python installations.

### Linux and macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
```

### Windows PowerShell

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip setuptools wheel
```

If PowerShell blocks activation scripts, run:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

Then activate the environment again.

---

## Basic Installation

Install directly from the project repository:

```bash
python -m pip install "llama-cpp-python @ git+https://github.com/JamePeng/llama-cpp-python.git"
```

On Windows PowerShell:

```powershell
python -m pip install "llama-cpp-python @ git+https://github.com/JamePeng/llama-cpp-python.git"
```

This builds `llama.cpp` from source and installs the generated native runtime
libraries alongside the Python package.

Use verbose output when diagnosing build failures:

```bash
python -m pip install --verbose "llama-cpp-python @ git+https://github.com/JamePeng/llama-cpp-python.git"
```

---

## Install From a Local Clone

Clone recursively so the `vendor/llama.cpp` submodule is available:

```bash
git clone https://github.com/JamePeng/llama-cpp-python --recursive
cd llama-cpp-python
python -m pip install --upgrade pip
python -m pip install .
```

If you already cloned without `--recursive`, initialize the submodule manually:

```bash
git submodule update --init --recursive
```

For editable development installs:

```bash
python -m pip install -e .
```

---

## Passing CMake Options

`llama.cpp` backend options are passed through CMake. There are two common
ways to pass those options during `pip install`.

### Environment Variable

Linux and macOS:

```bash
CMAKE_ARGS="-DGGML_BLAS=ON -DGGML_BLAS_VENDOR=OpenBLAS" \
  python -m pip install "llama-cpp-python @ git+https://github.com/JamePeng/llama-cpp-python.git"
```

Windows PowerShell:

```powershell
$env:CMAKE_ARGS = "-DGGML_BLAS=ON -DGGML_BLAS_VENDOR=OpenBLAS"
python -m pip install "llama-cpp-python @ git+https://github.com/JamePeng/llama-cpp-python.git"
```

Clear the variable after the build if you do not want it reused:

```powershell
Remove-Item Env:CMAKE_ARGS
```

### `pip --config-settings`

You can also pass CMake arguments through `pip`:

```bash
python -m pip install "llama-cpp-python @ git+https://github.com/JamePeng/llama-cpp-python.git" \
  -C cmake.args="-DGGML_BLAS=ON;-DGGML_BLAS_VENDOR=OpenBLAS"
```

Use semicolons inside `cmake.args` when passing multiple CMake definitions.

---

## Common CMake Options

The Python package forwards CMake options to the bundled `vendor/llama.cpp`
build. These options are useful across many backends.

| Option | Typical values | Use |
|---|---|---|
| `CMAKE_BUILD_TYPE` | `Release`, `Debug` | Selects build type for single-config generators such as Ninja or Unix Makefiles. Release is the normal install choice. |
| `GGML_NATIVE` | `ON`, `OFF` | Controls whether ggml builds for the current host CPU/GPU. Use `OFF` for more portable wheels; use `ON` for local machine-specific optimization. |
| `BUILD_SHARED_LIBS` | `ON` for Python | The Python build sets this to `ON` and installs shared libraries for the ctypes bindings. For a static library, configure `vendor/llama.cpp` as a standalone CMake project. |
| `GGML_BACKEND_DL` | `ON`, `OFF` | Builds backend libraries so they can be loaded dynamically at runtime. Requires `BUILD_SHARED_LIBS=ON`. |
| `GGML_RPC` | `ON`, `OFF` | Builds the RPC backend so Python can register remote ggml devices. A compatible `ggml-rpc-server` is required separately. |
| `GGML_CPU_ALL_VARIANTS` | `ON`, `OFF` | Builds multiple CPU backend variants for x86 feature sets. Requires `GGML_BACKEND_DL=ON` and is useful for portable x64 wheels. |
| `GGML_OPENMP` | `ON`, `OFF` | Enables OpenMP CPU parallelism. On Windows, OpenMP runtime DLLs may need to be packaged beside backend DLLs. |
| `CMAKE_PREFIX_PATH` | path list | Helps CMake find SDKs or libraries installed outside default locations. |
| `CMAKE_C_COMPILER` / `CMAKE_CXX_COMPILER` | compiler paths or names | Selects compilers, often needed for SYCL, HIP, or custom toolchains. |

Example portable CUDA build:

```bash
CMAKE_ARGS="-DGGML_CUDA=ON -DGGML_NATIVE=OFF" \
  python -m pip install --force-reinstall --no-cache-dir \
  "llama-cpp-python @ git+https://github.com/JamePeng/llama-cpp-python.git"
```

Example dynamic CPU backend build:

```bash
CMAKE_ARGS="-DBUILD_SHARED_LIBS=ON -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON -DGGML_NATIVE=OFF" \
  python -m pip install --force-reinstall --no-cache-dir \
  "llama-cpp-python @ git+https://github.com/JamePeng/llama-cpp-python.git"
```

---

## Backend Quick Reference

Choose one backend path that matches your hardware and installed SDKs.

| Backend | Typical CMake option | Notes |
|---|---|---|
| CPU build | No accelerator option; add `-DGGML_METAL=OFF` on macOS | Performance depends on CPU features and build options. Metal is enabled by default on supported macOS builds. |
| OpenBLAS | `-DGGML_BLAS=ON -DGGML_BLAS_VENDOR=OpenBLAS` | CPU BLAS acceleration for prompt processing and larger batches. |
| BLIS | `-DGGML_BLAS=ON -DGGML_BLAS_VENDOR=FLAME` | CPU BLAS route using BLIS. |
| Intel oneMKL | `-DGGML_BLAS=ON -DGGML_BLAS_VENDOR=Intel10_64lp` | Intel CPU BLAS route. This is not the Intel GPU path. |
| CUDA | `-DGGML_CUDA=on` | Requires NVIDIA CUDA Toolkit matching your driver and GPU. |
| RPC | `-DGGML_RPC=ON` | Offloads model layers to devices exposed by a compatible `ggml-rpc-server`; see the [RPC guide](features/rpc.md). |
| Metal | `-DGGML_METAL=on` | Enabled by default on supported macOS builds. Use `-DGGML_METAL=OFF` to disable. |
| Vulkan | `-DGGML_VULKAN=ON` | Requires Vulkan headers and the loader development library. See [Vulkan](#vulkan) for platform setup. |
| OpenVINO | `-DGGML_OPENVINO=ON` | Useful for Intel CPU, GPU, and NPU workflows after OpenVINO environment setup. |
| HIP / ROCm | `-DGGML_HIP=ON` | For supported AMD GPUs. May require `GPU_TARGETS`. |
| SYCL | `-DGGML_SYCL=on` | Usually used with Intel oneAPI compilers. |
| OpenCL | `-DGGML_OPENCL=ON` | Primarily documented for Qualcomm Adreno and Snapdragon workflows; can also apply to some other OpenCL devices. |
| CANN | `-DGGML_CANN=ON` | Ascend NPU backend. Requires Ascend drivers and CANN toolkit. |
| ZenDNN | `-DGGML_ZENDNN=ON` | AMD Zen CPU acceleration, mainly matrix multiplication paths. |
| zDNN | `-DGGML_ZDNN=ON -DZDNN_ROOT=/path/to/zdnn` | IBM Z / LinuxONE acceleration path. |
| MUSA | `-DGGML_MUSA=ON` | Moore Threads GPUs; requires the MUSA SDK. |
| KleidiAI | `-DGGML_CPU_KLEIDIAI=ON` | Arm CPU kernels; valid only for AArch64/arm64 targets. |
| WebGPU | `-DGGML_WEBGPU=ON` | Requires a compatible Dawn installation. |
| Hexagon | `-DGGML_HEXAGON=ON` | Qualcomm Hexagon backend with target-specific setup. |

These advanced backends are build options present in the bundled vendor source;
they are not all exercised by this project's wheel or test matrix. For the full
list, check the current `vendor/llama.cpp` source first. Upstream `master`
documents newer work that may not exist in the revision bundled by a release.

---

## RPC Build Option

Enable the RPC backend in the Python package build. On Linux or macOS:

```bash
CMAKE_ARGS="-DGGML_RPC=ON" \
  python -m pip install "llama-cpp-python @ git+https://github.com/JamePeng/llama-cpp-python.git"
```

On Windows PowerShell:

```powershell
$env:CMAKE_ARGS = "-DGGML_RPC=ON"
python -m pip install "llama-cpp-python @ git+https://github.com/JamePeng/llama-cpp-python.git"
```

This builds the Python-side RPC backend. Run a compatible
`ggml-rpc-server` separately on the device host. For server startup, device
selection, failure behavior, and multimodal input, follow the
[RPC model offloading guide](features/rpc.md).

---

## CUDA

CUDA builds require the NVIDIA CUDA Toolkit. Choose a toolkit version that is
compatible with your driver and GPU.

Linux:

```bash
CMAKE_ARGS="-DGGML_CUDA=on" \
  python -m pip install "llama-cpp-python @ git+https://github.com/JamePeng/llama-cpp-python.git"
```

Windows PowerShell:

```powershell
$env:CMAKE_ARGS = "-DGGML_CUDA=on"
python -m pip install "llama-cpp-python @ git+https://github.com/JamePeng/llama-cpp-python.git"
```

For compatible CUDA toolchains, the backend compiles Programmatic Dependent
Launch support automatically. On Hopper-class or newer GPUs, leave
`GGML_CUDA_PDL` unset to allow it, or set `GGML_CUDA_PDL=0` at runtime to
disable it. It is not a CMake option.

If `nvcc` produces large volumes of non-blocking template warnings, the README
documents optional CUDA warning suppression:

```bash
-DCMAKE_CUDA_FLAGS="--diag-suppress=177 --diag-suppress=221 --diag-suppress=550"
```

### CUDA Portability and Architecture Selection

By default, llama.cpp may build for the GPU detected on the build machine. For
a wheel intended to run across multiple CUDA GPUs, disable native detection:

```bash
CMAKE_ARGS="-DGGML_CUDA=ON -DGGML_NATIVE=OFF" \
  python -m pip install "llama-cpp-python @ git+https://github.com/JamePeng/llama-cpp-python.git"
```

If `nvcc` cannot detect your GPU, or if you want to control the generated
binary size, specify CUDA architectures explicitly:

```bash
CMAKE_ARGS="-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86;89" \
  python -m pip install "llama-cpp-python @ git+https://github.com/JamePeng/llama-cpp-python.git"
```

Use NVIDIA's compute capability table to choose architecture numbers. For
example, RTX 30-series GPUs commonly use `86`, and RTX 4090 uses `89`.

If multiple CUDA toolkits are installed, point CMake at the intended compiler:

```bash
CMAKE_ARGS="-DGGML_CUDA=ON -DCMAKE_CUDA_COMPILER=/opt/cuda-12.8/bin/nvcc" \
  python -m pip install "llama-cpp-python @ git+https://github.com/JamePeng/llama-cpp-python.git"
```

Runtime variables that may matter after installation:

| Variable | Use |
|---|---|
| `CUDA_VISIBLE_DEVICES` | Selects or hides CUDA devices for the current process. |
| `CUDA_SCALE_LAUNCH_QUEUES` | Controls CUDA command-buffer capacity. Upstream suggests testing `4x` for multi-GPU pipeline workloads. |
| `GGML_CUDA_ENABLE_UNIFIED_MEMORY` | Enables unified-memory fallback on Linux when VRAM is exhausted. On Windows, similar behavior may be controlled by NVIDIA driver settings. |
| `GGML_CUDA_P2P` | Enables peer-to-peer access between GPUs when driver and hardware support it. |
| `GGML_CUDA_CUBLAS_COMPUTE_TYPE` | Overrides the cuBLAS compute type. Supported values are `auto`, `f16`, `fp16`, `bf16`, `f32`, and `fp32`. |
| `GGML_CUDA_PDL` | Runtime PDL switch when support was compiled automatically. Unset enables supported launches; `0` disables them. |

CUDA build-time tuning also includes `GGML_CUDA_FORCE_MMQ` and
`GGML_CUDA_FORCE_CUBLAS`.

### Flash Attention K/V Combinations

| CMake option | Supported values | llama.cpp default | Project CUDA wheel builds |
|---|---|---|---|
| `GGML_CUDA` | `ON` enables the CUDA backend, `OFF` disables it | **`OFF`** | Explicitly set to **`ON`**. |
| `GGML_CUDA_FA` | `ON` enables CUDA Flash Attention, `OFF` disables it | **`ON`** | Inherits **`ON`**. |
| `GGML_CUDA_FA_QUANTS` | `all` builds all 64 ordered K/V pairs. A comma- or semicolon-separated list selects individual `K-type-V-type` pairs. | **Five pairs**, listed below | Inherits the **five default pairs**. |

The five pairs compiled by default are `q4_0-q4_0`, `q8_0-q8_0`, `f16-f16`,
`bf16-bf16`, and `f8_e4m3-f8_e4m3`. The other 59 pairs get specialized vector
kernels when selected through a custom list or `all`.

K and V each support `f16`, `bf16`, `f8_e4m3`, `q4_0`, `q4_1`, `q5_0`,
`q5_1`, and `q8_0`.

Prebuilt CUDA wheels ship with the default pairs listed above. If your local
workload uses a specific K/V cache quantization pair outside that set,
[clone the repository recursively](#install-from-a-local-clone) and build
from source with that pair in `GGML_CUDA_FA_QUANTS`. A custom list lets you
compile the kernels your workload needs and keep the build focused on those
pairs. Use `all` if you need every supported pair.

Building all 64 pairs across the GPU architectures targeted by the release
wheels adds substantial compilation time. GitHub-hosted runners terminate a
job when it reaches the six-hour execution limit, which can cause a full CUDA
build to fail before it produces a wheel. See the
[GitHub Actions job limits](https://docs.github.com/en/actions/reference/limits#existing-system-limits).

The wheel workflows compile the native libraries once per platform and CUDA
toolkit version. The Python version matrix reuses that build to package each
wheel and verify its installation and import in its own environment. Reusing
the libraries saves the time spent recompiling CUDA for every Python version.
The native build still runs within a single job, so the default pairs help
keep it within the runner's time limit.

To build all K/V pairs from source, run the following commands from the root
of your local `llama-cpp-python` clone with the CUDA Toolkit available.

On Linux:

```bash
CMAKE_ARGS="-DGGML_CUDA=ON -DGGML_CUDA_FA=ON -DGGML_CUDA_FA_QUANTS=all" \
  python -m pip install --force-reinstall --no-cache-dir .
```

On Windows PowerShell:

```powershell
$env:CMAKE_ARGS = '-DGGML_CUDA=ON -DGGML_CUDA_FA=ON -DGGML_CUDA_FA_QUANTS=all'
python -m pip install --force-reinstall --no-cache-dir .
```

A custom list replaces the defaults, with `f16-f16` always included. Pairs
use `K-type-V-type` order, so `q8_0-q4_0` and `q4_0-q8_0` are distinct.
Use commas or semicolons to separate pairs. For example, to retain the
defaults and add K=`q8_0`, V=`q4_0` in PowerShell:

```powershell
$env:CMAKE_ARGS = '-DGGML_CUDA=ON -DGGML_CUDA_FA_QUANTS=q4_0-q4_0,q8_0-q8_0,f16-f16,bf16-bf16,f8_e4m3-f8_e4m3,q8_0-q4_0'
python -m pip install --force-reinstall --no-cache-dir .
```

Run this from the Python repository root. When the runtime selects the vector
path and the requested pair is missing, ggml warns and converts K and V to
`f16` for the calculation, which can reduce performance.

---

## BLAS and CPU Acceleration

BLAS acceleration mainly improves prompt processing and larger batch prefill.
It generally does not improve single-token generation speed as much as GPU
offload.

### OpenBLAS

Use OpenBLAS when the OpenBLAS development package is available on your system.

```bash
CMAKE_ARGS="-DGGML_BLAS=ON -DGGML_BLAS_VENDOR=OpenBLAS" \
  python -m pip install "llama-cpp-python @ git+https://github.com/JamePeng/llama-cpp-python.git"
```

On Linux, install the OpenBLAS development package with your system package
manager before building. Package names vary by distribution.

### BLIS

BLIS is selected through the `FLAME` BLAS vendor after BLIS is installed:

```bash
CMAKE_ARGS="-DGGML_BLAS=ON -DGGML_BLAS_VENDOR=FLAME" \
  python -m pip install "llama-cpp-python @ git+https://github.com/JamePeng/llama-cpp-python.git"
```

The upstream BLIS guide also notes that runtime variables such as
`BLIS_NUM_THREADS` and OpenMP affinity settings can affect CPU performance.

### Intel oneMKL for CPU

Intel oneMKL is a CPU BLAS path. It is different from Intel GPU acceleration,
which is usually handled through SYCL or OpenVINO.

```bash
source /opt/intel/oneapi/setvars.sh
CMAKE_ARGS="-DGGML_BLAS=ON -DGGML_BLAS_VENDOR=Intel10_64lp -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx -DGGML_NATIVE=ON" \
  python -m pip install "llama-cpp-python @ git+https://github.com/JamePeng/llama-cpp-python.git"
```

---

## Metal on macOS

On macOS, Metal is enabled by default by this project when building on Apple
platforms. A normal install is usually enough:

```bash
python -m pip install "llama-cpp-python @ git+https://github.com/JamePeng/llama-cpp-python.git"
```

To disable Metal at build time:

```bash
CMAKE_ARGS="-DGGML_METAL=OFF" \
  python -m pip install "llama-cpp-python @ git+https://github.com/JamePeng/llama-cpp-python.git"
```

At runtime, `n_gpu_layers=0` disables model-layer offload, but llama.cpp may
still use an available GPU backend for other operations. The Python API does
not currently expose the CLI's `--device none` selector. Build with
`GGML_METAL=OFF` when all GPU use must be excluded.

---

## Vulkan

Vulkan source builds require CMake **3.22.1 or newer**, Python 3, a C/C++
toolchain, Vulkan C and C++ headers, and the Vulkan loader development
library. At runtime, use a Vulkan 1.2 or newer loader and a compatible driver
for your device.

| Platform | Source build dependencies |
|---|---|
| Windows | Visual Studio C++ Build Tools and the LunarG Vulkan SDK. Open a new developer shell after installing the SDK so it can see `VULKAN_SDK`. |
| Ubuntu / Debian | Install `libvulkan-dev` for the headers and loader development library. Install a Vulkan driver for your device. If you use the LunarG SDK instead of the system development package, source its `setup-env.sh` in the build shell. |
| macOS | Xcode Command Line Tools and the LunarG Vulkan SDK. Source the SDK's `setup-env.sh` and use a Vulkan implementation such as MoltenVK or KosmicKrisp. See the [vendor macOS setup](../../vendor/llama.cpp/docs/build.md#for-mac-users) for ICD selection. |

### Vulkan build options

| CMake option | Vendor default | Effect |
|---|---|---|
| `GGML_VULKAN` | `OFF` | Set to `ON` to build the Vulkan backend. |
| `GGML_VULKAN_SHADERC_SHARED` | `OFF` | Links Shaderc into the backend by default. Enabling it builds a separate `ggml-vulkan-shaderc` shared library that must be shipped alongside the backend. |
| `GGML_VULKAN_SHADERC_SOURCE_DIR` | Empty | Uses the pinned sources downloaded by CMake. Set this to a prepared local Shaderc checkout to reuse those sources without fetching them during the build. |
| `GGML_VULKAN_SHADERS_GEN_TOOLCHAIN` | Empty | Overrides the host toolchain for the shader metadata generator when cross-compiling. |
| `GGML_VULKAN_DEBUG` | `OFF` | Enables backend debug output. |
| `GGML_VULKAN_MEMORY_DEBUG` | `OFF` | Enables Vulkan memory diagnostics. |
| `GGML_VULKAN_SHADER_DEBUG_INFO` | `OFF` | Adds shader debug information. |
| `GGML_VULKAN_VALIDATE` | `OFF` | Enables support for Vulkan validation layers when available. |
| `GGML_VULKAN_CHECK_RESULTS` | `OFF` | Checks Vulkan operation results against the CPU reference. |
| `GGML_VULKAN_RUN_TESTS` | `OFF` | Enables the backend's Vulkan test paths. |

CMake fetches and builds Shaderc **v2026.4**, glslang, SPIRV-Tools, and
SPIRV-Headers. The build embeds GLSL sources in the backend, and Shaderc
compiles the required shader variants at runtime. For a local Shaderc build,
prepare a v2026.4 or newer checkout with `python3 utils/git-sync-deps` and
pass `-DGGML_VULKAN_SHADERC_SOURCE_DIR=/path/to/shaderc`. See the
[vendored Vulkan build guide](../../vendor/llama.cpp/docs/build.md#vulkan).

### Install with Vulkan

Run the commands below from the root of a
[recursive local clone](#install-from-a-local-clone).

On Linux:

```bash
sudo apt-get install libvulkan-dev
CMAKE_ARGS="-DGGML_VULKAN=ON" python -m pip install .
```

On Windows PowerShell:

```powershell
$env:CMAKE_ARGS = '-DGGML_VULKAN=ON'
python -m pip install .
```

On macOS, build with the native Metal backend disabled to test Vulkan through
the selected translation layer:

```bash
CMAKE_ARGS="-DGGML_VULKAN=ON -DGGML_METAL=OFF" python -m pip install .
```

### Vulkan wheels

The wheel workflows build the native libraries once per platform, then reuse
them to package and check `+vulkan` wheels for Python 3.10–3.14.

| Workflow target | Build configuration | Installation check |
|---|---|---|
| [Windows x64](../../.github/workflows/build-wheels-vulkan-win.yml) | Windows 2025 runner with LLVM/Clang and LunarG SDK 1.4.357.0 | Loads the installed backend DLL and checks its ggml entry point. A test-only Vulkan loader supplies the runtime dependency on the runner. |
| [Ubuntu 24.04 x64](../../.github/workflows/build-wheels-vulkan-linux.yml) | System Vulkan development package | Uses Mesa lavapipe to check backend registration and enumerate a Vulkan device. |

Download the wheel for your platform and Python version from
[GitHub Releases](https://github.com/JamePeng/llama-cpp-python/releases)
when available, then install the downloaded file with `python -m pip install`.

Prebuilt wheels require a compatible GPU driver and a **Vulkan 1.2 or newer**
loader.

- **Windows** graphics drivers typically install the Vulkan loader (`vulkan-1.dll`).
- **Ubuntu** users can run `sudo apt install libvulkan1` if the Vulkan loader
  (`libvulkan.so.1`) is missing.

The Vulkan SDK or system development packages are only needed for source builds.

Intel Arc A-Series and B-Series GPUs support Vulkan. On Windows, use the
official Intel graphics driver. On Ubuntu, use Mesa's ANV driver, provided by
`mesa-vulkan-drivers`, with a kernel and Mesa version that support your GPU.

### Verify Vulkan after installation

Run `vulkaninfo --summary` with Vulkan Tools available and check that it lists
the intended device. Then load a small GGUF model with offload enabled:

```python
from llama_cpp import Llama

llm = Llama(model_path="./model.gguf", n_gpu_layers="all", verbose=True)
try:
    result = llm("Hello", max_tokens=8)
    print(result["choices"][0]["text"])
finally:
    llm.close()
```

Look for `Vulkan0` (or another Vulkan device name) and a nonzero count of
offloaded model layers in the logs. This checks actual model offload in
addition to the wheel's installation check.

---

## OpenVINO

OpenVINO builds require the OpenVINO runtime and environment setup first.

Linux:

```bash
source /opt/intel/openvino/setupvars.sh
CMAKE_ARGS="-DGGML_OPENVINO=ON" \
  python -m pip install "llama-cpp-python @ git+https://github.com/JamePeng/llama-cpp-python.git"
```

Windows:

```powershell
# Run this from a shell where OpenVINO setupvars.bat has been initialized,
# such as an OpenVINO command prompt, or initialize it through cmd first.
$env:CMAKE_ARGS = "-DGGML_OPENVINO=ON"
python -m pip install "llama-cpp-python @ git+https://github.com/JamePeng/llama-cpp-python.git"
```

The OpenVINO backend is intended for Intel CPU, GPU, and NPU workflows when the
OpenVINO runtime supports the target device.

Runtime variables:

| Variable | Use |
|---|---|
| `GGML_OPENVINO_DEVICE` | Selects `CPU`, `GPU`, `NPU`, or a specific GPU such as `GPU.0`. Defaults to CPU when unset; an unavailable requested device is an error, with no CPU fallback. |
| `GGML_OPENVINO_CACHE_DIR` | Directory for OpenVINO's plugin cache; on NPU, sets `NPUW_CACHE_DIR`. |
| `GGML_OPENVINO_PREFILL_CHUNK_SIZE` | Controls NPU prefill chunk size. |
| `GGML_OPENVINO_PROFILING` | Enables OpenVINO profiling. |

Important limitations from the upstream OpenVINO backend docs:

- NPU runs may fail when context size is too large. Keep context size small for NPU workflows.
- Embedding and reranking support is limited and device/model-dependent; the current vendor lists `llama-embedding` among supported tools. Unsupported operations or shapes can still fail during translation.
- Some benchmark workflows require Flash Attention enabled in the llama.cpp tool layer; in Python, verify behavior against your target model and backend.

See the [vendored OpenVINO guide](../../vendor/llama.cpp/docs/backend/OPENVINO.md)
for the full runtime options and current device-specific limits.

---

## HIP / ROCm

HIP builds are for supported AMD GPUs.

Linux example:

```bash
CMAKE_ARGS="-DGGML_HIP=ON -DGPU_TARGETS=gfx1030" \
  python -m pip install "llama-cpp-python @ git+https://github.com/JamePeng/llama-cpp-python.git"
```

`GPU_TARGETS` is optional in some setups, but specifying your GPU architecture
can reduce build time and avoid unsupported target issues.

Windows ROCm builds are more environment-sensitive. The README currently
documents a TheRock ROCm workflow that sets `HIP_PATH`, `ROCM_PATH`,
`HIP_DEVICE_LIB_PATH`, compiler paths, `CMAKE_GENERATOR`, and `CMAKE_ARGS`
before running `pip install`.

Runtime variables that may matter:

| Variable | Use |
|---|---|
| `HIP_VISIBLE_DEVICES` | Selects visible HIP devices. |
| `HSA_OVERRIDE_GFX_VERSION` | Can help unsupported Linux GPUs use a nearby architecture value. Upstream docs note this is not supported on Windows. |
| `HIP_DEVICE_LIB_PATH` | Points to ROCm device bitcode libraries when clang cannot find them. |

---

## SYCL

SYCL builds are usually used with Intel oneAPI compilers.

```bash
source /opt/intel/oneapi/setvars.sh
CMAKE_ARGS="-DGGML_SYCL=on -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx" \
  python -m pip install "llama-cpp-python @ git+https://github.com/JamePeng/llama-cpp-python.git"
```

To request FP16 support:

```bash
CMAKE_ARGS="-DGGML_SYCL=on -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx -DGGML_SYCL_F16=ON" \
  python -m pip install "llama-cpp-python @ git+https://github.com/JamePeng/llama-cpp-python.git"
```

Useful SYCL build options from the upstream backend docs:

| Option | Use |
|---|---|
| `GGML_SYCL_F16` | Enables FP16 build path. Test both FP32 and FP16 for your model and device. |
| `GGML_SYCL_TARGET` | Selects SYCL target type. Intel is the default target in upstream docs. |
| `GGML_SYCL_DEVICE_ARCH` | Selects device architecture when known. |
| `GGML_SYCL_GRAPH` | Enables the experimental SYCL graph extension. |
| `GGML_SYCL_DNN` | Enables oneDNN integration. |
| `GGML_SYCL_HOST_MEM_FALLBACK` | Allows host-memory fallback when device memory is full, at reduced speed. |
| `GGML_SYCL_SUPPORT_LEVEL_ZERO_API` | Builds Level Zero API support for Intel GPU memory allocation. |

Useful SYCL runtime variables:

| Variable | Use |
|---|---|
| `ONEAPI_DEVICE_SELECTOR` | Selects a SYCL device, such as a specific Level Zero GPU. |
| `GGML_SYCL_ENABLE_FLASH_ATTN` | Enables or disables Flash Attention in the SYCL backend. |
| `GGML_SYCL_USE_LEVEL_ZERO_API` | Uses the Level Zero allocation path when build-time support is available. Set to `0` to disable it. |
| `GGML_SYCL_ENABLE_DNN` | Enables oneDNN at runtime; set to `0` to disable it. |
| `GGML_SYCL_GET_MEM_API` | Selects Level Zero (`0`) or the legacy SYCL API (`1`) for device-memory information. |
| `ZES_ENABLE_SYSMAN` | Helps query free GPU memory in some Intel GPU setups. |

---

## OpenCL

OpenCL support is documented upstream mainly for Qualcomm Adreno GPUs and
Snapdragon devices. It may also work on certain other OpenCL-capable GPUs, but
SYCL is usually preferred for modern Intel GPU workflows.

```bash
CMAKE_ARGS="-DGGML_OPENCL=ON" \
  python -m pip install "llama-cpp-python @ git+https://github.com/JamePeng/llama-cpp-python.git"
```

Useful OpenCL CMake options:

| Option | Default | Use |
|---|---|---|
| `GGML_OPENCL_EMBED_KERNELS` | `ON` | Embeds OpenCL kernels into the built binary or library. |
| `GGML_OPENCL_USE_ADRENO_KERNELS` | `ON` | Enables kernels optimized for Adreno. |

For Linux builds where OpenCL headers and ICD loader are installed in a custom
prefix, pass that location through `CMAKE_PREFIX_PATH`.

---

## CANN

CANN is the Ascend NPU backend for Linux on x86-64 and arm64. Install a
compatible Ascend driver, CANN Toolkit, and operator package for your chip.
See the [vendored CANN guide](../../vendor/llama.cpp/docs/backend/CANN.md#linux)
for the installation steps.

### Set up the Toolkit environment

Run the Toolkit environment script in the shell you will use to build and run
the package. Adjust the path to match your installation.

```bash
source /usr/local/Ascend/cann/set_env.sh
npu-smi info
```

The script sets `ASCEND_TOOLKIT_HOME` and the runtime library search path.
`npu-smi info` checks that the driver can see the NPU.

### Build options

| CMake option | Default | Usage |
|---|---|---|
| `GGML_CANN` | Unset (disabled) | Set `ON` to build the CANN backend. |
| `CANN_INSTALL_DIR` | Uses `ASCEND_TOOLKIT_HOME` when unset | Set this to the Toolkit root if CMake cannot find the Toolkit or you need a specific installation. |
| `SOC_TYPE` | Auto-detected using `npu-smi info` | Set the target chip explicitly if detection fails, for example `Ascend910B` or `Ascend310P`. |
| `USE_ACL_GRAPH` | `OFF` | Set `ON` to compile ACL Graph support on compatible chips. Keep it `OFF` on 310P. |

```bash
CMAKE_ARGS="-DGGML_CANN=ON -DCMAKE_BUILD_TYPE=Release" \
  python -m pip install "llama-cpp-python @ git+https://github.com/JamePeng/llama-cpp-python.git"
```

If CMake cannot detect the SoC, add `SOC_TYPE` to `CMAKE_ARGS`. For example,
from the root of a local clone targeting an Ascend 310P:

```bash
CMAKE_ARGS="-DGGML_CANN=ON -DSOC_TYPE=Ascend310P -DUSE_ACL_GRAPH=OFF" \
  python -m pip install --force-reinstall --no-cache-dir .
```

Use `-DSOC_TYPE=Ascend910B` for a 910B target. If the Toolkit path also
needs to be set explicitly, add `-DCANN_INSTALL_DIR=/path/to/toolkit`.

### Ascend 310P limitations

On 310P, CMake rejects `USE_ACL_GRAPH=ON`. The runtime variable
`GGML_CANN_ACL_GRAPH` controls graph execution in builds that already include
ACL Graph support.

Use an FP16 GGUF model to verify NPU inference on 310P. BF16 is unsupported.
Q4_0 and Q8_0 have partial support for data conversion and buffers, and Q8_0
also supports `GET_ROWS`. The 310P backend lacks quantized `MUL_MAT` and
`MUL_MAT_ID` for both types, so those paths do not provide full quantized
model offload. See the [vendored CANN data type table](../../vendor/llama.cpp/docs/backend/CANN.md#datatype-supports).

---

## ZenDNN and zDNN

ZenDNN and zDNN are different backends.

| Backend | Hardware | CMake option |
|---|---|---|
| ZenDNN | AMD Zen CPUs, especially AMD EPYC | `-DGGML_ZENDNN=ON` |
| zDNN | IBM Z / LinuxONE with NNPA acceleration | `-DGGML_ZDNN=ON -DZDNN_ROOT=/path/to/zdnn` |

ZenDNN can be downloaded and built automatically by CMake:

```bash
CMAKE_ARGS="-DGGML_ZENDNN=ON -DCMAKE_BUILD_TYPE=Release" \
  python -m pip install "llama-cpp-python @ git+https://github.com/JamePeng/llama-cpp-python.git"
```

If you already have a ZenDNN installation:

```bash
CMAKE_ARGS="-DGGML_ZENDNN=ON -DZENDNN_ROOT=/path/to/ZenDNN/build/install" \
  python -m pip install "llama-cpp-python @ git+https://github.com/JamePeng/llama-cpp-python.git"
```

zDNN requires a zDNN library installation first:

```bash
CMAKE_ARGS="-DGGML_ZDNN=ON -DZDNN_ROOT=/opt/zdnn-libs" \
  python -m pip install "llama-cpp-python @ git+https://github.com/JamePeng/llama-cpp-python.git"
```

ZenDNN currently accelerates matrix multiplication paths and may fall back to
the standard CPU backend for other operations.

---

## Dynamic Backend Wheels

The README notes that newer preview wheels may be built with:

```text
GGML_BACKEND_DL=ON
GGML_CPU_ALL_VARIANTS=ON
```

This mode also requires `BUILD_SHARED_LIBS=ON`. `GGML_NATIVE=ON` is incompatible
with the dynamic CPU backend path; use `GGML_NATIVE=OFF` for portable wheels.

In that build mode, CPU backend variants are installed as separate runtime
libraries under:

```text
site-packages/llama_cpp/lib
```

Examples include:

```text
ggml-cpu-x64
ggml-cpu-sse42
ggml-cpu-haswell
ggml-cpu-skylakex
ggml-cpu-alderlake
ggml-cpu-zen4
```

The available variants depend on the compiler. For example, vendor skips
`cooperlake`, `sapphirerapids`, and `zen4` with MSVC. Use the Windows
LLVM/Clang toolchain used by the wheel workflows to build those variants.

Based on the current top-level `CMakeLists.txt`, this project installs many
`llama`, `ggml`, CPU-variant, accelerator backend, and `mtmd` targets into the
Python package runtime directory when those targets are available.

### Windows OpenMP

For an MSVC build, prefer the OpenMP runtime supplied by the same Visual
Studio toolset used to compile the backend. Check the DLL dependencies of
the resulting backend to confirm which runtime it links against. The wheel's
`libomp140.x86_64.dll` is the LLVM OpenMP runtime supplied by Visual Studio
VC143 and is used by backends linked against that runtime.

The Python package's CMake build looks for this DLL in the following order:

1. The file specified by the `LLAMA_CPP_OPENMP_RUNTIME_DLL` CMake option.
2. The Visual Studio 2022 VC143 LLVM OpenMP runtime in the supported
   Enterprise and Build Tools paths.
3. `C:/Windows/System32/libomp140.x86_64.dll` as a fallback.

The build copies the selected DLL into `llama_cpp/lib` alongside the backend
DLLs. Python preloads it from that directory before loading ggml. If several
OpenMP runtimes are installed locally, prefer an LLVM/Clang build in a clean
environment and explicitly select the matching Visual Studio LLVM OpenMP DLL
with `-DLLAMA_CPP_OPENMP_RUNTIME_DLL=<full path to libomp140.x86_64.dll>`
to avoid relying on runtime discovery order.

For a standalone vendor build with Clang on Windows, `GGML_OPENMP_FETCH=ON`
downloads LLVM OpenMP and installs `libomp.dll` and its license into the
native runtime directory. In a Python build, that vendor install rule targets
`llama_cpp/bin`. The Python loader only preloads
`llama_cpp/lib/libomp140.x86_64.dll` and does not add `llama_cpp/bin` to its
DLL search path. A backend linked against `libomp.dll` therefore needs Windows
to find that DLL through another search location. Keep `GGML_OPENMP_FETCH`
disabled for Python wheels unless DLL packaging and loading are adapted for
that runtime.

---

## Upgrading and Rebuilding

Use `--upgrade`, `--force-reinstall`, and `--no-cache-dir` when you need to
force a rebuild with new CMake options:

```bash
CMAKE_ARGS="-DGGML_CUDA=on" \
  python -m pip install --upgrade --force-reinstall --no-cache-dir \
  "llama-cpp-python @ git+https://github.com/JamePeng/llama-cpp-python.git"
```

This is important because `pip` may otherwise reuse cached wheels or build
artifacts from a previous backend configuration.

For local editable builds, clean old native artifacts before rebuilding when
switching backends:

```bash
make clean
python -m pip install --verbose -e .
```

On Windows, if `make` is not available, remove `_skbuild` and old native
libraries under `llama_cpp/lib` manually before reinstalling.

---

## Verify Installation

Check that the package imports:

```bash
python -c "import llama_cpp; print(llama_cpp.__version__)"
```

Check where the package was installed:

```bash
python -c "import llama_cpp, pathlib; print(pathlib.Path(llama_cpp.__file__).parent)"
```

Check the bundled native runtime libraries:

```bash
python -c "import llama_cpp, pathlib; print(list((pathlib.Path(llama_cpp.__file__).parent / 'lib').glob('*')))"
```

Run a minimal model load after downloading a GGUF model:

```python
from llama_cpp import Llama

llm = Llama(
    model_path="./model.gguf",
    n_gpu_layers=0,
    verbose=False,
)

output = llm("Hello,", max_tokens=8)
print(output["choices"][0]["text"])
```

For GPU builds, `n_gpu_layers="auto"` (or `-1`) lets llama.cpp choose the offload
count. Use `"all"` (or `-2`) to request all possible layers, or a positive integer
for an explicit layer limit:

```python
from llama_cpp import Llama

llm = Llama(
    model_path="./model.gguf",
    n_gpu_layers=-1,
)
```

---

## Development Workflow

Common local development commands:

```bash
git clone https://github.com/JamePeng/llama-cpp-python --recursive
cd llama-cpp-python
python -m pip install --upgrade pip
python -m pip install -e ".[test]"
python -m pytest
```

For local model-backed checks, set `LLAMA_TEST_TRANSFORMER_MODEL`,
`LLAMA_TEST_HYBRID_MODEL`, and `LLAMA_TEST_MMPROJ` to compatible local GGUF paths.
Unconfigured model checks are skipped locally; a configured missing file or a
load failure is an error. Actions requires these paths and prepares pinned
models in one job, then shares a model artifact across its environment matrix.

The repository also includes a `Makefile` with useful targets:

| Target | Purpose |
|---|---|
| `make build` | Editable build with verbose output. |
| `make build.cuda` | Editable build with `GGML_CUDA=on`. |
| `make build.openblas` | Editable build with OpenBLAS. |
| `make build.openvino` | Editable build with OpenVINO. |
| `make build.vulkan` | Editable build with Vulkan. |
| `make build.sycl` | Editable build with SYCL. |
| `make test` | Run pytest with verbose tracing. |
| `make clean` | Remove local native build artifacts. |

When testing a different `llama.cpp` commit, update the `vendor/llama.cpp`
submodule, clean the local build, and reinstall. If the upstream C API changes,
the ctypes declarations in `llama_cpp/llama_cpp.py` may also need to be updated.

---

## Common Installation Pitfalls

| Symptom | Likely cause | What to try |
|---|---|---|
| CMake cannot find a compiler | Build tools are missing or not available in the current shell. | Install platform build tools and reopen the terminal. On Windows, use a Developer PowerShell or initialize Visual Studio build variables. |
| Build ignores new backend flags | `pip` reused a cached wheel or previous build. | Reinstall with `--force-reinstall --no-cache-dir`, and clean `_skbuild` for local builds. |
| CUDA backend does not build | CUDA Toolkit is missing, incompatible, or not on `PATH`. | Verify `nvcc --version`, CUDA driver compatibility, and `CUDA_PATH` on Windows. |
| CUDA build targets the wrong GPU generation | Native architecture detection picked the build machine GPU, or `nvcc` could not detect it. | Use `-DGGML_NATIVE=OFF` for portability or set `-DCMAKE_CUDA_ARCHITECTURES=...` explicitly. |
| Native library fails to load on Windows | Required DLLs are missing from `PATH` or `llama_cpp/lib`. | Check `llama_cpp/lib` for `llama.dll`, `ggml*.dll`, backend DLLs, and runtime DLLs such as OpenMP or CUDA dependencies. |
| GPU is not used at runtime | The package was built without that backend or `n_gpu_layers` is `0`. | Rebuild with the correct CMake backend flag and set `n_gpu_layers` to a positive value or `-1`. |
| OpenVINO GPU or NPU behaves unexpectedly | Runtime device selection or context size is unsuitable. | Check `GGML_OPENVINO_DEVICE` and reduce context size for NPU. |
| SYCL device is not selected | oneAPI environment or device selector is missing. | Source oneAPI setup and set `ONEAPI_DEVICE_SELECTOR` for the intended device. |
| Submodule files are missing | Repository was cloned without `--recursive`. | Run `git submodule update --init --recursive`. |

For detailed diagnostics, see [Runtime Troubleshooting](troubleshooting.md).

---

## Related Links

* [Wiki index](index.md)
* [Llama Core](core/Llama.md)
* [README Installation](https://github.com/JamePeng/llama-cpp-python/blob/main/README.md#installation)
* [llama.cpp build documentation](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md)
* [llama.cpp backend documentation](https://github.com/ggml-org/llama.cpp/tree/master/docs/backend)
