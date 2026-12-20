# Build instructions

## Supported and validated target

| Target | Toolchain | Status |
|---|---|---|
| Windows x64 | Visual Studio 2022 / MSVC | Primary CI target; Standalone and VST3 are built |
| Linux / macOS | GCC / Clang | Core engine is portable; JUCE product packaging is not CI-validated |

## Prerequisites

- CMake 3.22 or newer.
- C++17 compiler.
- Git (CMake FetchContent retrieves JUCE 9.0.7).
- Python 3 and the dependencies described in `INSTALL_WINDOWS.md` when converting models or generating reference output.

## Configure and build

The CMake option `PSSM_BUILD_JUCE_HOSTS` defaults to `ON`. It adds a shared JUCE AudioProcessor/editor and the VST3 and Standalone formats.

Windows / Visual Studio 2022:

```cmd
BUILD.bat
```

Manual configure/build:

```cmd
cmake -S . -B build -G "Visual Studio 17 2022" -A x64 -DPSSM_BUILD_JUCE_HOSTS=ON
cmake --build build --config Release --parallel
```

For a core-only build without JUCE:

```cmd
cmake -S . -B build-core -DPSSM_BUILD_JUCE_HOSTS=OFF -DPSSM_BUILD_TESTS=ON
cmake --build build-core --config Release --parallel
```

The only translation unit compiled with AVX2/FMA3 flags is `src/core/ssm_kernel_avx2.cpp`. Other project code stays baseline so the runtime can select the scalar kernel on CPUs that do not support AVX2/FMA3.

## Product outputs

With Visual Studio 2022, the JUCE artefacts are generated under:

```text
build/PianoSSMPlugin_artefacts/Release/Standalone/Piano-SSM.exe
build/PianoSSMPlugin_artefacts/Release/VST3/Piano-SSM.vst3
```

The Windows CI additionally stages a ZIP with the Standalone executable, VST3 bundle, nine-model bank, README and NOTICE files.

## Tests

After converting the models and packaging the model bank:

```cmd
build\Release\pssm_tests.exe --models build\models --bank build\PianoSSM_Bank.pssmb --report build\test_results.json
```

Optional test flags:

- `--golden <dir>` compares output with original PyTorch reference output.
- `--report <file.json>` writes machine-readable test results.

The Windows CI checks the engine, MIDI/pedals, model bank selection, sample-offset MIDI scheduling, SIMD/scalar agreement, PyTorch golden outputs, phase continuity, denormal handling and realtime allocation/timing.

## Model conversion

The upstream `.pth` checkpoints are converted to `.ssmw` files and packed into `PianoSSM_Bank.pssmb` using:

```cmd
python tools\convert_models.py --pretrained upstream\piano-ssm\pretrained_models --out build\models
python tools\pack_model_bank.py --models build\models --out build\PianoSSM_Bank.pssmb --manifest build\model_bank_manifest.json
```

The converted weights carry the same CC BY-NC-SA 4.0 licence as the original checkpoints. See `NOTICE.md`.

## Install optional core library

```cmd
cmake --install build --prefix C:\\some\\install\\folder
```

Headers are installed under `include/pssm/` and the static library under `lib/`.
