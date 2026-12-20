# Build instructions

## Supported platforms

| Platform | Compiler          | Notes                                      |
|----------|-------------------|--------------------------------------------|
| Windows  | MSVC 2022 (x64)   | Primary CI target; AVX2 object verified    |
| Linux    | GCC 9+ / Clang 10+| Fully supported                            |
| macOS    | Apple Clang       | Supported (AVX2 only on Intel Macs)        |

## Prerequisites

- CMake 3.20 or newer
- A C++17 compiler
- (Optional) Python 3 + NumPy to produce `.ssmw` weight files from the upstream `.pth` checkpoints

## Configure & build

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
```

On Windows with Visual Studio:

```cmd
cmake -S . -B build -G "Visual Studio 17 2022" -A x64
cmake --build build --config Release --parallel
```

The only translation unit that is compiled with AVX2/FMA flags is `src/core/ssm_kernel_avx2.cpp`. All other code stays baseline so that the binary can still run on older CPUs (it simply selects the scalar kernel at runtime).

## Tests

```bash
# After converting models (see tools/convert_models.py)
./build/pssm_tests --models build/models
# or on Windows:
build\Release\pssm_tests.exe --models build\models
```

Useful optional flags:

- `--golden <dir>` – compare against PyTorch golden outputs
- `--report <file.json>` – write machine-readable results

## Generating the native weight files

```bash
git clone https://github.com/domdal/piano-ssm upstream/piano-ssm
# (optionally pin the commit used by CI)
python tools/convert_models.py \
  --pretrained upstream/piano-ssm/pretrained_models \
  --out build/models
```

The resulting `.ssmw` files are covered by the same CC BY-NC-SA 4.0 licence as the original checkpoints.

## Install (optional)

```bash
cmake --install build --prefix /path/to/prefix
```

Headers are installed under `include/pssm/` and the static library under `lib/`.
