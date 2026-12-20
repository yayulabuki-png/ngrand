# Piano-SSM Engine (pssm_core)

High-performance C++ implementation of the **Piano-SSM** diagonal state-space model for real-time MIDI-to-raw-audio synthesis.

This repository contains the portable, real-time-safe core engine that was designed to be shared by a Standalone application and a VST3 plug-in. It provides:

- CPUID + XGETBV runtime detection of AVX2 + FMA3
- Scalar double-precision reference kernels
- Highly optimised AVX2 + FMA3 fused kernels (float32)
- Full MIDI note / sustain / sostenuto / soft-pedal state machine
- Zero-allocation, lock-free audio callback path
- Native `.ssmw` weight format (converted from the original PyTorch checkpoints)

## Paper & upstream

- Paper: D. Dallinger et al., “Piano-SSM: Diagonal State Space Models for Efficient MIDI-to-Raw Audio Synthesis”, DAFx25
- Original models: https://github.com/domdal/piano-ssm (commit `68dfff3c…`)
- Weights are licensed **CC BY-NC-SA 4.0** (non-commercial). See `NOTICE.md`.

## Requirements

- CMake ≥ 3.20
- C++17 compiler
  - Windows: Visual Studio 2022 (MSVC) recommended
  - Linux / macOS: GCC ≥ 9 or Clang ≥ 10
- Python 3.8+ with NumPy (only needed to convert `.pth` → `.ssmw`)

AVX2 + FMA3 is **not** required at compile time; the engine falls back to the scalar path automatically when the CPU lacks the features.

## Quick start (Linux / macOS)

```bash
# 1. Convert the upstream .pth checkpoints (once)
git clone https://github.com/domdal/piano-ssm upstream/piano-ssm
python tools/convert_models.py \
  --pretrained upstream/piano-ssm/pretrained_models \
  --out build/models

# 2. Build
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel

# 3. Run the test suite
./build/pssm_tests --models build/models
```

## Quick start (Windows)

See `INSTALL_WINDOWS.md` and the supplied `BUILD.bat`.

Or use GitHub Actions (see `.github/workflows/build.yml`).

## Project layout

```
src/core/          Core engine sources (headers are public API)
tests/             Self-contained test suite (no external deps)
tools/             Model conversion & verification scripts
.github/workflows/ CI (Windows + MSVC + model conversion + golden tests)
```

## Licence

- Engine source: licence not yet chosen by the original author (see `NOTICE.md`)
- Pre-trained weights: CC BY-NC-SA 4.0 (attribution + non-commercial + share-alike)

## Building a larger product

The static library `pssm_core` is intentionally small and has a clean C++ API (`Synth`, `SsmNet`, `MidiState`, `Model`). Link it into a Standalone host or a VST3 / CLAP / AU wrapper. All real-time methods are allocation-free and thread-safe when each instance is used from a single audio thread.

## Continuous integration

The Windows x64/MSVC workflow in `.github/workflows/build.yml` runs on every
`push`, `pull_request`, and manual `workflow_dispatch`. It pins the two
upstream repositories, verifies all nine checkpoint hashes, converts the model
weights, generates PyTorch reference outputs, builds Release with MSVC 2022,
checks the compiled AVX2/FMA3 and scalar machine code, and runs the engine tests.
The generated reports and disassembly logs are published as the
`engine-results` workflow artifact. Model weights are not committed or uploaded
as workflow artifacts.
