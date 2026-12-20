# Piano-SSM Engine (pssm_core)

High-performance C++ implementation of the **Piano-SSM** diagonal state-space model for real-time MIDI-to-raw-audio synthesis.

This repository contains the portable, real-time-safe core engine that was designed to be shared by a Standalone application and a VST3 plug-in. It provides:

- CPUID + XGETBV runtime detection of AVX2 + FMA3
- Scalar double-precision reference kernels
- Highly optimised AVX2 + FMA3 fused kernels (float32)
- Full MIDI note / sustain / sostenuto / soft-pedal state machine
- Zero-allocation, lock-free audio callback path
- Native `.ssmw` weight format plus a single selectable `.pssmb` model bank
- Runtime model catalog for S / L / XL and 16 / 24 / 44.1 kHz choices, with year-head metadata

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
python tools/pack_model_bank.py --models build/models \
  --out build/PianoSSM_Bank.pssmb --manifest build/model_bank_manifest.json

# 2. Build
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel

# 3. Run the test suite
./build/pssm_tests --models build/models --bank build/PianoSSM_Bank.pssmb
```

## Quick start (Windows)

See `INSTALL_WINDOWS.md` and the supplied `BUILD.bat`.

Or use GitHub Actions (see `.github/workflows/build.yml`).

## Project layout

```
src/core/          Core engine sources (headers are public API; includes ModelBank selection API)
tests/             Self-contained test suite (no external deps)
tools/             Model conversion & verification scripts
.github/workflows/ CI (Windows + MSVC + model conversion + golden tests)
```

## Licence

- Engine source: licence not yet chosen by the original author (see `NOTICE.md`)
- Pre-trained weights: CC BY-NC-SA 4.0 (attribution + non-commercial + share-alike)

## Building a larger product

The static library `pssm_core` exposes `ModelBank`, `Model`, `Synth`, `SsmNet`, and `MidiState`. A host can populate its model-size and sample-rate selectors from `ModelBank::choice(i)`, load the user's selection with `ModelBank::load(size, sampleRate, model, error)`, then show the available year-head choices from `ModelChoice::years`. Apply `Synth::setHead(index)` for the selected head. Open and load models before starting the audio callback; do not switch/load models from the realtime audio thread. The `.pssmb` file contains the nine original converted models unchanged, and only the selected entry is loaded into memory.

## Selectable model bank

After converting the nine upstream checkpoints, create the single-file bank:

```bash
python tools/pack_model_bank.py --models build/models \
  --out build/PianoSSM_Bank.pssmb --manifest build/model_bank_manifest.json
```

The UI can present the three model sizes (S / L / XL), the three engine sample rates (16 / 24 / 44.1 kHz), and the ten year heads (2004, 2006, 2008, 2009, 2011, 2013, 2014, 2015, 2017, 2018). These are explicit user choices; no models are blended. The current repository is still the DSP/core library and does not yet contain the JUCE Standalone/VST3 graphical host, so the selector API is ready for those host controls but is not itself a rendered GUI.
