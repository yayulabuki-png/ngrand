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

- CMake ≥ 3.22
- JUCE 9.0.7 (fetched automatically when JUCE host builds are enabled)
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

# 2. Build the core, VST3 and Standalone targets (JUCE 9.0.7 is fetched by CMake)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DPSSM_BUILD_JUCE_HOSTS=ON
cmake --build build --parallel

# 3. Run the engine and model-bank tests
./build/pssm_tests --models build/models --bank build/PianoSSM_Bank.pssmb
```

## Quick start (Windows)

For the ready-to-run Standalone and VST3 package, extract `PianoSSM-Windows-x64.zip` and follow the steps in [INSTALL_WINDOWS.md](INSTALL_WINDOWS.md). The Standalone executable expects `PianoSSM_Bank.pssmb` beside it. The VST3 bundle carries the same bank under `Contents/Resources`; load it from the editor's **Load Model Bank** button.

To build from source, see [INSTALL_WINDOWS.md](INSTALL_WINDOWS.md) and run `BUILD.bat`. The Windows CI pipeline (see `.github/workflows/build.yml`) builds and tests both product formats.

## Project layout

```
src/core/          Core engine sources and model-bank API
src/plugin/        Shared JUCE AudioProcessor and editor for Standalone/VST3
tests/             Engine, model-bank, MIDI and realtime validation
tools/             Model conversion, bank packaging and reference generation
.github/workflows/ Windows/MSVC builds, model conversion, tests and release packaging
```

## Modern editor and MIDI input

The JUCE editor uses a wide dB master fader, dedicated model and MIDI-channel controls, live diagnostics, and a full-range A0–C8 on-screen keyboard. MIDI 1.0 channel-voice input supports OMNI or a selected channel, per-channel note/pedal state, 14-bit channel volume/expression, and parsed pressure, pitch-bend and program messages. See [MIDI input and performance compatibility](docs/MIDI_COMPATIBILITY.md) for supported behaviour and model limitations; parsed messages are not necessarily audible controls.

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

The UI can present the three model sizes (S / L / XL), the three engine sample rates (16 / 24 / 44.1 kHz), and the ten year heads (2004, 2006, 2008, 2009, 2011, 2013, 2014, 2015, 2017, 2018). These are explicit user choices; no models are blended. The JUCE VST3 and Standalone formats share the same editor. Users can load the single model-bank file, choose model size, engine rate, and year head, then apply the selection. The editor also includes an on-screen keyboard for MIDI audition. The engine-rate stream is resampled to the host/device rate.

## Audio-noise diagnosis and validation

The investigation of the reported L-versus-XL and 44.1-versus-48 kHz sizzling/crackling symptoms is documented in [docs/NOISE_DIAGNOSTICS_AND_VALIDATION.md](docs/NOISE_DIAGNOSTICS_AND_VALIDATION.md). It records the model-reference and idle-state tests, the JUCE host-rate conversion change, failed-test analysis, final Windows CI results, generated diagnostic artifacts, and remaining real-device verification work. The investigation is not marked resolved until user-device audio captures are analysed.
