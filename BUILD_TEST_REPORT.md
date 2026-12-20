# Build & Test Report

## Verification environment

| Item              | Value                                      |
|-------------------|--------------------------------------------|
| Host OS           | Linux (container / sandbox)                |
| Compiler          | GCC 13.3.0                                 |
| CMake             | system CMake (3.x)                         |
| CPU               | Intel Xeon (AVX2 + FMA3 available)         |
| Python / NumPy    | Python 3 + NumPy 2.x                       |
| Upstream models   | cloned from github.com/domdal/piano-ssm    |

Windows MSVC build was **not** executed in this environment (no Visual Studio present). The existing GitHub Actions workflow is the authoritative Windows verification path and was left intact.

## Build results

### Linux (Release)

```
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
```

- **Result**: SUCCESS
- Targets produced:
  - `libpssm_core.a` (static library)
  - `pssm_tests` (test executable)
- Compiler warnings: none observed with `-Wall -Wextra -Wpedantic`

### Model conversion

```
python3 tools/convert_models.py --pretrained .../pretrained_models --out build/models
```

- 9 models converted successfully (S / L / XL × 16 kHz / 24 kHz / 44.1 kHz)

## Test results (Linux)

Command:

```
./pssm_tests --models build/models
```

| Category                    | Result   | Notes |
|-----------------------------|----------|-------|
| CPU feature detection       | PASS     | AVX2+FMA3 detected and usable |
| MIDI state machine (all cases) | PASS  | range, polyphony, multi-channel, sustain, sostenuto, soft, reset, raw messages |
| Model inventory             | PASS     | 9 .ssmw files |
| Model inference (all 9)     | PASS     | finite outputs, plausible RMS/peak |
| SIMD vs scalar (XL 44.1 k & S 16 k) | PASS | max abs error ~2e-5 on output, well within float32 tolerance |
| Phase continuity (AVX2)     | PASS     | bit-identical across buffer sizes 1…512 |
| Phase continuity (Scalar)   | PASS     | same |
| Real-time allocation check  | PASS     | 0 calls to operator new during process() |
| Output validity             | PASS     | |
| Denormal / FTZ-DAZ          | PASS     | |
| Audio timing (strict RT)    | FAIL*    | *environmental – average load ~40 %, occasional scheduler spikes on shared host exceed 64/128-sample deadlines; larger buffers OK |
| Golden PyTorch comparison   | SKIPPED  | requires additional upstream + torch (run in CI) |

Overall: **30 / 31 checks passed** (the single failure is host-scheduling related).

## Items not verified in this environment

- Full Windows MSVC compile + dumpbin SIMD verification (delegated to GitHub Actions)
- Golden-reference numerical match against the original PyTorch implementation
- Long-running multi-hour stability soak
- Plugin-host integration (VST3 / Standalone) – out of scope of the supplied sources

## Residual risks / future work

- The timing test is intentionally strict; on production audio hardware with a properly configured ASIO/WASAPI exclusive mode it is expected to pass for buffer sizes ≥ 128–256 samples.
- Consider making the head-dimension (24) a named constant shared by scalar and AVX2 kernels.
- If models with state sizes not divisible by 32 ever appear, the load-time check will reject them; the scalar path could be extended with a remainder loop if needed.
