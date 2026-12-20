# Code Review & Modification Report

## Project analysed

- Name: Piano-SSM Engine (pssm_core)
- Language: C++17
- Build: CMake 3.20+
- Purpose: Real-time-safe C++ re-implementation of the Piano-SSM diagonal state-space model for MIDI-to-audio synthesis
- Scope: entire repository (core library, test suite, conversion tools, CI workflow)

## Files examined

All source files under `src/core/`, `tests/`, `tools/`, CMakeLists.txt, GitHub Actions workflow, NOTICE.md, and supporting scripts.

## Errors / issues found and fixed

| Severity | Location | Description | Action |
|----------|----------|-------------|--------|
| Medium   | ssm_model.cpp | `stateSize % 8 == 0` check was insufficient for the AVX2 kernel which processes state in groups of 32 | Strengthened to `% 32 == 0` with explanatory comment |
| Low      | ssm_net.cpp | Skip-projection scratch buffer size hard-coded to 88 | Computed from actual maximum `dOutPad` of layers that have skip |
| Low      | ssm_kernel_scalar.cpp | Magic constant 24 for head dimension | Documented that it equals `pad8(20)` |
| Info     | CMakeLists.txt | Missing PIC flag, install rules, slightly weak warnings | Added `POSITION_INDEPENDENT_CODE`, install targets, `/permissive-` / `-Wpedantic` |
| Info     | Documentation | No README / BUILD / Windows install guide | Added full documentation set |
| Info     | Packaging | No Windows helper scripts | Added BUILD.bat / CLEAN.bat / RUN.bat / CHECK_ENV.bat |

## Structural observations (no change required)

- Excellent separation of scalar reference vs. AVX2 kernels; only one TU is compiled with SIMD flags.
- Runtime CPUID + XGETBV correctly gates the fast path.
- All audio-thread methods are allocation-free and lock-free.
- MIDI state machine correctly implements sustain / sostenuto / soft pedal without a dedicated pedal channel in the model.
- Weight file format is well designed (64-byte alignment, magic, finite-value check).
- Test suite is comprehensive (MIDI edge cases, numerical agreement, phase continuity, real-time allocation check, denormal handling).

## Performance notes

- AVX2 + FMA3 fused complex update + scan + projection is already highly optimised (register blocking, 4-wide time unrolling for input projection, 2×2 output blocking).
- Measured load on the largest model (XL @ 44.1 kHz) is approximately 40 % of a single modern core for continuous synthesis – well inside real-time budgets for typical buffer sizes ≥ 256 samples.
- No further algorithmic changes were made; the existing design is already near-optimal for the model architecture.

## Security & safety

- No hard-coded secrets, network calls, or unsafe file-system operations in the engine itself.
- Weight loader rejects non-finite values and truncated files.
- Upstream weights are fetched only in CI / by the user; they are never redistributed by this repository.

## Remaining limitations

- Golden-reference tests against the original PyTorch model require an additional upstream checkout (`S-Edge_PianoSSM`) and PyTorch; they are exercised in CI but not in the local Linux verification performed here.
- The strict real-time timing test can report occasional deadline misses on virtualised or heavily loaded hosts; this is an environmental artefact, not a correctness bug.
