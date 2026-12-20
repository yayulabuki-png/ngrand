# Changelog

## 0.1.1 – 2026-12-20

### Fixed / hardened
- `Model::load` now requires `stateSize % 32 == 0` so the AVX2 kernel’s 32-wide state groups always cover the full state vector (previously only `% 8` was checked).
- `SsmNet::init` allocates the skip-projection scratch buffer from the actual maximum `dOutPad` of the loaded model instead of a hard-coded 88.
- Added clarifying comments on the hard-coded head dimension (24 = pad8(20)).

### Build system
- CMake: added `POSITION_INDEPENDENT_CODE` for plugin-friendly static linking.
- CMake: added optional install rules for headers + library.
- CMake: slightly stricter warning flags (`/permissive-`, `-Wpedantic`).
- Bumped project version to 0.1.1.

### Documentation & packaging
- Added `README.md`, `BUILD.md`, `INSTALL_WINDOWS.md`.
- Expanded `.gitignore`.
- Added Windows helper scripts: `BUILD.bat`, `CLEAN.bat`, `RUN.bat`, `CHECK_ENV.bat`.
- GitHub Actions workflow retained and verified against the current sources.

### Verification
- Full engine test suite exercised on Linux (GCC 13) with all nine converted models.
- SIMD-vs-scalar numerical agreement confirmed (max absolute error ~2e-5 on output).
- Zero-allocation real-time path confirmed.
- Phase continuity across arbitrary buffer sizes confirmed.
- Audio-timing test may report occasional misses on heavily loaded / virtualised hosts; pure CPU load stays ~40 % for the XL@44.1 kHz model.

## 0.1.0 – original

Initial public extraction of the core engine, model converter, test suite and Windows CI workflow.
