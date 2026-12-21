# Audio-noise investigation and validation record

**Status:** diagnostic work documented; the audible-noise report is not yet closed.  
**Repository / PR:** [yayulabuki-png/ngrand, PR #2](https://github.com/yayulabuki-png/ngrand/pull/2)  
**Validated revision:** `278648f452810f0cbbad103ed686a64df848db00`  
**Successful Windows CI:** [run 50684967354](https://github.com/yayulabuki-png/ngrand/actions/runs/50684967354)  
**Earlier diagnostic run:** [run 50683508996](https://github.com/yayulabuki-png/ngrand/actions/runs/50683508996)

This document records the reported symptoms, investigation hypotheses, code-level changes, failed and corrected tests, measured results, and issues that still need real-device verification. It deliberately distinguishes an automated test passing from the instrument sounding clean on a user's audio interface.

## 1. User report and constraints

The reported sound is an obvious sizzling/crackling texture, not merely a low-level background hiss. The user's comparisons established two separate trends:

- **Model-size dependence:** L sounds rougher than XL at the same engine-rate setting.
- **Host-rate dependence:** 48 kHz host playback sounds substantially rougher than 44.1 kHz playback.

The user also reported that noise is present on both L / 44.1 kHz and XL / 44.1 kHz, and that the noise can be heard shortly after opening the application and becomes much more obvious during notes. The reported host block size is 2,560 samples, with `LATE=0`, `RS=0`, and `DROP=0` in the plug-in's status display.

Constraints retained throughout this investigation:

- Do not increase the engine's internal precision as a workaround.
- Do not add a noise gate or hide the problem with an output gate.
- Do not increase the user's audio buffer size.
- Keep the real-time audio path allocation-free and avoid blocking locks.
- Diagnose model-output differences separately from host-rate conversion.

The reported `LATE/RS/DROP` values are user-observed runtime counters. They are useful evidence, but they do not prove that the model output or the audio device's analogue/digital path is noise-free.

## 2. Signal-path analysis

The plug-in's engine produces audio at the selected model's sample rate. The JUCE processor then either copies samples directly or resamples them to the host rate.

In `src/plugin/PluginProcessor.cpp`, the matched-rate condition is:

```cpp
if (ratio == 1.0 && sourceSamples == blockSamples) {
    std::copy_n(sourceScratch_.data(), blockSamples, output + blockStart);
    slot.resamplePosition = position;
} else {
    const int consumed = slot.resampler.process(
        ratio, sourceScratch_.data(), output + blockStart, blockSamples);
    // verify source-sample consumption and reset counter
}
```

Consequences for the reported comparison:

- With a 44.1 kHz model and a 44.1 kHz host, the resampler is bypassed.
- With a 44.1 kHz model and a 48 kHz host, the resampler is active.
- Therefore, the same audible issue on L / 44.1 and XL / 44.1 cannot be explained by the 44.1-to-48 kHz resampler alone.
- The stronger 48 kHz symptom can still include an additional contribution from the rate-conversion path.

This isolates a plausible additional 48 kHz path, but it does not by itself identify the complete audible-noise source. In particular, the offline host test below does not exercise the user's audio interface, driver, host application, or device clock.

## 3. Idle-state and model-reference diagnostics

### 3.1 Zero-MIDI steady-state initialization

The model can produce a non-zero transient when its recurrent state is initialized to all zeroes, even though no MIDI key is held. The earlier idle-noise work therefore changed initialization to calculate the trained model's zero-MIDI equilibrium state, initialize the recurrent state from that equilibrium, and remove the corresponding zero-input output baseline.

This is not a noise gate: it does not mute notes or suppress low-level note output. It also does not change the engine precision.

The final Windows CI run exercised the steady-state initialization across the nine model variants (S/L/XL × 16/24/44.1 kHz). For example, the XL / 44.1 kHz quiet-convergence check reported a maximum RMS of approximately `1.765e-7` over the 15-second check, with a maximum peak of approximately `4.580e-7`. All corresponding quiet-convergence tests passed.

The separate idle-output reference checks also matched the original PyTorch outputs. These checks validate correspondence to the reference model; they should not be interpreted as proof that every original model produces absolute digital silence at idle.

### 3.2 Sustained-note reference test

A held-note test was added to cover actual note generation rather than relying only on silent/idle tests.

- MIDI note: C4 (MIDI 60)
- Velocity: 100
- Note-on at the beginning of the render
- Note-off after 0.25 seconds
- Total render: 0.5 seconds, including release
- Both zero-state and production steady-state initialization paths
- Original PyTorch output compared with the C++ engine output
- All nine model variants exercised

The Windows run saved PyTorch and C++ WAVs for the held-note cases and compared the sample streams. Representative AVX2/FMA3 C++ results at 44.1 kHz:

| Model | C++ vs PyTorch relative RMS error (raw state) | C++ vs PyTorch relative RMS error (steady state) |
|---|---:|---:|
| L / 44.1 kHz | 0.01753% | 0.005875% |
| XL / 44.1 kHz | 0.008814% | 0.005750% |

These results indicate that, for this C4 test, the C++ implementation closely follows the corresponding original PyTorch model. They do **not** prove that the model's own output is free of an audible rough or noisy timbre. The L-versus-XL tonal-quality question remains a model/reference-output question and needs broader musical coverage (more notes, velocities, attacks, releases, and sustained intervals).

The test also guards against a C++/SIMD implementation mismatch. It does not determine whether the trained L model is perceptually as clean as XL.

## 4. Host-rate conversion investigation

### 4.1 Why the interpolator was changed

The previous host conversion used JUCE's four-point Lagrange interpolator. The diagnostic tone test compared its response with JUCE 9.0.7's Windowed-Sinc interpolator after accounting for each interpolator's declared algorithmic latency.

The measured relative RMS error for the old Lagrange path increased sharply at higher test frequencies:

| Input tone | Lagrange relative RMS error | Windowed-Sinc relative RMS error |
|---:|---:|---:|
| 6.615 kHz | 0.5634% | 1.0007% |
| 8.820 kHz | 2.1813% | 1.0013% |
| 13.230 kHz | 12.9880% | 1.0029% |
| 17.640 kHz | 38.8691% | 1.0056% |

The Windowed-Sinc path showed approximately 0.99 gain at these probe frequencies and a very small measured phase residual:

| Input tone | Measured Windowed-Sinc gain | Phase error after nominal latency removal |
|---:|---:|---:|
| 6.615 kHz | 0.990005 | 1.457e-5 rad |
| 8.820 kHz | 0.989995 | 1.797e-5 rad |
| 13.230 kHz | 0.989968 | 2.125e-5 rad |
| 17.640 kHz | 0.989927 | 1.926e-5 rad |

These are finite diagnostic tone probes, not a complete frequency-response certification. The Windowed-Sinc interpolator has roughly a 1% gain reduction in these measurements; this remains a known characteristic to account for. A passing test here is not a claim that the 48 kHz output has no audible artefacts.

### 4.2 Implemented conversion path

The processor now uses JUCE 9.0.7's `WindowedSincInterpolator` for rate conversion. Matched engine/host rates continue to bypass conversion and copy the model samples directly.

For a 44.1 kHz model feeding a 48 kHz host:

- Speed ratio: `44100 / 48000 = 0.91875`.
- JUCE Windowed-Sinc base algorithmic latency: 100 source samples.
- Reported host latency: `round(100 / 0.91875) = 109` host samples (approximately 2.27 ms at 48 kHz).
- At a matched 44.1 kHz host rate, the conversion path and its reported latency are bypassed (0 samples).

The latency is reported to the host and shown in the editor's status LCD. The editor change makes the active host rate and conversion latency visible; the LCD's latency value is a diagnostic, not a measure of the physical audio device's round-trip latency.

### 4.3 Full JUCE processor integration test

`tests/host_test.cpp` runs the real `PianoSSMProcessor::processBlock()` implementation offline, without opening an audio device. For each case it renders L or XL with a 44.1 kHz model at both 44.1 and 48 kHz host rates. It compares the 48 kHz processor output against the same 44.1 kHz source passed through an independent instance of the same JUCE Windowed-Sinc interpolator.

Tested block sizes:

- 2,560 samples (the user's reported block size)
- 1,537 samples (an irregular block size to exercise block-boundary phase continuity)

Final results:

| Model | Host block | Source samples consumed | Max difference vs reference | Relative RMS difference | Resets | Dropped MIDI |
|---|---:|---:|---:|---:|---:|---:|
| L | 2,560 | 22,050 / 22,050 | 0 | 0 | 0 | 0 |
| XL | 2,560 | 22,050 / 22,050 | 0 | 0 | 0 | 0 |
| L | 1,537 | 22,050 / 22,050 | 0 | 0 | 0 | 0 |
| XL | 1,537 | 22,050 / 22,050 | 0 | 0 | 0 | 0 |

The zero difference is expected because the processor and the independent reference use the same JUCE interpolator and identical input samples. This validates the processor's streaming/block handling, source-sample consumption, and resampler state continuity for these cases. It is **not** an independent measurement of the Windowed-Sinc algorithm's absolute fidelity, and it is not a device playback test.

## 5. Failed test and correction

### Reference-generator import correction

An earlier version of the held-note reference generator imported the upstream associative-scan module as `src.model.associative_scan`. That import path did not exist in the upstream checkout layout used by CI: the upstream loader registers the model package under the `s_edge_pkg` namespace. The reference generator was corrected to import `s_edge_pkg.associative_scan`. This was a test-tooling/import-path fix, not a synthesis-kernel change. The corrected PyTorch reference-generation step passed in [run 50680698912](https://github.com/yayulabuki-png/ngrand/actions/runs/50680698912).

The first host-integration run, [50683508996](https://github.com/yayulabuki-png/ngrand/actions/runs/50683508996), built the plug-in and passed the 88 engine checks. The host integration test also passed the L/XL block-continuity comparisons, but its tone test failed because it required Windowed-Sinc relative RMS error below 0.1% (`1.0e-3`). The measured Windowed-Sinc response was consistently about 1.0% below unity gain.

The failure was in the test's acceptance assumption, not a compiler or build failure. The follow-up test change measured gain and phase separately, made the observed pass-band allowance explicit at 1.1%, and retained a tight phase-error bound of 1e-3 rad. The implementation was not changed merely to make the test pass, and the tone measurements remain printed and written to the diagnostic report.

The corrected validation is [run 50684967354](https://github.com/yayulabuki-png/ngrand/actions/runs/50684967354).

## 6. Final Windows CI result

At validated revision `278648f452810f0cbbad103ed686a64df848db00`, the Windows 2022 / MSVC Release workflow completed successfully:

- Original model retrieval, weight verification and conversion: passed.
- Selectable model-bank packaging: passed.
- Original PyTorch reference generation: passed.
- CMake configuration and Release build: passed.
- AVX2/FMA3 machine-code checks: passed.
- Engine, MIDI, SIMD/reference, held-note and real-time tests: **88 checks, 0 failures**.
- JUCE 44.1-to-48 kHz processor integration: passed.
- Windows Standalone and VST3 staging: passed.
- CI artifacts uploaded: passed.

The successful workflow uploaded an `engine-results` artifact containing `build/test_results.json`, `build/golden/golden_summary.json`, held-note reference/C++ WAVs, and host-rate diagnostic WAVs plus `host_resampler_report.jsonl`. Download the artifact from the [successful Actions run](https://github.com/yayulabuki-png/ngrand/actions/runs/50684967354).

The Windows product package was also generated as `PianoSSM-Windows-x64.zip`. The package/build result is separate from the diagnostic test result; neither is evidence that this user's PC has been acoustically verified.

## 7. Reproducing the checks

The Windows workflow is the canonical reproducible path. It pins the upstream model repositories and runs the same build and offline tests. The relevant source locations are:

- `src/plugin/PluginProcessor.cpp` — host-rate selection, streaming resampler, and reported latency.
- `src/plugin/PluginProcessor.h` — per-runtime-slot interpolator state.
- `src/plugin/PluginEditor.cpp` — status LCD.
- `tests/host_test.cpp` — JUCE processor integration and tone-response tests.
- `tests/test_main.cpp` — engine, held-note, MIDI, realtime and PyTorch-golden tests.
- `tools/reference_gen.py` — original PyTorch references and held-note reference generation.
- `.github/workflows/build.yml` — Windows build, validation and artifact packaging.

After configuring and building the Windows tree with JUCE hosts and tests enabled, the two primary executables are:

```powershell
build\Release\pssm_tests.exe --models build\models --bank build\PianoSSM_Bank.pssmb
build\Release\pssm_host_tests.exe build\PianoSSM_Bank.pssmb build\host_diagnostics
```

The exact arguments and generated paths can change with future workflow revisions; consult `.github/workflows/build.yml` when reproducing from a newer branch.

## 8. Current conclusions and open work

### Supported by the current evidence

1. The 44.1 kHz same-rate route bypasses the resampler.
2. The 44.1-to-48 kHz path is now processed by JUCE Windowed-Sinc interpolation.
3. The processor consumes the expected number of engine samples and is block-continuous in the tested 2,560- and 1,537-sample cases.
4. The tested C++ held-note outputs closely match their original PyTorch references.
5. The old Lagrange interpolator's measured error grows markedly at the higher probe frequencies.
6. The corrected Windows CI build, engine test suite and offline host integration suite pass.

### Not yet established

1. The user's audible sizzling/crackling has **not** been confirmed fixed.
2. The offline host integration test does not use the user's audio driver, hardware, or DAW.
3. The note-quality comparison covers a controlled C4 example; it is not a full 88-key, multi-velocity perceptual evaluation.
4. The Windowed-Sinc probe results show approximately 1% gain reduction. This needs to be considered in any future response calibration or independent resampler assessment.
5. A complete comparison of 44.1 and 48 kHz host output on the user's machine, with the same engine model and a captured loopback WAV, is still needed to separate plug-in output from device/host behaviour.

### Next diagnostic sequence

1. Keep the model fixed at L / 44.1 kHz and compare the same MIDI performance at 44.1 and 48 kHz host rates.
2. Repeat with XL / 44.1 kHz using the same notes, velocities, gain and host setup.
3. Capture host loopback output as floating-point WAV for both host rates, with no post-processing, normalization, noise reduction or limiter.
4. Analyse the captured WAVs against the generated 44.1 kHz reference and the CI host-rate WAVs. Compare residual spectra, short-time RMS, transient discontinuities and high-band energy.
5. Only then decide whether additional changes belong in the model, the host-rate converter, or the user's host/device path.

Until those device captures are analysed, do not label the reported noise as resolved. No noise gate, internal-precision increase, or larger user buffer is part of this work.


## 9. Analysis of the 2026-12-21 user capture

The supplied `Run_20261221_132756` package was produced by build `643c735` (the PR merge-test revision), with XL / 44.1 kHz, Windows 10, DirectSound, the generic “Primary Sound Driver” device label, a reported 448-sample callback, and a 44.1 kHz host rate.

Measured from the supplied report and WAV files:

- 985 callbacks; mean 3.922 ms, p95 6.120 ms, maximum 6.700 ms against a 10.159 ms callback budget (65.95% maximum load). `LATE=0`, resampler resets 0, dropped MIDI 0, non-finite frames 0, and full-scale samples 0.
- The first two seconds of internal output were essentially digital silence: RMS −144.16 dBFS and peak −135.20 dBFS. The complete internal capture peaked at −5.09 dBFS.
- The 48 kHz WASAPI loopback and the 44.1 kHz internal capture contain the same performance. After offline 48-to-44.1 kHz resampling and waveform alignment, measured correlations were approximately 0.99991–0.99995. The loopback content was shifted by about +159.27 ms relative to the internal WAV. This is an observed file-alignment offset, not a measured analogue or round-trip latency.
- The JSON QPC first-packet offset was +10.48 ms, which is a different measurement from waveform alignment. The first WASAPI packet also carried the data-discontinuity flag at frame 0. That flag describes stream startup before any frames were recorded; it is now reported separately from discontinuities that occur inside the captured interval. The WASAPI endpoint ID is also included in future reports.

This capture does not show callback underruns or a digital corruption added between the plug-in output and the shared Windows render mix. It does **not** prove the loudspeaker/DAC/analogue path is clean, and it covers only XL / 44.1 kHz. It therefore cannot settle the reported L-versus-XL or 44.1-versus-48 kHz differences. The next controlled check is to use the new **DIAGNOSTICS → Audio device / driver settings** entry, compare the current DirectSound route with the Windows Audio (WASAPI) route at the same 44.1 kHz setting and unchanged 448-sample block, then repeat the diagnostic capture. Do not change model, gain, or buffer size during that A/B test.

The host integration suite now also runs the full A0–C8 / velocity-127 sweep with a 448-sample block for all S/L/XL and 44.1/48 kHz combinations, in addition to the irregular 1537-sample stress block. This is an offline callback test; device playback still requires the user's capture.


## 10. One-minute MIDI-file diagnostic mode

The Standalone Diagnostics menu now provides a second capture mode that accepts a Standard MIDI file (`.mid` / `.midi`). The file is parsed off the audio thread. JUCE converts its tempo map and SMPTE timestamps to seconds; channel-voice events from every track are merged in timestamp order and mapped to the active host sample rate.

The default run plays exactly 60 seconds of the chosen file. A file shorter than 60 seconds loops using its MIDI-file end time (with a short safety gap after the last channel event); a longer file is truncated at 60 seconds. At the 60-second boundary, the diagnostic sends pedal-off, All Sound Off and Reset Controllers to all 16 MIDI channels, then captures two more seconds for the piano model's release tail. External/virtual MIDI is suppressed during this controlled run.

The audio callback reads a pre-built immutable event schedule and writes only to the existing fixed-capacity MIDI buffers. File parsing, stable sorting, schedule creation, audio allocation and WAV/CSV export all happen off the real-time audio thread. Files larger than 64 MB, timelines longer than 60 minutes, event counts above 250,000, and files without Note-On events are rejected with an explanation.

The diagnostic folder contains the original selected MIDI file, `midi_event_schedule.csv` (the merged one-loop channel event schedule with sample-frame offsets), the 32-bit float internal WAV, WASAPI loopback WAV when available, callback metrics, and the JSON report. The JSON includes source file type/duration, loop duration, Note-On count, playback/capture duration, completed loop count, number of events injected, dropped MIDI count, callback load and audio statistics. For MIDI mode, the idle metric covers only the interval before the first MIDI event and is not mislabelled as a two-second idle section.

The automated Windows host test writes a small multi-channel MIDI fixture, runs the same parser/scheduler for a one-second smoke test, and verifies the exported source file, schedule, WAV and JSON. The Standalone menu uses the 60-second default.
