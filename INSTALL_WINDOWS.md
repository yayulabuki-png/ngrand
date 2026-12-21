# Windows installation and development guide

This guide covers both the ready-to-run Windows package and building the project from source.

## 1. Ready-to-run Windows package

Download `PianoSSM-Windows-x64.zip` from the CI artifact or release package and extract it to a writable folder.

### Standalone application

1. Open the `Standalone` folder.
2. Keep `Piano-SSM.exe` and `PianoSSM_Bank.pssmb` in the same folder.
3. Run `Piano-SSM.exe`.
4. Select an audio device and output in the JUCE audio setup dialog if prompted.
5. The editor should report that the model is ready. If it does not, click **Load Model Bank** and choose the adjacent `PianoSSM_Bank.pssmb`.
6. Play the on-screen keys to verify audio, or connect a MIDI keyboard.

### VST3 plug-in

1. Copy the entire `VST3\Piano-SSM.vst3` folder from the ZIP to:
   `C:\Program Files\Common Files\VST3\Piano-SSM.vst3`
2. Restart or rescan plug-ins in the DAW.
3. Insert **Piano-SSM** as an instrument on an instrument/MIDI track.
4. In the plug-in editor, click **Load Model Bank** and select:
   `Piano-SSM.vst3\Contents\Resources\PianoSSM_Bank.pssmb`
5. Choose the model size, engine rate and year head, then click **Apply Selection**.
6. Route the MIDI track to the instrument and make sure the DAW track is record-armed or monitoring MIDI input.

The plug-in editor also includes a small on-screen keyboard, which is useful for checking the instrument before configuring an external MIDI controller.

## 2. Model choices

The bank contains nine converted models:

- Model capacity: S, L or XL.
- Engine sample rate: 16 kHz, 24 kHz or 44.1 kHz.
- Year head: 2004, 2006, 2008, 2009, 2011, 2013, 2014, 2015, 2017 or 2018.

The selected engine output is resampled to the host/device rate. AVX2/FMA3 is selected when supported by the CPU and operating system; otherwise the engine uses the scalar kernel.

## 3. Required tools for building from source

| Tool | Purpose | Installation |
|---|---|---|
| Visual Studio 2022 or Build Tools | MSVC x64 compiler and Windows SDK | Install the **Desktop development with C++** workload |
| CMake 3.22 or newer | Configure the project | Official installer or `winget install Kitware.CMake` |
| Git | Fetch the pinned JUCE source | `winget install Git.Git` |
| Python 3.10+ | Convert and package model weights | `winget install Python.Python.3.12` |
| NumPy and SciPy | Weight conversion/reference tools | `python -m pip install "numpy<2" scipy` |
| CPU PyTorch + torchaudio | Generate the original-model golden references | See the pinned CI install command in `.github/workflows/build.yml` |

JUCE 9.0.7 is fetched by CMake during configuration. The source build therefore needs network access to GitHub the first time it configures.

### Visual Studio components

Select at least:

- Desktop development with C++.
- MSVC v143 - VS 2022 C++ x64/x86 build tools.
- A recent Windows 10/11 SDK.
- C++ CMake tools for Windows (optional).

The standalone Build Tools package is sufficient; the full Visual Studio IDE is not required.

## 4. One-time environment check

Open an x64 Native Tools Command Prompt or a regular terminal where MSVC is available, then run:

```cmd
CHECK_ENV.bat
```

## 5. Obtain and convert the model weights

From the repository root:

```cmd
git clone https://github.com/domdal/piano-ssm upstream\piano-ssm
python tools\convert_models.py --pretrained upstream\piano-ssm\pretrained_models --out build\models
python tools\pack_model_bank.py --models build\models --out build\PianoSSM_Bank.pssmb --manifest build\model_bank_manifest.json
```

The original pretrained weights are distributed under CC BY-NC-SA 4.0. Read `NOTICE.md` before redistributing or using the package.

## 6. Build

Run:

```cmd
BUILD.bat
```

The script configures the VS 2022 x64 generator and builds the core tests, Standalone application and VST3 plug-in in Release mode. JUCE 9.0.7 is fetched automatically.

Expected products are under:

```text
build\PianoSSMPlugin_artefacts\Release\Standalone\Piano-SSM.exe
build\PianoSSMPlugin_artefacts\Release\VST3\Piano-SSM.vst3
build\Release\pssm_tests.exe
```

To build Debug:

```cmd
BUILD.bat debug
```

## 7. Run the engine tests

```cmd
RUN.bat
```

Or run the test executable directly:

```cmd
build\Release\pssm_tests.exe --models build\models --bank build\PianoSSM_Bank.pssmb
```

## 8. Troubleshooting

| Symptom | Check |
|---|---|
| Standalone opens but is silent | Confirm an output device is selected; check the model-ready status; load the bank; test with the on-screen keyboard |
| VST3 is missing from the DAW | Confirm the complete `.vst3` folder is under the DAW's scanned VST3 path, then rescan/restart the DAW |
| VST3 loads but is silent | Load the bank in the plug-in editor, route MIDI to the instrument track and check the DAW output routing |
| No MIDI response | Verify the DAW track is monitoring/armed and the MIDI input is enabled |
| `cl.exe` not found | Use the x64 Native Tools Command Prompt or install the VS 2022 C++ workload |
| CMake cannot find JUCE | Check internet access to GitHub and rerun `BUILD.bat` |
| Tests report no `.ssmw` files | Run the conversion commands in section 5 |

## 9. Clean build files

```cmd
CLEAN.bat
```

This deletes the local `build` directory only.

## 10. Licensing

The bundled Piano-SSM pretrained weights are CC BY-NC-SA 4.0: attribution, non-commercial use and share-alike obligations apply. The repository's own source-code licence has not yet been selected. JUCE 9.0.7 is subject to its commercial licence or AGPLv3 terms. See `NOTICE.md` and the JUCE licence page before distributing products.
