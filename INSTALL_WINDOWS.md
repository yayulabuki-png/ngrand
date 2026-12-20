# Windows development environment & build guide

This document describes how to obtain a working development environment on a clean Windows 10/11 machine and how to compile the Piano-SSM engine with the supplied batch files.

## 1. Required tools

| Tool                    | Purpose                          | Installation                                      |
|-------------------------|----------------------------------|---------------------------------------------------|
| Visual Studio 2022      | MSVC compiler, Windows SDK       | Community edition is sufficient                   |
| CMake >= 3.22
- Git (JUCE is fetched by CMake during configuration when plugin targets are enabled)           | Build system                     | Official installer or winget install Kitware.CMake |
| Git                     | Source control / upstream fetch  | winget install Git.Git                            |
| Python 3.10+            | Model conversion only            | winget install Python.Python.3.12                 |
| NumPy                   | Model conversion only            | pip install numpy                                 |

### Visual Studio 2022 workload

When installing (or modifying) Visual Studio, select at least:

- Desktop development with C++
- Individual components:
  - MSVC v143 - VS 2022 C++ x64/x86 build tools
  - Windows 10/11 SDK (any recent version)
  - C++ CMake tools for Windows (optional but convenient)

You do not need the full Visual Studio IDE if you already have the Build Tools; the "Build Tools for Visual Studio 2022" package is enough.

## 2. One-time environment check

Open a normal (non-admin) Developer Command Prompt or PowerShell and run:

```cmd
CHECK_ENV.bat
```

It reports whether cl.exe, cmake, git and Python are visible on PATH.

## 3. Obtaining the upstream weights (once)

```cmd
git clone https://github.com/domdal/piano-ssm upstream\piano-ssm
python tools\convert_models.py --pretrained upstream\piano-ssm\pretrained_models --out build\models
python tools\pack_model_bank.py --models build\models --out build\PianoSSM_Bank.pssmb --manifest build\model_bank_manifest.json
```

(The conversion and single-file model-bank packaging steps are also performed automatically by the GitHub Actions workflow. The Standalone executable and VST3 targets are built by the same JUCE project.)

## 4. Building

Double-click or run from a Developer Command Prompt:

```cmd
BUILD.bat
```

The script:

1. Verifies that a usable MSVC environment is present (or launches one via vcvars64.bat).
2. Configures the project with CMake (Visual Studio 17 2022, x64).
3. Builds the Release configuration in parallel.
4. Prints the location of the resulting pssm_tests.exe and pssm_core.lib.

Debug build:

```cmd
BUILD.bat debug
```

## 5. Running the tests

```cmd
RUN.bat
```

or manually:

```cmd
build\Release\pssm_tests.exe --models build\models --bank build\PianoSSM_Bank.pssmb
```

## 6. Cleaning

```cmd
CLEAN.bat
```

Removes the build directory only; source files and converted models are left untouched.

## 7. Common problems

| Symptom                                      | Remedy                                                                 |
|----------------------------------------------|------------------------------------------------------------------------|
| cl.exe not found                             | Run from "x64 Native Tools Command Prompt for VS 2022" or let BUILD.bat call vcvars64.bat |
| CMake cannot find a generator                | Install the "C++ CMake tools" component or pass `-G "Ninja"` after installing Ninja |
| Link errors about AVX                        | Make sure only ssm_kernel_avx2.cpp is compiled with /arch:AVX2 (the CMakeLists already does this) |
| Tests report "no .ssmw files"                | Run the model conversion step shown in section 3                       |
| Timing test fails with high max latency      | Normal on a busy desktop / VM; the average load is still well under 50 % |

## 8. Using the library in another project

After a successful build the static library lives at:

```
build\Release\pssm_core.lib
```

Headers are under src\core\. Add the include path and link against the library. The public API surface is:

- pssm::ModelBank (enumerate/select S, L, XL and engine sample rate)
- pssm::Model
- pssm::SsmNet
- pssm::MidiState
- pssm::Synth
- pssm::cpuFeatures()


## 9. User model selection

Both the Standalone application and VST3 plug-in use the same editor. Select **Load Model Bank** once and choose `PianoSSM_Bank.pssmb`. Then choose the model size (S/L/XL), engine rate (16/24/44.1 kHz), and year head, and press **Apply Selection**. The Standalone build searches beside its executable for the model bank; VST3 users can use the file browser and the selected path is saved in plug-in state.

The on-screen keyboard can audition notes without an external MIDI keyboard. Incoming host MIDI is also supported. The selected engine-rate audio is resampled to the active host/device sample rate.
