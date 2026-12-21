@echo off
setlocal EnableDelayedExpansion

set "CONFIG=Release"
if /I "%~1"=="debug" set "CONFIG=Debug"
if /I "%~1"=="Debug" set "CONFIG=Debug"

echo ============================================================
echo  Piano-SSM Engine - Windows build (%CONFIG%)
echo ============================================================
echo.

REM ---- locate VS / try to load developer environment ----
where cl.exe >nul 2>&1
if errorlevel 1 (
    echo [info] cl.exe not on PATH - searching for Visual Studio...
    set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
    if not exist "!VSWHERE!" set "VSWHERE=%ProgramFiles%\Microsoft Visual Studio\Installer\vswhere.exe"
    if exist "!VSWHERE!" (
        for /f "usebackq tokens=*" %%i in (`"!VSWHERE!" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do (
            set "VSINSTALL=%%i"
        )
        if defined VSINSTALL (
            if exist "!VSINSTALL!\VC\Auxiliary\Build\vcvars64.bat" (
                echo [info] Loading "!VSINSTALL!\VC\Auxiliary\Build\vcvars64.bat"
                call "!VSINSTALL!\VC\Auxiliary\Build\vcvars64.bat" >nul
            )
        )
    )
)

where cl.exe >nul 2>&1
if errorlevel 1 (
    echo [ERROR] MSVC compiler (cl.exe) not found.
    echo         Install "Desktop development with C++" from Visual Studio 2022
    echo         or open this script from an "x64 Native Tools Command Prompt".
    exit /b 1
)

where cmake.exe >nul 2>&1
if errorlevel 1 (
    echo [ERROR] cmake.exe not found on PATH.
    echo         Install CMake from https://cmake.org/download/ or via winget.
    exit /b 1
)

echo [ok] Compiler: 
cl 2>&1 | findstr /C:"Version"
echo [ok] CMake:
cmake --version | findstr /C:"version"
echo.

if not exist build mkdir build

REM ---- package model bank when the converted models are available ----
if exist "build\models\*.ssmw" (
    python tools\pack_model_bank.py --models build\models --out build\PianoSSM_Bank.pssmb --manifest build\model_bank_manifest.json
    if errorlevel 1 (
        echo [ERROR] Model-bank packaging failed.
        exit /b 1
    )
)

echo [1/2] Configuring (Visual Studio 17 2022, x64, JUCE hosts)...
cmake -S . -B build -G "Visual Studio 17 2022" -A x64 -DPSSM_BUILD_JUCE_HOSTS=ON
if errorlevel 1 (
    echo [ERROR] CMake configure failed.
    exit /b 1
)

echo.
echo [2/2] Building %CONFIG%...
cmake --build build --config %CONFIG% --parallel
if errorlevel 1 (
    echo [ERROR] Build failed.
    exit /b 1
)

echo.
echo ============================================================
echo  BUILD SUCCEEDED (%CONFIG%)
echo ============================================================
if exist "build\%CONFIG%\pssm_tests.exe" (
    echo   Test executable : build\%CONFIG%\pssm_tests.exe
)
if exist "build\PianoSSMPlugin_artefacts\%CONFIG%\Standalone\Piano-SSM.exe" (
    echo   Standalone      : build\PianoSSMPlugin_artefacts\%CONFIG%\Standalone\Piano-SSM.exe
)
if exist "build\PianoSSMPlugin_artefacts\%CONFIG%\VST3\Piano-SSM.vst3" (
    echo   VST3            : build\PianoSSMPlugin_artefacts\%CONFIG%\VST3\Piano-SSM.vst3
)
if exist "build\%CONFIG%\pssm_core.lib" (
    echo   Static library  : build\%CONFIG%\pssm_core.lib
)
echo.
echo  Next steps:
echo    - If no model bank was staged, see INSTALL_WINDOWS.md to obtain weights.
echo    - Run engine tests: RUN.bat
echo.
exit /b 0
