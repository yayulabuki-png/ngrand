@echo off
setlocal

set "EXE="
if exist "build\Release\pssm_tests.exe" set "EXE=build\Release\pssm_tests.exe"
if exist "build\Debug\pssm_tests.exe"   set "EXE=build\Debug\pssm_tests.exe"
if exist "build\pssm_tests.exe"         set "EXE=build\pssm_tests.exe"

if not defined EXE (
    echo [ERROR] pssm_tests.exe not found. Run BUILD.bat first.
    exit /b 1
)

set "MODELS=build\models"
if not exist "%MODELS%\*.ssmw" (
    echo [WARN] No .ssmw files found in %MODELS%.
    echo        Convert upstream models first (see INSTALL_WINDOWS.md).
    echo        Running tests without models (MIDI / CPU checks only)...
    "%EXE%"
    exit /b %ERRORLEVEL%
)

set "BANK=build\PianoSSM_Bank.pssmb"
if exist "%BANK%" (
    echo Running: %EXE% --models %MODELS% --bank %BANK%
    "%EXE%" --models "%MODELS%" --bank "%BANK%"
) else (
    echo Running: %EXE% --models %MODELS%
    "%EXE%" --models "%MODELS%"
)
exit /b %ERRORLEVEL%
