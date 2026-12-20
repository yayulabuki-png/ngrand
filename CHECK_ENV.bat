@echo off
setlocal EnableDelayedExpansion
echo ============================================================
echo  Piano-SSM environment check
echo ============================================================
echo.

set "OK=1"

where cl.exe >nul 2>&1
if errorlevel 1 (
    echo [MISS] cl.exe          - MSVC compiler not on PATH
    set "OK=0"
) else (
    echo [ok]   cl.exe
    cl 2>&1 | findstr /C:"Version"
)

where cmake.exe >nul 2>&1
if errorlevel 1 (
    echo [MISS] cmake.exe       - install from https://cmake.org or winget
    set "OK=0"
) else (
    echo [ok]   cmake.exe
    cmake --version | findstr /C:"version"
)

where git.exe >nul 2>&1
if errorlevel 1 (
    echo [MISS] git.exe         - optional, needed only for fetching upstream models
) else (
    echo [ok]   git.exe
)

where python.exe >nul 2>&1
if errorlevel 1 (
    where python3.exe >nul 2>&1
    if errorlevel 1 (
        echo [MISS] python          - optional, needed only for model conversion
    ) else (
        echo [ok]   python3
    )
) else (
    echo [ok]   python
)

echo.
if "%OK%"=="1" (
    echo Environment looks ready for BUILD.bat
    exit /b 0
) else (
    echo Some required tools are missing. See INSTALL_WINDOWS.md
    exit /b 1
)
