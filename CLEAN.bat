@echo off
setlocal
echo Cleaning build artifacts...
if exist build (
    rmdir /s /q build
    if errorlevel 1 (
        echo [ERROR] Failed to remove build directory. Close any programs that may lock files.
        exit /b 1
    )
    echo [ok] build\ removed.
) else (
    echo [ok] Nothing to clean (build\ does not exist).
)
echo Done.
exit /b 0
