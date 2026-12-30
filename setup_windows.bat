@echo off
setlocal enabledelayedexpansion

echo ========================================================
echo  Local AI Image Studio - Windows Setup
echo ========================================================

cd /d "%~dp0"

set "PY_CMD="
where py >nul 2>nul
if %errorlevel%==0 (
    set "PY_CMD=py -3"
) else (
    where python >nul 2>nul
    if %errorlevel%==0 (
        set "PY_CMD=python"
    )
)

if "%PY_CMD%"=="" (
    echo [ERROR] Python 3.10+ was not found on PATH.
    echo Download Python from https://www.python.org/downloads/windows/ and check "Add Python to PATH".
    pause
    exit /b 1
)

echo Using Python: %PY_CMD%
if not exist ".venv\Scripts\python.exe" (
    echo Creating virtual environment in .venv ...
    %PY_CMD% -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Failed to create .venv.
        pause
        exit /b 1
    )
)

echo Upgrading pip...
".venv\Scripts\python.exe" -m pip install --upgrade pip

where nvidia-smi >nul 2>nul
if %errorlevel%==0 (
    echo NVIDIA GPU detected! Installing PyTorch with CUDA support...
    ".venv\Scripts\python.exe" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
    if errorlevel 1 (
        echo CUDA 12.6 wheel unavailable, trying CUDA 12.4...
        ".venv\Scripts\python.exe" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
    )
) else (
    echo No NVIDIA GPU detected via nvidia-smi. Installing standard CPU PyTorch...
    ".venv\Scripts\python.exe" -m pip install torch torchvision
)

if errorlevel 1 (
    echo [ERROR] Failed to install PyTorch.
    pause
    exit /b 1
)

echo Installing Windows application dependencies...
".venv\Scripts\python.exe" -m pip install -r requirements-windows.txt
if errorlevel 1 (
    echo [ERROR] Failed to install requirements-windows.txt.
    pause
    exit /b 1
)

echo.
echo ========================================================
echo  Setup complete! Double-click run_windows.bat to start.
echo ========================================================
pause
