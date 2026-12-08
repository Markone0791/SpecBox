@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"
echo ============================================================
echo   SpecBox GPU installer  (online)
echo ============================================================
echo.
echo This will create a local .venv folder and install:
echo   - PyTorch with CUDA
echo   - ultralytics and its dependencies
echo.
echo It needs internet access and about 6 GB of disk space.
echo.

set "PY="
py -3.13 -c "import sys" >nul 2>&1 && set "PY=py -3.13"
if not defined PY (
    py -3.12 -c "import sys" >nul 2>&1 && set "PY=py -3.12"
)
if not defined PY (
    py -3.11 -c "import sys" >nul 2>&1 && set "PY=py -3.11"
)
if not defined PY (
    py -3 -c "import sys" >nul 2>&1 && set "PY=py -3"
)
if not defined PY (
    python -c "import sys" >nul 2>&1 && set "PY=python"
)
if not defined PY (
    echo [ERROR] Python not found.
    echo Install Python 3.10-3.13 x64 first, tick "Add python.exe to PATH".
    echo Download: https://www.python.org/downloads/windows/
    pause
    exit /b 1
)

echo [1/5] Using interpreter: !PY!
%PY% -c "import sys;v=sys.version_info;print('      version',sys.version.split()[0]);sys.exit(0 if v>=(3,10) else 1)"
if errorlevel 1 (
    echo [ERROR] Python 3.10 or newer is required.
    pause
    exit /b 1
)
echo.

if "%SPECBOX_DRYRUN%"=="1" (
    echo [DRYRUN] PY=!PY!
    exit /b 0
)

echo [2/5] Creating virtual environment .venv
if exist ".venv\Scripts\python.exe" (
    echo       .venv already exists, reusing it
) else (
    %PY% -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Failed to create venv.
        pause
        exit /b 1
    )
)
set "VPY=.venv\Scripts\python.exe"
echo.

echo [3/5] Choose CUDA build
echo       1 = cu126  ^(GTX 10xx / RTX 20xx / 30xx / 40xx^)  recommended
echo       2 = cu128  ^(RTX 50xx and newer^)
echo       3 = CPU only  ^(no NVIDIA GPU^)
set "PICK=1"
set /p PICK=CUDA build [1/2/3, default 1]:
if "%PICK%"=="2" set "CU=cu128"
if "%PICK%"=="3" set "CU=cpu"
if not defined CU set "CU=cu126"
echo       selected: %CU%
echo.

echo [4/5] Installing PyTorch (%CU%) - this is the big download
if "%CU%"=="cpu" (
    "%VPY%" -m pip install --upgrade pip
    "%VPY%" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
) else (
    "%VPY%" -m pip install --upgrade pip
    "%VPY%" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/%CU%
)
if errorlevel 1 (
    echo [ERROR] PyTorch install failed.
    echo If your network is slow, retry with a mirror, e.g.:
    echo   "%VPY%" -m pip install torch torchvision --index-url https://mirrors.tuna.tsinghua.edu.cn/pytorch-wheels/%CU%
    pause
    exit /b 1
)
echo.

echo [5/5] Installing ultralytics
"%VPY%" -m pip install ultralytics
if errorlevel 1 (
    echo [ERROR] ultralytics install failed.
    echo Try the Tsinghua mirror:
    echo   "%VPY%" -m pip install ultralytics -i https://pypi.tuna.tsinghua.edu.cn/simple
    pause
    exit /b 1
)
echo.

echo ============================================================
echo   Verifying
echo ============================================================
"%VPY%" -c "import torch;print('  torch      ',torch.__version__);print('  cuda ready ',torch.cuda.is_available());print('  device     ',(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'))"
"%VPY%" specbox.py --selftest
echo.
echo Done. Double-click start.bat to launch.
echo.
pause