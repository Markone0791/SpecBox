@echo off
setlocal
cd /d "%~dp0"

if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" specbox.py %*
    if errorlevel 1 pause
    exit /b 0
)

echo [WARN] .venv not found, falling back to system Python.
echo        Run install.bat first for the GPU build.
echo.

set "PY="
py -3.13 -c "import sys" >nul 2>&1 && set "PY=py -3.13"
if not defined PY py -3 -c "import sys" >nul 2>&1 && set "PY=py -3"
if not defined PY python -c "import sys" >nul 2>&1 && set "PY=python"
if not defined PY (
    echo [ERROR] Python not found. Run install.bat after installing Python.
    pause
    exit /b 1
)

%PY% specbox.py %*
if errorlevel 1 pause