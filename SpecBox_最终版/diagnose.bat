@echo off
setlocal
cd /d "%~dp0"
echo ============================================================
echo   SpecBox diagnostics
echo ============================================================
echo.

echo [1] where python / where py
where python 2>nul
if errorlevel 1 echo     python : NOT FOUND
where py 2>nul
if errorlevel 1 echo     py     : NOT FOUND
echo.

echo [2] py launcher inventory
py -0p 2>nul
if errorlevel 1 echo     py launcher not available
echo.

echo [3] version probe
python -c "import sys;print('    python ->',sys.version.split()[0],sys.executable)" 2>nul
if errorlevel 1 echo     python -c failed
py -3 -c "import sys;print('    py -3  ->',sys.version.split()[0],sys.executable)" 2>nul
if errorlevel 1 echo     py -3 -c failed
echo.

echo [4] dependencies
python -c "import numpy,PIL;print('    numpy',numpy.__version__,'| pillow',PIL.__version__)" 2>nul
if errorlevel 1 echo     numpy/pillow NOT installed
python -c "import ultralytics;print('    ultralytics',ultralytics.__version__)" 2>nul
if errorlevel 1 echo     ultralytics NOT installed
echo.

echo [5] files in this folder
dir /b
echo.

echo [6] torch deep check
if exist check_torch.py (
    python check_torch.py < nul
    if errorlevel 1 echo     torch check failed
) else (
    echo     check_torch.py not found
)
echo.
echo ============================================================
echo   Copy this window text back if you need help.
echo ============================================================
pause