@echo off
setlocal
cd /d "%~dp0"

echo ============================================================
echo   SpecBox offline install + start
echo ============================================================
echo.

set "PY="
python -c "import sys;sys.exit(0 if sys.version_info[:2]==(3,13) else 1)" >nul 2>nul && set "PY=python"
if not defined PY ( py -3.13 -c "import sys;sys.exit(0 if sys.version_info[:2]==(3,13) else 1)" >nul 2>nul && set "PY=py -3.13" )
if not defined PY ( py -3 -c "import sys;sys.exit(0 if sys.version_info[:2]==(3,13) else 1)" >nul 2>nul && set "PY=py -3" )
if not defined PY ( py -c "import sys;sys.exit(0 if sys.version_info[:2]==(3,13) else 1)" >nul 2>nul && set "PY=py" )

if not defined PY (
    echo [X] Python 3.13 not found on this machine.
    echo.
    echo     1. Double-click  python-3.13.17-amd64.exe
    echo     2. IMPORTANT: tick "Add python.exe to PATH" on the first screen
    echo     3. Close ALL cmd windows, then run this file again
    echo.
    pause
    exit /b 1
)

%PY% -c "import sys;print('Python',sys.version.split()[0],'|',sys.executable)"
echo.

%PY% -m pip --version >nul 2>nul
if errorlevel 1 (
    echo [i] pip missing, bootstrapping...
    %PY% -m ensurepip --upgrade
)

echo [1/3] installing packages from .\wheels  (about 270 MB, 3-5 min)
%PY% -m pip install --no-index --find-links wheels --disable-pip-version-check --no-warn-script-location ultralytics
if errorlevel 1 (
    echo.
    echo [X] install failed. Check that .\wheels contains 35 .whl files.
    pause
    exit /b 1
)
echo.

echo [2/3] self test
%PY% specbox.py --selftest
if errorlevel 1 (
    echo [X] self test failed
    pause
    exit /b 1
)
echo.

echo [3/3] starting SpecBox
echo     Tip: tick SAM in the toolbar to use sam2.1_t.pt  (~4 s per click on CPU)
echo.
%PY% specbox.py %*
if errorlevel 1 pause

endlocal