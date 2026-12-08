@echo off
setlocal
cd /d "%~dp0"

set "PY="
python -c "import sys;sys.exit(0 if sys.version_info[:2]==(3,13) else 1)" >nul 2>nul && set "PY=python"
if not defined PY ( py -3.13 -c "import sys;sys.exit(0 if sys.version_info[:2]==(3,13) else 1)" >nul 2>nul && set "PY=py -3.13" )
if not defined PY ( py -3 -c "import sys;sys.exit(0 if sys.version_info[:2]==(3,13) else 1)" >nul 2>nul && set "PY=py -3" )
if not defined PY ( py -c "import sys;sys.exit(0 if sys.version_info[:2]==(3,13) else 1)" >nul 2>nul && set "PY=py" )

if not defined PY (
    echo [X] Python 3.13 not found.
    echo.
    echo     - Not installed yet: run install.bat once
    echo     - Installed but not on PATH: try   py -3.13 --version   in cmd
    echo     - Details: see the readme txt in this folder
    echo.
    pause
    exit /b 1
)

%PY% specbox.py %*
if errorlevel 1 (
    echo.
    echo Something went wrong. See the message above.
    pause
)

endlocal