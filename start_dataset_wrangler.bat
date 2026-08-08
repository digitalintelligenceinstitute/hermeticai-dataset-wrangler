@echo off
setlocal
cd /d "%~dp0"

echo ============================================================
echo  Dataset Wrangler - Launcher
echo ============================================================
echo.

REM Make the source tree importable even if the package was never
REM installed with pip install -e . (venv exists but no install).
set "PYTHONPATH=%CD%\src"

set "PY="
if exist ".venv\Scripts\python.exe" (
    set "PY=.venv\Scripts\python.exe"
) else if exist "venv\Scripts\python.exe" (
    set "PY=venv\Scripts\python.exe"
)

if defined PY (
    echo [Dataset Wrangler] Launching with "%PY%" ...
    call "%PY%" -m dataset_wrangler.app
    if errorlevel 1 (
        echo.
        echo [Dataset Wrangler] The app failed to start.
        echo   The virtual environment exists, but the package or its
        echo   dependencies may be missing. To fix it, run:
        echo.
        echo     "%PY%" -m pip install -e .
        echo.
        pause
    )
    goto :eof
)

where dataset-wrangler >nul 2>nul
if %errorlevel%==0 (
    echo [Dataset Wrangler] Launching installed command: dataset-wrangler
    call dataset-wrangler
    if errorlevel 1 (
        echo.
        echo [Dataset Wrangler] The app failed to start.
        pause
    )
    goto :eof
)

echo [Dataset Wrangler] No virtual environment found, trying python -m dataset_wrangler.app
python -m dataset_wrangler.app
if errorlevel 1 (
    echo.
    echo [Dataset Wrangler] The app failed to start.
    echo   - Create a venv:  python -m venv .venv
    echo   - Install:        .venv\Scripts\pip install -e .
    pause
)

endlocal