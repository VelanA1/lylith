@echo off
rem Lylith launcher for WINDOWS: double-click this file. Mac users: use "Run Lylith (Mac).command" instead.
rem First run sets up Python packages (a few minutes); later runs start in seconds.
rem The app opens in your browser; close this window to stop it.
setlocal
cd /d "%~dp0"

rem Packages live outside OneDrive/Dropbox so thousands of library files are not synced.
if not defined LYLITH_VENV set "LYLITH_VENV=%LOCALAPPDATA%\Lylith\venv"
if not defined LYLITH_HEADLESS set "LYLITH_HEADLESS=false"
rem your own copy shows the team the written feedback comments; the public site does not
set "LYLITH_OWNER_VIEW=1"
set "VPY=%LYLITH_VENV%\Scripts\python.exe"

if not exist "%VPY%" (
    echo Setting up Lylith for the first time. This takes a few minutes...
    rem prefer 3.11 (the tested version), then any Python 3 the launcher knows, then python on PATH
    py -3.11 -m venv "%LYLITH_VENV%" 2>nul
    if not exist "%VPY%" py -3 -m venv "%LYLITH_VENV%" 2>nul
    if not exist "%VPY%" python -m venv "%LYLITH_VENV%" 2>nul
    if not exist "%VPY%" goto :nopython
)

echo Checking packages...
"%VPY%" -m pip install --disable-pip-version-check -q -r requirements.txt
if errorlevel 1 (
    rem a first install can trip over antivirus briefly locking new files; one retry usually finishes it
    echo Retrying package installation...
    "%VPY%" -m pip install --disable-pip-version-check -q -r requirements.txt
    if errorlevel 1 goto :fail
)

echo Starting Lylith. Your browser will open at http://localhost:8501
"%VPY%" -m streamlit run app.py --server.headless %LYLITH_HEADLESS%
goto :eof

:nopython
echo.
echo Python 3.11 or newer was not found. Install it from https://www.python.org/downloads/
echo (tick "Add python.exe to PATH" during setup), then double-click this file again.
pause
exit /b 1

:fail
echo.
echo Package installation failed. Check your internet connection and try again.
pause
exit /b 1
