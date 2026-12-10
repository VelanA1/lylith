#!/bin/bash
# Lylith launcher for MAC: double-click this file. Windows users: use "Run Lylith (Windows).bat" instead.
# First run sets up Python packages (a few minutes); later runs start in seconds.
# The app opens in your browser; close this Terminal window to stop it.
# First time only, if macOS says it "cannot be opened": right-click (or Control-click) this file, choose Open,
# then Open again. That tells macOS you trust it; after that a double-click works.

cd "$(dirname "$0")" || exit 1

VENV="${LYLITH_VENV:-$HOME/Library/Application Support/Lylith/venv}"
HEADLESS="${LYLITH_HEADLESS:-false}"
# your own copy shows the team the written feedback comments; the public site does not
export LYLITH_OWNER_VIEW=1

fail() {
    echo
    echo "$1"
    read -r -p "Press Enter to close this window. " _
    exit 1
}

venv_python() {  # bin/ on macOS; Scripts/ only when this script is tested under Git Bash on Windows
    if [ -x "$VENV/bin/python" ]; then echo "$VENV/bin/python"
    elif [ -x "$VENV/Scripts/python.exe" ]; then echo "$VENV/Scripts/python.exe"; fi
}

if [ -z "$(venv_python)" ]; then
    echo "Setting up Lylith for the first time. This takes a few minutes..."
    # prefer 3.11 (the tested version); macOS's built-in python3 is often 3.9, which is too old
    PY=""
    for c in python3.11 python3.12 python3.13 python3 python; do
        if command -v "$c" >/dev/null 2>&1 &&
           "$c" -c 'import sys; sys.exit(sys.version_info < (3, 11))' >/dev/null 2>&1; then
            PY="$c"
            break
        fi
    done
    [ -n "$PY" ] || fail "Python 3.11 or newer was not found. Install Python 3.11 from
https://www.python.org/downloads/macos/ and then double-click this file again."
    echo "Using $("$PY" --version 2>&1)"
    mkdir -p "$(dirname "$VENV")"
    "$PY" -m venv "$VENV" || fail "Could not create Lylith's Python environment in $VENV"
fi
VPY="$(venv_python)"

echo "Checking packages..."
if ! "$VPY" -m pip install --disable-pip-version-check -q -r requirements.txt; then
    echo "Retrying package installation..."
    "$VPY" -m pip install --disable-pip-version-check -q -r requirements.txt ||
        fail "Package installation failed. Check your internet connection and try again."
fi

echo "Starting Lylith. Your browser will open at http://localhost:8501"
exec "$VPY" -m streamlit run app.py --server.headless "$HEADLESS"
