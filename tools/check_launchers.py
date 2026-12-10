"""G14-G16: the one-file launchers really work.

    python tools/check_launchers.py windows     run "Run Lylith (Windows).bat" into a clean venv, app serves -> WIN_LAUNCHER_OK
    python tools/check_launchers.py mac         bash -n, then run "Run Lylith (Mac).command" with bash into a
                                                clean venv (Git Bash on Windows), app serves             -> MAC_LAUNCHER_OK
    python tools/check_launchers.py mac-wheels  every requirement resolves to binary wheels for CPython 3.11
                                                on macOS arm64 and x86_64 (pip --dry-run, no install)    -> MAC_WHEELS_OK

The launch checks use a throwaway venv (LYLITH_VENV) so the user's real install is untouched, and a fresh
install exercises the same first-run path a teammate gets. They need internet or a warm pip cache.
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WIN = ROOT / "Run Lylith (Windows).bat"
MAC = ROOT / "Run Lylith (Mac).command"
SETUP_TIMEOUT = 1500  # seconds: a cold first install downloads a few hundred MB


def git_bash() -> str:
    """Git's bash, not WSL's C:\\Windows\\System32\\bash.exe (which would run Linux, not this script's target)."""
    for c in (r"C:\Program Files\Git\bin\bash.exe", r"C:\Program Files (x86)\Git\bin\bash.exe"):
        if Path(c).exists():
            return c
    found = shutil.which("bash")
    if found and "system32" not in found.lower():
        return found
    raise SystemExit("bash not found (install Git for Windows, or run on a Mac)")


def kill_tree(proc: subprocess.Popen) -> None:
    if os.name == "nt":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True)
    else:
        proc.kill()
    proc.wait(timeout=30)


def launch(cmd: list[str], label: str) -> None:
    venv = Path(tempfile.mkdtemp(prefix="lylith-venv-test-")) / "venv"
    env = {**os.environ, "LYLITH_VENV": str(venv), "LYLITH_HEADLESS": "true", "PYTHONIOENCODING": "utf-8"}
    env.pop("VIRTUAL_ENV", None)
    proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    lines: list[str] = []
    threading.Thread(target=lambda: [lines.append(ln.rstrip()) for ln in proc.stdout], daemon=True).start()
    try:
        port, start = None, time.time()
        while time.time() - start < SETUP_TIMEOUT and port is None:
            if proc.poll() is not None:
                time.sleep(1)
                raise SystemExit(f"{label}: launcher exited ({proc.returncode}):\n" + "\n".join(lines[-15:]))
            m = next((re.search(r"Local URL: http://localhost:(\d+)", ln) for ln in lines if "Local URL" in ln), None)
            port = m and m[1]
            time.sleep(2)
        if port is None:
            raise SystemExit(f"{label}: app did not start within {SETUP_TIMEOUT}s:\n" + "\n".join(lines[-15:]))
        health = urllib.request.urlopen(f"http://127.0.0.1:{port}/_stcore/health", timeout=10).read().decode()
        html = urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=10).read().decode()
        assert health == "ok" and "<title>" in html, f"{label}: unhealthy ({health!r})"
        print(f"{label}: first-run setup + start took {time.time() - start:.0f}s; serving on port {port}")
        for ln in lines:
            if ln.startswith(("Setting up", "Using Python", "Checking", "Retrying", "Starting")):
                print("   ", ln)
        assert any(ln.startswith("Setting up Lylith") for ln in lines), f"{label}: did not take the first-run path"
    finally:
        kill_tree(proc)
        shutil.rmtree(venv.parent, ignore_errors=True)


def windows() -> None:
    raw = WIN.read_bytes()
    assert raw.count(b"\n") == raw.count(b"\r\n"), "Windows launcher must use CRLF line endings (cmd label parsing)"
    launch(["cmd", "/c", str(WIN)], "windows")
    print("WIN_LAUNCHER_OK")


def mac() -> None:
    raw = MAC.read_bytes()
    assert b"\r" not in raw, "Mac launcher must use LF line endings (bash would see '\\r' in every command)"
    assert raw.startswith(b"#!/bin/bash\n"), "Mac launcher needs a bash shebang"
    bash = git_bash()
    r = subprocess.run([bash, "-n", MAC.name], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, f"bash syntax error: {r.stderr}"
    print("mac: bash -n syntax OK, LF endings, shebang OK")
    launch([bash, MAC.name], "mac (executed by bash)")
    print("MAC_LAUNCHER_OK")


def mac_wheels() -> None:
    for plat in ("macosx_14_0_arm64", "macosx_14_0_x86_64"):
        with tempfile.TemporaryDirectory() as tmp:
            r = subprocess.run([sys.executable, "-m", "pip", "install", "--dry-run", "--ignore-installed",
                                "--only-binary=:all:", "--platform", plat, "--python-version", "3.11",
                                "--implementation", "cp", "--abi", "cp311", "--target", tmp,
                                "--disable-pip-version-check", "-r", str(ROOT / "requirements.txt")],
                               capture_output=True, text=True)
        out = r.stdout + r.stderr
        assert r.returncode == 0, f"{plat}: not installable from wheels:\n{out[-1500:]}"
        would = re.search(r"Would install (.+)", out)
        n = len(would[1].split()) if would else 0
        assert n >= 20, f"{plat}: suspiciously few packages resolved ({n})"
        print(f"{plat}: all {n} packages (pins + dependencies) available as wheels")
    print("MAC_WHEELS_OK")


if __name__ == "__main__":
    {"windows": windows, "mac": mac, "mac-wheels": mac_wheels}[sys.argv[1]]()
