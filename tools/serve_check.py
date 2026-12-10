"""Launch `streamlit run app.py` on a free port, wait for the health endpoint and the page HTML, then stop it."""
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
with socket.socket() as s:
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
proc = subprocess.Popen([sys.executable, "-m", "streamlit", "run", "app.py", "--server.port", str(port),
                         "--server.headless", "true", "--browser.gatherUsageStats", "false"],
                        cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
try:
    deadline, health = time.time() + 90, None
    while time.time() < deadline:
        try:
            health = urllib.request.urlopen(f"http://127.0.0.1:{port}/_stcore/health", timeout=3).read().decode()
            break
        except OSError:
            time.sleep(1)
    page = urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=10).read().decode()
    assert health == "ok", f"health endpoint said {health!r}"
    assert "<div id=\"root\">" in page or "streamlit" in page.lower(), "page HTML not served"
    print(f"health={health} page_bytes={len(page)} port={port}")
    print("SERVER_OK")
finally:
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
