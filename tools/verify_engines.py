"""Run each engine's own test suite in its own process (their module names collide)."""
import subprocess
import sys
from pathlib import Path

ENGINES = Path(__file__).resolve().parents[1] / "engines"
ok = 0
for name in ("E1", "E2", "E3", "E4"):
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "test_engine.py"],
                       cwd=ENGINES / name, capture_output=True, text=True)
    tail = (r.stdout.strip().splitlines() or ["(no output)"])[-1]
    print(f"{name}: exit {r.returncode} | {tail}")
    if r.returncode == 0:
        ok += 1
    else:
        print(r.stdout[-3000:], r.stderr[-2000:])
print(f"ENGINES_OK {ok}/4" if ok == 4 else f"ENGINES_FAILED {ok}/4")
sys.exit(0 if ok == 4 else 1)
