"""G21: the public GitHub repository exists, is public, main equals the local HEAD, and CI passed on that commit.

Uses GitHub's public REST API without a token (works only because the repository is public, which is the point).
                                                                     python tools/check_remote.py -> REMOTE_OK
"""
import json
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = "VelanA1/lylith"


def api(path: str) -> dict:
    req = urllib.request.Request(f"https://api.github.com/repos/{REPO}{path}",
                                 headers={"Accept": "application/vnd.github+json", "User-Agent": "lylith-check"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)


def main() -> int:
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    assert not dirty, f"local working tree has uncommitted changes:\n{dirty[:500]}"
    repo = api("")
    assert repo["private"] is False and repo["visibility"] == "public", "repository is not public"
    assert repo["default_branch"] == "main", f"default branch is {repo['default_branch']}"
    remote = api("/commits/main")["sha"]
    assert remote == head, f"remote main {remote[:12]} != local HEAD {head[:12]} (push first)"
    print(f"{repo['html_url']}: public, main = local HEAD {head[:12]}")
    runs = [r for r in api(f"/actions/runs?head_sha={head}&per_page=20")["workflow_runs"] if r["name"] == "CI"]
    assert runs, "no CI run for this commit yet"
    latest = max(runs, key=lambda r: r["id"])  # newest run for this commit
    assert latest["status"] == "completed", f"CI still {latest['status']}: {latest['html_url']}"
    assert latest["conclusion"] == "success", f"CI {latest['conclusion']}: {latest['html_url']}"
    print(f"CI passed on {head[:12]}: {latest['html_url']}")
    print("REMOTE_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
