"""G20: ready for the public host (Streamlit Community Cloud, Linux x86_64) before anything is pushed.

1. every pinned requirement installs from binary wheels on manylinux x86_64 for CPython 3.11, 3.12 and 3.13
   (pip --dry-run, nothing installed), so the host build cannot fail on a missing compiler;
2. the server config is hardened for a shared public site;
3. CI runs with read-only permissions, no persisted token, and every action pinned to a commit SHA that really is the
   tag named in its comment (checked against GitHub with git ls-remote).
Needs internet.                                                       python tools/check_deploy.py -> DEPLOY_READY_OK
"""
import re
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PLATFORMS = ["manylinux_2_28_x86_64", "manylinux_2_17_x86_64", "manylinux2014_x86_64"]
USES = re.compile(r"uses:\s*([\w.-]+/[\w.-]+)@(\S+)(?:\s*#\s*(\S+))?")


def wheels() -> None:
    for py in ("3.11", "3.12", "3.13"):
        abi = "cp" + py.replace(".", "")
        with tempfile.TemporaryDirectory() as tmp:
            plats = [a for p in PLATFORMS for a in ("--platform", p)]
            r = subprocess.run([sys.executable, "-m", "pip", "install", "--dry-run", "--ignore-installed",
                                "--only-binary=:all:", *plats, "--python-version", py, "--implementation", "cp",
                                "--abi", abi, "--target", tmp, "--disable-pip-version-check", "-q",
                                "--report", str(Path(tmp, "r.json")), "-r", str(ROOT / "requirements.txt")],
                               capture_output=True, text=True)
            assert r.returncode == 0, f"Linux {py}: not installable from wheels:\n{(r.stdout + r.stderr)[-1500:]}"
            n = Path(tmp, "r.json").read_text(encoding="utf-8").count('"download_info"')
        assert n >= 20, f"Linux {py}: suspiciously few packages resolved ({n})"
        print(f"linux x86_64 CPython {py}: all {n} packages available as wheels")


def config() -> None:
    cfg = tomllib.loads((ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8"))
    want = {("client", "toolbarMode"): "viewer", ("client", "showErrorDetails"): "none",
            ("server", "enableXsrfProtection"): True, ("server", "headless"): True,
            ("browser", "gatherUsageStats"): False}
    for (sec, key), val in want.items():
        assert cfg.get(sec, {}).get(key) == val, f"config.toml [{sec}] {key} should be {val!r}"
    assert not (ROOT / ".streamlit" / "secrets.toml").exists() or "secrets.toml" in (ROOT / ".gitignore").read_text()
    assert (ROOT / ".python-version").read_text().strip() == "3.11", ".python-version should be 3.11 (tested pins)"
    print("config: viewer toolbar, no error details, XSRF on, headless, no usage stats; Python 3.11")


def ci() -> None:
    text = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert re.search(r"^permissions:\s*\n\s+contents:\s*read\s*$", text, re.M), "CI must be read-only"
    assert "write" not in text.split("jobs:", 1)[0], "CI grants a write permission"
    assert "persist-credentials: false" in text, "checkout must not persist the token"
    uses = USES.findall(text)
    assert len(uses) >= 2, "no actions found"
    for repo, ref, tag in uses:
        assert re.fullmatch(r"[0-9a-f]{40}", ref), f"{repo}@{ref}: not pinned to a commit SHA"
        assert tag, f"{repo}@{ref}: pin has no '# tag' comment"
        out = subprocess.run(["git", "ls-remote", "--tags", f"https://github.com/{repo}", tag, f"{tag}^{{}}"],
                             capture_output=True, text=True, timeout=60).stdout
        assert ref in out.split(), f"{repo}: {ref[:12]} is not tag {tag} on GitHub"
        print(f"ci: {repo}@{ref[:12]} verified as {tag}")
    print("ci: read-only permissions, no persisted credentials, every action SHA-pinned")


def self_test() -> None:
    bad = "permissions:\n  contents: write\n"
    assert not re.search(r"^permissions:\s*\n\s+contents:\s*read\s*$", bad, re.M), "negative control: write passed"
    assert not re.fullmatch(r"[0-9a-f]{40}", "v6"), "negative control: tag accepted as SHA"


if __name__ == "__main__":
    self_test()
    config()
    ci()
    wheels()
    print("DEPLOY_READY_OK")
