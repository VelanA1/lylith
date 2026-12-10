"""G18: repository policy over the complete Git index (what would be pushed), never untracked files.

Rejects credential files, common token formats, non-example email addresses, private or generated paths, oversized
files, symlinks and unresolved merges. Requires the governance files and a README in every top-level folder, CRLF
checkout for the Windows launcher, and LF checkout plus the executable bit for the Mac launcher.
A built-in negative control proves each rule can fail.        python tools/check_repository.py -> REPOSITORY_OK
"""
import re
import subprocess
import sys
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = ["README.md", "LICENSE", "SECURITY.md", "CONTRIBUTING.md", "CHANGELOG.md", ".gitignore", ".gitattributes",
            ".editorconfig", ".python-version", "requirements.txt", "app.py", ".streamlit/config.toml",
            ".github/CODEOWNERS", ".github/dependabot.yml", ".github/pull_request_template.md",
            ".github/workflows/ci.yml", ".github/ISSUE_TEMPLATE/bug_report.md",
            ".github/ISSUE_TEMPLATE/feature_request.md", "docs/README.md", "docs/architecture/README.md",
            "docs/governance/README.md", "docs/deployment.md"]
WIN, MAC = "Run Lylith (Windows).bat", "Run Lylith (Mac).command"
PRIVATE_PARTS = {"feedback", "__pycache__", ".pytest_cache", ".venv", "venv", ".vscode", ".idea"}
SECRET = re.compile(rb"sk-ant-[A-Za-z0-9_-]{20,}|gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}"
                    rb"|AKIA[0-9A-Z]{16}|-----BEGIN [A-Z ]*PRIVATE KEY-----|xox[abp]-[A-Za-z0-9-]{10,}")
EMAIL = re.compile(rb"[A-Za-z0-9._%+-]+@([A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,})")
# reserved example domains (RFC 2606), plus the clearly fictional example-*.com names in E1's machine-shop sample
EXAMPLE = re.compile(rb"(^|\.)example\.(com|org|net|edu)$|\.example$|^example-[a-z]+\.com$", re.I)
LIMIT = 5 * 1024**2


def git(*args: str) -> bytes:
    return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True).stdout


def blob_problem(path: str, content: bytes) -> str | None:
    file = PurePosixPath(path)
    name = file.name.lower()
    if ((name == ".env" or name.startswith(".env.")) and name != ".env.example"
            or name in {"secrets.toml", "credentials.json", "id_rsa", "id_ed25519"}
            or file.suffix.lower() in {".pem", ".key", ".p12", ".pfx"}):
        return "credential file"
    if PRIVATE_PARTS & set(file.parts) or file.suffix.lower() in {".zip", ".pyc", ".jsonl"}:
        return "private or generated file (feedback, caches, bundles)"
    if len(content) > LIMIT:
        return "larger than 5 MiB"
    if SECRET.search(content):
        return "looks like a credential or token"
    real = sorted({m.group(1).decode() for m in EMAIL.finditer(content) if not EXAMPLE.search(m.group(1))})
    if real:
        return f"non-example email address domain(s): {real[:3]}"
    return None


def self_test() -> None:
    bad = {".streamlit/secrets.toml": b"x", "feedback/feedback.jsonl": b"{}", "a.py": b"k='sk-ant-" + b"a" * 30 + b"'",
           "b.md": b"mail someone@real" + b"company.com",  # split so this file passes its own scan "c/__pycache__/x.pyc": b"", "big.csv": b"0" * (LIMIT + 1),
           "d.txt": b"ghp_" + b"A" * 36, ".env": b"X=1"}
    for p, c in bad.items():
        assert blob_problem(p, c), f"negative control passed but should fail: {p}"
    for p, c in {"ok.txt": b"amy.chen@example.org ops@x.example.com events@psu-geosci.example",
                 ".env.example": b"ANTHROPIC_API_KEY="}.items():
        assert blob_problem(p, c) is None, f"positive control rejected: {p}"


def main() -> int:
    self_test()
    try:
        entries = [e for e in git("ls-files", "--stage", "-z").split(b"\0") if e]
    except (subprocess.CalledProcessError, OSError):
        print("Cannot read the Git index; run inside the repository with Git installed.")
        return 2
    failures, modes = [], {}
    for entry in entries:
        info, raw = entry.split(b"\t", 1)
        mode, oid, stage = info.decode().split()
        path = raw.decode("utf-8", errors="surrogateescape")
        modes[path] = mode
        if stage != "0":
            problem = "unresolved merge"
        elif mode not in {"100644", "100755"}:
            problem = "not a regular file (symlink or submodule)"
        else:
            problem = blob_problem(path, git("cat-file", "blob", oid))
        if problem:
            failures.append(f"{path}: {problem}")
    tracked = set(modes)
    failures += [f"missing required file: {p}" for p in REQUIRED if p not in tracked]
    for folder in sorted({p.split("/")[0] for p in tracked if "/" in p} - {".github", ".streamlit"}):
        if f"{folder}/README.md" not in tracked:
            failures.append(f"folder without README: {folder}/")
    if modes.get(MAC) != "100755":
        failures.append(f"{MAC}: not executable in Git (mode {modes.get(MAC)}); run git update-index --chmod=+x")
    for path, want in ((WIN, "crlf"), (MAC, "lf")):
        got = git("check-attr", "eol", "--", path).decode().strip().rsplit(": ", 1)[-1]
        if got != want:
            failures.append(f"{path}: checkout line endings {got}, need {want} (.gitattributes)")
    for f in failures:
        print("POLICY:", f)
    print(f"checked {len(entries)} tracked files")
    if failures:
        return 1
    print("REPOSITORY_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
