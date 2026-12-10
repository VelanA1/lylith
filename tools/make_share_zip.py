"""Build Lylith_prototype.zip, the bundle to send to teammates (Windows or Mac).

    python tools/make_share_zip.py           build ../Lylith_prototype.zip
    python tools/make_share_zip.py --check   build, then verify it (G17)          -> SHARE_ZIP_OK

Why a zip: a Mac only double-clicks a .command file that has the Unix "executable" bit. Windows file systems and
most cloud-drive copies drop that bit; a zip entry stored with Unix permissions keeps it, and macOS Archive Utility
restores it on unzip. Caches, virtual environments and collected feedback are left out.
"""
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT.parent / "Lylith_prototype.zip"
TOP = "Lylith"
SKIP_PARTS = {"__pycache__", ".pytest_cache", "feedback", ".venv", "venv", ".git", ".github", ".ruff_cache"}
MAC, WIN = "Run Lylith (Mac).command", "Run Lylith (Windows).bat"


def build() -> int:
    n = 0
    tmp = OUT.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for f in sorted(ROOT.rglob("*")):
            rel = f.relative_to(ROOT)
            if not f.is_file() or SKIP_PARTS & set(rel.parts) or f.suffix in {".pyc", ".tmp"}:
                continue
            zi = zipfile.ZipInfo.from_file(f, f"{TOP}/{rel.as_posix()}")
            zi.create_system = 3  # Unix, so the permission bits below are honoured on macOS
            zi.external_attr = (0o100755 if f.name == MAC else 0o100644) << 16
            zi.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(zi, f.read_bytes())
            n += 1
    tmp.replace(OUT)
    return n


def check(n: int) -> None:
    with zipfile.ZipFile(OUT) as z:
        names = z.namelist()
        assert z.testzip() is None, "corrupt entry"
        info = {i.filename: i for i in z.infolist()}
        mac = info.get(f"{TOP}/{MAC}")
        assert mac and f"{TOP}/{WIN}" in info and f"{TOP}/app.py" in info, "launchers/app.py not at bundle top"
        mode = mac.external_attr >> 16
        assert mac.create_system == 3 and mode & 0o111 == 0o111, f"Mac launcher not executable in zip ({oct(mode)})"
        assert b"\r" not in z.read(f"{TOP}/{MAC}"), "Mac launcher has CRLF line endings"
        bad = [x for x in names if SKIP_PARTS & set(x.split("/")) or x.endswith(".pyc")]
        assert not bad, f"junk in bundle: {bad[:5]}"
        with tempfile.TemporaryDirectory() as tmp:
            z.extractall(tmp)
            for tool, token in (("check_readme.py", "README_OK"), ("check_brand.py", "BRAND_OK")):
                r = subprocess.run([sys.executable, str(Path(tmp, TOP, "tools", tool))], capture_output=True, text=True)
                assert r.returncode == 0 and token in r.stdout, f"extracted copy fails {tool}: {r.stdout[-500:]}"
    print(f"{OUT.name}: {n} files, {OUT.stat().st_size / 1e6:.1f} MB; Mac launcher mode {oct(mode)}; "
          "extracted copy passes README and brand checks")
    print("SHARE_ZIP_OK")


if __name__ == "__main__":
    count = build()
    print(f"built {OUT} ({count} files)")
    if "--check" in sys.argv:
        check(count)
