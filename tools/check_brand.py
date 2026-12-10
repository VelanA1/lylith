"""G11: the product is called Lylith everywhere. Scans every text file under E5 (app, engines, docs, launchers,
data) for the old name. Test lines that must contain it as a search pattern carry the marker `brand-check: ok`.
Prints BRAND_OK only if nothing is found, Lylith is present where users see the name, and the negative control fails.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# old names: CCI (original), Cyric (second); substring match for Cyric also catches CYRIC_VENV, cyric_feedback, ...  # brand-check: ok
OLD = re.compile(r"\bCCI\b|Computational Commercial Intelligence|\bcci[_/-]|cyric", re.I)  # brand-check: ok
SKIP_DIRS = {"__pycache__", ".pytest_cache", "feedback", ".git"}
MUST_NAME = ["app.py", "components/policy.py", "README.md", "Run Lylith (Windows).bat", "Run Lylith (Mac).command"]


def hits(text: str) -> list[str]:
    return [ln.strip()[:120] for ln in text.splitlines() if OLD.search(ln) and "brand-check: ok" not in ln]


def main() -> int:
    bad, scanned, allowed = [], 0, 0
    for f in sorted(ROOT.rglob("*")):
        if not f.is_file() or SKIP_DIRS & set(f.relative_to(ROOT).parts):
            continue
        if OLD.search(f.name):
            bad.append(f"file name: {f.relative_to(ROOT)}")
        try:
            text = f.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue  # binary (images, archives)
        scanned += 1
        allowed += sum(1 for ln in text.splitlines() if OLD.search(ln) and "brand-check: ok" in ln)
        bad += [f"{f.relative_to(ROOT)}: {h}" for h in hits(text)]
    for name in MUST_NAME:
        if "Lylith" not in (ROOT / name).read_text(encoding="utf-8"):
            bad.append(f"{name}: does not name Lylith")
    # project folder: no leftover old-name share bundle (the user's own source documents are not product files)
    for name in sorted(p.name for p in ROOT.parent.glob("*.zip")):
        if OLD.search(name):
            bad.append(f"project folder still has old-name file: {name}")
    for sample in ("Welcome to CCI", "saved as cci_feedback.csv", "About Cyric", "set CYRIC_VENV"):  # brand-check: ok
        assert hits(sample), f"negative control missed: {sample}"
    assert not hits("Welcome to Lylith\nset LYLITH_VENV"), "negative control: new name flagged"
    for b in bad:
        print("OLD NAME:", b)
    print(f"scanned {scanned} text files; {allowed} marked test lines allowed")
    if bad:
        return 1
    print("BRAND_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
