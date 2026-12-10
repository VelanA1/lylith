"""G8: README carries run steps, architecture, rubric mapping, limitations, roadmap and a timed 5-minute demo script.

Checks structure, not prose quality: required sections, the run command, every path it names exists, all 16
features and 5 rubric criteria listed, the data-use policy wording, and a demo script whose time slots are
contiguous from 0:00 and end at or before 5:00. A built-in negative control proves the checker can fail.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SECTIONS = ["Run it", "Architecture", "Rubric mapping", "Responsible AI", "Roadmap", "Limitations",
            "5-minute demo script", "Sources"]
CRITERIA = ["Innovation", "Impact", "User experience", "Ethical", "Feasibility"]
POLICY = ["only for the product you purchased", "never sold", "never given away to any other party or organization"]


def secs(t: str) -> int:
    m, s = t.split(":")
    return int(m) * 60 + int(s)


def problems(text: str) -> list[str]:
    out = []
    heads = re.findall(r"^#{2,3} (.+)$", text, re.M)
    out += [f"missing section: {s}" for s in SECTIONS if not any(h.startswith(s) for h in heads)]
    if "streamlit run app.py" not in text or "pip install -r requirements.txt" not in text:
        out.append("run steps incomplete")
    for p in re.findall(r"^\| `([^`|]+)` \|", text, re.M):  # first-column paths of the folder table
        if "…" not in p and not (ROOT / p.rstrip("/")).exists():
            out.append(f"path in README does not exist: {p}")
    feats = set(re.findall(r"^\| (F\d+) ", text, re.M))
    if feats != {f"F{i}" for i in range(1, 17)}:
        out.append(f"feature table incomplete: {sorted(feats)}")
    rubric = text.split("## Rubric mapping", 1)[-1].split("\n## ", 1)[0]
    out += [f"rubric criterion missing: {c}" for c in CRITERIA if f"**{c}" not in rubric]
    flat = " ".join(text.split())
    out += [f"policy wording missing: {p}" for p in POLICY if p not in flat]
    demo = text.split("## 5-minute demo script", 1)[-1].split("\n## ", 1)[0]
    slots = re.findall(r"^\| (\d+:\d\d)[–-](\d+:\d\d) \|", demo, re.M)
    if len(slots) < 5:
        out.append(f"demo script has {len(slots)} timed rows (need >= 5)")
    else:
        if secs(slots[0][0]) != 0:
            out.append("demo script does not start at 0:00")
        for (a, b), (c, _) in zip(slots, slots[1:]):
            if secs(b) != secs(c) or secs(b) <= secs(a):
                out.append(f"demo slots not contiguous at {b} -> {c}")
        if secs(slots[-1][1]) > 300:
            out.append(f"demo script runs past 5:00 ({slots[-1][1]})")
    return out


text = (ROOT / "README.md").read_text(encoding="utf-8")
# negative control: a README missing its demo script and running long must fail
bad = text.replace("## 5-minute demo script", "## Demo").replace("4:50–5:00", "4:50–5:30")
assert problems(bad), "checker cannot fail: negative control passed"
found = problems(text)
for p in found:
    print("README problem:", p)
if found:
    sys.exit(1)
print("README_OK")
