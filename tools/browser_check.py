"""G13: real-browser check (Microsoft Edge via Playwright; dev-only tool, needs `pip install playwright`).

Starts `streamlit run app.py` on a free port, then: the consent screen names Lylith; the sidebar Dark mode toggle
turns the page background AND the data tables dark; every page renders in dark mode with no exception and no old
product name; toggling back restores light. Optional: --shots DIR saves light and dark screenshots of every page.
"""
import re
import socket
import subprocess
import sys
import time
import urllib.request
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageStat
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OLD = re.compile(r"\bCCI\b|Computational Commercial Intelligence|cyric", re.I)  # brand-check: ok
PAGES = ["Proactive intelligence", "Investigate a decision", "Decision Validation & Reliability", "Your data & privacy",
         "About"]
WAIT = 180_000
SHOTS = Path(sys.argv[sys.argv.index("--shots") + 1]) if "--shots" in sys.argv else None


def settle(page) -> None:
    page.wait_for_timeout(800)
    page.wait_for_function("() => { const w = document.querySelector('[data-testid=\"stStatusWidget\"]');"
                           " return !w || !/Running|Stop/.test(w.innerText); }", timeout=WAIT)
    page.wait_for_timeout(800)


def bg(page) -> str:
    return page.evaluate("getComputedStyle(document.querySelector('.stApp')).backgroundColor")


def luminance(png: bytes) -> float:
    """Mean brightness 0..1 of a screenshot (data tables are drawn on a canvas, so CSS can't be inspected)."""
    return ImageStat.Stat(Image.open(BytesIO(png)).convert("L")).mean[0] / 255


def check_page(page, name: str, mode: str) -> None:
    errs = page.query_selector_all("[data-testid='stException']")
    assert not errs, f"{name} ({mode}): exception {errs[0].inner_text()[:200]}"
    body = page.inner_text("body")
    assert not OLD.search(body), f"{name} ({mode}): old product name visible: {OLD.findall(body)[:3]}"
    if SHOTS:
        SHOTS.mkdir(parents=True, exist_ok=True)
        stem = re.sub(r"\W", "", name.split()[0]).lower()
        page.screenshot(path=str(SHOTS / f"{mode}_{PAGES.index(name) + 1}_{stem}.png"),
                        full_page=True)


def run(url: str) -> None:
    with sync_playwright() as p:
        b = p.chromium.launch(channel="msedge", headless=True)
        page = b.new_page(viewport={"width": 1400, "height": 5000})  # tall: Streamlit scrolls an inner container
        page.goto(url)
        page.wait_for_selector("text=only for the product you purchased", timeout=WAIT)
        settle(page)
        body = page.inner_text("body")
        assert "Lylith" in body and not OLD.search(body), "consent screen does not say Lylith"
        assert bg(page) == "rgb(255, 255, 255)", f"consent not light by default: {bg(page)}"
        page.get_by_role("button", name="I understand and agree").click()
        page.wait_for_selector("text=Every request, evaluated", timeout=WAIT)
        settle(page)
        for mode in ("light", "dark"):
            if mode == "dark":
                page.locator("[data-testid='stSidebar']").get_by_text("Dark mode").first.click()
                page.wait_for_function("() => getComputedStyle(document.querySelector('.stApp')).backgroundColor"
                                       " === 'rgb(25, 25, 25)'", timeout=WAIT)
                settle(page)
                # measure the table on the overview page (the light loop ended on About, which has none)
                page.locator("[data-testid='stSidebarNav']").get_by_text(PAGES[0], exact=True).click()
                settle(page)
            table =page.locator("[data-testid='stDataFrame']").first
            table.wait_for(timeout=WAIT)
            lum = luminance(table.screenshot())
            assert (lum < 0.35) if mode == "dark" else (lum > 0.65), f"{mode}: table brightness {lum:.2f}"
            print(f"{mode}: page background {bg(page)}, data table brightness {lum:.2f}")
            for name in PAGES:
                page.locator("[data-testid='stSidebarNav']").get_by_text(name, exact=True).click()
                settle(page)
                check_page(page, name, mode)
                want = "rgb(25, 25, 25)" if mode == "dark" else "rgb(255, 255, 255)"
                assert bg(page) == want, f"{name} ({mode}): background {bg(page)}"
            print(f"{mode}: {len(PAGES)} pages, no exceptions, no old name")
        page.locator("[data-testid='stSidebar']").get_by_text("Dark mode").first.click()
        page.wait_for_function("() => getComputedStyle(document.querySelector('.stApp')).backgroundColor"
                               " === 'rgb(255, 255, 255)'", timeout=WAIT)
        print("toggled back: light again")
        b.close()


def main() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    proc = subprocess.Popen([sys.executable, "-m", "streamlit", "run", "app.py", "--server.port", str(port),
                             "--server.headless", "true"], cwd=ROOT, stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL)
    try:
        deadline = time.time() + 90
        while time.time() < deadline:
            try:
                if urllib.request.urlopen(f"http://127.0.0.1:{port}/_stcore/health", timeout=3).read() == b"ok":
                    break
            except OSError:
                time.sleep(1)
        run(f"http://localhost:{port}")
    finally:
        proc.terminate()
        proc.wait(timeout=30)
    print("BROWSER_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
