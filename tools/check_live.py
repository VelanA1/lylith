"""G22: the live site serves Lylith over HTTPS with a valid certificate, and a deep link lands on the consent gate.

The URL is read from the README line "**Live demo:** https://...". Certificate: verified by Python's default TLS
context (trusted chain, hostname) and must be valid for at least 7 more days. Browser: Edge via Playwright opens a
deep link (/research); the consent text must appear, and no business data may appear before consent. A sleeping
free-tier app is woken first.                                               python tools/check_live.py -> LIVE_OK
"""
import re
import socket
import ssl
import sys
import time
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
WAIT = 300_000
CONSENT = "only for the product you purchased"
LEAKS = ("Nittany Table", "Ridgeline", "expected profit")


def live_url() -> str:
    m = re.search(r"\*\*Live demo:\*\*\s*<?(https?://[^\s>)]+)", (ROOT / "README.md").read_text(encoding="utf-8"))
    assert m, "README has no '**Live demo:** https://...' line"
    url = m[1].rstrip("/")
    assert url.startswith("https://"), f"live URL is not HTTPS: {url}"
    return url


def certificate(host: str) -> None:
    ctx = ssl.create_default_context()  # verifies chain and hostname; raises on any problem
    with socket.create_connection((host, 443), timeout=20) as s, ctx.wrap_socket(s, server_hostname=host) as t:
        cert, version = t.getpeercert(), t.version()
    days = (ssl.cert_time_to_seconds(cert["notAfter"]) - time.time()) / 86400
    assert days > 7, f"certificate expires in {days:.1f} days"
    issuer = dict(x[0] for x in cert["issuer"]).get("organizationName", "?")
    print(f"{host}: {version}, certificate valid (issuer {issuer}, {days:.0f} days left)")


def frames_text(page) -> str:
    out = []
    for f in page.frames:
        try:
            out.append(f.inner_text("body", timeout=2000))
        except Exception:  # detached or cross-origin frame mid-navigation
            pass
    return "\n".join(out)


def browser(url: str) -> None:
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        b = p.chromium.launch(channel="msedge", headless=True)
        page = b.new_page(viewport={"width": 1300, "height": 2400})
        page.goto(f"{url}/research", wait_until="domcontentloaded", timeout=WAIT)
        deadline, woke = time.time() + WAIT / 1000, False
        while time.time() < deadline:
            text = frames_text(page)
            if CONSENT in text:
                break
            wake = page.get_by_role("button", name=re.compile("get this app back up", re.I))
            if not woke and wake.count():
                wake.first.click()
                woke = True
                print("app was asleep: woke it")
            page.wait_for_timeout(3000)
        text = frames_text(page)
        assert CONSENT in text, f"consent gate not shown at {url}/research:\n{text[:400]}"
        assert "Lylith" in text, "page does not name Lylith"
        leaked = [w for w in LEAKS if w in text]
        assert not leaked, f"business data visible before consent: {leaked}"
        assert page.url.startswith("https://"), f"browser ended on {page.url}"
        print(f"browser: {url}/research shows the Lylith consent gate, no business data before consent")
        b.close()


def main() -> int:
    url = live_url()
    certificate(urlparse(url).hostname)
    with urllib.request.urlopen(url, timeout=60) as r:  # default context: certificate verified again
        assert r.status == 200, f"HTTP {r.status}"
    print(f"{url}: HTTP 200 over HTTPS")
    browser(url)
    print("LIVE_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
