"""Headless UI checks with Streamlit's AppTest.

    python tools/apptest_pages.py           every page renders (both businesses) + key interactions -> PAGES_OK
    python tools/apptest_pages.py consent   consent gate blocks data until accepted               -> CONSENT_GATE_OK
    python tools/apptest_pages.py dark      dark toggle switches theme + charts, all pages dark    -> DARK_MODE_OK
    python tools/apptest_pages.py brand     every rendered element says Lylith, never the old name  -> BRAND_RENDER_OK
    python tools/apptest_pages.py public    safe for a shared public server                         -> PUBLIC_SAFE_OK
    python tools/apptest_pages.py content   About trimmed, evidence page renamed                    -> CONTENT_OK
"""
import re
import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "app.py")
PAGES = ["views/overview.py", "views/research.py", "views/evidence.py", "views/data_privacy.py", "views/about.py"]
T = 300


def text_of(at) -> str:
    parts = []
    for kind in ("markdown", "title", "header", "subheader", "caption", "info", "success", "warning", "error", "metric"):
        for el in getattr(at, kind):
            parts.append(str(getattr(el, "value", "")) + " " + str(getattr(el, "label", "")))
    return "\n".join(parts)


def ok(at, where):
    assert not at.exception, f"{where}: {[e.value for e in at.exception]}"


def accept(at):
    at.button(key="consent_accept").click().run(timeout=T)
    ok(at, "after consent")


def consent():
    at = AppTest.from_file(APP, default_timeout=T).run()
    ok(at, "gate")
    t = text_of(at)
    assert "only for the product you purchased" in t, "training-use clause missing"
    assert "never sold, and never given away to any other party or organization" in t, "no-sale clause missing"
    for leak in ("Nittany Table", "Ridgeline", "expected profit"):
        assert leak not in t, f"business data shown before consent: {leak}"
    assert not at.selectbox, "business selector rendered before consent"
    at.radio(key="policy_lang").set_value("Español").run(timeout=T)
    t = text_of(at)
    assert "solo para el producto que usted compró" in t and "nunca se venden" in t, "Spanish policy missing"
    accept(at)
    assert at.session_state["consent"]["language"] == "Español"
    assert "Nittany Table Catering" in text_of(at), "app did not open after consent"
    print("CONSENT_GATE_OK")


def pages():
    at = AppTest.from_file(APP, default_timeout=T).run()
    accept(at)
    for slug in ("nittany_table", "ridgeline_rental"):
        # AppTest.switch_page runs the page file itself (no sidebar), so pick the business via session state
        at.session_state["biz_slug"] = slug
        for p in PAGES:
            at.switch_page(p).run(timeout=T)
            ok(at, f"{slug} {p}")
            assert len(text_of(at)) > 300, f"{slug} {p}: page looks empty"
        print(f"{slug}: {len(PAGES)} pages rendered")
    # interactions on the caterer: import an email, each research question, submit evidence, delete a source
    at.session_state["biz_slug"] = "nittany_table"
    at.switch_page("views/overview.py").run(timeout=T)
    btn = next(b for b in at.button if b.key and b.key.startswith("imp_"))
    btn.click().run(timeout=T)
    ok(at, "import email")
    assert "Just imported" in text_of(at), "import result not shown"
    at.switch_page("views/research.py").run(timeout=T)
    for q in ["Should we accept this request?", "What if conditions change?", "Build my own plan",
              "Would more capacity pay off?"]:
        at.segmented_control(key="research_q").set_value(q).run(timeout=T)
        ok(at, f"research: {q}")
    at.switch_page("views/evidence.py").run(timeout=T)
    ok(at, "evidence")
    assert "Needs evidence" in text_of(at) or "Best available" in text_of(at) or "Validated" in text_of(at)
    at.number_input[0].set_value(5000.0)
    next(b for b in at.button if "Submit evidence" in str(b.label)).click().run(timeout=T)
    ok(at, "submit evidence")
    t = text_of(at)
    assert "Recommendation updated by your evidence" in t or "Evidence recorded" in t, "evidence result not shown"
    at.switch_page("views/data_privacy.py").run(timeout=T)
    at.button(key="del_src_hist").click().run(timeout=T)
    at.button(key="yes_src_hist").click().run(timeout=T)
    ok(at, "delete history")
    assert "Deleted" in text_of(at), "deletion report not shown"
    at.switch_page("views/overview.py").run(timeout=T)
    ok(at, "overview after deleting history")
    print("interactions: import, 4 research questions, evidence update, deletion -> all rendered")
    print("PAGES_OK")


def protos(at) -> str:
    """Everything every rendered element carries (labels, help, markdown, chart specs, sidebar), as text."""
    def walk(n):
        if getattr(n, "proto", None) is not None:
            yield str(n.proto)
        for c in getattr(n, "children", {}).values():
            yield from walk(c)
    return "\n".join(walk(at._tree))


def chart_bgs(at) -> set[str]:
    return {re.search(r'"paper_bgcolor":"(#[0-9a-fA-F]{6})"', c.proto.spec.replace(" ", ""))[1]
            for c in at.get("plotly_chart")}


def dark():
    from streamlit import config
    at = AppTest.from_file(APP, default_timeout=T).run()
    accept(at)
    assert config.get_option("theme.base") == "light" and chart_bgs(at) == {"#ffffff"}, "should start light"
    at.toggle(key="dark_mode").set_value(True).run(timeout=T)
    ok(at, "dark on")
    assert config.get_option("theme.base") == "dark", "theme did not switch to dark"
    assert config.get_option("theme.backgroundColor") == "#191919", "dark background not applied"
    assert chart_bgs(at) == {"#191919"}, f"charts not dark: {chart_bgs(at)}"
    at.toggle(key="dark_mode").set_value(False).run(timeout=T)
    ok(at, "dark off")
    assert config.get_option("theme.base") == "light" and chart_bgs(at) == {"#ffffff"}, "did not switch back to light"
    print("toggle: light -> dark -> light, theme and charts follow")
    n_charts = 0
    for slug in ("nittany_table", "ridgeline_rental"):
        for p in PAGES:
            at.session_state["biz_slug"] = slug
            at.session_state["dark_mode"] = True  # switch_page runs the page alone, without app.py's sidebar
            at.switch_page(p).run(timeout=T)
            ok(at, f"dark {slug} {p}")
            bgs = chart_bgs(at)
            assert bgs <= {"#191919"}, f"{slug} {p}: light chart in dark mode {bgs}"
            n_charts += len(at.get("plotly_chart"))
    assert n_charts >= 6, f"too few charts checked ({n_charts})"
    config.set_option("theme.base", "light", where_defined="test-reset")
    print(f"dark mode: 10 page renders, {n_charts} charts all on the dark surface")
    print("DARK_MODE_OK")


def brand():
    old = re.compile(r"\bCCI\b|Computational Commercial Intelligence|cyric", re.I)  # brand-check: ok
    at = AppTest.from_file(APP, default_timeout=T).run()
    t = protos(at)
    assert "Lylith" in t and not old.search(t), f"consent page: {old.findall(t)[:3]}"
    accept(at)
    t = protos(at)  # full app run: sidebar + overview
    assert "Lylith" in t and not old.search(t), f"app shell: {old.findall(t)[:3]}"
    for slug in ("nittany_table", "ridgeline_rental"):
        at.session_state["biz_slug"] = slug
        for p in PAGES:
            at.switch_page(p).run(timeout=T)
            ok(at, f"brand {slug} {p}")
            t = protos(at)
            assert not old.search(t), f"{slug} {p}: old name rendered: {old.findall(t)[:3]}"
            assert "Lylith" in t, f"{slug} {p}: product name missing"
    assert old.search("About CCI") and old.search("About Cyric") and not old.search("Lylith"), "negative control failed"  # brand-check: ok
    print("consent, app shell and 10 page renders say Lylith; the old name appears in no rendered element")
    print("BRAND_RENDER_OK")


def public():
    import os
    import tomllib
    from unittest import mock
    from streamlit import config
    cfg = tomllib.loads((ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8"))
    assert cfg["client"]["toolbarMode"] == "viewer", "developer menu exposed"
    assert cfg["client"]["showErrorDetails"] == "none", "stack traces would be shown to visitors"
    assert cfg["server"]["enableXsrfProtection"] is True and cfg["browser"]["gatherUsageStats"] is False
    print("config: viewer toolbar, no error details, XSRF on, no usage stats")

    fb = ROOT / "feedback" / "feedback.jsonl"
    before = fb.read_bytes() if fb.exists() else None
    canary = "CANARY-private-comment-7f3a"
    fb.parent.mkdir(exist_ok=True)
    with fb.open("a", encoding="utf-8") as f:
        f.write('{"at": "2026-01-01T00:00:00+00:00", "where": "about", "rating": "Helpful", "comment": "%s"}\n' % canary)
    try:
        for owner in (False, True):
            env = {k: v for k, v in os.environ.items() if not k.startswith("ANTHROPIC") and k != "LYLITH_OWNER_VIEW"}
            if owner:
                env["LYLITH_OWNER_VIEW"] = "1"
            with mock.patch.dict(os.environ, env, clear=True):
                at = AppTest.from_file(APP, default_timeout=T).run()
                accept(at)
                at.switch_page("views/about.py").run(timeout=T)
                ok(at, f"about owner={owner}")
                shown = canary in protos(at)
                export = any("Export feedback" in str(b.proto) for b in at.get("download_button"))
                assert (shown, export) == (owner, owner), f"owner={owner}: comment shown={shown}, export={export}"
                if not owner:
                    at.switch_page("views/overview.py").run(timeout=T)
                    tog = at.toggle(key="ai_toggle_overview")
                    assert tog.disabled and not tog.value, "AI switch usable without a key"
                    assert at.text_area(key="paste_doc").proto.max_chars == 5000, "paste box unbounded"
                    at.switch_page("views/evidence.py").run(timeout=T)
                    notes = [t for t in at.text_input if "Where did this come from" in str(t.label)]
                    assert notes and all(t.proto.max_chars == 200 for t in notes), "evidence note unbounded"
        print("visitor: comments and CSV export hidden; owner copy: both shown (positive control)")
        print("AI switch locked without a key; paste box 5000 chars, evidence note 200 chars")
    finally:
        if before is None:
            fb.unlink()
        else:
            fb.write_bytes(before)

    # another visitor flips the shared theme on every run: the guard must stop after one sync rerun
    real = config.get_option
    with mock.patch("streamlit.config.get_option",
                    lambda k, *a, **kw: "#000000" if k == "theme.primaryColor" else real(k, *a, **kw)):
        at = AppTest.from_file(APP, default_timeout=60).run()
        accept(at)
        ok(at, "theme tug-of-war")
    config.set_option("theme.primaryColor", "#0B5CAD", where_defined="test-reset")
    print("theme tug-of-war: run finishes (one sync rerun, no loop)")
    print("PUBLIC_SAFE_OK")


def content():
    """About keeps only why/what/how/feedback; the evidence page carries its new title and description."""
    removed = ["All 16 product features", "judging criteria", "Responsible AI plan", "Roadmap: prototype",
               "Deployment challenges", "Known limitations"]
    at = AppTest.from_file(APP, default_timeout=T).run()
    accept(at)
    at.switch_page("views/about.py").run(timeout=T)
    ok(at, "about")
    t = text_of(at)
    assert all(s in t for s in ("About Lylith", "Why it matters", "How it works", "What users told us")), "About lost a kept section"
    left = [s for s in removed if s in t]
    assert not left, f"About still shows: {left}"
    assert not at.table, "About still renders a table"
    at.switch_page("views/evidence.py").run(timeout=T)
    ok(at, "evidence")
    t = " ".join(text_of(at).split())
    assert "Decision Validation & Reliability" in t and "Evidence & learning" not in t, "evidence page title"
    assert ("Evaluate whether a business decision is supported by sufficient evidence, identify missing information "
            "that could improve profitability or reduce risk, and update recommendations as new information becomes "
            "available.") in t, "evidence page description"
    nav = (ROOT / "app.py").read_text(encoding="utf-8")
    assert 'title="About",' in nav and 'title="Decision Validation & Reliability"' in nav, "navigation titles"
    assert [s for s in removed if s in "old page: Responsible AI plan"], "negative control: detector misses a section"
    print(f"About: {len(removed)} sections gone, 4 kept; evidence page renamed with the new description")
    print("CONTENT_OK")


if __name__ == "__main__":
    {"consent": consent, "dark": dark, "brand": brand, "public": public, "content": content}.get((sys.argv[1:] or [""])[0], pages)()
