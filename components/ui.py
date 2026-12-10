"""Shared UI pieces: formatting, accessible status badges, explanations, feedback."""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

import streamlit as st

FEEDBACK = Path(__file__).resolve().parents[1] / "feedback" / "feedback.jsonl"

# icon + word + color: status is never conveyed by color alone (WCAG 1.4.1)
STATUS = {
    "VALIDATED": ("✅", "Validated", "green"),
    "INSUFFICIENT_EVIDENCE": ("🔎", "Needs evidence", "orange"),
    "BEST_AVAILABLE": ("⚖️", "Best available", "blue"),
    "NO_ROOM": ("⛔", "No room in plan", "red"),
    "reliable": ("✅", "Reliable", "green"),
    "limited": ("⚠️", "Limited data", "orange"),
    "insufficient": ("⛔", "Insufficient data", "red"),
    "known": ("✔", "Known", "green"),
    "estimated": ("≈", "Estimated", "blue"),
    "assumed": ("?", "Assumed", "orange"),
    "missing": ("✖", "Missing", "red"),
    "observed": ("✔", "Observed", "green"),
    "estimate": ("≈", "Estimate", "blue"),
    "assumption": ("?", "Assumption", "orange"),
}


def money(x, signed: bool = False) -> str:
    if x is None or x != x:
        return "n/a"
    s = f"${abs(x):,.0f}"
    if x < 0:
        return "−" + s
    return ("+" + s) if signed else s


def pct(x) -> str:
    return "n/a" if x is None or x != x else f"{x:.0%}"


def badge(status: str) -> str:
    icon, word, color = STATUS.get(status, ("•", status, "gray"))
    return f":{color}-badge[{icon} {word}]"


def label(status: str) -> str:
    icon, word, _ = STATUS.get(status, ("•", status, ""))
    return f"{icon} {word}"


def plain() -> bool:
    return st.session_state.get("plain_language", True)


def explain(text: str) -> None:
    """Plain-language explanation, shown when the user keeps 'plain language' on."""
    if plain():
        st.caption(f"💡 {text}")


def text_alt(text: str) -> None:
    """Text alternative for a chart (screen readers, low vision, printed handouts)."""
    st.caption(f"Chart description: {text}")


THEMES = {
    "light": {"base": "light", "primaryColor": "#0B5CAD", "textColor": "#191919", "backgroundColor": "#FFFFFF",
              "secondaryBackgroundColor": "#F2F5F9"},
    # background = the dark chart surface, so charts sit flush; primary is a lighter blue that clears 3:1 on it
    "dark": {"base": "dark", "primaryColor": "#5AA2F0", "textColor": "#EFEFEF", "backgroundColor": "#191919",
             "secondaryBackgroundColor": "#262A31"},
}


def apply_theme() -> None:
    """Dark mode: set Streamlit's own theme (widgets, tables, sidebar all follow), then rerun once so the
    browser receives it. shortcut: theme options are server-wide config re-synced on every run, so each
    session still sees its own choice (one extra rerun if two sessions disagree); fine for a local app."""
    from streamlit import config
    want = THEMES["dark" if st.session_state.get("dark_mode") else "light"]
    if any(config.get_option(f"theme.{k}") != v for k, v in want.items()):
        for k, v in want.items():
            config.set_option(f"theme.{k}", v, where_defined="lylith-dark-mode")
        # at most one sync rerun per run: on a shared server two visitors can't bounce each other forever
        if not st.session_state.pop("_theme_synced", False):
            st.session_state["_theme_synced"] = True
            st.rerun()
    else:
        st.session_state.pop("_theme_synced", None)


def accessibility_css() -> None:
    big = st.session_state.get("large_text", False)
    hc = st.session_state.get("high_contrast", False)
    dark = st.session_state.get("dark_mode", False)
    bg, fg, focus = ("#000000", "#ffffff", "#9dc8f7") if dark else ("#ffffff", "#000000", "#0B5CAD")
    css = f"""
    :focus-visible {{ outline: 3px solid {focus} !important; outline-offset: 2px !important; }}
    a {{ text-decoration: underline; }}
    """
    if big:
        css += "html, body, [class*='st-'], .stMarkdown p, .stMarkdown li { font-size: 1.15rem !important; }"
    if hc:
        css += f"""
        .stApp, [data-testid='stSidebar'] {{ background: {bg} !important; color: {fg} !important; }}
        .stMarkdown, .stMarkdown p, label, .stCaption, [data-testid='stCaptionContainer'] {{ color: {fg} !important; }}
        [data-testid='stMetricValue'] {{ color: {fg} !important; }}
        button {{ border: 2px solid {fg} !important; }}
        """
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def feedback(where: str, context: dict | None = None) -> None:
    """Every screen collects feedback; About shows what users said (iterate on it)."""
    with st.expander("💬 Was this helpful? Tell us", expanded=False):
        with st.form(f"fb_{where}", clear_on_submit=True):
            rating = st.radio("Rating", ["👍 Helpful", "😐 Unsure", "👎 Not helpful"], horizontal=True,
                              key=f"fb_rating_{where}")
            comment = st.text_area("What would make this better? (optional)", key=f"fb_text_{where}", max_chars=1000)
            if st.form_submit_button("Send feedback"):
                save_feedback({"where": where, "rating": rating, "comment": comment.strip(),
                               "business": st.session_state.get("biz_slug"), **(context or {})})
                st.success("Thank you. Feedback is stored locally and reviewed by the team.")


def save_feedback(rec: dict) -> None:
    FEEDBACK.parent.mkdir(exist_ok=True)
    rec = {"at": datetime.now(timezone.utc).isoformat(timespec="seconds"), **rec}
    with FEEDBACK.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


def load_feedback() -> list[dict]:
    if not FEEDBACK.exists():
        return []
    out = []
    for line in FEEDBACK.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def header(title: str, subtitle: str, feature_tags: str = "") -> None:
    st.title(title)
    st.markdown(subtitle)
    if feature_tags:
        st.caption(feature_tags)


def ai_toggle(where: str) -> bool:
    """One persistent setting shown on several pages (widget keys are per page so state survives navigation)."""
    def _sync():
        st.session_state["ai_on"] = st.session_state[f"ai_toggle_{where}"]
    from adapters.engines import e1_extract
    available = e1_extract._has_credentials()  # the public demo has no key, so the switch is shown off and locked
    st.toggle("Use AI document reading (Claude)", value=available and st.session_state.get("ai_on", False),
              key=f"ai_toggle_{where}", on_change=_sync, disabled=not available,
              help="Off by default. When on, imported document text is sent to our AI provider only to extract it "
                   "for you. If AI is unavailable, Lylith falls back to its offline reader."
                   + ("" if available else " Not available in this demo: no AI key is configured."))
    return available and st.session_state.get("ai_on", False)


def owner_view() -> bool:
    """The local launchers set LYLITH_OWNER_VIEW=1; the public site never does, so visitors' comments stay private."""
    return os.environ.get("LYLITH_OWNER_VIEW") == "1"
