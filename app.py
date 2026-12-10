"""Lylith: corporate-grade commercial intelligence for small businesses. E5 integrated prototype.

    streamlit run app.py
"""
from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from adapters import e1_adapter as a1  # noqa: E402
from components import state, ui  # noqa: E402
from components.policy import POLICY, POLICY_VERSION  # noqa: E402

st.set_page_config(page_title="Lylith: corporate-grade intelligence for small businesses", page_icon="📊",
                   layout="wide", initial_sidebar_state="expanded")
ui.apply_theme()  # before anything renders: dark mode is a real theme, not just CSS
ui.accessibility_css()
DARK_HELP = "Dark background for the whole app, including tables and charts."


def consent_gate() -> None:
    """No business data is shown until the user has read and accepted the data-use policy."""
    lang = st.radio("Language / Idioma", list(POLICY), horizontal=True, key="policy_lang")
    p = POLICY[lang]
    st.toggle("🌙 Dark mode", value=False, key="dark_mode", help=DARK_HELP)
    st.title("Lylith")
    st.subheader(p["title"])
    for point in p["points"]:
        st.markdown(f"- {point}")
    st.caption(f"Policy version {POLICY_VERSION}. You can review this policy or withdraw consent at any time "
               "under 'Your data & privacy'.")
    if st.button(p["agree"], type="primary", key="consent_accept"):
        st.session_state["consent"] = {"version": POLICY_VERSION, "language": lang,
                                       "at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        st.rerun()


if not st.session_state.get("consent"):
    # st.navigation runs on EVERY script run: with the gate as the only registered page, any URL (including a
    # deep link like /research) lands on the gate, and Streamlit never falls back to auto-discovered page files.
    st.navigation([st.Page(consent_gate, title="Welcome to Lylith", icon="📊", url_path="welcome")],
                  position="hidden").run()
    st.stop()

with st.sidebar:
    st.markdown("### 📊 Lylith")
    st.caption("You don't need corporate-grade data for corporate-grade intelligence.")
    names = list(a1.BUSINESSES)
    choice = st.selectbox("Business", names, format_func=a1.BUSINESSES.get, index=names.index(state.slug()),
                          help="Two fictional demo businesses run on the same engines: no industry-specific code.")
    st.session_state["biz_slug"] = choice
    eco = state.model().data["economics"]
    st.caption(f"Planning window: {eco['horizon_days']} days from {eco['horizon_start']} (demo 'today').")
    st.toggle("🌙 Dark mode", value=False, key="dark_mode", help=DARK_HELP)
    with st.expander("♿ Display & accessibility", expanded=False):
        st.toggle("Plain-language explanations", value=True, key="plain_language")
        st.toggle("Larger text", value=False, key="large_text")
        st.toggle("High contrast", value=False, key="high_contrast")
        st.caption("Every chart has a text description and a data table. Statuses use icons and words, not "
                   "colour alone. Works with keyboard and screen readers.")
    if st.button("↺ Reset demo data", help="Restore the original demo business (removes imports and evidence)."):
        state.reset()
        st.rerun()

pages = [
    st.Page("views/overview.py", title="Proactive intelligence", icon="🔭", default=True),
    st.Page("views/research.py", title="Investigate a decision", icon="🧪"),
    st.Page("views/evidence.py", title="Evidence & learning", icon="🔎"),
    st.Page("views/data_privacy.py", title="Your data & privacy", icon="🔒"),
    st.Page("views/about.py", title="About, impact & roadmap", icon="🧭"),
]
st.navigation(pages).run()
