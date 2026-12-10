"""Session state: one mutable E1 model per business, results cached per model version."""
from __future__ import annotations

import streamlit as st

import pipeline as pl
from adapters import e1_adapter as a1


def slug() -> str:
    return st.session_state.setdefault("biz_slug", next(iter(a1.BUSINESSES)))


def model(s: str | None = None):
    s = s or slug()
    models = st.session_state.setdefault("models", {})
    if s not in models:
        models[s] = a1.load_business(s)
        st.session_state.setdefault("version", {})[s] = 0
    return models[s]


def version(s: str | None = None) -> int:
    s = s or slug()
    model(s)
    return st.session_state["version"][s]


def bump(s: str | None = None) -> None:
    """Call after any change to the model: every page recomputes from the new state."""
    s = s or slug()
    st.session_state["version"][s] = version(s) + 1


def reset(s: str | None = None) -> None:
    s = s or slug()
    st.session_state["models"].pop(s, None)
    st.session_state.get("results", {}).pop(s, None)
    model(s)
    bump(s)


def results(s: str | None = None) -> dict:
    """Proactive run for the current model version (computed once, then reused by every page)."""
    s = s or slug()
    cache = st.session_state.setdefault("results", {})
    v = version(s)
    if cache.get(s, {}).get("version") != v:
        with st.spinner("Lylith is analysing the business: predicting costs, searching arrangements, validating evidence..."):
            res = pl.proactive(model(s))
        cache[s] = {"version": v, "data": res}
    return cache[s]["data"]


def build(s: str | None = None):
    """E2 predictions + E3 business for the reactive workflow (cached per version)."""
    s = s or slug()
    cache = st.session_state.setdefault("built", {})
    v = version(s)
    if cache.get(s, {}).get("version") != v:
        cache[s] = {"version": v, "data": pl.build(model(s))}
    return cache[s]["data"]


def require_consent() -> None:
    """Backstop on every page: nothing renders without accepted consent, however the page was reached."""
    if not st.session_state.get("consent"):
        st.warning("Please open Lylith from its home page and accept the data-use policy first.")
        st.stop()
