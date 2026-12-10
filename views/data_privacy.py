"""Your data & privacy: policy, consent, provenance, export, deletion (E1 data governance)."""
import pandas as pd
import streamlit as st

from adapters import e1_adapter as a1
from components import state, ui

state.require_consent()
from components.policy import POLICY, SAFEGUARDS

model = state.model()
ui.header("🔒 Your data & privacy", "You own your data. Here you can see it, check where every number came from, "
          "export it and delete it.", "C7 Data Governance · C3 Evidence Representation")

consent = st.session_state.get("consent", {})
lang = st.radio("Language / Idioma", list(POLICY), horizontal=True,
                index=list(POLICY).index(consent.get("language", "English")), key="privacy_lang")
with st.container(border=True):
    st.markdown(f"#### {POLICY[lang]['title']}")
    for p in POLICY[lang]["points"]:
        st.markdown(f"- {p}")
    st.caption(f"You agreed to policy version {consent.get('version')} on {consent.get('at')} ({consent.get('language')}).")
    if st.button("Withdraw consent and stop using Lylith"):
        st.session_state.clear()
        st.rerun()

st.subheader("Documents and records Lylith holds")
ui.explain("Deleting a document removes everything that came only from it. Facts that relied on it become 'missing', "
           "and if it was your job history, Lylith's models forget what they learned from it.")
cite = {}
for path, f in model.iter_facts():
    for s in f.get("source_ids", []):
        cite[s] = cite.get(s, 0) + 1
hist_src = (model.data.get("history") or {}).get("source_id")
for s in list(model.data["sources"]):
    with st.container(border=True):
        c1, c2 = st.columns([4, 1])
        with c1:
            extra = ""
            if s["id"] == hist_src:
                h = model.data["history"]
                extra = f" · {len(h['jobs'])} past jobs and {sum(q['quotes_sent'] for q in h['quotes'])} quotes the models learn from"
            st.markdown(f"**{s.get('title', s['id'])}** · `{s['id']}` · {s['type'].replace('_', ' ')} · "
                        f"{cite.get(s['id'], 0)} facts cite it{extra}")
            st.caption(f"Imported {s.get('imported_at', '')} · consent recorded: {'yes' if s.get('user_consented') else 'no'}")
            text = a1.source_text(model, s["id"])
            if text:
                with st.expander("View original text"):
                    st.text(text)
        with c2:
            if st.button("🗑 Delete", key=f"del_{s['id']}", help="Delete this document and everything derived only from it"):
                st.session_state["confirm_delete"] = s["id"]
        if st.session_state.get("confirm_delete") == s["id"]:
            st.warning(f"Delete **{s.get('title')}**? This cannot be undone in your account (the demo can be reset).")
            k1, k2 = st.columns(2)
            if k1.button("Yes, delete", key=f"yes_{s['id']}", type="primary"):
                rep = a1.remove_source(model, s["id"])
                st.session_state.pop("confirm_delete")
                st.session_state["delete_report"] = (s.get("title"), rep)
                state.bump()
                st.rerun()
            if k2.button("Cancel", key=f"no_{s['id']}"):
                st.session_state.pop("confirm_delete")
                st.rerun()
rep = st.session_state.pop("delete_report", None)
if rep:
    st.success(f"Deleted **{rep[0]}**: " + ", ".join(f"{v} {k.replace('_', ' ')}" for k, v in rep[1].items()) +
               ". Every page has been recomputed without it.")

st.subheader("Every fact and where it came from")
facts = pd.DataFrame(a1.facts_table(model)).astype({"value": str})
statuses = st.multiselect("Show", ["known", "estimated", "assumed", "missing"],
                          default=["estimated", "assumed", "missing"], key="fact_filter")
st.dataframe(facts[facts.status.isin(statuses)].assign(status=lambda d: d.status.map(ui.label)),
             hide_index=True, width="stretch")
counts = model.status_counts()
st.caption(" · ".join(f"{ui.label(k)}: {v}" for k, v in counts.items()))

st.subheader("Export")
st.download_button("⬇ Download all my data (JSON)", a1.export_json(model), file_name=f"{state.slug()}_lylith_export.json",
                   mime="application/json")

st.subheader("Processing settings")
ui.ai_toggle("privacy")
st.toggle("Cross-business pattern learning", value=False, disabled=True,
          help="Not available. Your data is never pooled with other businesses' data.")
st.caption("Usage statistics are switched off (no analytics leave this machine). The prototype runs entirely "
           "locally unless you turn on AI document reading.")

st.subheader("Safeguards against misuse and unfair outcomes")
for title, text in SAFEGUARDS:
    st.markdown(f"- **{title}.** {text}")
ui.feedback("privacy")
