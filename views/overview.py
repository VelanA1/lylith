"""Proactive intelligence: Monitor -> Discover -> Engineer -> Evaluate -> Validate -> Recommend."""
import pandas as pd
import streamlit as st

import pipeline as pl
from adapters import e1_adapter as a1
from components import charts, state, ui

state.require_consent()

model = state.model()
eco = model.data["economics"]
ui.header(f"🔭 {model.data['business']['name']}: what Lylith found for you",
          "Lylith watches your requests, bookings, agreements and history, and looks for money you might be leaving "
          "on the table, before you ask.",
          "Monitor → Discover → Engineer → Evaluate → Validate → Recommend → Learn")

# ------------------------------------------------------------------ import / generate business information
with st.expander("📥 New information: import an email or document", expanded=False):
    ui.explain("Lylith reads the text, pulls out dates, quantities and prices, and labels each value as known, "
               "estimated, assumed or missing. Anything it had to assume becomes a question for the customer.")
    use_ai = ui.ai_toggle("overview")
    box = a1.inbox(state.slug())
    imported_titles = {s.get("title") for s in model.data["sources"]}
    cols = st.columns(max(len(box), 1))
    for col, (name, text) in zip(cols, box.items()):
        with col:
            subject = next((l[9:] for l in text.splitlines() if l.lower().startswith("subject:")), name)
            st.markdown(f"**✉️ {subject}**")
            st.caption(text.splitlines()[0])
            done = name in imported_titles
            if st.button("Imported ✓" if done else "Import this email", key=f"imp_{name}", disabled=done):
                st.session_state["last_import"] = a1.import_document(model, text, name, use_ai=use_ai)
                state.bump()
                st.rerun()
    pasted = st.text_area("…or paste any customer email", height=110, key="paste_doc", max_chars=5000,
                          placeholder="From: customer@example.com\nSubject: ...\nWe need catering for 80 people on ...")
    if st.button("Import pasted text", disabled=not pasted.strip()):
        try:
            st.session_state["last_import"] = a1.import_document(model, pasted, "Pasted email", use_ai=use_ai)
            state.bump()
            st.rerun()
        except ValueError as exc:
            st.error(str(exc))

last = st.session_state.get("last_import")
if last:
    with st.container(border=True):
        st.markdown(f"**Just imported** (read by: {'AI' if last['method'] == 'ai' else 'offline rules'}) "
                    f"as source `{last['source_id']}`")
        if last.get("warning"):
            st.warning(last["warning"])
        for c in last["items"]["commitments"]:
            rows = []
            for k in ("due", "quantity", "price", "owner_cost_estimate"):
                f = c.get(k)
                if f:
                    rows.append({"field": k.replace("_", " "), "value": str(f.get("value", "—")), "unit": f.get("unit", ""),
                                 "status": ui.label(f["status"]), "evidence": f.get("evidence_quote", "")})
            st.markdown(f"**{c.get('description')}** from {c.get('counterparty')}")
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            ops = c.get("operations", {})
            if ops.get("inferred"):
                st.markdown("**Assumed (not in the email):** " + "; ".join(ops["inferred"]))
            if ops.get("problems"):
                st.error("Cannot plan this yet: " + "; ".join(ops["problems"]))
        if last["missing_questions"]:
            st.markdown("**Questions to ask the customer:** " + " · ".join(last["missing_questions"]))
        if st.button("Dismiss", key="dismiss_import"):
            st.session_state.pop("last_import")
            st.rerun()

res = state.results()
rec = res["e3"]["recommended"]
reqs = res["requests"]
byrid = {r["rid"]: r for r in reqs}

if not rec:
    st.error("No arrangement meets your profitability requirements right now. Try 'Investigate a decision' to "
             "relax requirements or add capacity.")
    st.stop()

# ------------------------------------------------------------------ headline numbers
base = {b["arrangement"]["label"]: b for b in res["e3"]["baselines"]}
fcfs = next((b for k, b in base.items() if "first come" in k), None)
only = next((b for k, b in base.items() if "profitable on their own" in k), None)
pv = res["plan_validation"]
m1, m2, m3, m4 = st.columns(4)
m1.metric("Expected profit (Lylith plan)", ui.money(rec["expected_value"]),
          help="Average over thousands of simulated futures (cancellations, cost swings, walk-in demand).")
if fcfs:
    ref = fcfs["expected_value"] if fcfs["feasible"] else float("nan")
    m2.metric("vs. first-come-first-served", ui.money(rec["expected_value"] - ref, signed=True) if ref == ref else "not possible",
              help="What you would earn by accepting requests in the order they arrived.")
m3.metric("Chance of profit", ui.pct(rec["distribution"].get("prob_profit")))
m4.metric("Recovered from declined jobs", ui.money(res["missed"]["value"], signed=True),
          help="Expected value of previously declined requests that Lylith now recommends.")
st.markdown(f"Evidence check on this plan: {ui.badge(pv['validation']['status'])} "
            f"· P(right call) {ui.pct(pv['validation']['confidence'])} · expected regret of deciding now "
            f"{ui.money(pv['validation']['evpi'])}")
ui.explain("'Expected profit' is an average over simulated futures. The evidence check asks: is the data good "
           "enough to act on, or should we learn something first?")

# ------------------------------------------------------------------ discoveries
st.subheader("💡 Opportunities Lylith discovered")
c1, c2 = st.columns(2)
with c1:
    with st.container(border=True):
        st.markdown("**Missed opportunity recovered** · F2 · F4")
        miss = res["missed"]
        if miss["recovered"]:
            for r in miss["recovered"]:
                st.markdown(f"- **{r['name']}**: you declined it ({miss['reasons'].get(r['rid'], '').replace('Declined by owner: ', '').rstrip('.')}). "
                            f"Inside the plan it adds **{ui.money(r['value_added'], True)}**.")
        for b in miss["bundles"][:1]:
            names = [byrid[s['request_id']]['name'] for s in b["arrangement"]["selections"] if s["request_id"] in byrid]
            alone = ", ".join(f"{ui.money(v)}" for v in b["values_alone"].values())
            st.markdown(f"🔗 **Combination found:** {', '.join(names)}. Alone they are worth {alone}; together they "
                        f"share {pl.humanize(model, ', '.join(b['shares']))} and earn "
                        f"**{ui.money(b['expected_value_mc'], True)}** (profitable in {ui.pct(b['prob_profit'])} of futures).")
        ui.explain("Small jobs that cannot pay for a trip or a kitchen opening alone can pay when they share it.")
with c2:
    with st.container(border=True):
        st.markdown("**Counter-offers worth sending** · F3")
        shown = 0
        for r in reqs:
            o = r.get("counteroffer")
            if not o:
                continue
            win = res["e2"]["channels"].get(r["channel"] or "", {})
            st.markdown(f"- **{r['name']}** asked {ui.money(o['requested_price'])}. Quote **{ui.money(o['offer'])}** "
                        f"({pl.dates(model, o['dates'])}): adds {ui.money(r.get('value_added'), True)}. "
                        f"{ui.badge(r['decision_status'])}"
                        + (f" · {r['channel'].replace('_', ' ')} quotes win ~{ui.pct(win.get('rate'))}" if win else ""))
            shown += 1
            if shown >= 4:
                break
        if not shown:
            st.markdown("No declined request becomes profitable at a reasonable price.")
        ui.explain("The counter-offer is the lowest price at which the job adds value to your plan, checked by simulation.")

rights = [r for r in res["rights"] if r.get("value")]
if rights or res["alerts"]:
    c3, c4 = st.columns(2)
    with c3:
        with st.container(border=True):
            st.markdown("**Rights & agreements** · F1 · F8")
            for r in res["rights"]:
                flag = "" if r["active"] else " · ⚠️ agreement expired"
                st.markdown(f"- {r['kind'].title()} ({r['counterparty']}): {r['text']}{flag}"
                            + (f"<br>&nbsp;&nbsp;↳ {r['note']}" if r.get("note") else ""), unsafe_allow_html=True)
            if not res["rights"]:
                st.markdown("No contractual rights recorded yet. Import your agreements to find unclaimed benefits.")
    with c4:
        with st.container(border=True):
            st.markdown("**Risk monitor** · F11 · F5 · F9")
            icon = {"high": "🔴 High", "medium": "🟠 Medium", "low": "🔵 Note"}
            for a in res["alerts"][:6]:
                st.markdown(f"- **{icon[a['level']]}: {pl.humanize(model, a['title'])}**: {pl.humanize(model, a['text'])}")

# ------------------------------------------------------------------ recommended plan
st.subheader("📋 Every request, evaluated")
rows = []
for r in reqs:
    p = r.get("prediction") or {}
    m = r.get("marginal") or {}
    rows.append({
        "Request": r["name"] + (" 🆕" if r["imported"] else ""),
        "When": pl.day_label(model, m["start_day"] if m.get("feasible") else r["asked_day"])
        if m.get("feasible") or r["asked_day"] is not None else "—",
        "Price": m.get("price") or r["asked_price"],
        "Predicted cost": p.get("cost_mean"),
        "Cost range (90%)": f"{ui.money(p.get('q05'))}–{ui.money(p.get('q95'))}" if p else "—",
        "Value added": r.get("value_added"),
        "P(adds profit)": r.get("p_profit"),
        "Recommendation": ("✅ Accept" if r["in_plan"] else ("💬 Counter-offer" if r.get("counteroffer") else
                           ("⛔ No room" if r["decision_status"] == "NO_ROOM" else "✖ Decline"))),
        "Evidence": ui.label(r["decision_status"]),
        "Data": ui.label(p["reliability"]["status"]) if p else "—",
        "Was declined": "yes" if r["status"] == "rejected" else "",
    })
st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", column_config={
    "Price": st.column_config.NumberColumn(format="dollar"),
    "Predicted cost": st.column_config.NumberColumn(format="dollar", help="E2 small-data prediction from your past jobs"),
    "Value added": st.column_config.NumberColumn(format="dollar", help="Change in plan profit from including it"),
    "P(adds profit)": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1),
})
no_room = [r for r in reqs if r["decision_status"] == "NO_ROOM"]
for r in no_room:
    st.info(f"⛔ **{r['name']}** does not fit: {pl.humanize(model, '; '.join(r.get('reasons', [])[:2]))}. "
            "Test extra capacity in **Investigate a decision → Would more capacity pay off?**")

cA, cB = st.columns(2)
with cA:
    bars = [("Lylith recommended plan", rec["expected_value"], True)]
    for k, b in base.items():
        bars.append((k.replace("Baseline: ", "").capitalize(), b["expected_value"] if b["feasible"] else float("nan"), False))
    st.plotly_chart(charts.compare_bars(bars, "Expected profit: Lylith vs common rules of thumb"), config=charts.CONFIG)
    ui.text_alt("; ".join(f"{l}: {ui.money(v) if v == v else 'not possible (breaks capacity)'}" for l, v, _ in bars))
with cB:
    sim = pl.investigate(state.build()[1], rec["arrangement"], with_sensitivity=False)["evaluation"]
    st.plotly_chart(charts.profit_histogram(sim["samples"], "Recommended plan: profit across simulated futures"),
                    config=charts.CONFIG)
    d = sim["distribution"]
    ui.text_alt(f"Average {ui.money(d['mean'])}; 5% of futures below {ui.money(d['p05'])}; "
                f"chance of a loss {ui.pct(1 - d['prob_profit'])}.")

with st.expander("📅 Capacity calendar (F5): how full each day is with this plan"):
    biz = state.build()[1]
    grid = pl.capacity_grid(model, biz, rec["arrangement"])
    st.plotly_chart(charts.capacity_heatmap(grid["share"], grid["resources"], grid["days"]), config=charts.CONFIG)
    ui.text_alt("Fully booked: " + (", ".join(f"{r} on {d}" for r, d in grid["full_days"]) or "none"))
    st.dataframe(pd.DataFrame(grid["share"], index=grid["resources"], columns=grid["days"]).style.format("{:.0%}"),
                 width="stretch")

# ------------------------------------------------------------------ missing evidence & actions
st.subheader("🧭 Missing evidence & recommended next actions")
ui.explain("Ranked by how much the answer could change your decision. A request is only worth making if the "
           "information is worth more than it costs to get.")
board = res["evidence_board"][:8]
if board:
    st.dataframe(pd.DataFrame([{"Priority": b["priority"], "About": pl.humanize(model, b["about"]), "Type": b["kind"],
                                "Do this": b["action"], "Why": pl.humanize(model, b["why"]),
                                "Worth": b["value"], "Costs": b["cost"]} for b in board]),
                 hide_index=True, width="stretch",
                 column_config={"Worth": st.column_config.NumberColumn(format="$%.0f"),
                                "Costs": st.column_config.NumberColumn(format="$%.0f")})
    st.page_link("views/evidence.py", label="Submit evidence and update the recommendation →", icon="🔎")
st.caption("Lylith recommends. Nothing is sent, quoted or signed without your approval.")
ui.feedback("overview")
