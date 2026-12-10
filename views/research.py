"""Reactive intelligence: User request -> Model -> Analyze -> Simulate -> Validate -> Recommend."""
import pandas as pd
import streamlit as st

import pipeline as pl
from adapters import e3_adapter as a3, e4_adapter as a4
from adapters.engines import e3_eval
from components import charts, state, ui

state.require_consent()

model = state.model()
ui.header("🧪 Investigate a decision",
          "Ask your own question. Change prices, costs, demand, capacity or your rules, and Lylith recalculates "
          "the outcome with its uncertainty.",
          "User request → Model → Analyze → Simulate → Validate → Recommend")

res = state.results()
e2, biz, meta = state.build()
rec = res["e3"]["recommended"]
plan = rec["arrangement"] if rec else {"label": "empty", "selections": []}
views = {r["rid"]: r for r in res["requests"]}
name = lambda rid: views[rid]["name"] if rid in views else rid  # noqa: E731

QUESTIONS = ["Should we accept this request?", "What if conditions change?", "Build my own plan",
             "Would more capacity pay off?"]
q = st.segmented_control("Your question", QUESTIONS, default=QUESTIONS[0], key="research_q") or QUESTIONS[0]


def verdict_block(ev: dict, title: str) -> None:
    if not ev["feasible"]:
        st.error(f"**{title}: not possible.** " + pl.humanize(model, "; ".join(ev["violations"][:3])))
        return
    d = ev["distribution"]
    (st.success if ev["accepted"] else st.warning)(
        f"**{title}: {'meets' if ev['accepted'] else 'fails'} your requirements.** "
        + ("" if ev["accepted"] else pl.humanize(model, "; ".join(ev["reasons"][:3]))))
    c = st.columns(4)
    c[0].metric("Expected profit", ui.money(d["mean"]))
    c[1].metric("Chance of profit", ui.pct(d["prob_profit"]))
    c[2].metric("Bad case (5%)", ui.money(d["p05"]), help="5 in 100 simulated futures are worse than this.")
    c[3].metric("Average of worst 5%", ui.money(d["cvar05"]))


# ------------------------------------------------------------------ 1. accept a request?
if q == QUESTIONS[0]:
    ui.explain("Pick a request. Lylith shows what it adds to your plan, how sure it is, and what price would make it worth it.")
    rids = list(views)
    rid = st.selectbox("Request", rids, format_func=lambda r: f"{name(r)} ({views[r]['status']})", key="acc_rid")
    v = views[rid]
    p = v.get("prediction")
    if p:
        st.markdown(f"**Predicted cost (from your past jobs):** {ui.money(p['cost_mean'])} "
                    f"(90% range {ui.money(p['q05'])}–{ui.money(p['q95'])}) · your estimate "
                    f"{ui.money(p['owner_estimate'])} · data {ui.badge(p['reliability']['status'])}")
        for r_ in p["reliability"]["reasons"]:
            st.caption("• " + r_.split("] ", 1)[-1])
    if v["decision_status"] == "NO_ROOM":
        st.error("No room in the recommended plan: " + pl.humanize(model, "; ".join(v.get("reasons", [])[:2])))
        st.markdown("Try **Would more capacity pay off?** or **Build my own plan** to swap it for another job.")
    else:
        m = v["marginal"]
        default_price = float(round(m["price"]))
        with st.form("price_form"):
            price = st.slider("Quote price ($)", min_value=float(round(default_price * 0.5)),
                              max_value=float(round(default_price * 1.8)), value=default_price, step=10.0)
            go_ = st.form_submit_button("Recalculate", type="primary")
        sel = dict(next((s for s in m["with"]["selections"] if s["request_id"] == rid), {"request_id": rid, "shift": 0}))
        sel["price"] = price
        base_arr = a3.arrangement(plan).with_selection(e3_eval.Selection.from_dict(sel))
        b = biz if not v["evidence_count"] else a3.to_business(model, e2, use_evidence=v["cid"])[0]
        marg = a3.marginal(b, base_arr, rid)
        dec = a4.request_decision(model.get("commitments", v["cid"]), marg, p["cost_cv"] if p else 0.25,
                                  model.data["economics"]["industry"])
        obs = [e["observation"] for e in model.get("commitments", v["cid"]).get("evidence_log", [])]
        an = a4.apply(dec, obs)[2] if obs else a4.analyze(dec)
        r_ = an["recommendation"]
        c = st.columns(4)
        c[0].metric("Adds to plan profit", ui.money(r_["expected_profit"], True))
        c[1].metric("Chance it adds profit", ui.pct(r_["p_profitable"]))
        c[2].metric("Range (90%)", f"{ui.money(r_['profit_p05'])} to {ui.money(r_['profit_p95'])}")
        c[3].metric("Evidence", ui.label(an["validation"]["status"]))
        verdict = "ACCEPT" if r_["action"] == "pursue" else "DECLINE"
        st.markdown(f"### Recommendation at {ui.money(price)}: **{verdict}** {ui.badge(an['validation']['status'])}")
        for reason in an["validation"]["reasons"]:
            st.caption("• " + reason)
        if an["information_requests"]:
            st.info("Before committing: " + an["information_requests"][0]["text"])
        o = v.get("counteroffer")
        if o:
            st.markdown(f"💬 Break-even price inside your plan: **{ui.money(o['break_even_price'])}** "
                        f"(Lylith's counter-offer: {ui.money(o['offer'])}).")
        sc = an["scenarios"]
        st.caption(f"Scenarios: pessimistic {ui.money(sc['pessimistic'])} · base {ui.money(sc['base'])} · "
                   f"optimistic {ui.money(sc['optimistic'])}")

# ------------------------------------------------------------------ 2. what-if conditions
elif q == QUESTIONS[1]:
    ui.explain("Move the sliders to describe a different world (a supplier price rise, a slow month, a broken van) "
               "and see whether your current plan still holds, then let Lylith re-plan for it.")
    with st.form("whatif"):
        c1, c2 = st.columns(2)
        with c1:
            cost_m = st.slider("Job costs (ingredients, labor, wear)", 0.7, 1.6, 1.0, 0.05, format="×%.2f")
            share_m = st.slider("Trip / kitchen-opening costs", 0.5, 2.0, 1.0, 0.05, format="×%.2f")
            dem_m = st.slider("Walk-in demand", 0.5, 2.0, 1.0, 0.05, format="×%.2f")
        with c2:
            canc = st.slider("Extra cancellation risk", 0.0, 0.3, 0.0, 0.01, format="+%.2f")
            min_p = st.slider("Your minimum chance of profit", 0.5, 0.99,
                              float(biz.requirements.get("min_prob_profit", 0.7)), 0.01)
            res_changes = {}
            for r_ in biz.rnames:
                d = st.number_input(f"Change in {r_.replace('_', ' ')} units", -int(biz.resources[r_]), 5, 0, key=f"ru_{r_}")
                if d:
                    res_changes[r_] = int(d)
        st.form_submit_button("Recalculate", type="primary")
    changes = {k: v for k, v in {"cost_multiplier": cost_m, "shared_cost_multiplier": share_m,
                                 "demand_multiplier": dem_m}.items() if abs(v - 1) > 1e-9}
    if canc:
        changes["cancel_prob_add"] = canc
    if res_changes:
        changes["resource_units"] = res_changes
    if abs(min_p - biz.requirements.get("min_prob_profit", 0.7)) > 1e-9:
        changes["requirements"] = {"min_prob_profit": min_p}
    now = pl.investigate(biz, plan, with_sensitivity=False)["evaluation"]
    out = pl.investigate(biz, plan, changes or None, with_sensitivity=True)
    ev = out["evaluation"]
    verdict_block(ev, "Your current plan under these conditions")
    if ev["feasible"]:
        st.caption(f"Change vs today's conditions: {ui.money(ev['expected_value'] - now['expected_value'], True)} expected profit.")
        cA, cB = st.columns(2)
        with cA:
            st.plotly_chart(charts.profit_histogram(ev["samples"], "Profit under these conditions"), config=charts.CONFIG)
            d = ev["distribution"]
            ui.text_alt(f"average {ui.money(d['mean'])}, 5th percentile {ui.money(d['p05'])}, chance of loss {ui.pct(1 - d['prob_profit'])}")
        with cB:
            if out.get("sensitivity"):
                st.plotly_chart(charts.tornado(out["sensitivity"], ev["expected_value"]), config=charts.CONFIG)
                ui.text_alt("; ".join(f"{s['lever']}: {ui.money(s['value_at_low'])} to {ui.money(s['value_at_high'])}"
                                      for s in out["sensitivity"]))
    if st.button("🔁 Re-plan for these conditions (Lylith searches all arrangements again)", type="primary"):
        with st.spinner("Searching arrangements..."):
            new = pl.reoptimize(biz, changes or None)
        nr = new["recommended"]
        if not nr:
            st.error(new.get("error") or "No arrangement meets your requirements under these conditions. Consider "
                     "declining new work or relaxing the requirement.")
        else:
            old_ids = {s["request_id"] for s in plan["selections"]}
            new_ids = {s["request_id"] for s in nr["arrangement"]["selections"]}
            st.success(f"New best plan: expected profit {ui.money(nr['expected_value'])} "
                       f"({ui.pct(nr['distribution']['prob_profit'])} chance of profit).")
            if new_ids - old_ids:
                st.markdown("**Add:** " + ", ".join(name(x) for x in sorted(new_ids - old_ids)))
            if old_ids - new_ids:
                st.markdown("**Drop:** " + ", ".join(name(x) for x in sorted(old_ids - new_ids)))
            if new_ids == old_ids:
                st.markdown("Same requests as today: your plan is robust to this change.")

# ------------------------------------------------------------------ 3. build my own plan
elif q == QUESTIONS[2]:
    ui.explain("Choose which requests to accept, change their prices or dates, and Lylith checks feasibility, "
               "profit and risk. Or let it find the best plan using only the requests you choose.")
    current = {s["request_id"]: s for s in plan["selections"]}
    rows = []
    for rid, req in biz.requests.items():
        s = current.get(rid, {})
        rows.append({"Accept": rid in current, "Request": name(rid), "id": rid,
                     "Price ($)": float(s.get("price") or round(req["price"] * (1 - req.get("flexibility", {}).get(
                         "discount_per_day", 0) * abs(s.get("shift", 0))), 2)),
                     "Move by days": int(s.get("shift", 0)),
                     "Allowed moves": ", ".join(f"{x:+d}" for x in e3_eval.allowed_shifts(req) if x) or "none"})
    with st.form("own_plan"):
        edited = st.data_editor(pd.DataFrame(rows), hide_index=True, width="stretch", disabled=["Request", "id", "Allowed moves"],
                                column_config={"id": None, "Price ($)": st.column_config.NumberColumn(min_value=0, step=10),
                                               "Move by days": st.column_config.NumberColumn(min_value=-7, max_value=7, step=1)})
        go_ = st.form_submit_button("Evaluate my plan", type="primary")
    sels = [{"request_id": r["id"], "shift": int(r["Move by days"]), "price": float(r["Price ($)"])}
            for _, r in edited.iterrows() if r["Accept"]]
    mine = {"label": "My plan", "selections": sels}
    if not sels:
        st.info("Tick at least one request.")
    else:
        out = pl.investigate(biz, mine, with_sensitivity=True)
        ev = out["evaluation"]
        verdict_block(ev, "Your plan")
        if ev["feasible"]:
            st.caption(f"Compared with Lylith's recommended plan: {ui.money(ev['expected_value'] - rec['expected_value'], True)}.")
            cA, cB = st.columns(2)
            with cA:
                st.plotly_chart(charts.profit_histogram(ev["samples"], "Your plan: profit across futures"), config=charts.CONFIG)
                ui.text_alt(f"average {ui.money(ev['distribution']['mean'])}, 5th percentile {ui.money(ev['distribution']['p05'])}")
            with cB:
                if out.get("sensitivity"):
                    st.plotly_chart(charts.tornado(out["sensitivity"], ev["expected_value"]), config=charts.CONFIG)
                    ui.text_alt("; ".join(f"{s['lever']}: {ui.money(s['value_at_low'])} to {ui.money(s['value_at_high'])}"
                                          for s in out["sensitivity"]))
            pr = pd.DataFrame([{"Request": name(p_["request_id"]), "When": pl.humanize(model, p_["dates"]),
                                "Price": p_["price"], "Value it adds": p_["marginal_value"]} for p_ in ev["per_request"]])
            st.dataframe(pr, hide_index=True, width="stretch", column_config={
                "Price": st.column_config.NumberColumn(format="$%.0f"),
                "Value it adds": st.column_config.NumberColumn(format="$%.0f")})
            if st.button("Under what conditions does my plan still work? (F12)"):
                with st.spinner("Finding the breaking points..."):
                    conds = pl.investigate(biz, mine, with_sensitivity=False, with_conditions=True).get("conditions", [])
                for c_ in conds:
                    st.markdown(f"- {'✅' if c_.get('satisfied') else '⚠️'} {pl.humanize(model, c_['text'])}")
    if st.button("🎯 Find the best plan using only the requests I ticked (F6)"):
        chosen = [r["id"] for _, r in edited.iterrows() if r["Accept"]]
        with st.spinner("Optimizing..."):
            best = pl.reoptimize(biz, only=chosen)
        br = best["recommended"]
        if br:
            st.success(f"Best arrangement of your selection: {ui.money(br['expected_value'])} expected profit.")
            st.markdown(", ".join(f"{name(s['request_id'])}" + (f" (move {s['shift']:+d} days)" if s.get("shift") else "")
                                  for s in br["arrangement"]["selections"]))
        else:
            st.warning("No arrangement of these requests meets your requirements.")

# ------------------------------------------------------------------ 4. expansion
else:
    ui.explain("Should you hire, rent or buy more capacity? Lylith re-plans with the extra capacity and compares the "
               "extra profit with what it costs.")
    with st.form("expand"):
        r_ = st.selectbox("Resource", biz.rnames, format_func=lambda x: x.replace("_", " "))
        units = st.number_input("Extra units", 1, 5, 1)
        cost = st.number_input(f"What it costs you over the {biz.horizon}-day window ($)", 0.0, 50000.0, 300.0, 50.0)
        go_ = st.form_submit_button("Evaluate", type="primary")
    if go_:
        with st.spinner("Re-planning with extra capacity..."):
            x = pl.expansion(biz, r_, int(units), float(cost))
        c = st.columns(3)
        c[0].metric("Best plan now", ui.money(x["plan_value_before"]))
        c[1].metric(f"With +{units} {r_.replace('_', ' ')}", ui.money(x["plan_value_after"]))
        c[2].metric("Net after its cost", ui.money(x["net"], True))
        (st.success if x["worth_it"] else st.warning)(
            f"**{'Worth it' if x['worth_it'] else 'Not worth it'}**: the extra capacity adds {ui.money(x['gain'])} of "
            f"expected profit against a cost of {ui.money(x['cost'])}.")
        if x["after"]["recommended"]:
            new_ids = {s["request_id"] for s in x["after"]["recommended"]["arrangement"]["selections"]}
            added = new_ids - {s["request_id"] for s in plan["selections"]}
            if added:
                st.markdown("**Requests that now fit:** " + ", ".join(name(a) for a in sorted(added)))

ui.feedback("research", {"question": q})
