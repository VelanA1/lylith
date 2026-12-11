"""Decision Validation & Reliability: validate decisions, acquire evidence, update recommendations, learn from outcomes."""
import re
from pathlib import Path

import pandas as pd
import streamlit as st

import pipeline as pl
from adapters import e1_adapter as a1, e2_adapter as a2, e4_adapter as a4
from components import charts, state, ui

state.require_consent()


def _usd(text: str) -> str:
    """E4 writes '740.9 $'; show '$740.9'."""
    return re.sub(r"(-?[0-9,]+(?:\.[0-9]+)?) \$", r"$\1", text)

model = state.model()
ui.header("🔎 Decision Validation & Reliability",
          "Evaluate whether a business decision is supported by sufficient evidence, identify missing information that "
          "could improve profitability or reduce risk, and update recommendations as new information becomes available.",
          "F12 Decision Validation · F13 Evidence Construction · F14 Information Acquisition · F15 Experimentation · "
          "F16 Performance & Learning")
res = state.results()
views = [r for r in res["requests"] if r.get("analysis")]
order = {"INSUFFICIENT_EVIDENCE": 0, "BEST_AVAILABLE": 1, "VALIDATED": 2}
views.sort(key=lambda r: (order.get(r["decision_status"], 3), -abs(r.get("value_added") or 0)))

tab_dec, tab_models, tab_learn = st.tabs(["Validate a decision", "How reliable are the models?", "Learn from outcomes"])

# ------------------------------------------------------------------ decision validation + evidence submission
with tab_dec:
    if not views:
        st.info("No decisions to validate.")
    else:
        cid = st.selectbox("Decision", [v["cid"] for v in views], key="ev_cid",
                           format_func=lambda c: next(f"{ui.label(v['decision_status'])} · {v['name']}"
                                                      + (" (counter-offer)" if v.get("counteroffer") else "")
                                                      for v in views if v["cid"] == c))
        v = next(x for x in views if x["cid"] == cid)
        a = v["analysis"]
        rec_, val = a["recommendation"], a["validation"]
        price = v["decision"]["variables"]["price"]["value"]
        diff = st.session_state.pop("evidence_diff", None)
        if diff and diff["cid"] == cid:
            if diff["lines"]:
                st.success("**Recommendation updated by your evidence:** " + "; ".join(diff["lines"]))
            else:
                st.info("Evidence recorded. The recommendation did not change: the new information confirms it.")
        st.markdown(f"### {'Accept' if rec_['action'] == 'pursue' else 'Decline'} at {ui.money(price)} "
                    f"{ui.badge(val['status'])}")
        c = st.columns(4)
        c[0].metric("Adds to plan profit", ui.money(rec_["expected_profit"], True))
        c[1].metric("P(this is the right call)", ui.pct(val["confidence"]), help=f"Required: {ui.pct(val['required_confidence'])}")
        c[2].metric("Cost of deciding now (EVPI)", ui.money(val["evpi"]),
                    help="Expected regret if we decide without more information.")
        c[3].metric("Your tolerance", ui.money(val["materiality"]))
        for r_ in val["reasons"]:
            st.caption("• " + r_)
        ui.explain("VALIDATED = confident enough and little to gain from waiting. NEEDS EVIDENCE = a cheap check could "
                   "change the answer. BEST AVAILABLE = more checking would cost more than it is worth, so act now.")

        st.markdown("#### What Lylith knows and what it is assuming")
        _n = lambda x: "—" if x is None else (f"{x:,.0f}" if abs(x) >= 100 else f"{x:.3g}")  # 1800, not 1.8e+03
        vt = pd.DataFrame([{"Quantity": r["label"], "Status": ui.label(r["status"]), "Estimate": _n(r["mean"]),
                            "90% range": "—" if r["swing_low"] is None else f"{_n(r['p05'])} to {_n(r['p95'])}",
                            "Could flip the decision": ui.pct(r["flip_probability"]),
                            "Worth knowing": r["evppi"], "Breakeven": _n(r["breakeven"])} for r in a["variables"]])
        st.dataframe(vt, hide_index=True, width="stretch",
                     column_config={"Worth knowing": st.column_config.NumberColumn(format="$%.0f")})
        if a["information_requests"]:
            st.markdown("#### Information worth getting, best first")
            for q in a["information_requests"]:
                st.markdown(f"{q['rank']}. **{q['request']}**: worth {ui.money(q['value_of_information'])}, costs "
                            f"{ui.money(q['cost'])}.  \n  {_usd(q['text'])}")
        else:
            st.markdown("No further information is worth its cost for this decision.")

        st.markdown("#### Submit new evidence")
        with st.form(f"evidence_{cid}", clear_on_submit=True):
            pred_cost = v["decision"]["variables"]["cost"]["value"]
            quote = st.number_input(f"Firm cost quote for this job ($). Lylith predicts {ui.money(pred_cost)}",
                                    min_value=0.0, value=0.0, step=10.0, help="Leave at 0 if you do not have one.")
            deposit = st.checkbox("Customer signed and paid the deposit")
            other = st.number_input("Checked calendar / walk-in records: shared and displaced costs for these dates ($)",
                                    min_value=0.0, value=0.0, step=10.0,
                                    help=f"Lylith's current estimate is {ui.money(v['decision']['variables']['other_costs']['mean'])}. Leave at 0 to skip.")
            note = st.text_input("Where did this come from? (kept as the source)", value="Owner entry", max_chars=200)
            sub = st.form_submit_button("Submit evidence and update", type="primary")
        if sub:
            dec = v["decision"]
            obs = []
            if quote > 0:
                obs.append(a4.observation_from_form(dec, "cost_quote", quote))
            if deposit:
                obs.append(a4.observation_from_form(dec, "deposit_paid", None))
            if other > 0:
                obs.append(a4.observation_from_form(dec, "other_costs", other))
            if not obs:
                st.warning("Enter at least one piece of evidence.")
            else:
                try:
                    pl.submit_evidence(model, cid, obs, f"Evidence for {v['name']}: {note}")
                except ValueError as exc:
                    st.error(f"Evidence rejected: {exc}")
                else:
                    state.bump()
                    after = next(x for x in state.results()["requests"] if x["cid"] == cid)
                    st.session_state["evidence_diff"] = {"cid": cid, **pl.diff_views(v, after)}
                    st.rerun()
        log = model.get("commitments", cid).get("evidence_log", [])
        if log:
            with st.expander(f"Evidence on file ({len(log)})"):
                st.dataframe(pd.DataFrame([{"variable": e["observation"]["variable"], "source": e["source_id"],
                                            "detail": e["observation"].get("source"), "at": e["at"]} for e in log]),
                             hide_index=True, width="stretch")
                st.caption("Delete the source under 'Your data & privacy' to withdraw this evidence.")

    pv = res.get("plan_validation")
    if pv:
        with st.expander("Evidence check for the whole recommended plan"):
            st.markdown(f"{ui.badge(pv['validation']['status'])} · expected profit "
                        f"{ui.money(pv['recommendation']['expected_profit'])} · 90% range "
                        f"{ui.money(pv['recommendation']['profit_p05'])} to {ui.money(pv['recommendation']['profit_p95'])}")
            for r_ in pv["validation"]["reasons"]:
                st.caption("• " + r_)

# ------------------------------------------------------------------ model reliability
with tab_models:
    e2 = res["e2"]
    s = e2["summary"]
    st.markdown(f"Learned from **{s['jobs']} past jobs** ({s['unpaid']} invoices still unpaid) and "
                f"**{s.get('offers_observed', 0)} quotes**. That is small data, so every number carries a range and a "
                "reliability verdict.")
    rows = [{"name": r["name"][:34], "estimate": r["prediction"]["owner_estimate"], "mean": r["prediction"]["cost_mean"],
             "q05": r["prediction"]["q05"], "q95": r["prediction"]["q95"]} for r in res["requests"] if r.get("prediction")]
    if rows:
        bias = s.get("mean_bias_pct")
        st.plotly_chart(charts.cost_ranges(rows), config=charts.CONFIG)
        ui.text_alt((f"On average, actual costs run {bias:+.0f}% versus the owner's estimates. " if bias is not None else "")
                    + "; ".join(f"{r['name']}: estimate {ui.money(r['estimate'])}, predicted {ui.money(r['mean'])} "
                                f"({ui.money(r['q05'])}–{ui.money(r['q95'])})" for r in rows[:6]))
    if e2["channels"]:
        st.plotly_chart(charts.win_rates(e2["channels"]), config=charts.CONFIG)
        ui.text_alt("; ".join(f"{k.replace('_', ' ')}: {ui.pct(v['rate'])} (raw {ui.pct(v['raw'])}, "
                              f"{v['observed']['offers']} quotes)" for k, v in e2["channels"].items()))
        ui.explain("With only a few quotes, a raw share can say 0% or 100%. Lylith borrows strength from your other channels "
                   "(partial pooling), so small channels get sensible estimates with honest ranges.")
    pay = next((r["prediction"]["payment"] for r in res["requests"] if r.get("prediction") and r["prediction"].get("payment")), None)
    if pay:
        conv = pay.get("conventional", {})
        st.markdown(f"**Getting paid:** expected {pay['mean']:.0f} days; P(paid within 30 days) "
                    f"{ui.pct(pay.get('prob_within_promised'))}. Lylith counts unpaid invoices as 'still waiting'. A spreadsheet "
                    f"that drops them says {conv.get('median', float('nan')):.0f} days with a range starting at "
                    f"{conv.get('interval', {}).get('lower', float('nan')):.0f} days, which is impossible.")

    st.markdown("#### Tested before you trust it")
    bench = Path(__file__).resolve().parents[1] / "engines" / "E2" / "results" / "benchmark_summary.csv"
    if bench.exists():
        b = pd.read_csv(bench)
        b = b[(b.track == "replicated") & (b.scenario == "typical") & (b.n.isin([5, 10]))]
        names = {"bayes_regression": "Lylith (Bayesian, informative prior)", "ols_t_interval": "Standard regression",
                 "bayes_censored_weibull": "Lylith (censoring-aware)", "complete_case_normal": "Spreadsheet (drop unpaid)",
                 "weibull_mle_plugin": "Plug-in fit", "partial_pooling": "Lylith (partial pooling)",
                 "no_pooling_wald": "Raw shares", "complete_pooling_wald": "One rate for all"}
        task = {"cost": "Job cost", "duration": "Time to get paid", "response": "Quote win rate"}
        show = pd.DataFrame({"Task": b.task.map(task), "Past records": b.n, "Method": b.method.map(names),
                             "90% range really covers": b.coverage, "Range width": b.width,
                             "Lylith wins (share of tests)": b.advanced_win_rate})
        st.dataframe(show, hide_index=True, width="stretch", column_config={
            "90% range really covers": st.column_config.NumberColumn(format="%.2f", help="Target 0.90"),
            "Range width": st.column_config.NumberColumn(format="%.2f"),
            "Lylith wins (share of tests)": st.column_config.NumberColumn(format="%.2f",
                                                                       help="Share of 200 simulated businesses where Lylith's method beat this baseline")})
        st.caption("E2 benchmark: 200 simulated businesses per row, scored on held-out data. With 5 past jobs Lylith's cost "
                   "model beats standard regression in 95% of tests with a range about 3× narrower, at the same honest 90% coverage.")

    st.markdown("#### Plan a quote test (F15)")
    with st.form("experiment"):
        ch = st.selectbox("Channel", list(e2["channels"]) or ["email"], format_func=lambda x: x.replace("_", " "))
        nq = st.slider("Quotes to send in the test", 5, 60, 20, 5)
        run = st.form_submit_button("Plan test")
    if run:
        x = a2.plan_experiment(model, ch, nq)
        ex = x["expected"]
        st.markdown(f"Expect about **{ex['mean']:.1f} accepted** (90% range {ex['interval']['lower']:.0f}–"
                    f"{ex['interval']['upper']:.0f}). The win-rate range would narrow from ±{x['width_now'] / 2:.0%} to about "
                    f"±{x['width_after'] / 2:.0%}. Sending the test needs your approval.")

# ------------------------------------------------------------------ learning from outcomes
with tab_learn:
    ui.explain("When a job is done, enter what it really cost. Lylith checks whether its prediction was right and "
               "learns from it, so the next prediction for you is better.")
    done = [r for r in res["requests"] if r.get("prediction") and r["in_plan"]]
    if done:
        with st.form("outcome"):
            cid = st.selectbox("Finished job", [r["cid"] for r in done],
                               format_func=lambda c: next(r["name"] for r in done if r["cid"] == c))
            r = next(r for r in done if r["cid"] == cid)
            cost = st.number_input("Actual cost ($)", min_value=1.0, value=float(round(r["prediction"]["cost_mean"])), step=10.0)
            days = st.number_input("Days until the customer paid", min_value=0.0, value=21.0, step=1.0)
            paid = st.checkbox("Paid", value=True)
            sub = st.form_submit_button("Record outcome", type="primary")
        if sub:
            try:
                rec_ = a1.record_outcome(model, cid, cost, days, paid, r["prediction"])
            except ValueError as exc:
                st.error(str(exc))
            else:
                state.bump()
                st.success(f"Recorded. The prediction range {ui.money(rec_['lower'])}–{ui.money(rec_['upper'])} "
                           f"{'contained' if rec_['inside'] else 'MISSED'} the actual {ui.money(rec_['actual'])}. "
                           "E2 has re-learned from this job.")
    cal = (model.data.get("history") or {}).get("calibration", [])
    if cal:
        hits = sum(1 for c_ in cal if c_.get("inside"))
        st.metric("Predictions whose 90% range contained the actual", f"{hits} of {len(cal)}",
                  help="Over many jobs this should be close to 90%. If not, Lylith widens or shifts its ranges.")
        st.dataframe(pd.DataFrame(cal), hide_index=True, width="stretch")

ui.feedback("evidence")
