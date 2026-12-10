"""E5 orchestration: proactive and reactive workflows over the integrated E1-E4 engines.

    proactive(model)                      Monitor -> Discover -> Engineer -> Evaluate -> Validate -> Recommend
    investigate(model, arrangement, ...)  User request -> Model -> Analyze -> Simulate -> Validate -> Recommend
    request_evidence(model, cid)          E4 analysis of one decision, before/after the evidence on file
    submit_evidence(model, cid, obs)      Learn: evidence -> E1 source -> E4 update -> E3 re-plan

All functions take an E1 BusinessModel; nothing reads raw files except the E1 adapter.
"""
from __future__ import annotations

import copy
import re
from datetime import date, timedelta

import numpy as np

from adapters import e1_adapter as a1
from adapters import e2_adapter as a2
from adapters import e3_adapter as a3
from adapters import e4_adapter as a4
from adapters.engines import e3_eval

FEATURES = {
    "F1": "Rights & Opportunity Intelligence", "F2": "Missed Opportunity Intelligence", "F3": "Intelligent Quotation",
    "F4": "Alternative Generator", "F5": "Economic Capacity Calendar", "F6": "Portfolio Optimizer",
    "F7": "Commitment Evaluator", "F8": "Agreement Evaluator", "F9": "Expansion Evaluator",
    "F10": "Scenario Simulator", "F11": "Risk Monitoring", "F12": "Decision Validation",
    "F13": "Evidence Construction", "F14": "Intelligent Information Acquisition",
    "F15": "Business Experimentation", "F16": "Performance & Learning",
}


# ---------------------------------------------------------------- shared helpers

def predict(model) -> dict:
    """E2 predictions, then refresh evidence overrides (E4 posteriors) on the model."""
    e2 = a2.predict(model)
    refresh_overrides(model, e2)
    return e2


def refresh_overrides(model, e2: dict) -> None:
    """E4 posterior for cost and cancellation depends only on the E2 prior and the evidence,
    so it is computed without the plan (no circularity), then handed to E3."""
    for c in model.data["commitments"]:
        log = c.get("evidence_log")
        if not log:
            c.pop("evidence_override", None)
            continue
        p = e2["requests"].get(c["id"])
        ops = c.get("operations", {})
        if not p:
            continue
        marg = {"price": float(a1.fval(c.get("price"), ops.get("price_total", 0.0)) or 0.0),
                "deposit_fraction": ops.get("deposit_fraction", 0.0), "cost_mean": p["cost_mean"],
                "cancel_prob": ops.get("cancel_prob", 0.05), "marginal_mean": 0.0}
        dec = a4.request_decision(c, marg, p["cost_cv"], model.data["economics"]["industry"])
        obs = [e["observation"] for e in log if e["observation"]["variable"] in ("cost_factor", "cancel_rate")]
        if obs:
            dec, _ = a4.e4_feedback.apply_observations(dec, obs)
        c["evidence_override"] = a4.posterior_override(dec)


def day_label(model, d: int) -> str:
    start = date.fromisoformat(model.data["economics"]["horizon_start"])
    return (start + timedelta(days=int(d))).strftime("%a %b %d")


def humanize(model, text: str) -> str:
    """E3 writes days as 'Sat d5'; show real calendar dates instead."""
    return re.sub(r"\b(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun) d(\d+)\b", lambda m: day_label(model, int(m.group(1))), str(text))


def dates(model, text: str) -> str:
    """'Mon d7 to Mon d7' -> 'Mon Jan 18'; ranges keep both ends."""
    parts = [humanize(model, x.strip()) for x in str(text).split(" to ")]
    return parts[0] if len(set(parts)) == 1 else " to ".join(parts)


def commitment_for(meta: dict, model, rid: str) -> dict:
    return model.get("commitments", meta["idmap"][rid])


# ---------------------------------------------------------------- proactive workflow

def proactive(model, n_sims: int = a3.N_SIMS) -> dict:
    e2 = predict(model)
    biz, meta = a3.to_business(model, e2)
    disc = a3.discover(biz, n_sims=n_sims)
    rec = disc["recommended"]
    plan = a3.arrangement(rec["arrangement"]) if rec else a3.arrangement(None)
    out = {"business": model.data["business"]["name"], "e2": e2, "e3": disc, "meta": meta,
           "e1": {"counts": model.status_counts(), "gaps": model.find_missing(), "summary": model.summary()}}

    # E4: validate the recommended plan
    if rec:
        sel = [biz.requests[s["request_id"]] for s in rec["arrangement"]["selections"]]
        avg_cancel = float(np.mean([r.get("cancel_prob", 0) for r in sel])) if sel else 0.0
        avg_dep = float(np.mean([r.get("deposit_fraction", 0) for r in sel])) if sel else 0.0
        cvs = [r["cost"]["cv"] for r in sel]
        # assumption: about half of per-job cost uncertainty is a shared level effect (does not average out)
        plan_dec = a4.plan_decision("Accept the recommended plan", rec, avg_cancel, avg_dep,
                                    0.5 * float(np.mean(cvs)) if cvs else 0.1,
                                    biz.data["forecast"].get("level_uncertainty_cv", 0.2))
        out["plan_decision"] = plan_dec
        out["plan_validation"] = a4.analyze(plan_dec)

    # E4 for every request: is accepting it (in the plan context) supported by evidence?
    offers = {o["request_id"]: o for o in disc.get("counteroffers", []) if o.get("offer") is not None}
    out["requests"] = [request_view(model, e2, biz, meta, plan, rid, n_sims, offers.get(rid)) for rid in biz.requests]
    out["alerts"] = alerts(model, e2, biz, meta, disc, out["requests"])
    out["rights"] = rights_and_obligations(model, disc, biz, meta)
    out["evidence_board"] = evidence_board(model, e2, out["requests"])
    out["missed"] = missed_opportunities(model, meta, out["requests"], disc)
    return out


def request_view(model, e2, biz, meta, plan, rid, n_sims=a3.N_SIMS, offer: dict | None = None) -> dict:
    """One request's decision. A declined request with an E3 counter-offer is judged at the offer price
    (F3: that is the decision the owner actually faces)."""
    c = commitment_for(meta, model, rid)
    view = {"rid": rid, "cid": c["id"], "name": c.get("description", rid), "status": c["status"],
            "in_plan": rid in plan.ids, "channel": c.get("operations", {}).get("channel"),
            "prediction": e2["requests"].get(c["id"]), "evidence_count": len(c.get("evidence_log", [])),
            "imported": c.get("operations", {}).get("imported", False),
            "inferred": c.get("operations", {}).get("inferred", []),
            "asked_day": c.get("operations", {}).get("start_day"), "asked_price": c.get("operations", {}).get("price_total") or a1.fval(c.get("price"))}
    # the decision prior excludes this request's own evidence (it is applied as observations instead)
    b = biz
    if c.get("evidence_log"):
        b, _ = a3.to_business(model, e2, use_evidence=c["id"])
    base = plan
    if offer and rid not in plan.ids:
        base = plan.with_selection(e3_eval.Selection(rid, int(offer.get("shift", 0)), float(offer["offer"])))
        view["counteroffer"] = offer
    marg = a3.marginal(b, base, rid, n_sims=n_sims)
    if offer and rid not in plan.ids and marg.get("feasible"):
        # marginal() saw the request inside `base`; report it against the plan without it
        marg["with"] = base.to_dict()
    view["marginal"] = marg
    if not marg["feasible"]:
        view["decision_status"] = "NO_ROOM"
        view["reasons"] = marg["reasons"]
        return view
    pred = e2["requests"].get(c["id"])
    cv = pred["cost_cv"] if pred else 0.25
    dec = a4.request_decision(c, marg, cv, model.data["economics"]["industry"])
    obs = [e["observation"] for e in c.get("evidence_log", [])]
    if obs:
        dec_after, before, after, log = a4.apply(dec, obs)
        view.update(decision=dec_after, analysis=after, analysis_before=before, update_log=log,
                    change=a4.compare(before, after))
    else:
        view.update(decision=dec, analysis=a4.analyze(dec))
    view["decision_status"] = view["analysis"]["validation"]["status"]
    view["action"] = view["analysis"]["recommendation"]["action"]
    # E4 posterior (includes this request's evidence); equals E3's marginal value when there is none
    view["value_added"] = view["analysis"]["recommendation"]["expected_profit"]
    view["p_profit"] = view["analysis"]["recommendation"]["p_profitable"]
    return view


def alerts(model, e2, biz, meta, disc, reqs) -> list[dict]:
    """F11 risk monitoring + F8 agreement deadlines + F9 capacity pressure + E2 reliability."""
    out = []
    start = date.fromisoformat(model.data["economics"]["horizon_start"])
    for c in model.data["commitments"]:
        if c["kind"] in ("supplier_agreement", "lease", "service_contract") and c["status"] == "accepted":
            end = a1.fval(c.get("due"))
            if end:
                left = (date.fromisoformat(str(end)[:10]) - start).days
                if left < 0:
                    out.append({"level": "high", "feature": "F8", "title": f"Agreement expired: {c.get('counterparty')}",
                                "text": f"'{c.get('description')}' ended on {end}. Its rights (for example "
                                        f"{'; '.join(a1.fval(r) for r in c.get('rights', []) if a1.fval(r)) or 'none recorded'}) "
                                        "no longer apply until it is renewed."})
                elif left <= 45:
                    out.append({"level": "medium", "feature": "F8", "title": f"Agreement ends in {left} days",
                                "text": f"'{c.get('description')}' with {c.get('counterparty')} ends {end}."})
    allb = next((b for b in disc["baselines"] if "every" in b["arrangement"]["label"]), None)
    if allb and not allb["feasible"]:
        out.append({"level": "medium", "feature": "F5/F9", "title": "Demand exceeds capacity",
                    "text": "Accepting every request is impossible: " + "; ".join(allb["violations"][:3])})
    for r in reqs:
        p = r.get("prediction")
        if p and p["reliability"]["status"] != "reliable":
            out.append({"level": "low", "feature": "F12", "title": f"Cost prediction {p['reliability']['status']}: {r['name']}",
                        "text": "; ".join(x.split("] ", 1)[-1] for x in p["reliability"]["reasons"])})
        m = r.get("marginal", {})
        if r["in_plan"] and m.get("feasible") and m["p_positive"] < 0.7:
            out.append({"level": "medium", "feature": "F11", "title": f"Thin margin: {r['name']}",
                        "text": f"Adds ${m['marginal_mean']:,.0f} on average but loses money in "
                                f"{1 - m['p_positive']:.0%} of simulated futures."})
    unpaid = e2["summary"].get("unpaid", 0)
    if unpaid:
        pay = next((p["payment"] for p in e2["requests"].values() if p.get("payment")), None)
        if pay:
            out.append({"level": "low", "feature": "F11", "title": f"{unpaid} invoices still unpaid",
                        "text": f"Counting them as 'still waiting' (not dropping them), the expected time to get paid is "
                                f"{pay['mean']:.0f} days; P(paid within 30 days) = {pay.get('prob_within_promised', 0):.0%}."})
    order = {"high": 0, "medium": 1, "low": 2}
    return sorted(out, key=lambda a: order[a["level"]])


def rights_and_obligations(model, disc, biz, meta) -> list[dict]:
    """F1: rights in agreements and what they are worth for the recommended plan."""
    out = []
    rec = disc["recommended"]
    start = date.fromisoformat(model.data["economics"]["horizon_start"])
    for c in model.data["commitments"]:
        for kind in ("rights", "obligations"):
            for f in c.get(kind, []):
                text = a1.fval(f)
                if not text:
                    continue
                row = {"agreement": c.get("description"), "counterparty": c.get("counterparty"), "kind": kind[:-1],
                       "text": text, "status": f["status"], "value": None}
                end = a1.fval(c.get("due"))
                row["active"] = not end or date.fromisoformat(str(end)[:10]) >= start
                m = re.search(r"(\d+(?:\.\d+)?)%\s*discount on orders over \$([\d,]+)", text)
                if m and rec:
                    pct, threshold = float(m.group(1)) / 100, float(m.group(2).replace(",", ""))
                    share = 0.35  # assumption: ingredients are ~35% of a catering job's variable cost
                    eligible = [p for p in rec["per_request"] if biz.requests[p["request_id"]]["cost"]["mean"] * share > threshold]
                    saving = sum(biz.requests[p["request_id"]]["cost"]["mean"] * share * pct for p in eligible)
                    row["value"] = round(saving, 2)
                    row["note"] = (f"{len(eligible)} jobs in the plan have ingredient orders over ${threshold:,.0f} "
                                   f"(assuming ingredients are {share:.0%} of job cost). Ordering 5 days ahead would save "
                                   f"about ${saving:,.0f}" + ("" if row["active"] else " if the agreement is renewed") + ".")
                out.append(row)
    return out


def missed_opportunities(model, meta, reqs, disc) -> dict:
    """F2: requests the owner declined that the engines now recommend, and what they recover."""
    recovered = [r for r in reqs if r["status"] == "rejected" and r["in_plan"]]
    value = sum(r["marginal"]["marginal_mean"] for r in recovered if r["marginal"].get("feasible"))
    reasons = {r["rid"]: commitment_for(meta, model, r["rid"]).get("rejection_reason", "") for r in recovered}
    bundles = [b for b in disc["bundles"] if b.get("unprofitable_alone")]
    return {"recovered": recovered, "value": value, "reasons": reasons, "bundles": bundles,
            "history_rejections": [c for c in model.data["commitments"]
                                   if c["status"] == "rejected" and not c.get("operations")]}


def fact_label(model, path: str) -> str:
    """'resources[4].cost_rate' -> 'Delivery van: cost rate' (falls back to the raw path)."""
    m = re.match(r"(\w+)\[(\d+)\]\.(\w+)$", path)
    try:
        item = model.data[m[1]][int(m[2])]
    except (TypeError, KeyError, IndexError):
        return path
    name = item.get("name") or item.get("description") or item.get("id") or m[1]
    return f"{a1.fval(name, name) if isinstance(name, dict) else name}: {m[3].replace('_', ' ')}"


def evidence_board(model, e2, reqs) -> list[dict]:
    """F13/F14: one prioritised list of what is missing and what to do about it."""
    rows = []
    for r in reqs:
        a = r.get("analysis")
        if a and a["information_requests"]:
            q = a["information_requests"][0]
            rows.append({"priority": 1 if r["decision_status"] == "INSUFFICIENT_EVIDENCE" else 3,
                         "about": r["name"], "kind": "Decision evidence (E4)", "action": q["request"],
                         "why": q["text"], "value": q["value_of_information"], "cost": q["cost"], "cid": r["cid"]})
        for f in r.get("inferred", []):
            rows.append({"priority": 2, "about": r["name"], "kind": "Assumption to confirm (E1)",
                         "action": f"Confirm {f} with the customer", "why": "Not stated in the request; filled with a default.",
                         "value": None, "cost": None, "cid": r["cid"]})
        p = r.get("prediction")
        if p and p["reliability"]["status"] != "reliable":
            rows.append({"priority": 2, "about": r["name"], "kind": "Thin data (E2)",
                         "action": "Get a firm cost quote for this job",
                         "why": "; ".join(x.split("] ", 1)[-1] for x in p["reliability"]["reasons"]),
                         "value": None, "cost": None, "cid": r["cid"]})
    for g in model.find_missing():
        rows.append({"priority": 4, "about": fact_label(model, g["path"]), "kind": "Missing fact (E1)", "action": "Add this value or its source document",
                     "why": g["reason"], "value": None, "cost": None, "cid": None})
    for ch, v in e2["channels"].items():
        if v["reliability"]["status"] == "insufficient":
            rows.append({"priority": 4, "about": f"Win rate, {ch.replace('_', ' ')}", "kind": "Thin data (E2)",
                         "action": "Log quote outcomes for this channel",
                         "why": f"only {v['observed']['offers']} quotes on record; estimate borrows from other channels",
                         "value": None, "cost": None, "cid": None})
    return sorted(rows, key=lambda r: (r["priority"], -(r["value"] or 0)))


# ---------------------------------------------------------------- reactive workflow

def _e3_error(exc: Exception) -> str:
    """E3 rejects impossible business data with a ValueError; keep only the human-readable part."""
    return str(exc).split("invalid business data:", 1)[-1].strip()


def build(model) -> tuple:
    e2 = predict(model)
    biz, meta = a3.to_business(model, e2)
    return e2, biz, meta


def investigate(biz, arrangement: dict, changes: dict | None = None, n_sims: int = a3.N_SIMS,
                with_sensitivity: bool = True, with_conditions: bool = False) -> dict:
    """Evaluate a user-defined arrangement under user-defined conditions, with full uncertainty."""
    arr = a3.arrangement(arrangement)
    try:
        b = e3_eval.apply_conditions(biz, changes) if changes else biz
    except ValueError as exc:  # e.g. capacity removed below what existing bookings already use
        msg = _e3_error(exc)
        return {"evaluation": {"feasible": False, "accepted": False, "violations": [msg], "reasons": [msg],
                               "samples": [], "per_request": [], "distribution": {}}}
    out = {"evaluation": a3.evaluate(b, arr, n_sims=n_sims)}
    if with_sensitivity and out["evaluation"]["feasible"] and arr.selections:
        out["sensitivity"] = a3.sensitivity(b, arr)
    if with_conditions and out["evaluation"]["feasible"] and arr.selections:
        out["conditions"] = a3.conditions(b, arr)
    return out


def reoptimize(biz, changes: dict | None = None, only: list[str] | None = None, n_sims: int = a3.N_SIMS) -> dict:
    """F4/F6/F10: re-run discovery under changed conditions, optionally over a user-chosen subset."""
    try:
        b = e3_eval.apply_conditions(biz, changes) if changes else biz
    except ValueError as exc:
        return {"recommended": None, "error": _e3_error(exc)}
    if only is not None:
        d = copy.deepcopy(b.data)
        d["requests"] = [r for r in d["requests"] if r["id"] in set(only)]
        b = e3_eval.Business(d)
    return a3.discover(b, n_sims=n_sims)


def expansion(biz, resource: str, units: int, cost_over_horizon: float, n_sims: int = 2000) -> dict:
    """F9: value of adding capacity = best plan with it - best plan without it - its cost."""
    before = a3.discover(biz, n_sims=n_sims)
    after = a3.discover(e3_eval.apply_conditions(biz, {"resource_units": {resource: units}}), n_sims=n_sims)
    ev = lambda d: d["recommended"]["expected_value"] if d["recommended"] else 0.0
    gain = ev(after) - ev(before)
    return {"resource": resource, "units": units, "plan_value_before": ev(before), "plan_value_after": ev(after),
            "gain": gain, "cost": cost_over_horizon, "net": gain - cost_over_horizon,
            "worth_it": gain - cost_over_horizon > 0, "after": after}


def submit_evidence(model, cid: str, observations: list[dict], title: str) -> str:
    """Evidence is stored as an E1 source (auditable, deletable); the next run re-derives everything."""
    for o in observations:  # validate before storing: a bad observation must not poison the record
        if o["variable"] not in ("cost_factor", "cancel_rate", "other_costs"):
            raise ValueError(f"unknown evidence variable {o['variable']}")
    return a1.add_evidence(model, cid, observations, title)


def diff_views(before: dict, after: dict) -> dict:
    """What changed for one request between two runs (e.g. before/after new evidence)."""
    lines = []
    if before.get("in_plan") != after.get("in_plan"):
        lines.append("now IN the recommended plan" if after.get("in_plan") else "now LEFT OUT of the recommended plan")
    ob, oa = (before.get("counteroffer") or {}).get("offer"), (after.get("counteroffer") or {}).get("offer")
    if ob != oa:
        lines.append(f"counter-offer price {'$' + format(ob, ',.0f') if ob else 'none'} -> "
                     f"{'$' + format(oa, ',.0f') if oa else 'none'}")
    if before.get("action") != after.get("action"):
        lines.append(f"recommendation {str(before.get('action')).upper()} -> {str(after.get('action')).upper()}")
    if before.get("decision_status") != after.get("decision_status"):
        lines.append(f"evidence status {before.get('decision_status')} -> {after.get('decision_status')}")
    mb, ma = before.get("value_added"), after.get("value_added")
    if mb is not None and ma is not None and abs(ma - mb) >= 1:
        lines.append(f"expected value added ${mb:,.0f} -> ${ma:,.0f}")
    return {"changed": bool(lines), "lines": lines}


def capacity_grid(model, biz, arrangement: dict | None) -> dict:
    """F5 economic capacity calendar: share of each resource used per day by bookings + the plan."""
    total = np.array([[biz.resources[r]] * biz.horizon for r in biz.rnames], dtype=float)
    used = total - biz.base_capacity()
    for s in (arrangement or {}).get("selections", []):
        r = e3_eval.resolve(biz, e3_eval.Selection.from_dict(s))
        used += r.usage
    share = np.divide(used, total, out=np.zeros_like(used), where=total > 0)
    return {"share": share.tolist(), "resources": [r.replace("_", " ") for r in biz.rnames],
            "days": [day_label(model, d) for d in range(biz.horizon)],
            "full_days": [(biz.rnames[i].replace("_", " "), day_label(model, d))
                          for i, d in zip(*np.where(share >= 0.999))]}
