"""E2 adapter: business history -> E2 small-data engine -> per-request cost, payment and win-rate predictions.

E2's cost model is log(cost) = b0 + b1*log(weight/5) + b2*log(distance/300). We reuse it unchanged by
feeding the owner's own cost estimate as the size covariate, rescaled to E2's reference point, so E2
learns how actual costs relate to the owner's estimates (systematic bias + uncertainty). The duration
model (Weibull with right-censoring) is used for days-until-the-invoice-is-paid, where unpaid invoices
are the censored observations. The response model (partial pooling) is quote win-rate per inquiry channel.
"""
from __future__ import annotations

from .e1_adapter import fval
from .engines import e2_prediction

DRAWS = 4000


def _covariates(eco, estimate, distance):
    e2 = eco["e2"]
    return {"weight_kg": max(float(estimate), 1.0) * 5.0 / e2["ref_estimate"],
            "distance_km": max(float(distance), 0.2) * 300.0 / e2["ref_distance"]}


def open_requests(model) -> list[dict]:
    """Requests E2 should price: open or previously declined, with an owner estimate."""
    out = []
    for c in model.data["commitments"]:
        if c.get("kind") == "customer_request" and c.get("status") in ("requested", "rejected") \
                and fval(c.get("owner_cost_estimate")) is not None:
            out.append(c)
    return out


def build_payload(model, seed: int = 7) -> dict:
    eco = model.data["economics"]
    hist = model.data.get("history") or {}
    orders = []
    for j in hist.get("jobs", []):
        if j.get("owner_estimate_usd") is None:
            continue
        o = _covariates(eco, j["owner_estimate_usd"], j["distance_miles"])
        o.update(order_id=j["job_id"], cost_usd=j["actual_cost_usd"], duration_days=j["days_to_payment"],
                 delivered=bool(j["paid"]))
        orders.append(o)
    responses = [{"segment": q["channel"], "offers": int(q["quotes_sent"]), "responses": int(q["quotes_accepted"])}
                 for q in hist.get("quotes", [])]
    queries = []
    for c in open_requests(model):
        ops = c.get("operations", {})
        q = _covariates(eco, fval(c["owner_cost_estimate"]), ops.get("distance_miles", 5.0))
        q.update(query_id=c["id"], promised_days=eco["e2"]["payment_terms_days"])
        queries.append(q)
    channels = sorted({r["segment"] for r in responses} | {c.get("operations", {}).get("channel", "email")
                                                          for c in open_requests(model)})
    return {"config": {"seed": seed, "monte_carlo_draws": DRAWS, "interval": 0.9, "priors": eco["e2"]["priors"]},
            "history": {"orders": orders, "responses": responses},
            "queries": {"orders": queries, "segments": channels}}


def predict(model, seed: int = 7) -> dict:
    payload = build_payload(model, seed)
    if not payload["queries"]["orders"]:
        payload["queries"].pop("orders")
    engine = e2_prediction.Engine.from_config(payload["config"])
    raw = engine.predict(payload)
    by_id = {}
    for r in raw.get("orders", []):
        cost = r["cost_usd"]
        c = model.get("commitments", r["query_id"])
        est = fval(c.get("owner_cost_estimate"))
        cv = cost["sd"] / max(cost["mean"], 1e-9)
        rel = cost["reliability"]
        if (c.get("owner_cost_estimate") or {}).get("status") == "assumed":
            # E2 learned actual-vs-OWNER-estimate; a rule-of-thumb estimate adds its own error (assumed 25%)
            cv = (cv ** 2 + 0.25 ** 2) ** 0.5
            rel = {"status": "limited" if rel["status"] == "reliable" else rel["status"],
                   "reasons": rel["reasons"] + ["[limited] cost estimate is a rule of thumb, not the owner's; "
                                                "+25% uncertainty added until a firm quote arrives"]}
        by_id[r["query_id"]] = {
            "cost_mean": cost["mean"], "cost_sd": cv * cost["mean"], "cost_cv": cv,
            "q05": cost["quantiles"]["q05"], "q50": cost["quantiles"]["q50"], "q95": cost["quantiles"]["q95"],
            "histogram": cost.get("histogram"), "owner_estimate": est,
            "bias_pct": 100.0 * (cost["mean"] / est - 1.0) if est else None,
            "reliability": rel, "conventional": cost.get("conventional", {}),
            "payment": r.get("duration_days"),
        }
    channels = {s["segment"]: {"rate": s["response_rate"]["mean"],
                               "lower": s["response_rate"]["interval"]["lower"],
                               "upper": s["response_rate"]["interval"]["upper"],
                               "observed": s["observed"], "pooling_weight": s["pooling_weight"],
                               "reliability": s["response_rate"]["reliability"],
                               "raw": s["response_rate"].get("conventional", {}).get("estimate")}
                for s in raw.get("segments", [])}
    jobs = (model.data.get("history") or {}).get("jobs", [])
    biases = [v["bias_pct"] for v in by_id.values() if v["bias_pct"] is not None]
    summary = dict(raw.get("data_summary", {}))
    summary.update(jobs=len(jobs), unpaid=sum(1 for j in jobs if not j["paid"]),
                   mean_bias_pct=(sum(biases) / len(biases)) if biases else None)
    return {"requests": by_id, "channels": channels, "summary": summary, "settings": raw.get("settings", {})}


def status_rank(status: str) -> int:
    return {"reliable": 0, "limited": 1, "insufficient": 2}.get(status, 2)


def plan_experiment(model, channel: str, quotes: int, seed: int = 11) -> dict:
    """F15: how many acceptances to expect if we send `quotes` more quotes on a channel (E2 predictive)."""
    payload = build_payload(model, seed)
    payload["queries"] = {"segments": [channel], "planned_offers": {channel: int(quotes)}}
    seg = e2_prediction.Engine.from_config(payload["config"]).predict(payload)["segments"][0]
    rr = seg["response_rate"]
    n0 = seg["observed"]["offers"]
    width = rr["interval"]["upper"] - rr["interval"]["lower"]
    # shortcut: width shrinks ~ 1/sqrt(n) once data dominate the pooling prior; exact would need preposterior simulation
    projected = width * (max(n0, 1) / (max(n0, 1) + quotes)) ** 0.5
    return {"channel": channel, "quotes": quotes, "rate": rr["mean"], "width_now": width,
            "width_after": projected, "expected": seg["expected_responses"], "observed": seg["observed"]}
