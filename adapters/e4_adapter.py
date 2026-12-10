"""E4 adapter: turns an E3 evaluation into an E4 decision, analyses it, and maps evidence back to E3.

Request decision ("should we accept request X in this plan?"):

    profit = price * (1 - cancel_rate * (1 - deposit)) - cost * cost_factor * (1 - cancel_rate) - other_costs

  price, deposit, cost   fixed at E3's resolved values (cost = E2 predicted mean)
  cost_factor            Normal(1, E2 predictive cv): actual cost / predicted cost
  cancel_rate            Beta with the request's cancel probability as mean, 30 pseudo-observations
  other_costs            E3's shared-cost, displaced-demand and risk share for this request, calibrated so the
                         formula reproduces E3's simulated marginal value at the prior means

Plan decision: same structure over the whole plan, with E3's mean revenue / cost / shared / displaced
components and level uncertainty on costs, demand and trip costs.
"""
from __future__ import annotations

import copy

from .engines import e4_evidence, e4_feedback

PSEUDO_N = 30.0


def _beta(mean: float, n: float = PSEUDO_N) -> dict:
    m = min(max(mean, 0.005), 0.995)
    return {"dist": "beta", "alpha": round(m * n, 4), "beta": round((1 - m) * n, 4)}


def request_decision(c: dict, marg: dict, cost_cv: float, industry: str, materiality: float | None = None) -> dict:
    p, d, cost, q = marg["price"], marg["deposit_fraction"], marg["cost_mean"], marg["cancel_prob"]
    other = p * (1 - q * (1 - d)) - cost * (1 - q) - marg["marginal_mean"]
    what = "ingredient and staffing" if industry == "catering" else "transport and prep"
    mat = materiality if materiality is not None else max(25.0, round(0.02 * p, 0))
    return {
        "id": c["id"], "name": f"Accept: {c.get('description', c['id'])}",
        "profit_formula": "price * (1 - cancel_rate * (1 - deposit)) - cost * cost_factor * (1 - cancel_rate) - other_costs",
        "materiality": mat, "required_confidence": 0.8, "n_samples": 20000, "seed": 2026,
        "variables": {
            "price": {"dist": "fixed", "value": round(p, 2), "status": "known", "label": "quoted price", "unit": "$"},
            "deposit": {"dist": "fixed", "value": d, "status": "known", "label": "deposit share"},
            "cost": {"dist": "fixed", "value": round(cost, 2), "status": "estimate", "label": "predicted cost (E2)", "unit": "$"},
            "cost_factor": {"dist": "normal", "mean": 1.0, "sd": round(max(cost_cv, 0.02), 4), "min": 0.3,
                            "obs_sd": 0.04, "status": "estimate", "label": "actual cost / predicted cost",
                            "info": {"request": f"Get a firm {what} quote for this job", "cost": 25}},
            "cancel_rate": {**_beta(q), "status": "assumption", "label": "chance the customer cancels",
                            "info": {"request": "Ask the customer to sign and pay the deposit", "cost": 10}},
            "other_costs": {"dist": "normal", "mean": round(other, 2), "sd": round(max(abs(other) * 0.2, 25.0), 2),
                            "obs_sd": round(max(abs(other) * 0.05, 10.0), 2), "status": "estimate",
                            "label": "shared trips/kitchen, displaced walk-in profit and risks", "unit": "$",
                            "info": {"request": "Check the calendar and walk-in records for those dates", "cost": 15}},
        },
    }


def plan_decision(name: str, ev: dict, avg_cancel: float, avg_deposit: float, cost_cv: float, demand_cv: float,
                  materiality: float | None = None) -> dict:
    c = ev["components"]
    kept = 1 - avg_cancel * (1 - avg_deposit)
    gross = c["revenue"] / max(kept, 1e-9)
    var_gross = c["variable_costs"] / max(1 - avg_cancel, 1e-9)
    mat = materiality if materiality is not None else max(100.0, round(0.03 * c["revenue"], 0))
    return {
        "id": "plan", "name": name,
        "profit_formula": ("gross * (1 - cancel_rate * (1 - deposit)) - var_costs * cost_level * (1 - cancel_rate)"
                           " - risk_costs - shared * trip_level - displaced * demand_level"),
        "materiality": mat, "required_confidence": 0.8, "n_samples": 20000, "seed": 2026,
        "variables": {
            "gross": {"dist": "fixed", "value": round(gross, 2), "label": "prices of accepted jobs", "unit": "$"},
            "deposit": {"dist": "fixed", "value": round(avg_deposit, 3), "label": "average deposit share"},
            "var_costs": {"dist": "fixed", "value": round(var_gross, 2), "label": "predicted job costs (E2)", "unit": "$"},
            "risk_costs": {"dist": "fixed", "value": round(c["risk_costs"], 2), "label": "expected incident costs", "unit": "$"},
            "shared": {"dist": "fixed", "value": round(c["shared_costs"], 2), "label": "shared trips / kitchen days", "unit": "$"},
            "displaced": {"dist": "fixed", "value": round(c["displaced_profit"], 2), "label": "walk-in profit given up", "unit": "$"},
            "cost_level": {"dist": "normal", "mean": 1.0, "sd": round(max(cost_cv, 0.02), 4), "min": 0.3, "obs_sd": 0.05,
                           "status": "estimate", "label": "overall cost level vs E2 prediction",
                           "info": {"request": "Lock supplier prices for the period", "cost": 75}},
            "cancel_rate": {**_beta(avg_cancel), "status": "assumption", "label": "share of customers who cancel",
                            "info": {"request": "Collect signed confirmations and deposits", "cost": 40}},
            "demand_level": {"dist": "normal", "mean": 1.0, "sd": round(max(demand_cv, 0.02), 4), "min": 0.0,
                             "obs_sd": 0.1, "status": "estimate", "label": "walk-in demand vs forecast",
                             "info": {"request": "Review reservations and last year's same weeks", "cost": 30}},
            "trip_level": {"dist": "normal", "mean": 1.0, "sd": 0.1, "min": 0.3, "obs_sd": 0.03, "status": "estimate",
                           "label": "shared trip cost vs estimate",
                           "info": {"request": "Confirm driver and fuel rates", "cost": 15}},
        },
    }


def analyze(decision: dict) -> dict:
    return e4_evidence.analyze(decision)


def apply(decision: dict, observations: list[dict]) -> tuple[dict, dict, dict, list]:
    """Analyse before, apply observations (conjugate updates), analyse after. Returns
    (updated decision, before, after, update log)."""
    before = e4_evidence.analyze(decision)
    updated, log = e4_feedback.apply_observations(copy.deepcopy(decision), observations)
    after = e4_evidence.analyze(updated)
    return updated, before, after, log


def compare(before: dict, after: dict) -> dict:
    return e4_feedback.compare(before, after)


def posterior_override(decision: dict) -> dict:
    """E4 posterior -> E3 request override (cost mean/cv, cancel probability)."""
    v = decision["variables"]
    cost = v["cost"]["value"]
    cf = v["cost_factor"]
    if cf["dist"] == "fixed":
        k, sd = cf["value"], 0.0
    else:
        k, sd = cf["mean"], cf["sd"]
    cr = v["cancel_rate"]
    q = cr["value"] if cr["dist"] == "fixed" else cr["alpha"] / (cr["alpha"] + cr["beta"])
    return {"cost_mean": round(cost * k, 2), "cost_cv": round(sd / max(k, 1e-9), 4), "cancel_prob": round(q, 4)}


def observation_from_form(decision: dict, kind: str, value) -> dict:
    """Plain-language evidence -> E4 observation."""
    v = decision["variables"]
    if kind == "cost_quote":  # firm quote in dollars
        return {"variable": "cost_factor", "values": [float(value) / v["cost"]["value"]], "source": "firm cost quote"}
    if kind == "deposit_paid":
        return {"variable": "cancel_rate", "exact": 0.02, "source": "signed contract with deposit"}
    if kind == "cancel_history":  # (cancelled, total) from similar past jobs
        s, n = value
        return {"variable": "cancel_rate", "successes": int(s), "trials": int(n), "source": "similar past jobs"}
    if kind == "other_costs":
        return {"variable": "other_costs", "values": [float(value)], "source": "calendar / walk-in records"}
    raise ValueError(f"unknown evidence kind {kind!r}")
