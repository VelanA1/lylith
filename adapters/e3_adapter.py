"""E3 adapter: E1 business model + E2 predictions -> E3 Business; runs discovery and evaluation.

E3 originally ran on hand-written cost guesses ("stand-in for E2"). Here every request's cost mean and
cv come from E2's predictive distribution, every resource count and shared cost from E1 facts, and
user-submitted evidence (E4 posterior) overrides cost and cancellation for the request it is about.
"""
from __future__ import annotations

import copy

import numpy as np

from .e1_adapter import fval
from .engines import e3_eval, e3_opt

N_SIMS = 3000


def _resources(model, warnings):
    out = {}
    for r in model.data["resources"]:
        key = r.get("operations", {}).get("key")
        if not key:
            continue
        units = fval(r.get("capacity"))
        if units is None:
            warnings.append(f"{r['name']}: capacity unknown, treated as 0 units")
            units = 0
        out[key] = out.get(key, 0) + int(units)
    return out


def _shared_costs(model):
    eco = model.data["economics"]
    sc = copy.deepcopy(eco["shared_costs"])
    for e in model.data["expenses"]:
        k = e.get("operations", {}).get("shared_cost")
        if k in sc and fval(e.get("amount")) is not None:
            sc[k]["cost"] = float(fval(e["amount"]))
    return sc


def to_business(model, e2: dict, use_evidence: bool | str = True) -> tuple["e3_eval.Business", dict]:
    """Build the E3 business. use_evidence=True applies all evidence overrides; a commitment id
    excludes that one request's overrides (used to build E4 priors without double counting)."""
    eco = model.data["economics"]
    warnings: list[str] = []
    existing, requests, idmap = [], [], {}
    preds = e2.get("requests", {})
    for c in model.data["commitments"]:
        ops = c.get("operations")
        if not ops or "start_day" not in ops:
            continue
        if not 0 <= ops["start_day"] < eco["horizon_days"]:
            continue
        if c["status"] in ("accepted", "in_progress"):
            existing.append({"id": ops["e3_id"], "customer": c.get("description", ""), "items": ops["items"],
                             "start_day": ops["start_day"], "end_day": ops["end_day"], "zone": ops["zone"],
                             "uses": ops.get("uses", [])})
            continue
        if c["status"] not in ("requested", "rejected") or not ops.get("schedulable", True):
            continue
        price = fval(c.get("price"))
        if ops.get("price_total") is not None:
            price = ops["price_total"]
        if price is None:
            warnings.append(f"{c.get('description')}: no price, left out of planning")
            continue
        p = preds.get(c["id"])
        if p:
            cost = {"mean": round(p["cost_mean"], 2), "cv": round(p["cost_cv"], 4)}
        else:
            est = fval(c.get("owner_cost_estimate"), 0.0)
            cost = {"mean": float(est), "cv": 0.25}
            warnings.append(f"{c.get('description')}: no E2 prediction, used owner estimate with 25% uncertainty")
        req = {"id": ops["e3_id"], "customer": c.get("description", ops["e3_id"]), "items": ops["items"],
               "start_day": ops["start_day"], "end_day": ops["end_day"], "zone": ops["zone"],
               "price": float(price), "cost": cost, "uses": ops.get("uses", []),
               "cancel_prob": ops.get("cancel_prob", 0.05), "deposit_fraction": ops.get("deposit_fraction", 0.0),
               "risks": ops.get("risks", []), "flexibility": ops.get("flexibility", {"shifts": [], "discount_per_day": 0})}
        if fval(c.get("quantity")) is not None and eco.get("size_label") == "guests":
            req["guests"] = fval(c["quantity"])
        ev = c.get("evidence_override")
        if ev and (use_evidence is True or (isinstance(use_evidence, str) and use_evidence != c["id"])):
            if "cost_mean" in ev:
                req["cost"] = {"mean": ev["cost_mean"], "cv": ev.get("cost_cv", req["cost"]["cv"])}
            if "cancel_prob" in ev:
                req["cancel_prob"] = ev["cancel_prob"]
        requests.append(req)
        idmap[ops["e3_id"]] = c["id"]
    data = {"business": {"name": eco.get("business_name_e3", model.data["business"]["name"]),
                         "industry": eco["industry"], "horizon_days": eco["horizon_days"],
                         "start_weekday": eco["start_weekday"], "currency": eco["currency"], "notes": eco.get("notes", "")},
            "resources": _resources(model, warnings), "shared_costs": _shared_costs(model),
            "requirements": copy.deepcopy(eco["requirements"]), "forecast": copy.deepcopy(eco["forecast"]),
            "existing_commitments": existing, "requests": requests}
    return e3_eval.Business(data), {"idmap": idmap, "warnings": warnings}


def discover(biz, n_sims: int = N_SIMS, seed: int = 0) -> dict:
    return e3_opt.discover(biz, n_sims=n_sims, seed=seed)


def arrangement(d: dict | None) -> "e3_eval.Arrangement":
    return e3_eval.Arrangement.from_dict(d or {"label": "empty", "selections": []})


def evaluate(biz, arr, changes: dict | None = None, n_sims: int = N_SIMS, seed: int = 0) -> dict:
    """Evaluation + the full simulated profit distribution (for histograms)."""
    b = e3_eval.apply_conditions(biz, changes) if changes else biz
    sim = e3_eval.Simulator(b, n_sims, seed)
    ev = e3_eval.evaluate(b, arr, sim)
    out = ev.to_dict()
    out["samples"] = sim.simulate(arr)["value"].tolist() if ev.feasible and arr.selections else []
    return out


def marginal(biz, base, rid: str, n_sims: int = N_SIMS, seed: int = 0) -> dict:
    """Value of adding (or keeping) one request in a base arrangement, on common random numbers."""
    sim = e3_eval.Simulator(biz, n_sims, seed)
    if rid in base.ids:
        with_, without = base, base.without(rid)
    else:
        req = biz.requests[rid]
        best = None
        for s in e3_eval.allowed_shifts(req):
            a = base.with_selection(e3_eval.Selection(rid, s))
            if not e3_eval.check_feasibility(biz, a):
                v = sim.planning_value(a)
                if best is None or v > best[0]:
                    best = (v, a)
        if best is None:
            return {"feasible": False, "reasons": e3_eval.check_feasibility(
                biz, base.with_selection(e3_eval.Selection(rid, 0)))}
        with_, without = best[1], base
    v_with = sim.simulate(with_)["value"]
    v_without = sim.simulate(without)["value"] if without.selections else np.zeros(sim.S)
    diff = v_with - v_without
    sel = with_.get(rid)
    r = e3_eval.resolve(biz, sel)
    return {"feasible": True, "with": with_.to_dict(), "marginal_mean": float(diff.mean()),
            "marginal_p05": float(np.quantile(diff, 0.05)), "p_positive": float((diff > 0).mean()),
            "price": float(r.price), "start_day": r.start, "shift": sel.shift,
            "deposit_fraction": float(r.deposit_fraction), "cancel_prob": float(r.cancel_prob),
            "cost_mean": float(r.cost_mean), "cost_cv": float(r.cost_cv),
            "risk_mean": float(sum(x["probability"] * x["cost_mean"] for x in r.risks))}


def sensitivity(biz, arr, n_sims: int = 1500) -> list[dict]:
    return e3_eval.sensitivity(biz, arr, n_sims=n_sims)


def conditions(biz, arr, n_sims: int = 1500) -> list[dict]:
    return e3_eval.conditions_for_acceptance(biz, arr, n_sims=n_sims)
