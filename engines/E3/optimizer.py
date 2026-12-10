"""
E3 Optimizer: opportunity discovery, opportunity synthesis, mathematical optimization.
                                                                (Person 1 in the E3 plan)

Proactive side of E3. Given a business (resources, existing commitments, requests,
shared expenses, forecasts) it:

  1. builds VARIANTS of every request: as requested, or on other dates the
     customer accepts (with the discount they ask for)
  2. OPTIMIZES which variants to accept together:
        - CP-SAT constraint program (OR-Tools), exact for the planning objective
        - exhaustive search for small datasets (also used to cross-check CP-SAT)
     and pulls the top-K distinct arrangements
  3. EVALUATES each candidate with the Monte Carlo evaluator and selects robustly:
     reject anything infeasible or failing the profitability requirements, then rank
     by a risk-adjusted score (mean blended with CVaR 5%)
  4. DISCOVERS opportunities explicitly:
        - bundles: requests that are unprofitable alone but profitable together
          because they share trips/setups (found by combinatorial search over every
          shared expense, including ones reachable by moving dates)
        - piggybacks: requests that ride on a trip an existing booking already pays for
        - counter-offers: for every declined request, the price/date at which it
          would be worth adding, checked by simulation
  5. attaches the CONDITIONS under which the recommended arrangement stays acceptable

Nothing about which opportunities exist is hard-coded; everything is computed from the data.

    python optimizer.py sample_input.json --out sample_output.json
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from ortools.sat.python import cp_model

from evaluator import (Arrangement, Business, Evaluation, Resolved, Selection, Simulator, allowed_shifts,
                       check_feasibility, conditions_for_acceptance, evaluate)


@dataclass
class Variant:
    rid: str
    sel: Selection
    res: Resolved

    @property
    def label(self) -> str:
        return self.rid + (f" shift{self.sel.shift:+d}" if self.sel.shift else "")


# =============================================================================
# 1. Arrangement building blocks
# =============================================================================
def build_variants(biz: Business, sim: Simulator) -> List[Variant]:
    """Every (request, date option) that fits the horizon and free capacity on its own."""
    out = []
    for rid, req in biz.requests.items():
        for sh in allowed_shifts(req):
            if req["start_day"] + sh < 0 or req["end_day"] + sh > biz.horizon:
                continue
            sel = Selection(rid, sh)
            res = sim.resolve(sel)
            if (sim.cap0 - res.usage >= 0).all():
                out.append(Variant(rid, sel, res))
    return out


# =============================================================================
# 2. Optimization
# =============================================================================
def solve_cpsat(biz: Business, sim: Simulator, variants: List[Variant], k: int = 8,
                time_limit_s: float = 10.0) -> List[Arrangement]:
    """Top-k distinct arrangements by planning value, solved exactly with CP-SAT.

    Decision x_v = 1 if variant v is accepted (at most one variant per request).
    Objective (in cents) = sum contribution_v x_v
                           - sum_shared cost_k * extra_instances_k     (trips needed = ceil(load/capacity))
                           - sum_{resource,day} displaced walk-in margin(units used)   (exact, via element tables)
    Constraints: capacity on every resource-day; one variant per request.
    """
    m = cp_model.CpModel()
    x = [m.NewBoolVar(f"x_{v.label}") for v in variants]
    by_req = defaultdict(list)
    for j, v in enumerate(variants):
        by_req[v.rid].append(j)
    for js in by_req.values():
        m.Add(sum(x[j] for j in js) <= 1)

    obj = [int(round(v.res.expected_contribution * 100)) * x[j] for j, v in enumerate(variants)]
    R, T = sim.cap0.shape
    for r in range(R):
        for t in range(T):
            users = [(j, int(v.res.usage[r, t])) for j, v in enumerate(variants) if v.res.usage[r, t] > 0]
            if not users:
                continue
            c0 = int(sim.cap0[r, t])
            used = m.NewIntVar(0, c0, f"use_{r}_{t}")
            m.Add(used == sum(q * x[j] for j, q in users))
            table = [int(round((sim.V[r, t, c0] - sim.V[r, t, c0 - u]) * 100)) for u in range(c0 + 1)]
            disp = m.NewIntVar(min(table), max(table), f"disp_{r}_{t}")
            m.AddElement(used, table, disp)
            obj.append(-disp)

    key_users = defaultdict(list)
    for j, v in enumerate(variants):
        for key, load in v.res.keys:
            key_users[key].append((j, load))
    for key, users in key_users.items():
        cost, cap, base = sim.shared_info(key)
        lo = math.ceil(base / cap)
        hi = math.ceil((base + sum(l for _, l in users)) / cap)
        n = m.NewIntVar(lo, hi, f"inst_{'_'.join(map(str, key))}")
        m.Add(n * cap >= base + sum(l * x[j] for j, l in users))
        obj.append(-int(round(cost * 100)) * n)
    m.Maximize(sum(obj))

    sols: List[Arrangement] = []
    for _ in range(k):
        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = time_limit_s
        solver.parameters.num_workers = 8
        status = solver.Solve(m)
        if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            break
        chosen = [j for j in range(len(x)) if solver.Value(x[j])]
        sols.append(Arrangement([variants[j].sel for j in chosen]))
        # no-good cut on the SET OF REQUESTS: the next plan must accept/decline at least one
        # request differently (date-only variations of the same plan are not new alternatives)
        taken = {variants[j].rid for j in chosen}
        y = {rid: sum(x[j] for j in js) for rid, js in by_req.items()}
        m.Add(sum(y[r] for r in taken) - sum(y[r] for r in by_req if r not in taken) <= len(taken) - 1)
    return sols


def count_combinations(variants: List[Variant]) -> int:
    per = defaultdict(int)
    for v in variants:
        per[v.rid] += 1
    return math.prod(n + 1 for n in per.values())


def exhaustive(biz: Business, sim: Simulator, variants: List[Variant], k: int = 8,
               max_combinations: int = 300_000) -> List[Arrangement]:
    """Enumerate every combination (decline / each variant per request). Small datasets only."""
    n = count_combinations(variants)
    if n > max_combinations:
        raise ValueError(f"{n:,} combinations exceeds the exhaustive limit ({max_combinations:,}); use CP-SAT")
    per = defaultdict(list)
    for v in variants:
        per[v.rid].append(v)
    options = [[None] + vs for vs in per.values()]
    scored: List[Tuple[float, tuple]] = []
    for combo in itertools.product(*options):
        sels = [v.sel for v in combo if v is not None]
        val = sim.planning_value(Arrangement(sels))
        if val == -math.inf:
            continue
        scored.append((val, tuple((s.request_id, s.shift) for s in sels)))
    scored.sort(key=lambda t: -t[0])
    out, seen = [], set()
    for _, sig in scored:  # best date choice per distinct set of requests
        rs = frozenset(r for r, _ in sig)
        if rs in seen:
            continue
        seen.add(rs)
        out.append(Arrangement([Selection(r, s) for r, s in sig]))
        if len(out) == k:
            break
    return out


def baselines(biz: Business, sim: Simulator) -> List[Arrangement]:
    """How a business without Lylith might decide, for comparison (all as requested, no date changes)."""
    ids = list(biz.requests)
    out = [Arrangement([Selection(r) for r in ids], "Baseline: accept every request")]
    fcfs: List[Selection] = []
    for r in ids:  # requests in the order they arrived (file order)
        if not check_feasibility(biz, Arrangement(fcfs + [Selection(r)])):
            fcfs.append(Selection(r))
    out.append(Arrangement(fcfs, "Baseline: first come, first served"))
    good = [Selection(r) for r in ids if sim.planning_value(Arrangement([Selection(r)])) > 0]
    kept: List[Selection] = []
    for g in good:
        if not check_feasibility(biz, Arrangement(kept + [g])):
            kept.append(g)
    out.append(Arrangement(kept, "Baseline: only requests profitable on their own"))
    return out


# =============================================================================
# 3. Opportunity discovery
# =============================================================================
def discover_bundles(biz: Business, sim: Simulator, variants: List[Variant], max_size: int = 4,
                     max_users_per_key: int = 12, top: int = 8) -> List[dict]:
    """Groups of requests worth more together than apart because they share an expense.

    For every shared expense instance (a trip to a zone on a day, opening the kitchen on
    a day ...), collect all request variants that would use it, and search all groups of
    2..max_size distinct requests. Keep groups that are profitable as a whole, have positive
    synergy (value together > sum of values alone) and contain at least one request that is
    unprofitable on its own.
    """
    single = {id(v): sim.planning_value(Arrangement([v.sel])) for v in variants}
    key_users = defaultdict(list)
    for v in variants:
        for key, _ in v.res.keys:
            key_users[key].append(v)
    best_by_set: Dict[frozenset, dict] = {}
    for key, users in key_users.items():
        users = sorted(users, key=lambda v: -single[id(v)])[:max_users_per_key]
        for size in range(2, max_size + 1):
            for combo in itertools.combinations(users, size):
                rids = [v.rid for v in combo]
                if len(set(rids)) < size:
                    continue
                arr = Arrangement([v.sel for v in combo])
                val = sim.planning_value(arr)
                if val == -math.inf or val <= 0:
                    continue
                alone = [single[id(v)] for v in combo]
                synergy = val - sum(alone)
                if synergy <= 1 or min(alone) > 0:
                    continue
                fs = frozenset(rids)
                if fs in best_by_set and best_by_set[fs]["planning_value"] >= val:
                    continue
                shared_keys = set.intersection(*[{k for k, _ in v.res.keys} for v in combo])
                best_by_set[fs] = {
                    "requests": [v.label for v in combo],
                    "arrangement": arr,
                    "shares": sorted(biz.key_label(k) for k in shared_keys),
                    "planning_value": val,
                    "values_alone": {v.label: a for v, a in zip(combo, alone)},
                    "synergy": synergy,
                    "unprofitable_alone": [v.label for v, a in zip(combo, alone) if a <= 0],
                    "all_unprofitable_alone": max(alone) <= 0,
                }
    bundles = sorted(best_by_set.values(), key=lambda b: -b["synergy"])
    # drop bundles that are just a better bundle minus members (keep the list readable)
    kept: List[dict] = []
    for b in bundles:
        if any(set(b["requests"]) < set(k["requests"]) and k["synergy"] >= b["synergy"]
               for k in kept):
            continue
        kept.append(b)
    out = []
    for b in kept[:3 * top]:
        ev = evaluate(biz, b["arrangement"], sim)
        b = dict(b)
        b["arrangement"] = b["arrangement"].to_dict()
        b["expected_value_mc"] = ev.expected_value
        b["prob_profit"] = ev.distribution.get("prob_profit")
        b["accepted_standalone"] = ev.accepted
        b["rejection_reasons"] = ev.reasons
        out.append(b)
    out.sort(key=lambda b: (not b["accepted_standalone"], -b["synergy"]))
    return out[:top]


def discover_piggybacks(biz: Business, sim: Simulator, variants: List[Variant]) -> List[dict]:
    """Single requests that become profitable because an existing booking already pays the trip."""
    out = []
    best: Dict[str, dict] = {}
    for v in variants:
        piggy = [k for k, _ in v.res.keys if sim.base_loads.get(k, 0) > 0]
        if not piggy:
            continue
        val = sim.planning_value(Arrangement([v.sel]))
        # value if it had to pay its own trips
        full = val - sum(sim.shared_info(k)[0] for k in piggy
                         if math.ceil((sim.base_loads[k] + dict(v.res.keys)[k]) / sim.shared_info(k)[1]) ==
                         math.ceil(sim.base_loads[k] / sim.shared_info(k)[1]))
        if val > 0 and full <= 0 and (v.rid not in best or best[v.rid]["planning_value"] < val):
            best[v.rid] = {"request": v.label, "arrangement": Arrangement([v.sel]).to_dict(), "planning_value": val,
                           "value_if_paying_own_trips": full,
                           "rides_on": [biz.key_label(k) for k in piggy]}
    out = sorted(best.values(), key=lambda d: -d["planning_value"])
    return out


def counteroffers(biz: Business, sim: Simulator, base: Arrangement, variants: List[Variant]) -> List[dict]:
    """For each request NOT in the plan: the cheapest price/date at which adding it pays.

    The marginal value of adding variant v is linear in its price, so the break-even
    price is exact for the planning objective; the offer (rounded up to $10) is then
    verified with the Monte Carlo evaluator on the full arrangement.
    """
    in_plan = set(base.ids)
    base_val = sim.planning_value(base)
    per = defaultdict(list)
    for v in variants:
        if v.rid not in in_plan:
            per[v.rid].append(v)
    out = []
    for rid in sorted(set(biz.requests) - in_plan):
        req = biz.requests[rid]
        options, conflicts = [], []
        for v in per.get(rid, []):
            arr2 = Arrangement(base.selections + [v.sel])
            viol = check_feasibility(biz, arr2)
            if viol:
                conflicts.append(f"{v.label}: {viol[0]}")
                continue
            delta = sim.planning_value(arr2) - base_val
            need = v.res.price - delta / v.res.kept_fraction
            options.append((need, v))
        if not options:
            out.append({"request_id": rid, "customer": req["customer"], "requested_price": req["price"],
                        "offer": None, "reason": "cannot fit alongside the recommended plan",
                        "conflicts": conflicts[:3]})
            continue
        need, v = min(options, key=lambda t: t[0] - t[1].res.price)
        offer = max(10 * math.ceil(need / 10), 0)
        arr_offer = Arrangement(base.selections + [Selection(rid, v.sel.shift, float(offer))])
        ev = evaluate(biz, arr_offer, sim)
        base_ev = evaluate(biz, base, sim)
        out.append({
            "request_id": rid, "customer": req["customer"], "requested_price": req["price"],
            "shift": v.sel.shift, "dates": f"{biz.day_name(v.res.start)} to {biz.day_name(v.res.end - 1)}",
            "break_even_price": round(need, 2), "offer": offer,
            "uplift_pct": round(offer / req["price"] - 1, 4),
            "verified_expected_gain": round(ev.expected_value - base_ev.expected_value, 2) if ev.feasible else None,
            "plan_still_accepted": ev.accepted,
            "arrangement_with_offer": arr_offer.to_dict(),
        })
    out.sort(key=lambda o: (o["offer"] is None, o.get("uplift_pct") or 0))
    return out


# =============================================================================
# 4. Orchestration
# =============================================================================
def discover(biz: Business, n_sims: int = 4000, seed: int = 0, k: int = 8, method: str = "auto",
             with_conditions: bool = True) -> dict:
    """Run the full proactive pipeline and return a JSON-serialisable report."""
    t0 = time.time()
    sim = Simulator(biz, n_sims, seed)
    variants = build_variants(biz, sim)
    n_comb = count_combinations(variants)
    if method == "auto":
        method = "exhaustive" if n_comb <= 50_000 else "cpsat"
    cands = exhaustive(biz, sim, variants, k) if method == "exhaustive" else solve_cpsat(biz, sim, variants, k)

    evals: List[Evaluation] = []
    for i, a in enumerate(cands):
        a.label = f"candidate {i + 1}"
        evals.append(evaluate(biz, a, sim))
    accepted = sorted([e for e in evals if e.accepted], key=lambda e: -e.robust_score)
    rejected = [e for e in evals if not e.accepted]
    for i, e in enumerate(accepted):
        e.arrangement.label = f"Plan {chr(65 + i)}"
    recommended = accepted[0] if accepted else None

    singles = []
    for rid, req in biz.requests.items():
        vs = [v for v in variants if v.rid == rid]
        if not vs:
            singles.append({"request_id": rid, "customer": req["customer"], "best_option": None,
                            "planning_value_alone": None, "profitable_alone": False,
                            "note": "does not fit free capacity on any allowed date"})
            continue
        best = max(vs, key=lambda v: sim.planning_value(Arrangement([v.sel])))
        val = sim.planning_value(Arrangement([best.sel]))
        singles.append({"request_id": rid, "customer": req["customer"], "best_option": best.label,
                        "planning_value_alone": round(val, 2), "profitable_alone": val > 0,
                        "in_recommended_plan": bool(recommended and rid in recommended.arrangement.ids)})

    report = {
        "business": biz.name,
        "settings": {"n_sims": n_sims, "seed": seed, "method": method, "top_k": k,
                     "variants": len(variants), "combinations": n_comb},
        "requirements": biz.requirements,
        "recommended": recommended.to_dict() if recommended else None,
        "arrangements": [e.to_dict() for e in accepted] + [e.to_dict() for e in rejected],
        "rejected_count": len(rejected),
        "baselines": [evaluate(biz, a, sim).to_dict() for a in baselines(biz, sim)],
        "singles": singles,
        "bundles": discover_bundles(biz, sim, variants),
        "piggybacks": discover_piggybacks(biz, sim, variants),
        "counteroffers": counteroffers(biz, sim, recommended.arrangement, variants) if recommended else [],
        "conditions": (conditions_for_acceptance(biz, recommended.arrangement, n_sims, seed)
                       if recommended and with_conditions else []),
    }
    report["settings"]["runtime_s"] = round(time.time() - t0, 2)
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description="Discover profitable arrangements for a business.")
    ap.add_argument("business", nargs="?", default="sample_input.json")
    ap.add_argument("--out", default=None, help="write the JSON report here")
    ap.add_argument("--method", choices=["auto", "cpsat", "exhaustive"], default="auto")
    ap.add_argument("--k", type=int, default=8, help="number of candidate arrangements to evaluate")
    ap.add_argument("--sims", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    rep = discover(Business.load(a.business), a.sims, a.seed, a.k, a.method)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(rep, f, indent=2, default=float)
        print(f"wrote {a.out}")
    rec = rep["recommended"]
    print(json.dumps(rec["arrangement"] if rec else None, indent=2))


if __name__ == "__main__":
    main()
