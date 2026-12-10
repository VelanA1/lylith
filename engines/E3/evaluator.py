"""
E3 Evaluator: profitability, feasibility, downside exposure, scenario simulation
and conditional commitment engineering.            (Person 2 in the E3 plan)

The optimizer proposes arrangements and this module judges them. It is just as
usable on its own: a user writes an arrangement by hand (which requests to
accept, on which dates, at what price) and gets back

    * feasibility         - capacity, horizon and customer-flexibility constraints
    * profitability       - expected incremental value, broken into components
    * downside exposure   - P(loss), 5th percentile, CVaR(5%), worst case
    * accept / reject     - against the business's profitability requirements
    * scenario results    - the same arrangement under changed business conditions
    * conditions          - what would have to be true for the work to be acceptable

Incremental value of an arrangement, per simulated future s:

    revenue (price, or the kept deposit if the customer cancels)
  - variable costs           (uncertain, lognormal around the predicted mean)
  - risk costs               (damage, overruns ... probability x severity)
  - shared costs             (extra delivery trips, opening the kitchen ...; shared
                              by every request that uses the same trip/setup)
  - displaced profit         (walk-in demand turned away because capacity is used)

All arrangements are evaluated on the same random draws (common random numbers),
so differences between arrangements are real, not simulation noise.

CLI (manual modification and re-evaluation):
    python evaluator.py sample_input.json --from-output sample_output.json
    python evaluator.py sample_input.json --from-output sample_output.json \
        --set R05.price=400 --add R09:1 --remove R02 --condition demand_multiplier=1.3
    python evaluator.py sample_input.json --arrangement my_plan.json --conditions --sensitivity
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import zlib
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

DEFAULT_REQUIREMENTS = {
    "min_expected_value": 0.0,   # $; expected incremental value must be at least this
    "min_prob_profit": 0.60,     # share of simulated futures in which value > 0
    "min_p05": None,             # $; 5th-percentile floor (downside limit). None = off
    "min_margin_pct": 0.0,       # expected value / expected revenue
    "risk_weight": 0.2,          # robust score = (1-w)*mean + w*CVaR(5%)
    "require_marginal_profit": True,  # every accepted request must add value to the plan
}

CONDITION_KEYS = ("resource_units", "cost_multiplier", "shared_cost_multiplier",
                  "demand_multiplier", "cancel_prob_add", "requests", "requirements")


# =============================================================================
# Business (what E1 would provide)
# =============================================================================
class Business:
    """A business loaded from JSON. See README for the schema."""

    def __init__(self, data: dict):
        self.data = copy.deepcopy(data)
        d = self.data
        b = d["business"]
        self.name: str = b["name"]
        self.horizon: int = int(b["horizon_days"])
        self.start_weekday: int = WEEKDAYS.index(b.get("start_weekday", "Mon"))
        self.resources: Dict[str, int] = {k: int(v) for k, v in d["resources"].items()}
        self.rnames: List[str] = list(self.resources)
        self.ridx = {r: i for i, r in enumerate(self.rnames)}
        self.shared_costs: Dict[str, dict] = d.get("shared_costs", {})
        self.requirements = {**DEFAULT_REQUIREMENTS, **d.get("requirements", {})}
        self.forecast: dict = d.get("forecast", {"walk_in": {}})
        self.existing: List[dict] = d.get("existing_commitments", [])
        self.requests: Dict[str, dict] = {r["id"]: r for r in d["requests"]}
        self._validate()

    @classmethod
    def load(cls, path: str) -> "Business":
        with open(path) as f:
            return cls(json.load(f))

    # -- helpers ---------------------------------------------------------------
    def day_name(self, day: int) -> str:
        return f"{WEEKDAYS[(self.start_weekday + day) % 7]} d{day}"

    def usage(self, items: Dict[str, int], start: int, end: int) -> np.ndarray:
        u = np.zeros((len(self.rnames), self.horizon), dtype=int)
        for r, q in items.items():
            u[self.ridx[r], max(start, 0):min(end, self.horizon)] += int(q)
        return u

    def base_capacity(self) -> np.ndarray:
        """Units free on each day after existing commitments: array [resource, day]."""
        cap = np.array([[self.resources[r]] * self.horizon for r in self.rnames], dtype=int)
        for c in self.existing:
            cap -= self.usage(c["items"], c["start_day"], c["end_day"])
        return cap

    def shared_keys(self, rec: dict, start: int, end: int) -> List[Tuple[tuple, int]]:
        """Shared-cost instances a request/commitment triggers, with its load on each."""
        out = []
        vals = {**rec, "start_day": start, "end_day": end}
        for u in rec.get("uses", []):
            tpl = self.shared_costs[u]
            key = (u,) + tuple(vals[f] for f in tpl.get("key_fields", []))
            load = sum(rec["items"].values()) if tpl.get("load", "units") == "units" else 1
            out.append((key, int(load)))
        return out

    def base_loads(self) -> Dict[tuple, int]:
        loads: Dict[tuple, int] = {}
        for c in self.existing:
            for k, l in self.shared_keys(c, c["start_day"], c["end_day"]):
                loads[k] = loads.get(k, 0) + l
        return loads

    def key_label(self, key: tuple) -> str:
        tpl = self.shared_costs[key[0]]
        parts = [key[0]]
        for f, v in zip(tpl.get("key_fields", []), key[1:]):
            parts.append(self.day_name(v) if f.endswith("_day") else str(v))
        return " ".join(parts)

    def _validate(self) -> None:
        errs = []
        for kind, recs in (("existing", self.existing), ("request", list(self.requests.values()))):
            for c in recs:
                cid = c.get("id", "?")
                for r in c["items"]:
                    if r not in self.resources:
                        errs.append(f"{kind} {cid}: unknown resource '{r}'")
                for u in c.get("uses", []):
                    if u not in self.shared_costs:
                        errs.append(f"{kind} {cid}: unknown shared cost '{u}'")
                if not (0 <= c["start_day"] < c["end_day"] <= self.horizon):
                    errs.append(f"{kind} {cid}: days must satisfy 0 <= start < end <= horizon")
        if (self.base_capacity() < 0).any():
            errs.append("existing commitments already exceed capacity")
        if errs:
            raise ValueError("invalid business data:\n  " + "\n  ".join(errs))


# =============================================================================
# Arrangements (what the optimizer produces and the user edits)
# =============================================================================
@dataclass
class Selection:
    """Accept one request, optionally on shifted dates and/or at a negotiated price."""
    request_id: str
    shift: int = 0
    price: Optional[float] = None             # None -> requested price (minus shift discount)
    deposit_fraction: Optional[float] = None  # None -> request's default

    def to_dict(self) -> dict:
        d = {"request_id": self.request_id, "shift": self.shift}
        if self.price is not None:
            d["price"] = round(float(self.price), 2)
        if self.deposit_fraction is not None:
            d["deposit_fraction"] = self.deposit_fraction
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Selection":
        return cls(d["request_id"], int(d.get("shift", 0)), d.get("price"), d.get("deposit_fraction"))


@dataclass
class Arrangement:
    selections: List[Selection] = field(default_factory=list)
    label: str = ""

    @property
    def ids(self) -> List[str]:
        return [s.request_id for s in self.selections]

    def get(self, rid: str) -> Optional[Selection]:
        return next((s for s in self.selections if s.request_id == rid), None)

    def with_selection(self, sel: Selection) -> "Arrangement":
        rest = [s for s in self.selections if s.request_id != sel.request_id]
        return Arrangement(rest + [sel], self.label)

    def without(self, rid: str) -> "Arrangement":
        return Arrangement([s for s in self.selections if s.request_id != rid], self.label)

    def to_dict(self) -> dict:
        return {"label": self.label, "selections": [s.to_dict() for s in self.selections]}

    @classmethod
    def from_dict(cls, d: dict) -> "Arrangement":
        return cls([Selection.from_dict(s) for s in d["selections"]], d.get("label", ""))

    def describe(self, biz: Optional[Business] = None) -> str:
        if not self.selections:
            return "(nothing accepted)"
        parts = []
        for s in self.selections:
            t = s.request_id + (f" shift{s.shift:+d}" if s.shift else "")
            if s.price is not None:
                t += f" @${s.price:,.0f}"
            parts.append(t)
        return ", ".join(parts)


@dataclass
class Resolved:
    """A selection with everything worked out (dates, price, costs, shared costs)."""
    rid: str
    start: int
    end: int
    price: float
    deposit_fraction: float
    cancel_prob: float
    cost_mean: float
    cost_cv: float
    risks: list
    items: dict
    usage: np.ndarray
    keys: List[Tuple[tuple, int]]

    @property
    def kept_fraction(self) -> float:
        """Expected share of the price actually collected (cancellations keep the deposit)."""
        return (1 - self.cancel_prob) + self.cancel_prob * self.deposit_fraction

    @property
    def expected_contribution(self) -> float:
        """E[revenue - variable cost - risk cost], before shared costs and displacement."""
        a = 1 - self.cancel_prob
        risk = sum(r["probability"] * r["cost_mean"] for r in self.risks)
        return self.price * self.kept_fraction - a * self.cost_mean - a * risk


def resolve(biz: Business, sel: Selection) -> Resolved:
    if sel.request_id not in biz.requests:
        raise KeyError(f"unknown request {sel.request_id}")
    req = biz.requests[sel.request_id]
    start, end = req["start_day"] + sel.shift, req["end_day"] + sel.shift
    disc = req.get("flexibility", {}).get("discount_per_day", 0.0)
    price = sel.price if sel.price is not None else req["price"] * (1 - disc * abs(sel.shift))
    dep = sel.deposit_fraction if sel.deposit_fraction is not None else req.get("deposit_fraction", 0.0)
    cost = req.get("cost", {"mean": 0.0, "cv": 0.0})
    return Resolved(sel.request_id, start, end, float(price), float(dep), float(req.get("cancel_prob", 0.0)),
                    float(cost["mean"]), float(cost.get("cv", 0.0)), req.get("risks", []), req["items"],
                    biz.usage(req["items"], start, end), biz.shared_keys(req, start, end))


def allowed_shifts(req: dict) -> List[int]:
    return sorted({0, *req.get("flexibility", {}).get("shifts", [])})


# =============================================================================
# Feasibility (hard constraints)
# =============================================================================
def check_feasibility(biz: Business, arr: Arrangement) -> List[str]:
    """Return a list of human-readable violations; empty list means feasible."""
    v: List[str] = []
    seen = set()
    for s in arr.selections:
        rid = s.request_id
        if rid not in biz.requests:
            v.append(f"{rid}: unknown request")
            continue
        if rid in seen:
            v.append(f"{rid}: listed more than once")
        seen.add(rid)
        req = biz.requests[rid]
        if s.shift not in allowed_shifts(req):
            v.append(f"{rid}: customer does not accept a {s.shift:+d}-day shift "
                     f"(allowed: {allowed_shifts(req)})")
        if req["start_day"] + s.shift < 0 or req["end_day"] + s.shift > biz.horizon:
            v.append(f"{rid}: shifted dates fall outside the planning horizon")
        if s.price is not None and s.price < 0:
            v.append(f"{rid}: negative price")
        if s.deposit_fraction is not None and not 0 <= s.deposit_fraction <= 1:
            v.append(f"{rid}: deposit fraction must be between 0 and 1")
    if v:
        return v
    cap = biz.base_capacity()
    for s in arr.selections:
        cap = cap - resolve(biz, s).usage
    for i, r in enumerate(biz.rnames):
        days = np.nonzero(cap[i] < 0)[0]
        if len(days):
            worst = int(-cap[i, days].min())
            v.append(f"{r} over capacity on {', '.join(biz.day_name(int(d)) for d in days)} "
                     f"(short by up to {worst} unit{'s' if worst > 1 else ''})")
    return v


# =============================================================================
# Simulation (uses E2-style statistical predictions from the business file)
# =============================================================================
def _lognormal(mean: float, cv: float, z: np.ndarray) -> np.ndarray:
    if mean <= 0:
        return np.zeros_like(z)
    if cv <= 0:
        return np.full_like(z, mean, dtype=float)
    sigma = math.sqrt(math.log1p(cv * cv))
    return np.exp(math.log(mean) - sigma * sigma / 2 + sigma * z)


class Simulator:
    """Holds the sampled futures for one business. Reuse one instance across many evaluations."""

    def __init__(self, biz: Business, n_sims: int = 4000, seed: int = 0):
        self.biz, self.S, self.seed = biz, int(n_sims), int(seed)
        R, T = len(biz.rnames), biz.horizon
        fc = biz.forecast
        rng = np.random.default_rng([self.seed, 7])
        mean = np.zeros((R, T))
        self.margin = np.zeros(R)
        for r, spec in fc.get("walk_in", {}).items():
            i = biz.ridx[r]
            wk = np.asarray(spec["mean_units_per_day"], dtype=float)
            mean[i] = [wk[(biz.start_weekday + t) % 7] for t in range(T)]
            self.margin[i] = spec["margin_per_unit_day"]
        mean *= fc.get("demand_multiplier", 1.0)
        cv = fc.get("level_uncertainty_cv", 0.2)
        level = rng.gamma(1 / cv ** 2, cv ** 2, self.S) if cv > 0 else np.ones(self.S)
        self.D = rng.poisson(level[:, None, None] * mean[None])          # walk-in demand [S,R,T]
        self.cap0 = np.maximum(biz.base_capacity(), 0)
        self.served0 = np.minimum(self.D, self.cap0[None])
        cs = np.arange(max(biz.resources.values()) + 1)
        # V[r,t,c] = expected walk-in margin earned with c free units (used by planners)
        self.V = self.margin[:, None, None] * np.minimum(self.D[..., None], cs).mean(axis=0)
        self.base_loads = biz.base_loads()
        self._draws: Dict[Tuple[str, int], dict] = {}
        self._resolved: Dict[tuple, Resolved] = {}

    # -- random numbers tied to each request (common random numbers) -------------
    def draws(self, rid: str, n_risks: int) -> dict:
        k = (rid, n_risks)
        if k not in self._draws:
            rng = np.random.default_rng([self.seed, zlib.crc32(rid.encode())])
            self._draws[k] = {"cancel": rng.random(self.S), "cost": rng.standard_normal(self.S),
                              "risk_u": rng.random((n_risks, self.S)),
                              "risk_z": rng.standard_normal((n_risks, self.S))}
        return self._draws[k]

    def resolve(self, sel: Selection) -> Resolved:
        k = (sel.request_id, sel.shift, sel.price, sel.deposit_fraction)
        if k not in self._resolved:
            self._resolved[k] = resolve(self.biz, sel)
        return self._resolved[k]

    def shared_info(self, key: tuple) -> Tuple[float, int, int]:
        tpl = self.biz.shared_costs[key[0]]
        base = self.base_loads.get(key, 0)
        cap = int(tpl.get("capacity", 10 ** 9))
        return float(tpl["cost"]), cap, base

    # -- deterministic planning value (exact expectation except shared-cost cancellations)
    def planning_value(self, arr: Arrangement) -> float:
        """Expected value assuming every accepted customer shows up for shared-cost purposes.

        This is the objective the optimizer maximises; it is cheap and deterministic.
        evaluate() then checks candidates with the full Monte Carlo.
        """
        res = [self.resolve(s) for s in arr.selections]
        contrib = sum(r.expected_contribution for r in res)
        use = sum((r.usage for r in res), np.zeros_like(self.cap0))
        cap1 = self.cap0 - use
        if (cap1 < 0).any():
            return -math.inf
        R, T = cap1.shape
        ii, tt = np.meshgrid(np.arange(R), np.arange(T), indexing="ij")
        disp = float((self.V[ii, tt, self.cap0] - self.V[ii, tt, cap1]).sum())
        loads: Dict[tuple, int] = {}
        for r in res:
            for k, l in r.keys:
                loads[k] = loads.get(k, 0) + l
        shared = 0.0
        for k, l in loads.items():
            cost, cap, base = self.shared_info(k)
            shared += (math.ceil((base + l) / cap) - math.ceil(base / cap)) * cost
        return contrib - shared - disp

    # -- full Monte Carlo ------------------------------------------------------
    def simulate(self, arr: Arrangement) -> dict:
        S = self.S
        res = [self.resolve(s) for s in arr.selections]
        rev = np.zeros(S); var = np.zeros(S); risk = np.zeros(S)
        loads: Dict[tuple, np.ndarray] = {}
        members: Dict[tuple, List[str]] = {}
        use = np.zeros_like(self.cap0)
        per_req = {}
        for r in res:
            dr = self.draws(r.rid, len(r.risks))
            active = dr["cancel"] >= r.cancel_prob
            rv = np.where(active, r.price, r.deposit_fraction * r.price)
            vc = active * _lognormal(r.cost_mean, r.cost_cv, dr["cost"])
            rk = np.zeros(S)
            for j, x in enumerate(r.risks):
                occurs = dr["risk_u"][j] < x["probability"]
                rk += active * occurs * _lognormal(x["cost_mean"], x.get("cost_cv", 0.5), dr["risk_z"][j])
            rev += rv; var += vc; risk += rk
            per_req[r.rid] = rv - vc - rk
            for k, l in r.keys:
                loads[k] = loads.get(k, np.zeros(S)) + active * l
                members.setdefault(k, []).append(r.rid)
            use = use + r.usage
        shared = np.zeros(S)
        shared_detail = []
        for k, L in loads.items():
            cost, cap, base = self.shared_info(k)
            base_trips = math.ceil(base / cap)
            inc = (np.ceil((base + L) / cap - 1e-9) - base_trips) * cost
            shared += inc
            shared_detail.append({"cost_item": self.biz.key_label(k), "members": members[k],
                                  "already_paid_by_existing": base > 0,
                                  "expected_cost": float(inc.mean()),
                                  "max_instances": int(math.ceil((base + max(L.max(), 0)) / cap))})
        cap1 = np.maximum(self.cap0 - use, 0)
        disp = (self.margin[None, :, None] * (self.served0 - np.minimum(self.D, cap1[None]))).sum(axis=(1, 2))
        return {"value": rev - var - risk - shared - disp, "revenue": rev, "variable_costs": var,
                "risk_costs": risk, "shared_costs": shared, "displaced_profit": disp,
                "per_request": per_req, "shared_detail": shared_detail, "resolved": res}


# =============================================================================
# Evaluation result
# =============================================================================
@dataclass
class Evaluation:
    arrangement: Arrangement
    feasible: bool
    violations: List[str]
    accepted: bool
    reasons: List[str]
    expected_value: float = float("nan")
    planning_value: float = float("nan")
    components: Dict[str, float] = field(default_factory=dict)
    distribution: Dict[str, float] = field(default_factory=dict)
    checks: List[dict] = field(default_factory=list)
    per_request: List[dict] = field(default_factory=list)
    shared_detail: List[dict] = field(default_factory=list)
    n_sims: int = 0

    @property
    def robust_score(self) -> float:
        return self.distribution.get("robust_score", -math.inf)

    def to_dict(self) -> dict:
        r2 = lambda x: round(float(x), 2) if isinstance(x, (int, float, np.floating)) else x
        return {
            "arrangement": self.arrangement.to_dict(),
            "feasible": self.feasible,
            "accepted": self.accepted,
            "reasons": self.reasons,
            "violations": self.violations,
            "expected_value": r2(self.expected_value),
            "planning_value": r2(self.planning_value),
            "components": {k: r2(v) for k, v in self.components.items()},
            "distribution": {k: r2(v) for k, v in self.distribution.items()},
            "requirement_checks": self.checks,
            "per_request": [{k: r2(v) for k, v in p.items()} for p in self.per_request],
            "shared_costs": [{k: r2(v) for k, v in s.items()} for s in self.shared_detail],
            "n_sims": self.n_sims,
        }

    def to_text(self, biz: Business) -> str:
        a = self.arrangement
        L = [f"Arrangement {a.label or ''}: {a.describe()}".rstrip()]
        if not self.feasible:
            L.append("  REJECTED (infeasible):")
            L += [f"    - {x}" for x in self.violations]
            return "\n".join(L)
        if self.per_request:
            L.append(f"  {'request':<8}{'dates':<16}{'price':>8}{'own margin':>12}{'adds to plan':>14}  shared costs")
            for p in self.per_request:
                L.append(f"  {p['request_id']:<8}{p['dates']:<16}{p['price']:>8,.0f}{p['expected_contribution']:>12,.0f}"
                         f"{p['marginal_value']:>14,.0f}  {p['shared']}")
        c = self.components
        L += ["", f"  {'Revenue (incl. kept deposits)':<40}{c['revenue']:>+12,.0f}",
              f"  {'Variable costs':<40}{-c['variable_costs']:>+12,.0f}",
              f"  {'Risk costs':<40}{-c['risk_costs']:>+12,.0f}",
              f"  {'Shared costs (trips, setups)':<40}{-c['shared_costs']:>+12,.0f}",
              f"  {'Displaced walk-in profit':<40}{-c['displaced_profit']:>+12,.0f}",
              "  " + "-" * 52,
              f"  {'Expected incremental value':<40}{self.expected_value:>+12,.0f}"]
        d = self.distribution
        L += [f"  Downside: P(loss) {1 - d['prob_profit']:.0%} | 5th pct ${d['p05']:,.0f} | "
              f"CVaR5% ${d['cvar05']:,.0f} | worst ${d['worst']:,.0f}",
              f"  Upside: median ${d['p50']:,.0f} | 95th pct ${d['p95']:,.0f}"]
        if self.accepted:
            L.append(f"  ACCEPTED: meets all requirements ({self.n_sims} simulated futures)")
        else:
            L.append("  REJECTED:")
            L += [f"    - {x}" for x in self.reasons]
        return "\n".join(L)


def _summarize(v: np.ndarray, risk_weight: float) -> Dict[str, float]:
    p05 = float(np.percentile(v, 5))
    tail = v[v <= p05]
    cvar = float(tail.mean()) if len(tail) else p05
    mean = float(v.mean())
    return {"mean": mean, "std": float(v.std()), "p05": p05, "p50": float(np.percentile(v, 50)),
            "p95": float(np.percentile(v, 95)), "prob_profit": float((v > 0).mean()),
            "cvar05": cvar, "worst": float(v.min()), "mc_std_error": float(v.std() / math.sqrt(len(v))),
            "robust_score": (1 - risk_weight) * mean + risk_weight * cvar}


def _requirement_checks(req: dict, dist: dict, comps: dict) -> Tuple[List[dict], List[str]]:
    checks, reasons = [], []

    def add(name, ok, value, thr, msg):
        checks.append({"requirement": name, "passed": bool(ok), "value": round(float(value), 4),
                       "threshold": thr})
        if not ok:
            reasons.append(msg)

    t = req.get("min_expected_value")
    if t is not None:
        add("min_expected_value", dist["mean"] >= t, dist["mean"], t,
            f"expected value ${dist['mean']:,.0f} is below the required ${t:,.0f}")
    t = req.get("min_prob_profit")
    if t is not None:
        add("min_prob_profit", dist["prob_profit"] >= t, dist["prob_profit"], t,
            f"profitable in only {dist['prob_profit']:.0%} of futures (need {t:.0%})")
    t = req.get("min_p05")
    if t is not None:
        add("min_p05", dist["p05"] >= t, dist["p05"], t,
            f"downside too large: 5th percentile ${dist['p05']:,.0f} below floor ${t:,.0f}")
    t = req.get("min_margin_pct")
    if t is not None and comps.get("revenue", 0) > 0:
        m = dist["mean"] / comps["revenue"]
        add("min_margin_pct", m >= t, m, t, f"margin {m:.1%} below required {t:.1%}")
    return checks, reasons


def evaluate(biz: Business, arr: Arrangement, sim: Optional[Simulator] = None,
             n_sims: int = 4000, seed: int = 0) -> Evaluation:
    """Feasibility + Monte Carlo profitability + requirement checks for one arrangement."""
    violations = check_feasibility(biz, arr)
    if violations:
        return Evaluation(arr, False, violations, False, list(violations))
    sim = sim if sim is not None and sim.biz is biz else Simulator(biz, n_sims, seed)
    out = sim.simulate(arr)
    v = out["value"]
    dist = _summarize(v, biz.requirements.get("risk_weight", 0.2))
    comps = {k: float(out[k].mean()) for k in
             ("revenue", "variable_costs", "risk_costs", "shared_costs", "displaced_profit")}
    checks, reasons = _requirement_checks(biz.requirements, dist, comps)
    if not arr.selections:
        reasons = ["arrangement is empty"] + reasons
    marginal = {}
    if len(arr.selections) > 1:
        for s in arr.selections:
            marginal[s.request_id] = dist["mean"] - float(sim.simulate(arr.without(s.request_id))["value"].mean())
        if biz.requirements.get("require_marginal_profit", True):
            losers = {k: v for k, v in marginal.items() if v < 0}
            checks.append({"requirement": "require_marginal_profit", "passed": not losers,
                           "value": round(min(marginal.values()), 2), "threshold": 0})
            reasons += [f"{k} loses ${-v:,.0f} at the margin: the plan is worth more without it"
                        for k, v in losers.items()]
    elif arr.selections:
        marginal[arr.selections[0].request_id] = dist["mean"]
    per_req = []
    for r in out["resolved"]:
        per_req.append({"request_id": r.rid,
                        "dates": biz.day_name(r.start) + ("" if r.end - r.start == 1 else
                                                          f"-{biz.day_name(r.end - 1).split()[-1]}"),
                        "start_day": r.start, "end_day": r.end, "price": r.price,
                        "expected_contribution": float(out["per_request"][r.rid].mean()),
                        "marginal_value": marginal.get(r.rid, float("nan")),
                        "shared": ", ".join(biz.key_label(k) for k, _ in r.keys) or "-"})
    return Evaluation(arr, True, [], not reasons, reasons, dist["mean"], sim.planning_value(arr),
                      comps, dist, checks, per_req, out["shared_detail"], sim.S)


# =============================================================================
# Scenario simulation: change business conditions and re-evaluate
# =============================================================================
def apply_conditions(biz: Business, changes: dict) -> Business:
    """Return a modified copy of the business. Supported keys:

    resource_units          {"excavator": -1}   add/remove units (e.g. a breakdown)
    cost_multiplier         1.2                 all variable costs x1.2
    shared_cost_multiplier  1.3 or {"delivery": 1.3}
    demand_multiplier       1.25                walk-in demand forecast x1.25
    cancel_prob_add         0.05                every request more likely to cancel
    requests                {"R03": {"price": 900, "start_day": 4, "cost_mean": 300}}
    requirements            {"min_prob_profit": 0.8}
    """
    d = copy.deepcopy(biz.data)
    for key, val in changes.items():
        if key == "resource_units":
            for r, delta in val.items():
                d["resources"][r] = max(0, int(d["resources"][r]) + int(delta))
        elif key == "cost_multiplier":
            for q in d["requests"]:
                q.setdefault("cost", {"mean": 0, "cv": 0})["mean"] *= float(val)
        elif key == "shared_cost_multiplier":
            for name, tpl in d.get("shared_costs", {}).items():
                m = val.get(name, 1.0) if isinstance(val, dict) else float(val)
                tpl["cost"] = tpl["cost"] * m
        elif key == "demand_multiplier":
            fc = d.setdefault("forecast", {"walk_in": {}})
            fc["demand_multiplier"] = fc.get("demand_multiplier", 1.0) * float(val)
        elif key == "cancel_prob_add":
            for q in d["requests"]:
                q["cancel_prob"] = float(np.clip(q.get("cancel_prob", 0) + float(val), 0, 1))
        elif key == "requests":
            byid = {q["id"]: q for q in d["requests"]}
            for rid, upd in val.items():
                q = byid[rid]
                for f, x in upd.items():
                    if f in ("cost_mean", "cost_cv"):
                        q.setdefault("cost", {"mean": 0, "cv": 0})[f[5:]] = x
                    else:
                        q[f] = x
        elif key == "requirements":
            d.setdefault("requirements", {}).update(val)
        else:
            raise ValueError(f"unknown condition '{key}'. Supported: {', '.join(CONDITION_KEYS)}")
    return Business(d)


def simulate_conditions(biz: Business, arr: Arrangement, changes: dict,
                        n_sims: int = 4000, seed: int = 0) -> Tuple[Evaluation, Evaluation]:
    """Evaluate an arrangement before and after a change in business conditions."""
    return evaluate(biz, arr, n_sims=n_sims, seed=seed), \
        evaluate(apply_conditions(biz, changes), arr, n_sims=n_sims, seed=seed)


DEFAULT_SENSITIVITY = {
    "cost_multiplier": (0.8, 1.3),
    "shared_cost_multiplier": (0.7, 1.5),
    "demand_multiplier": (0.7, 1.4),
    "cancel_prob_add": (0.0, 0.15),
}


def sensitivity(biz: Business, arr: Arrangement, ranges: Optional[dict] = None,
                n_sims: int = 2000, seed: int = 0) -> List[dict]:
    """One-at-a-time sensitivity (tornado): expected value at the low/high end of each lever."""
    rows = []
    for lever, (lo, hi) in (ranges or DEFAULT_SENSITIVITY).items():
        e_lo = evaluate(apply_conditions(biz, {lever: lo}), arr, n_sims=n_sims, seed=seed)
        e_hi = evaluate(apply_conditions(biz, {lever: hi}), arr, n_sims=n_sims, seed=seed)
        rows.append({"lever": lever, "low": lo, "high": hi,
                     "value_at_low": e_lo.expected_value, "value_at_high": e_hi.expected_value,
                     "accepted_at_low": e_lo.accepted, "accepted_at_high": e_hi.accepted,
                     "swing": abs(e_hi.expected_value - e_lo.expected_value)})
    return sorted(rows, key=lambda r: -r["swing"])


# =============================================================================
# Conditional commitment engineering
# =============================================================================
def _boundary(passes: Callable[[float], bool], lo: float, hi: float, increasing: bool,
              iters: int = 22) -> Optional[float]:
    """Smallest x passing (increasing=True) or largest x passing (increasing=False)."""
    good, bad = (hi, lo) if increasing else (lo, hi)
    if not passes(good):
        return None
    if passes(bad):
        return bad
    for _ in range(iters):
        mid = (good + bad) / 2
        if passes(mid):
            good = mid
        else:
            bad = mid
    return good


def conditions_for_acceptance(biz: Business, arr: Arrangement, n_sims: int = 4000, seed: int = 0,
                              partners: bool = True) -> List[dict]:
    """Determine the conditions under which this arrangement meets the requirements.

    Returns a list of conditions, each with a threshold, the current value, whether it
    is currently satisfied and a plain-language statement:
      * min_price          per request: lowest price at which the arrangement still passes
      * min_deposit        deposit fraction needed (if customers may cancel)
      * max_cost_multiplier, max_shared_cost_multiplier, max_demand_multiplier:
                           how much conditions can worsen before it stops passing
      * partner            requests whose addition makes it pass / adds value (shared costs)
      * date               alternative dates the customer accepts that make it pass
    """
    if check_feasibility(biz, arr):
        return [{"type": "infeasible", "satisfied": False,
                 "text": "Arrangement violates constraints: " + "; ".join(check_feasibility(biz, arr))}]
    sim = Simulator(biz, n_sims, seed)
    base = evaluate(biz, arr, sim)
    out: List[dict] = []

    def ok_arr(a: Arrangement) -> bool:
        return evaluate(biz, a, sim).accepted

    for s in arr.selections:
        r = sim.resolve(s)
        price_at = lambda p: arr.with_selection(Selection(s.request_id, s.shift, p, s.deposit_fraction))
        # marginal value is exactly linear in this request's price (slope = share of price kept)
        dr = sim.draws(s.request_id, len(r.risks))
        slope = float(np.where(dr["cancel"] >= r.cancel_prob, 1.0, r.deposit_fraction).mean())
        without = float(sim.simulate(arr.without(s.request_id))["value"].mean()) if len(arr.selections) > 1 else 0.0
        p_marg = r.price - (base.expected_value - without) / slope
        thr = float(math.ceil(max(p_marg, 0.0)))
        if not ok_arr(price_at(thr)):
            thr = _boundary(lambda p: ok_arr(price_at(p)), thr, max(4 * r.price, thr + 1000.0), increasing=True)
            thr = None if thr is None else float(math.ceil(thr))
        if thr is None:
            out.append({"type": "min_price", "request_id": s.request_id, "threshold": None, "current": r.price,
                        "satisfied": False, "text": f"{s.request_id}: no price makes this arrangement acceptable"})
        else:
            out.append({"type": "min_price", "request_id": s.request_id, "threshold": thr, "current": round(r.price, 2),
                        "satisfied": r.price >= thr,
                        "text": f"{s.request_id}: accept only at ${thr:,.0f} or more (quoted ${r.price:,.0f}); "
                                f"below that the plan is better without it"})

    if any(sim.resolve(s).cancel_prob > 0 for s in arr.selections):
        def dep_ok(f):
            a = Arrangement([Selection(s.request_id, s.shift, s.price, f) for s in arr.selections])
            return ok_arr(a)
        thr = _boundary(dep_ok, 0.0, 1.0, increasing=True, iters=14)
        cur = min(sim.resolve(s).deposit_fraction for s in arr.selections)
        if thr is not None and thr > 0.005:
            out.append({"type": "min_deposit", "threshold": round(thr, 3), "current": cur,
                        "satisfied": cur >= thr - 1e-9,
                        "text": f"non-refundable deposit of at least {thr:.0%} on every booking"})
        elif thr is not None:
            out.append({"type": "min_deposit", "threshold": 0.0, "current": cur, "satisfied": True,
                        "text": "no deposit needed: acceptable even if cancelling customers pay nothing"})

    for lever, label in (("cost_multiplier", "variable costs are"), ("shared_cost_multiplier", "trip/setup costs are"),
                         ("demand_multiplier", "walk-in demand is")):
        thr = _boundary(lambda m: evaluate(apply_conditions(biz, {lever: m}), arr, n_sims=n_sims, seed=seed).accepted,
                        0.25, 4.0, increasing=False, iters=14)
        if thr is None:
            out.append({"type": f"max_{lever}", "threshold": None, "current": 1.0, "satisfied": False,
                        "text": f"not acceptable even if {label.rsplit(' ', 1)[0]} drop to 25% of forecast"})
        else:
            out.append({"type": f"max_{lever}", "threshold": round(thr, 3), "current": 1.0, "satisfied": thr >= 1.0,
                        "text": (f"stays acceptable while {label} at most {thr:.0%} of forecast"
                                 if thr < 4.0 else f"stays acceptable even if {label.rsplit(' ', 1)[0]} quadruple")})

    if partners:
        in_arr = set(arr.ids)
        my_keys = {k[0:] for s in arr.selections for k, _ in sim.resolve(s).keys}
        found = []
        for rid, req in biz.requests.items():
            if rid in in_arr:
                continue
            for sh in allowed_shifts(req):
                sel = Selection(rid, sh)
                if req["start_day"] + sh < 0 or req["end_day"] + sh > biz.horizon:
                    continue
                shares = {k for k, _ in sim.resolve(sel).keys} & my_keys
                if not shares:
                    continue
                a2 = Arrangement(arr.selections + [sel])
                e2 = evaluate(biz, a2, sim)
                if e2.feasible and (e2.accepted and not base.accepted or
                                    e2.expected_value > base.expected_value + 1):
                    found.append((e2.expected_value, rid, sh, shares, e2.accepted))
        found.sort(reverse=True)
        used = set()
        for val, rid, sh, shares, acc in found:
            if rid in used:
                continue
            used.add(rid)
            tag = f" shifted {sh:+d}d" if sh else ""
            out.append({"type": "partner", "request_id": rid, "shift": sh, "satisfied": False,
                        "expected_value_with_partner": round(val, 2), "makes_acceptable": acc and not base.accepted,
                        "text": f"also booking {rid}{tag} (shares {', '.join(biz.key_label(k) for k in shares)}) "
                                f"raises expected value to ${val:,.0f}"})
            if len(used) >= 3:
                break

    for s in arr.selections:
        req = biz.requests[s.request_id]
        for sh in allowed_shifts(req):
            if sh == s.shift or req["start_day"] + sh < 0 or req["end_day"] + sh > biz.horizon:
                continue
            a2 = arr.with_selection(Selection(s.request_id, sh, None, s.deposit_fraction))
            e2 = evaluate(biz, a2, sim)
            if e2.feasible and (e2.accepted and not base.accepted or
                                e2.expected_value > base.expected_value + 50):
                out.append({"type": "date", "request_id": s.request_id, "shift": sh, "satisfied": False,
                            "expected_value": round(e2.expected_value, 2), "accepted": e2.accepted,
                            "text": f"moving {s.request_id} by {sh:+d} day(s) (customer allows it) "
                                    f"gives expected value ${e2.expected_value:,.0f}"})
    return out


# =============================================================================
# CLI
# =============================================================================
def parse_assignment(expr: str):
    """'a.b.c=3' -> ('a', {'b': {'c': 3}})-style nested dict entry."""
    path, _, raw = expr.partition("=")
    try:
        val = json.loads(raw)
    except json.JSONDecodeError:
        val = raw
    keys = path.split(".")
    node = val
    for k in reversed(keys[1:]):
        node = {k: node}
    return keys[0], node


def _merge(a: dict, b: dict) -> dict:
    for k, v in b.items():
        a[k] = _merge(a.get(k, {}), v) if isinstance(v, dict) and isinstance(a.get(k), dict) else v
    return a


def modify_arrangement(arr: Arrangement, sets=(), adds=(), removes=()) -> Arrangement:
    """Apply CLI-style edits: set 'R05.price=400', add 'R09' or 'R09:1', remove 'R02'."""
    for rid in removes:
        arr = arr.without(rid)
    for item in adds:
        rid, _, sh = item.partition(":")
        arr = arr.with_selection(Selection(rid, int(sh) if sh else 0))
    for expr in sets:
        path, _, raw = expr.partition("=")
        rid, _, attr = path.partition(".")
        s = arr.get(rid) or Selection(rid)
        val = None if raw.lower() in ("none", "") else float(raw)
        if attr == "shift":
            s = Selection(rid, int(val or 0), s.price, s.deposit_fraction)
        elif attr == "price":
            s = Selection(rid, s.shift, val, s.deposit_fraction)
        elif attr in ("deposit", "deposit_fraction"):
            s = Selection(rid, s.shift, s.price, val)
        else:
            raise ValueError(f"cannot set '{attr}' (use price, shift or deposit)")
        arr = arr.with_selection(s)
    return arr


def main(argv=None):
    ap = argparse.ArgumentParser(description="Evaluate (and modify) a commercial arrangement.")
    ap.add_argument("business", help="business JSON (e.g. sample_input.json)")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--arrangement", help="arrangement JSON file")
    src.add_argument("--from-output", help="use an arrangement from an optimizer output file")
    ap.add_argument("--rank", type=int, default=1, help="which arrangement from --from-output (1 = recommended)")
    ap.add_argument("--set", action="append", default=[], help="e.g. R05.price=400, R05.shift=1, R05.deposit=0.3")
    ap.add_argument("--add", action="append", default=[], help="accept another request: R09 or R09:shift")
    ap.add_argument("--remove", action="append", default=[], help="drop a request from the arrangement")
    ap.add_argument("--condition", action="append", default=[],
                    help="business condition, e.g. demand_multiplier=1.3, resource_units.excavator=-1")
    ap.add_argument("--conditions", action="store_true", help="print conditions for acceptance")
    ap.add_argument("--sensitivity", action="store_true", help="print one-at-a-time sensitivity")
    ap.add_argument("--sims", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", help="write the evaluation to this file")
    a = ap.parse_args(argv)

    biz = Business.load(a.business)
    if a.arrangement:
        with open(a.arrangement) as f:
            arr = Arrangement.from_dict(json.load(f))
    elif a.from_output:
        with open(a.from_output) as f:
            out = json.load(f)
        ranked = [x for x in out["arrangements"] if x["accepted"]]
        arr = Arrangement.from_dict(ranked[a.rank - 1]["arrangement"])
    else:
        arr = Arrangement()
    arr = modify_arrangement(arr, a.set, a.add, a.remove)
    if a.condition:
        changes: dict = {}
        for c in a.condition:
            k, v = parse_assignment(c)
            _merge(changes, {k: v})
        print(f"Business conditions changed: {json.dumps(changes)}\n")
        biz = apply_conditions(biz, changes)

    ev = evaluate(biz, arr, n_sims=a.sims, seed=a.seed)
    print(ev.to_text(biz))
    if a.conditions and ev.feasible:
        print("\nConditions for acceptance:")
        for c in conditions_for_acceptance(biz, arr, a.sims, a.seed):
            print(f"  [{'ok' if c['satisfied'] else '  '}] {c['text']}")
    if a.sensitivity and ev.feasible:
        print("\nSensitivity (expected value at low / high):")
        for r in sensitivity(biz, arr, seed=a.seed):
            print(f"  {r['lever']:<24}{r['low']:>6} -> ${r['value_at_low']:>9,.0f}   "
                  f"{r['high']:>6} -> ${r['value_at_high']:>9,.0f}")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(ev.to_dict(), f, indent=2)
    return ev


if __name__ == "__main__":
    main()
