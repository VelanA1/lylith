"""E4 evidence engine (Person 1): information-gap identification, evidence prioritisation,
sensitivity / threshold / scenario analysis and decision validation.

A decision is a JSON object:

    {
      "id": "launch", "name": "...", "description": "...",
      "profit_formula": "min(market_size * conversion_rate, capacity_units) * (price - unit_cost) - fixed_cost",
      "materiality": 15000,            # largest expected regret the decision-maker will accept
      "required_confidence": 0.8,      # optional, P(chosen action is the right side of zero)
      "variables": {
        "unit_cost": {"label": "...", "unit": "$/unit", "dist": "normal", "mean": 70, "sd": 10,
                      "min": 0, "status": "estimate", "obs_sd": 6,
                      "info": {"request": "Get firm quotes from two suppliers", "cost": 2000}},
        "conversion_rate": {"dist": "beta", "alpha": 3, "beta": 47, ...},
        "price": {"dist": "fixed", "value": 120, "status": "known"}
      }
    }

The action is binary: pursue (profit = the formula) or decline (profit = 0). Variables are
treated as independent. Everything is Monte Carlo on a fixed seed, so results are reproducible.
"""

import ast
import json
import sys
import zlib

import numpy as np
from scipy import stats

DEFAULTS = {"n_samples": 20000, "seed": 7, "required_confidence": 0.8, "grid_points": 60}
STATUSES = ("VALIDATED", "INSUFFICIENT_EVIDENCE", "BEST_AVAILABLE")

# ----------------------------------------------------------------------------- safe formula

_BINOPS = {ast.Add: np.add, ast.Sub: np.subtract, ast.Mult: np.multiply,
           ast.Div: np.divide, ast.Pow: np.power}
_FUNCS = {"min": np.minimum, "max": np.maximum}


def evaluate(expr, env):
    """Evaluate an arithmetic profit formula over scalars or numpy arrays.

    Only numbers, variable names, + - * / **, unary minus and min()/max() are allowed: the
    formula comes from an input file, so it is never handed to eval()."""
    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.BinOp) and type(n.op) in _BINOPS:
            return _BINOPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)):
            v = ev(n.operand)
            return -v if isinstance(n.op, ast.USub) else v
        if isinstance(n, ast.Constant) and type(n.value) in (int, float):
            return float(n.value)
        if isinstance(n, ast.Name):
            if n.id not in env:
                raise ValueError(f"formula uses unknown variable '{n.id}'")
            return env[n.id]
        if (isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in _FUNCS
                and len(n.args) >= 2 and not n.keywords):
            out = ev(n.args[0])
            for a in n.args[1:]:
                out = _FUNCS[n.func.id](out, ev(a))
            return out
        raise ValueError(f"unsupported syntax in profit formula: {ast.unparse(n)!r}")
    return ev(ast.parse(expr, mode="eval"))


# ----------------------------------------------------------------------------- distributions

def validate_decision(decision):
    """Reject malformed decisions at the input boundary with a readable message."""
    for key in ("id", "profit_formula", "materiality", "variables"):
        if key not in decision:
            raise ValueError(f"decision is missing '{key}'")
    if not decision["variables"]:
        raise ValueError("decision has no variables")
    if not float(decision["materiality"]) > 0:
        raise ValueError("materiality must be positive")
    for name, v in decision["variables"].items():
        d = v.get("dist")
        need = {"normal": ("mean", "sd"), "beta": ("alpha", "beta"), "fixed": ("value",)}.get(d)
        if need is None:
            raise ValueError(f"{name}: dist must be normal, beta or fixed, got {d!r}")
        for k in need:
            if not np.isfinite(float(v.get(k, np.nan))):
                raise ValueError(f"{name}: '{k}' must be a finite number")
        if d == "normal" and not v["sd"] > 0:
            raise ValueError(f"{name}: sd must be positive")
        if d == "beta" and not (v["alpha"] > 0 and v["beta"] > 0):
            raise ValueError(f"{name}: alpha and beta must be positive")
    evaluate(decision["profit_formula"], {n: 1.0 for n in decision["variables"]})


def _frozen(v):
    if v["dist"] == "normal":
        return stats.norm(v["mean"], v["sd"])
    if v["dist"] == "beta":
        return stats.beta(v["alpha"], v["beta"])
    return None


def quantile(v, q):
    """Quantile(s) of a variable, honouring optional min/max bounds (values are clipped)."""
    q = np.asarray(q, dtype=float)
    if v["dist"] == "fixed":
        return np.full(q.shape, float(v["value"]))
    x = _frozen(v).ppf(q)
    return np.clip(x, v.get("min", -np.inf), v.get("max", np.inf))


def draw(name, v, n, seed):
    """Inverse-CDF draws from a per-variable stream, so updating one variable leaves the
    others' draws untouched (common random numbers make before/after comparisons clean)."""
    u = np.random.default_rng([seed, zlib.crc32(name.encode())]).random(n)
    return quantile(v, u)


def describe(v, n=4000):
    """Mean and 90% range of a variable, for reports and information requests."""
    if v["dist"] == "fixed":
        x = float(v["value"])
        return {"mean": x, "p05": x, "p95": x}
    qs = (np.arange(n) + 0.5) / n
    return {"mean": float(quantile(v, qs).mean()), "p05": float(quantile(v, 0.05)),
            "p95": float(quantile(v, 0.95))}


# ----------------------------------------------------------------------------- analysis

def _r(x, d=2):
    return None if x is None else round(float(x), d)


def _fmt(x, unit=""):
    if abs(x) < 1:
        s = f"{x:.3f}"
    elif abs(x) < 1000:
        s = f"{x:,.1f}"
    else:
        s = f"{x:,.0f}"
    return f"{s} {unit}".strip()


def _breakeven(xs, g):
    """First value of the variable where conditional expected profit crosses zero (linear
    interpolation on the quantile grid), or None when it never does inside the grid."""
    s = np.sign(g)
    idx = np.nonzero(s[:-1] * s[1:] < 0)[0]
    if len(idx) == 0:
        return None
    i = idx[0]
    return float(xs[i] + (xs[i + 1] - xs[i]) * g[i] / (g[i] - g[i + 1]))


def analyze(decision, n_samples=None, seed=None):
    """Full evidence analysis of one decision. Returns a JSON-serialisable dict."""
    validate_decision(decision)
    cfg = {**DEFAULTS, **{k: decision[k] for k in DEFAULTS if k in decision}}
    n = int(n_samples or cfg["n_samples"])
    seed = int(seed if seed is not None else cfg["seed"])
    formula, variables = decision["profit_formula"], decision["variables"]
    materiality = float(decision["materiality"])

    samples = {k: draw(k, v, n, seed) for k, v in variables.items()}
    profit = np.broadcast_to(evaluate(formula, samples), (n,))
    ev = float(profit.mean())
    action = "pursue" if ev > 0 else "decline"
    p_profit = float((profit > 0).mean())
    confidence = p_profit if action == "pursue" else 1 - p_profit
    evpi = float(np.maximum(profit, 0).mean() - max(ev, 0))

    G = int(cfg["grid_points"])
    qs = (np.arange(G) + 0.5) / G
    rows = []
    for k, v in variables.items():
        d = describe(v)
        row = {"variable": k, "label": v.get("label", k), "unit": v.get("unit", ""),
               "status": v.get("status", "known" if v["dist"] == "fixed" else "estimate"),
               "mean": _r(d["mean"], 4), "p05": _r(d["p05"], 4), "p95": _r(d["p95"], 4)}
        if v["dist"] == "fixed":
            rows.append({**row, "evppi": 0.0, "swing_low": None, "swing_high": None, "breakeven": None,
                         "flip_probability": 0.0, "decision_critical": False, "information_gap": False,
                         "info_cost": None, "net_value": None})
            continue
        # Conditional expected profit E[profit | X = x] on a quantile grid of X, others sampled.
        xs = quantile(v, qs)
        g = np.array([np.broadcast_to(evaluate(formula, {**samples, k: x}), (n,)).mean() for x in xs])
        evppi = max(float(np.maximum(g, 0).mean() - max(g.mean(), 0)), 0.0)
        lo, hi = (float(np.broadcast_to(evaluate(formula, {**samples, k: x}), (n,)).mean())
                  for x in quantile(v, [0.1, 0.9]))
        be = _breakeven(xs, g)
        flip_p = float(((g > 0) != (ev > 0)).mean())
        info = v.get("info") or {}
        cost = info.get("cost")
        critical = flip_p >= 0.05
        gap = critical or (evppi > (cost or 0) and evppi >= 0.01 * materiality)
        rows.append({**row, "evppi": _r(evppi), "swing_low": _r(lo), "swing_high": _r(hi),
                     "breakeven": _r(be, 4), "flip_probability": _r(flip_p, 4),
                     "decision_critical": critical, "information_gap": gap,
                     "info_cost": cost, "net_value": _r(evppi - (cost or 0))})
    rows.sort(key=lambda r: -r["evppi"])

    requests = []
    for r in rows:
        v = variables[r["variable"]]
        info = v.get("info")
        if not r["information_gap"] or not info or r["net_value"] <= 0:
            continue
        side = ""
        if r["breakeven"] is not None:
            # Profit rising in X means a pursue decision is lost when X falls below breakeven.
            rising = (r["swing_high"] or 0) > (r["swing_low"] or 0)
            side = (f" The recommendation flips to {'decline' if action == 'pursue' else 'pursue'} if it is "
                    f"{'below' if rising == (action == 'pursue') else 'above'} "
                    f"{_fmt(r['breakeven'], r['unit'])}.")
        cost_txt = "an unestimated cost" if info.get("cost") is None else f"a cost of ${info['cost']:,.0f}"
        requests.append({
            "variable": r["variable"], "request": info["request"], "cost": info.get("cost"),
            "value_of_information": r["evppi"], "net_value": r["net_value"],
            "text": (f"{info['request']} to pin down {r['label']} (now {_fmt(r['mean'], r['unit'])}, "
                     f"90% range {_fmt(r['p05'], r['unit'])} to {_fmt(r['p95'], r['unit'])}). "
                     f"Expected value of knowing it: ${r['evppi']:,.0f} against {cost_txt}.{side}")})
    requests.sort(key=lambda q: -q["net_value"])
    for i, q in enumerate(requests, 1):
        q["rank"] = i
    rank = {q["variable"]: q["rank"] for q in requests}
    for r in rows:
        r["request_rank"] = rank.get(r["variable"])

    reasons = []
    req = float(cfg["required_confidence"])
    ok_conf = confidence >= req
    ok_evpi = evpi <= materiality
    reasons.append(f"P({action} is the right call) = {confidence:.0%} "
                   f"({'meets' if ok_conf else 'below'} the {req:.0%} requirement)")
    reasons.append(f"expected regret of deciding now (EVPI) = ${evpi:,.0f} "
                   f"({'within' if ok_evpi else 'above'} materiality ${materiality:,.0f})")
    if ok_conf and ok_evpi:
        status = "VALIDATED"
    elif requests:
        status = "INSUFFICIENT_EVIDENCE"
        reasons.append(f"worth obtaining first: {requests[0]['variable']}")
    else:
        status = "BEST_AVAILABLE"
        reasons.append("no available information is worth its cost; act on expected profit")

    # Scenario comparison: every uncertain variable at its unfavourable P10 / median / favourable P90.
    direction = {r["variable"]: (1 if (r["swing_high"] or 0) >= (r["swing_low"] or 0) else -1)
                 for r in rows if r["swing_low"] is not None}
    scen = {}
    for nm, q in (("pessimistic", 0.1), ("base", 0.5), ("optimistic", 0.9)):
        env = {k: float(quantile(v, q if direction.get(k, 1) > 0 else 1 - q))
               for k, v in variables.items()}
        scen[nm] = _r(evaluate(formula, env))

    return {
        "decision_id": decision["id"], "name": decision.get("name", decision["id"]),
        "n_samples": n, "seed": seed,
        "recommendation": {"action": action, "expected_profit": _r(ev), "p_profitable": _r(p_profit, 4),
                           "profit_p05": _r(np.quantile(profit, 0.05)), "profit_p50": _r(np.quantile(profit, 0.5)),
                           "profit_p95": _r(np.quantile(profit, 0.95))},
        "validation": {"status": status, "confidence": _r(confidence, 4), "required_confidence": req,
                       "evpi": _r(evpi), "materiality": materiality, "reasons": reasons},
        "information_gaps": [r["variable"] for r in rows if r["information_gap"]],
        "decision_critical": [r["variable"] for r in rows if r["decision_critical"]],
        "information_requests": requests,
        "variables": rows,
        "scenarios": scen,
    }


# ----------------------------------------------------------------------------- reporting

def report(a):
    """Short human-readable summary of an analysis."""
    rec, val = a["recommendation"], a["validation"]
    lines = [f"{a['name']}",
             f"  Recommendation: {rec['action'].upper()}  (expected profit ${rec['expected_profit']:,.0f}, "
             f"P(profit>0) {rec['p_profitable']:.0%}, 90% range ${rec['profit_p05']:,.0f} to ${rec['profit_p95']:,.0f})",
             f"  Validation: {val['status']}"]
    lines += [f"    - {x}" for x in val["reasons"]]
    s = a["scenarios"]
    lines.append(f"  Scenarios: pessimistic ${s['pessimistic']:,.0f} | base ${s['base']:,.0f} | "
                 f"optimistic ${s['optimistic']:,.0f}")
    lines.append("  Sensitivity (value of perfect information per variable):")
    for r in a["variables"]:
        if r["swing_low"] is None:
            continue
        flag = " CRITICAL" if r["decision_critical"] else (" gap" if r["information_gap"] else "")
        be = "" if r["breakeven"] is None else f", breakeven {_fmt(r['breakeven'], r['unit'])}"
        lines.append(f"    {r['variable']:<18} EVPPI ${r['evppi']:>9,.0f}  swing ${r['swing_low']:>10,.0f} .. "
                     f"${r['swing_high']:>10,.0f}  P(flip) {r['flip_probability']:.0%}{be}{flag}")
    if a["information_requests"]:
        lines.append("  Information requests (ranked by value minus cost):")
        lines += [f"    {q['rank']}. {q['text']}" for q in a["information_requests"]]
    else:
        lines.append("  Information requests: none worth their cost.")
    return "\n".join(lines)


def load_decision(path):
    with open(path, encoding="utf-8") as f:
        obj = json.load(f)
    return obj.get("decision", obj)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python evidence.py <decision.json | sample_input.json>")
    res = analyze(load_decision(sys.argv[1]))
    print(report(res))
