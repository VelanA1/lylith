"""Prediction engine: turns a small history of orders and offers into predictive distributions.

Usage:
    python prediction.py sample_input.json --output sample_output.json

For each queried order it predicts fulfillment cost and duration; for each queried
customer segment it predicts the response rate. Every prediction carries:

* a predictive distribution (mean, quantiles, histogram from Monte Carlo draws),
* an uncertainty interval at the requested level,
* the conventional baseline's answer for the same question, side by side,
* a reliability verdict ("reliable", "limited", "insufficient") with the reasons.

The verdict is how the engine says "the data cannot support this conclusion yet".
It never silently returns a confident number from five rows.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

import inference as inf

# Feature reference points: features are log ratios to a typical order, so the cost
# intercept means "log cost of a 5 kg parcel shipped 300 km". Fixed constants, not data
# means, so that the prior keeps the same meaning whatever the sample.
REF_WEIGHT_KG = 5.0
REF_DISTANCE_KM = 300.0
FEATURES = ["intercept", "log_weight", "log_distance"]

DEFAULT_COST_PRIOR = inf.RegressionPrior(
    m0=np.array([2.4, 0.5, 0.25]),  # ~ $11 typical order, sub-linear in weight and distance
    coef_sd=np.array([0.6, 0.3, 0.2]),
    sigma_guess=0.35,
)
DEFAULT_DURATION_PRIOR = inf.WeibullPrior()
DEFAULT_RESPONSE_PRIOR = inf.PoolingPrior()

QUANTILES = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]

# Reliability thresholds. Each rule names the evidence it looks at.
RULES = {
    "min_orders": 3,  # below this, cost and duration are prior guesses
    "min_events": 3,  # completed deliveries needed before duration is data-driven
    # posterior var / prior var for the least-informed parameter: above 0.25 the prior
    # still supplies over a quarter of the precision, above 0.5 it supplies most of it
    "prior_dominance_limited": 0.25,
    "prior_dominance_insufficient": 0.5,
    # Interval width / width if the parameters were known exactly. Measures what the
    # data have not yet pinned down, not the irreducible order-to-order cost noise.
    "cost_inflation_limited": 1.25,
    "cost_inflation_insufficient": 1.6,
    "censored_fraction_limited": 0.5,
    "extrapolation_log_units": 0.5,  # query beyond observed feature range
    "min_total_offers": 10,
    "rate_width_limited": 0.20,  # width of the response-rate interval
    "rate_width_insufficient": 0.35,
}

_LEVEL = {"reliable": 0, "limited": 1, "insufficient": 2}


def design_matrix(weight_kg, distance_km) -> np.ndarray:
    w = np.asarray(weight_kg, float)
    d = np.asarray(distance_km, float)
    if np.any(w <= 0) or np.any(d <= 0):
        raise ValueError("weight_kg and distance_km must be positive")
    return np.column_stack([np.ones_like(w), np.log(w / REF_WEIGHT_KG), np.log(d / REF_DISTANCE_KM)])


class Verdict:
    """Accumulates reasons; the status is the worst level raised."""

    def __init__(self):
        self.level = 0
        self.reasons: list[str] = []

    def raise_(self, level: str, reason: str):
        self.level = max(self.level, _LEVEL[level])
        self.reasons.append(f"[{level}] {reason}")

    def to_json(self):
        status = [k for k, v in _LEVEL.items() if v == self.level][0]
        return {"status": status, "reasons": self.reasons}


# --- reliability rules (shared with benchmark.py) ---------------------------


def cost_inflation(fit: inf.BayesLinearFit, pred, level: float) -> np.ndarray:
    """Predictive interval width (log scale) relative to the width with parameters known exactly."""
    a = (1 - level) / 2
    lo, hi = np.log(pred.quantile([a, 1 - a]))
    known = 2 * stats.norm.ppf(1 - a) * np.sqrt(fit.noise_var_mean())
    return (hi - lo) / known


def assess_cost(n: int, dominance: float, inflation: float, extrapolation: float = 0.0) -> Verdict:
    v = Verdict()
    if n < RULES["min_orders"]:
        v.raise_("insufficient", f"only {n} historical orders; the cost prediction is essentially the prior")
    if dominance > RULES["prior_dominance_insufficient"]:
        v.raise_("insufficient", f"posterior/prior variance ratio {dominance:.2f}: data barely constrain a cost driver")
    elif dominance > RULES["prior_dominance_limited"]:
        v.raise_("limited", f"posterior/prior variance ratio {dominance:.2f}: a cost driver still leans on the prior")
    if inflation > RULES["cost_inflation_insufficient"]:
        v.raise_("insufficient", f"parameter uncertainty widens the interval {inflation:.2f}x beyond the noise floor")
    elif inflation > RULES["cost_inflation_limited"]:
        v.raise_("limited", f"parameter uncertainty widens the interval {inflation:.2f}x beyond the noise floor")
    if extrapolation > RULES["extrapolation_log_units"]:
        v.raise_("limited", f"query lies {extrapolation:.2f} log-units outside the observed weight/distance range")
    return v


def assess_duration(n: int, events: int, dominance: float) -> Verdict:
    v = Verdict()
    if events < RULES["min_events"]:
        v.raise_("insufficient", f"only {events} completed deliveries; duration is driven by the prior")
    if n and (n - events) / n > RULES["censored_fraction_limited"]:
        v.raise_("limited", f"{n - events} of {n} orders still open (censored); tail estimates are uncertain")
    if dominance > RULES["prior_dominance_insufficient"]:
        v.raise_("insufficient", f"posterior/prior variance ratio {dominance:.2f} for a Weibull parameter")
    elif dominance > RULES["prior_dominance_limited"]:
        v.raise_("limited", f"posterior/prior variance ratio {dominance:.2f} for a Weibull parameter")
    return v


def assess_rate(segment_trials: float, total_trials: float, lo: float, hi: float) -> Verdict:
    v = Verdict()
    if total_trials < RULES["min_total_offers"]:
        v.raise_("insufficient", f"only {int(total_trials)} offers observed across all segments")
    if segment_trials == 0:
        v.raise_("limited", "no offers observed in this segment; estimate is the pooled population rate")
    width = hi - lo
    if width > RULES["rate_width_insufficient"]:
        v.raise_("insufficient", f"90% interval for the rate is {width:.2f} wide")
    elif width > RULES["rate_width_limited"]:
        v.raise_("limited", f"90% interval for the rate is {width:.2f} wide")
    return v


# --- output helpers ----------------------------------------------------------


def _r(x, nd=4):
    if isinstance(x, (list, tuple, np.ndarray)):
        return [_r(v, nd) for v in x]
    x = float(x)
    return None if not np.isfinite(x) else round(x, nd)


def summarize_draws(draws: np.ndarray, level: float, bins: int = 20) -> dict:
    a = (1 - level) / 2
    lo, hi = np.quantile(draws, [0.005, 0.995])
    counts, edges = np.histogram(np.clip(draws, lo, hi), bins=bins, range=(lo, hi))
    return {
        "mean": _r(draws.mean()),
        "sd": _r(draws.std()),
        "quantiles": {f"q{int(round(q * 100)):02d}": _r(np.quantile(draws, q)) for q in QUANTILES},
        "interval": {"level": level, "lower": _r(np.quantile(draws, a)), "upper": _r(np.quantile(draws, 1 - a))},
        "histogram": {"edges": _r(edges, 3), "probabilities": _r(counts / counts.sum())},
    }


def _t_interval(pred: inf.StudentTPredictive, level: float) -> dict:
    a = (1 - level) / 2
    q = pred.quantile([a, 0.5, 1 - a])[:, 0]
    return {"median": _r(q[1]), "interval": {"level": level, "lower": _r(q[0]), "upper": _r(q[2])}}


# --- engine ------------------------------------------------------------------


class Engine:
    def __init__(self, cost_prior=None, duration_prior=None, response_prior=None,
                 draws: int = 4000, level: float = 0.9, seed: int = 0):
        self.cost_prior = cost_prior or DEFAULT_COST_PRIOR
        self.duration_prior = duration_prior or DEFAULT_DURATION_PRIOR
        self.response_prior = response_prior or DEFAULT_RESPONSE_PRIOR
        self.draws = draws
        self.level = level
        self.seed = seed

    @classmethod
    def from_config(cls, cfg: dict) -> "Engine":
        p = cfg.get("priors", {})
        cost = DEFAULT_COST_PRIOR
        if "cost" in p:
            c = p["cost"]
            cost = inf.RegressionPrior(np.array(c["coef_mean"], float), np.array(c["coef_sd"], float),
                                float(c.get("sigma_guess", 0.35)), float(c.get("a0", 3.0)))
        dur = inf.WeibullPrior(**p["duration"]) if "duration" in p else DEFAULT_DURATION_PRIOR
        resp = inf.PoolingPrior(**p["response"]) if "response" in p else DEFAULT_RESPONSE_PRIOR
        return cls(cost, dur, resp, int(cfg.get("monte_carlo_draws", 4000)),
                   float(cfg.get("interval", 0.9)), int(cfg.get("seed", 0)))

    def predict(self, payload: dict) -> dict:
        rng = np.random.default_rng(self.seed)
        hist = payload.get("history", {})
        queries = payload.get("queries", {})
        orders = hist.get("orders", [])
        out = {
            "engine": "E2 small-data engine",
            "settings": {"seed": self.seed, "monte_carlo_draws": self.draws, "interval": self.level},
            "data_summary": {},
            "orders": [],
            "segments": [],
        }
        if queries.get("orders"):
            out["orders"] = self._predict_orders(orders, queries["orders"], rng, out["data_summary"])
        if queries.get("segments") is not None:
            out["segments"] = self._predict_segments(hist.get("responses", []), queries, rng,
                                                     out["data_summary"])
        return out

    # -- orders: cost and duration
    def _predict_orders(self, orders, qorders, rng, summary):
        level = self.level
        if orders:
            X = design_matrix([o["weight_kg"] for o in orders], [o["distance_km"] for o in orders])
            cost_rows = [i for i, o in enumerate(orders) if o.get("cost_usd") is not None]
            Xc = X[cost_rows]
            yc = np.log([orders[i]["cost_usd"] for i in cost_rows])
            t = np.array([o["duration_days"] for o in orders if o.get("duration_days") is not None], float)
            ev = np.array([bool(o.get("delivered", True)) for o in orders if o.get("duration_days") is not None])
        else:
            Xc, yc, t, ev = np.empty((0, 3)), np.empty(0), np.empty(0), np.empty(0, bool)
        summary.update({"orders_observed": len(orders), "orders_with_cost": int(len(yc)),
                        "durations_observed": int(len(t)), "deliveries_completed": int(ev.sum()),
                        "deliveries_censored": int(len(t) - ev.sum())})

        bayes = inf.fit_bayes_linear(Xc, yc, self.cost_prior)
        ols = inf.fit_ols(Xc, yc)
        wpost = inf.fit_weibull_censored(t, ev, self.duration_prior) if len(t) else None
        cc = inf.fit_complete_case(t, ev) if len(t) else None
        dom = bayes.prior_dominance()

        Xq = design_matrix([q["weight_kg"] for q in qorders], [q["distance_km"] for q in qorders])
        cost_pred = bayes.predictive(Xq)
        cost_draws = cost_pred.sample(rng, self.draws)
        inflation = cost_inflation(bayes, cost_pred, level)
        dur_draws = wpost.sample(rng, self.draws) if wpost else None

        results = []
        for i, q in enumerate(qorders):
            extrap = 0.0
            if len(Xc):
                lo, hi = Xc[:, 1:].min(0), Xc[:, 1:].max(0)
                extrap = float(np.max(np.maximum(lo - Xq[i, 1:], Xq[i, 1:] - hi)).clip(0))
            cost = summarize_draws(cost_draws[:, i], level)
            cost["method"] = "Bayesian regression on log cost (normal coefficient prior, inverse-gamma noise), Monte Carlo predictive"
            cost["reliability"] = assess_cost(len(yc), dom, float(inflation[i]), extrap).to_json()
            cost["conventional"] = (dict(method="OLS on log cost, classical t prediction interval",
                                         **_t_interval(ols.predictive(Xq[i:i + 1]), level))
                                    if ols else {"method": "OLS", "available": False,
                                                 "reason": f"needs more than {Xq.shape[1]} orders"})
            res = {"query_id": q.get("query_id", str(i)), "cost_usd": cost}

            if wpost is not None:
                dur = summarize_draws(dur_draws, level)
                dur["method"] = "Bayesian Weibull with right-censoring (grid posterior), Monte Carlo predictive"
                if q.get("promised_days") is not None:
                    dur["prob_within_promised"] = _r(np.mean(dur_draws <= float(q["promised_days"])))
                dur["reliability"] = assess_duration(len(t), int(ev.sum()), wpost.prior_dominance()).to_json()
                dur["conventional"] = (dict(method="Mean of completed orders only, t prediction interval",
                                            n_used=cc.n_used, **_t_interval(cc.predictive, level))
                                       if cc else {"method": "complete-case normal", "available": False,
                                                   "reason": "fewer than 2 completed deliveries"})
                res["duration_days"] = dur
            results.append(res)
        return results

    # -- segments: response rates
    def _predict_segments(self, responses, queries, rng, summary):
        level, a = self.level, (1 - self.level) / 2
        names = [r["segment"] for r in responses]
        y = np.array([r["responses"] for r in responses], float)
        n = np.array([r["offers"] for r in responses], float)
        post = inf.fit_partial_pooling(y, n, self.response_prior, names)
        raw = inf.no_pooling_rates(y, n) if len(n) else np.empty(0)
        wl, wh = inf.wald_interval(y, n)
        summary.update({"segments_observed": len(names), "offers_observed": int(n.sum()),
                        "responses_observed": int(y.sum())})
        planned = queries.get("planned_offers", {})
        out = []
        for seg in queries["segments"]:
            j = names.index(seg) if seg in names else None
            rates = post.sample_rate(j, rng, self.draws)
            lo, hi = np.quantile(rates, [a, 1 - a])
            seg_n = float(n[j]) if j is not None else 0.0
            res = {
                "segment": seg,
                "observed": {"offers": int(seg_n), "responses": int(y[j]) if j is not None else 0},
                "response_rate": dict(summarize_draws(rates, level),
                                      method="Hierarchical beta-binomial partial pooling (grid posterior)"),
                "pooling_weight": _r(post.shrinkage(j)) if j is not None else 1.0,
            }
            res["response_rate"]["reliability"] = assess_rate(seg_n, n.sum(), lo, hi).to_json()
            if j is not None:
                res["response_rate"]["conventional"] = {
                    "method": "Raw segment proportion (no pooling), Wald interval",
                    "estimate": _r(y[j] / n[j]) if n[j] else None,
                    "interval": {"level": level, "lower": _r(wl[j]), "upper": _r(wh[j])},
                }
            else:
                res["response_rate"]["conventional"] = {"method": "Raw segment proportion", "available": False,
                                                        "reason": "segment has no observations"}
            if seg in planned:
                m = int(planned[seg])
                counts = rng.binomial(m, rates)
                res["planned_offers"] = m
                res["expected_responses"] = summarize_draws(counts.astype(float), level, bins=min(20, m + 1))
            out.append(res)
        return out


def predict_file(path_in: str | Path) -> dict:
    payload = json.loads(Path(path_in).read_text(encoding="utf-8"))
    return Engine.from_config(payload.get("config", {})).predict(payload)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("input", help="input JSON (see sample_input.json)")
    ap.add_argument("--output", "-o", help="write JSON here instead of stdout")
    args = ap.parse_args(argv)
    text = json.dumps(predict_file(args.input), indent=2) + "\n"
    if args.output:
        Path(args.output).write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()
