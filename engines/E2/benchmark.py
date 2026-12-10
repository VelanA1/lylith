"""Benchmark: small-data methods vs conventional baselines at n = 5, 10, 20, 50.

Each replication draws a fresh "true world" (data/generate_data.py), a training sample
of size n, and a separate held-out test set from the same world. Every method is
scored on the test set only. Two tracks:

* replicated: many random worlds, in a "typical" and a "shifted" (prior-hostile) scenario;
* fixed: the committed CSVs in data/, nested training subsets of the first n rows.

Usage:
    python benchmark.py                    # full run (200 reps), writes results/
    python benchmark.py --reps 20 --out /tmp/x
    python benchmark.py --update-readme    # also refresh the table embedded in README.md

Metrics (lower is better unless noted):
    crps      continuous ranked probability score (cost on log scale, duration in days)
    logscore  mean log predictive density on test data (higher is better)
    coverage  share of test outcomes inside the 90% interval (target 0.90)
    width     cost: median q95/q05 ratio; duration: median 90% width in days;
              response: mean 90% width of the segment-rate interval
    mae       cost: $ error of the predictive median; duration: days; response: |rate - true rate|
    logloss / brier   response: scored on held-out customers
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
from scipy import stats

import inference as inf
from data import generate_data as gd
from prediction import (DEFAULT_COST_PRIOR, DEFAULT_DURATION_PRIOR, DEFAULT_RESPONSE_PRIOR,
                        assess_cost, assess_duration, assess_rate, cost_inflation, design_matrix)

HERE = Path(__file__).resolve().parent
SIZES = [5, 10, 20, 50]
SCENARIOS = ["typical", "shifted"]
N_TEST_ORDERS = 300
N_TEST_CUSTOMERS = 2000
S_DRAWS = 1000
LEVEL = 0.90
QLO, QHI = (1 - LEVEL) / 2, 1 - (1 - LEVEL) / 2

ADVANCED = {"cost": "bayes_regression", "duration": "bayes_censored_weibull", "response": "partial_pooling"}
PRIMARY = {"cost": "crps", "duration": "crps", "response": "logloss"}


def crps_from_samples(draws: np.ndarray, y: np.ndarray) -> np.ndarray:
    """CRPS = E|X - y| - 0.5 E|X - X'|, from Monte Carlo draws. draws: (S,) or (S, m)."""
    if draws.ndim == 1:
        draws = draws[:, None]
    S = draws.shape[0]
    t1 = np.mean(np.abs(draws - y[None, :]), axis=0)
    xs = np.sort(draws, axis=0)
    i = np.arange(1, S + 1)[:, None]
    t2 = 2.0 * np.sum((2 * i - S - 1) * xs, axis=0) / S**2
    return t1 - 0.5 * t2


# --- per-task evaluation ------------------------------------------------------


def eval_log_cost(pred, ly: np.ndarray, y: np.ndarray, rng) -> dict:
    """Score a predictive for log cost (Student t or normal mixture; both share the interface)."""
    pred.log_scale_target = False
    lo, med, hi = pred.quantile([QLO, 0.5, QHI])
    return {"crps": float(np.mean(crps_from_samples(pred.sample(rng, S_DRAWS), ly))),
            "logscore": float(np.mean(pred.logpdf(ly))),
            "coverage": float(np.mean((ly >= lo) & (ly <= hi))),
            "width": float(np.median(np.exp(hi - lo))),
            "mae": float(np.mean(np.abs(np.exp(med) - y)))}


def eval_cost(train, test, rng) -> list[dict]:
    X = design_matrix(train["weight_kg"], train["distance_km"])
    Xt = design_matrix(test["weight_kg"], test["distance_km"])
    y, yt = np.log(train["cost_usd"]), test["cost_usd"]
    out = []
    bayes = inf.fit_bayes_linear(X, y, DEFAULT_COST_PRIOR)
    m = eval_log_cost(bayes.predictive(Xt), np.log(yt), yt, rng)
    ref = bayes.predictive(np.array([[1.0, 0.0, 0.0]]))  # the typical 5 kg / 300 km order
    verdict = assess_cost(len(y), bayes.prior_dominance(), float(cost_inflation(bayes, ref, LEVEL)[0]))
    out.append(dict(method=ADVANCED["cost"], available=1, status=verdict.to_json()["status"], **m))
    ols = inf.fit_ols(X, y)
    out.append(dict(method="ols_t_interval", available=1, **eval_log_cost(ols.predictive(Xt), np.log(yt), yt, rng))
               if ols else dict(method="ols_t_interval", available=0))
    return out


def _dur_metrics(draws, logpdf, lo, hi, med, T):
    return {"crps": float(np.mean(crps_from_samples(draws, T))), "logscore": float(np.mean(logpdf)),
            "coverage": float(np.mean((T >= lo) & (T <= hi))), "width": float(hi - lo),
            "mae": float(np.mean(np.abs(T - med)))}


def eval_duration(train, test, rng) -> list[dict]:
    t, ev, T = train["duration_days"], train["delivered"], test["duration_days"]
    out = []
    post = inf.fit_weibull_censored(t, ev, DEFAULT_DURATION_PRIOR)
    draws = post.sample(rng, S_DRAWS * 4)
    lo, med, hi = np.quantile(draws, [QLO, 0.5, QHI])
    verdict = assess_duration(len(t), int(ev.sum()), post.prior_dominance())
    out.append(dict(method=ADVANCED["duration"], available=1, status=verdict.to_json()["status"],
                    **_dur_metrics(draws, post.logpdf(T, rng), lo, hi, med, T)))
    mle = inf.fit_weibull_mle(t, ev)
    if mle:
        lo, med, hi = mle.quantile([QLO, 0.5, QHI])
        out.append(dict(method="weibull_mle_plugin", available=1,
                        **_dur_metrics(mle.sample(rng, S_DRAWS * 4), mle.logpdf(T), lo, hi, med, T)))
    else:
        out.append(dict(method="weibull_mle_plugin", available=0))
    cc = inf.fit_complete_case(t, ev)
    if cc:
        p = cc.predictive
        lo, med, hi = (float(v) for v in p.quantile([QLO, 0.5, QHI])[:, 0])
        out.append(dict(method="complete_case_normal", available=1,
                        **_dur_metrics(p.sample(rng, S_DRAWS * 4)[:, 0], p.logpdf(T), lo, hi, med, T)))
    else:
        out.append(dict(method="complete_case_normal", available=0))
    return out


def _resp_metrics(rate, lo, hi, true_p, test, has_interval):
    q = rate[test["segment_idx"]]
    yv = test["responded"].astype(float)
    m = {"logloss": float(-np.mean(yv * np.log(q) + (1 - yv) * np.log(1 - q))),
         "brier": float(np.mean((q - yv) ** 2)),
         "mae": float(np.sum(gd.SEGMENT_SHARE * np.abs(rate - true_p)))}
    if has_interval.any():
        m["coverage"] = float(np.mean(((true_p >= lo) & (true_p <= hi))[has_interval]))
        m["width"] = float(np.mean((hi - lo)[has_interval]))
    return m


def eval_response(train, test, world, rng) -> list[dict]:
    succ, trials = gd.counts_by_segment(train)
    true_p = np.array([world["segment_rates"][s] for s in gd.SEGMENTS])
    J = len(true_p)
    out = []
    post = inf.fit_partial_pooling(succ, trials, DEFAULT_RESPONSE_PRIOR)
    rate = np.array([post.mean(j) for j in range(J)])
    qs = np.array([np.quantile(post.sample_rate(j, rng, S_DRAWS), [QLO, QHI]) for j in range(J)])
    statuses = [assess_rate(trials[j], trials.sum(), *qs[j]).to_json()["status"] for j in range(J)]
    worst = max(statuses, key=["reliable", "limited", "insufficient"].index)
    # Verdicts are per segment, so keep per-segment evidence for flag validation.
    segs = [{"status": statuses[j], "abs_err": float(abs(rate[j] - true_p[j])),
             "covered": bool(qs[j, 0] <= true_p[j] <= qs[j, 1])} for j in range(J)]
    out.append(dict(method=ADVANCED["response"], available=1, status=worst, segments=segs,
                    **_resp_metrics(rate, qs[:, 0], qs[:, 1], true_p, test, np.ones(J, bool))))
    lo, hi = inf.wald_interval(succ, trials)
    out.append(dict(method="no_pooling_wald", available=1,
                    **_resp_metrics(inf.no_pooling_rates(succ, trials), lo, hi, true_p, test, trials > 0)))
    pooled = inf.complete_pooling_rate(succ, trials)
    plo, phi = inf.wald_interval([succ.sum()], [trials.sum()])
    out.append(dict(method="complete_pooling_wald", available=1,
                    **_resp_metrics(np.full(J, pooled), np.full(J, plo[0]), np.full(J, phi[0]),
                                    true_p, test, np.ones(J, bool))))
    return out


# --- runs ----------------------------------------------------------------------


def run_replicated(reps: int, seed: int, sizes=SIZES, scenarios=SCENARIOS) -> list[dict]:
    rows = []
    for si, scen in enumerate(scenarios):
        for rep in range(reps):
            wrng = np.random.default_rng([seed, si, rep])
            world = gd.draw_world(wrng, scen)
            test_orders = gd.draw_orders(wrng, world, N_TEST_ORDERS, censor=False)
            test_cust = gd.draw_customers(wrng, world, N_TEST_CUSTOMERS)
            for n in sizes:
                trng = np.random.default_rng([seed, si, rep, n])
                orders = gd.draw_orders(trng, world, n, censor=True)
                cust = gd.draw_customers(trng, world, n)
                erng = np.random.default_rng([seed, si, rep, n, 1])
                for task, res in (("cost", eval_cost(orders, test_orders, erng)),
                                  ("duration", eval_duration(orders, test_orders, erng)),
                                  ("response", eval_response(cust, test_cust, world, erng))):
                    for r in res:
                        rows.append(dict(track="replicated", scenario=scen, n=n, rep=rep, task=task, **r))
    return rows


def _orders_from_csv(path):
    recs = gd.read_orders(path)
    return {k: np.array([r[k] for r in recs]) for k in ("weight_kg", "distance_km", "cost_usd",
                                                        "duration_days", "delivered")}


def _customers_from_csv(path):
    recs = gd.read_customers(path)
    return {"segment_idx": np.array([gd.SEGMENTS.index(r["segment"]) for r in recs]),
            "responded": np.array([r["responded"] for r in recs])}


def run_fixed(seed: int, sizes=SIZES) -> list[dict]:
    d = HERE / "data"
    world = json.loads((d / "ground_truth.json").read_text(encoding="utf-8"))
    tr, te = _orders_from_csv(d / "orders_train.csv"), _orders_from_csv(d / "orders_test.csv")
    ctr, cte = _customers_from_csv(d / "responses_train.csv"), _customers_from_csv(d / "responses_test.csv")
    rows = []
    for n in sizes:
        sub = {k: v[:n] for k, v in tr.items()}
        csub = {k: v[:n] for k, v in ctr.items()}
        rng = np.random.default_rng([seed, 99, n])
        for task, res in (("cost", eval_cost(sub, te, rng)), ("duration", eval_duration(sub, te, rng)),
                          ("response", eval_response(csub, cte, world, rng))):
            for r in res:
                rows.append(dict(track="fixed", scenario="fixed_csv", n=n, rep=0, task=task, **r))
    return rows


# --- summaries ------------------------------------------------------------------

METRICS = ["crps", "logscore", "coverage", "width", "mae", "logloss", "brier"]


def summarize(rows: list[dict]) -> list[dict]:
    keys = sorted({(r["track"], r["scenario"], r["task"], r["n"], r["method"]) for r in rows},
                  key=lambda k: (k[0] != "replicated", k[1], k[2], k[3], k[4] != ADVANCED[k[2]], k[4]))
    out = []
    for track, scen, task, n, method in keys:
        sel = [r for r in rows if (r["track"], r["scenario"], r["task"], r["n"], r["method"]) ==
               (track, scen, task, n, method)]
        ok = [r for r in sel if r["available"]]
        s = {"track": track, "scenario": scen, "task": task, "n": n, "method": method,
             "reps": len(sel), "available": len(ok)}
        for m in METRICS:
            vals = [r[m] for r in ok if r.get(m) is not None and np.isfinite(r[m])]
            if vals:
                s[m] = float(np.median(vals)) if m == "width" else float(np.mean(vals))
        prim = PRIMARY[task]
        if method != ADVANCED[task]:
            adv = {r["rep"]: r[prim] for r in rows if (r["track"], r["scenario"], r["task"], r["n"],
                   r["method"]) == (track, scen, task, n, ADVANCED[task])}
            pairs = [(adv[r["rep"]], r[prim]) for r in ok if r["rep"] in adv]
            if pairs:
                a, b = np.array(pairs).T
                s["advanced_win_rate"] = float(np.mean(a < b))
                s["paired_reps"] = len(pairs)
        else:
            for st in ("reliable", "limited", "insufficient"):
                s[f"share_{st}"] = float(np.mean([r["status"] == st for r in ok])) if ok else None
        out.append(s)
    return out


def flag_validation(rows: list[dict]) -> list[dict]:
    """Does the reliability verdict track actual error? The advanced method's mean error
    and coverage, split by the verdict it gave, pooled over all n. Cost and duration use
    the replication's CRPS; response uses each segment's |estimated - true rate|."""
    out = []
    for scen in SCENARIOS:
        for task in ("cost", "duration", "response"):
            sel = [r for r in rows if r["track"] == "replicated" and r["scenario"] == scen
                   and r["task"] == task and r["method"] == ADVANCED[task]]
            if not sel:
                continue
            if task == "response":
                units = [dict(s, n=r["n"]) for r in sel for s in r["segments"]]
                metric, err, cov = "rate_abs_error", "abs_err", "covered"
            else:
                units = sel
                metric, err, cov = "crps", "crps", "coverage"
            for st in ("reliable", "limited", "insufficient"):
                u = [x for x in units if x["status"] == st]
                out.append({"scenario": scen, "task": task, "status": st, "count": len(u), "metric": metric,
                            "mean_error": float(np.mean([x[err] for x in u])) if u else None,
                            "mean_coverage": float(np.mean([x[cov] for x in u])) if u else None,
                            "n_values": sorted({x["n"] for x in u})})
    return out


def _f(x, nd=3):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "-"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def to_markdown(summary: list[dict], flags: list[dict], meta: dict) -> str:
    L = [f"Settings: {meta['reps']} replications per scenario and n, seed {meta['seed']}, "
         f"{N_TEST_ORDERS} held-out orders and {N_TEST_CUSTOMERS} held-out customers per replication, "
         f"{int(LEVEL * 100)}% intervals. Means over replications (width: median). "
         "`win` = share of paired replications where the advanced method beats that baseline on the primary "
         "metric (CRPS for cost and duration, log loss for response).", ""]
    cols = {"cost": ["crps", "logscore", "coverage", "width", "mae"],
            "duration": ["crps", "logscore", "coverage", "width", "mae"],
            "response": ["logloss", "brier", "coverage", "width", "mae"]}
    titles = {"cost": "Fulfillment cost (CRPS and log score on log-cost; width = q95/q05 ratio; MAE in $)",
              "duration": "Fulfillment duration in days (training data right-censored)",
              "response": "Customer response rate by segment (6 segments)"}
    for track, scen in [("replicated", s) for s in SCENARIOS] + [("fixed", "fixed_csv")]:
        label = {"typical": "Replicated, typical worlds", "shifted": "Replicated, shifted worlds (priors off-target)",
                 "fixed_csv": "Fixed dataset (data/*.csv, single run)"}[scen]
        L.append(f"#### {label}")
        L.append("")
        for task in ("cost", "duration", "response"):
            rows = [s for s in summary if s["track"] == track and s["scenario"] == scen and s["task"] == task]
            if not rows:
                continue
            L.append(f"**{titles[task]}**")
            L.append("")
            hdr = ["n", "method", "avail"] + cols[task] + ["win"]
            L.append("| " + " | ".join(hdr) + " |")
            L.append("|" + "---|" * len(hdr))
            for s in rows:
                win = _f(s.get("advanced_win_rate"), 2) if "advanced_win_rate" in s else ""
                L.append("| " + " | ".join([str(s["n"]), s["method"], f"{s['available']}/{s['reps']}"]
                                           + [_f(s.get(c)) for c in cols[task]] + [win]) + " |")
            L.append("")
    L.append("#### Reliability verdicts vs actual error (advanced methods, replicated tracks, all n pooled)")
    L.append("")
    L.append("Cost and duration: one verdict per replication (typical-order query), error = CRPS. "
             "Response: one verdict per segment, error = |estimated - true rate|.")
    L.append("")
    L.append("| scenario | task | verdict | count | mean error | mean coverage | n values |")
    L.append("|---|---|---|---|---|---|---|")
    for f in flags:
        L.append(f"| {f['scenario']} | {f['task']} | {f['status']} | {f['count']} | {_f(f['mean_error'])} | "
                 f"{_f(f['mean_coverage'])} | {','.join(map(str, f['n_values'])) or '-'} |")
    L.append("")
    return "\n".join(L)


def write_outputs(out_dir: Path, rows, summary, flags, md, meta):
    out_dir.mkdir(parents=True, exist_ok=True)
    fields = ["track", "scenario", "n", "rep", "task", "method", "available", "status"] + METRICS
    with (out_dir / "benchmark_runs.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})
    sfields = ["track", "scenario", "task", "n", "method", "reps", "available"] + METRICS + [
        "advanced_win_rate", "paired_reps", "share_reliable", "share_limited", "share_insufficient"]
    with (out_dir / "benchmark_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=sfields)
        w.writeheader()
        for s in summary:
            w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in s.items()})
    (out_dir / "benchmark_summary.json").write_text(
        json.dumps({"meta": meta, "summary": summary, "reliability_validation": flags}, indent=2) + "\n",
        encoding="utf-8")
    (out_dir / "summary.md").write_text(md, encoding="utf-8")


START, END = "<!-- BENCHMARK:START -->", "<!-- BENCHMARK:END -->"


def embed_in_readme(readme: Path, md: str):
    text = readme.read_text(encoding="utf-8")
    a, b = text.index(START) + len(START), text.index(END)
    readme.write_text(text[:a] + "\n" + md + text[b:], encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser(description="E2 benchmark: advanced small-data methods vs baselines")
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20261206)
    ap.add_argument("--out", default=str(HERE / "results"))
    ap.add_argument("--update-readme", action="store_true")
    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    rows = run_replicated(args.reps, args.seed) + run_fixed(args.seed)
    summary = summarize(rows)
    flags = flag_validation(rows)
    meta = {"reps": args.reps, "seed": args.seed, "sizes": SIZES, "scenarios": SCENARIOS,
            "test_orders": N_TEST_ORDERS, "test_customers": N_TEST_CUSTOMERS, "interval": LEVEL}
    md = to_markdown(summary, flags, meta)
    write_outputs(Path(args.out), rows, summary, flags, md, meta)
    if args.update_readme:
        embed_in_readme(HERE / "README.md", md)
    print(md)
    print(f"benchmark finished: {len(rows)} method evaluations in {time.perf_counter() - t0:.1f}s -> {args.out}")


if __name__ == "__main__":
    main()
