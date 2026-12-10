"""Synthetic fulfillment data with known ground truth.

The generative process ("world") is deliberately NOT the same as the engine's priors:
each benchmark replication draws its own true parameters, and the engine only gets
weakly informative, slightly off-centre priors. Two scenarios:

* "typical": true parameters come from the range a fulfillment operator would expect.
* "shifted": true parameters sit well away from the priors (a new market, a new
  carrier). This is the stress test for prior-based methods.

Run as a script to (re)write the fixed CSV datasets and sample_input.json:
    python data/generate_data.py
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

SEGMENTS = ["email", "sms", "web_banner", "call_center", "partner_referral", "direct_mail"]
SEGMENT_SHARE = np.array([0.30, 0.25, 0.15, 0.12, 0.10, 0.08])  # where offers go
REF_WEIGHT_KG, REF_DISTANCE_KM = 5.0, 300.0


def draw_world(rng: np.random.Generator, scenario: str = "typical") -> dict:
    if scenario == "typical":
        beta = [rng.normal(2.5, 0.3), rng.normal(0.6, 0.15), rng.normal(0.3, 0.1)]
        k, lam = rng.uniform(1.2, 3.0), rng.uniform(3.0, 9.0)
        mu = rng.uniform(0.08, 0.35)
    elif scenario == "shifted":
        beta = [rng.normal(3.4, 0.2), rng.normal(0.9, 0.1), rng.normal(0.05, 0.05)]
        k, lam = rng.uniform(0.9, 1.3), rng.uniform(10.0, 16.0)
        mu = rng.uniform(0.45, 0.60)
    else:
        raise ValueError(f"unknown scenario {scenario!r}")
    kappa = float(np.exp(rng.uniform(np.log(5), np.log(60))))
    rates = rng.beta(mu * kappa, (1 - mu) * kappa, size=len(SEGMENTS))
    return {"scenario": scenario, "beta": [float(b) for b in beta], "sigma": float(rng.uniform(0.2, 0.5)),
            "shape": float(k), "scale_days": float(lam), "mu": float(mu), "kappa": kappa,
            "segment_rates": dict(zip(SEGMENTS, map(float, rates)))}


def draw_orders(rng: np.random.Generator, world: dict, n: int, censor: bool = True) -> dict:
    """Orders with cost and duration. With censor=True, orders still in transit at the
    data cutoff report only the time elapsed so far (delivered=False)."""
    w = np.exp(rng.normal(np.log(REF_WEIGHT_KG), 0.7, n))
    d = np.exp(rng.normal(np.log(REF_DISTANCE_KM), 0.9, n))
    X = np.column_stack([np.ones(n), np.log(w / REF_WEIGHT_KG), np.log(d / REF_DISTANCE_KM)])
    cost = np.exp(X @ np.array(world["beta"]) + world["sigma"] * rng.standard_normal(n))
    T = world["scale_days"] * rng.weibull(world["shape"], n)
    if censor:
        cutoff = world["scale_days"] * rng.uniform(0.5, 3.0, n)  # time since the order was placed
        delivered = T <= cutoff
        dur = np.where(delivered, T, cutoff)
    else:
        delivered, dur = np.ones(n, bool), T
    return {"weight_kg": w, "distance_km": d, "cost_usd": cost, "duration_days": dur, "delivered": delivered}


def draw_customers(rng: np.random.Generator, world: dict, n: int) -> dict:
    seg = rng.choice(len(SEGMENTS), size=n, p=SEGMENT_SHARE)
    p = np.array([world["segment_rates"][s] for s in SEGMENTS])
    return {"segment_idx": seg, "responded": rng.random(n) < p[seg]}


def counts_by_segment(customers: dict):
    seg, r = customers["segment_idx"], customers["responded"]
    trials = np.bincount(seg, minlength=len(SEGMENTS)).astype(float)
    succ = np.bincount(seg, weights=r.astype(float), minlength=len(SEGMENTS))
    return succ, trials


# --- fixed datasets ----------------------------------------------------------


def _write_csv(path: Path, header, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(header)
        wr.writerows(rows)


def write_fixed_datasets(out_dir: Path, seed: int = 2026, n_train: int = 50, n_test: int = 500):
    rng = np.random.default_rng(seed)
    world = draw_world(rng, "typical")
    tr = draw_orders(rng, world, n_train, censor=True)
    te = draw_orders(rng, world, n_test, censor=False)
    hdr = ["order_id", "weight_kg", "distance_km", "cost_usd", "duration_days", "delivered"]

    def rows(o, prefix):
        return [[f"{prefix}{i + 1:04d}", round(o["weight_kg"][i], 3), round(o["distance_km"][i], 1),
                 round(o["cost_usd"][i], 2), round(o["duration_days"][i], 3), int(o["delivered"][i])]
                for i in range(len(o["cost_usd"]))]

    _write_csv(out_dir / "orders_train.csv", hdr, rows(tr, "TR"))
    _write_csv(out_dir / "orders_test.csv", hdr, rows(te, "TE"))
    ctr = draw_customers(rng, world, n_train)
    cte = draw_customers(rng, world, 2000)
    for name, c in (("responses_train.csv", ctr), ("responses_test.csv", cte)):
        _write_csv(out_dir / name, ["customer_id", "segment", "responded"],
                   [[f"C{i + 1:05d}", SEGMENTS[s], int(r)] for i, (s, r) in
                    enumerate(zip(c["segment_idx"], c["responded"]))])
    (out_dir / "ground_truth.json").write_text(json.dumps({"seed": seed, **world}, indent=2) + "\n",
                                               encoding="utf-8")
    return world


def read_orders(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [{"order_id": r["order_id"], "weight_kg": float(r["weight_kg"]),
                 "distance_km": float(r["distance_km"]), "cost_usd": float(r["cost_usd"]),
                 "duration_days": float(r["duration_days"]), "delivered": r["delivered"] == "1"}
                for r in csv.DictReader(f)]


def read_customers(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [{"segment": r["segment"], "responded": r["responded"] == "1"} for r in csv.DictReader(f)]


def build_sample_input(data_dir: Path, n_orders: int = 20, n_customers: int = 20) -> dict:
    orders = read_orders(data_dir / "orders_train.csv")[:n_orders]
    customers = read_customers(data_dir / "responses_train.csv")[:n_customers]
    responses = []
    for s in SEGMENTS:
        rs = [c["responded"] for c in customers if c["segment"] == s]
        if rs:
            responses.append({"segment": s, "offers": len(rs), "responses": int(sum(rs))})
    return {
        "config": {"seed": 7, "monte_carlo_draws": 4000, "interval": 0.9},
        "history": {"orders": orders, "responses": responses},
        "queries": {
            "orders": [
                {"query_id": "typical_parcel", "weight_kg": 5.0, "distance_km": 300.0, "promised_days": 7},
                {"query_id": "heavy_long_haul", "weight_kg": 25.0, "distance_km": 1500.0, "promised_days": 7},
                {"query_id": "light_local", "weight_kg": 0.8, "distance_km": 40.0, "promised_days": 3},
            ],
            "segments": SEGMENTS + ["new_channel"],
            "planned_offers": {"email": 500, "direct_mail": 200, "new_channel": 100},
        },
    }


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    world = write_fixed_datasets(here)
    sample = build_sample_input(here)
    (here.parent / "sample_input.json").write_text(json.dumps(sample, indent=2) + "\n", encoding="utf-8")
    print(f"wrote fixed datasets to {here} and sample_input.json (world: {world['scenario']})")
