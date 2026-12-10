"""Walk-through: how predictions and their reliability change as history grows 5 -> 50.

Uses the fixed dataset in data/ (whose true parameters are in data/ground_truth.json),
so every printed number can be checked against the truth.

    python demo.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from data import generate_data as gd
from prediction import Engine

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"


def payload(n: int) -> dict:
    orders = gd.read_orders(DATA / "orders_train.csv")[:n]
    customers = gd.read_customers(DATA / "responses_train.csv")[:n]
    responses = []
    for s in gd.SEGMENTS:
        rs = [c["responded"] for c in customers if c["segment"] == s]
        if rs:
            responses.append({"segment": s, "offers": len(rs), "responses": int(sum(rs))})
    return {"history": {"orders": orders, "responses": responses},
            "queries": {"orders": [{"query_id": "typical_parcel", "weight_kg": 5.0, "distance_km": 300.0,
                                    "promised_days": 7}],
                        "segments": ["email", "new_channel"]}}


def iv(d):
    return f"[{d['lower']:.2f}, {d['upper']:.2f}]"


def main():
    truth = json.loads((DATA / "ground_truth.json").read_text(encoding="utf-8"))
    eng = Engine(seed=11)
    true_median_cost = float(np.exp(truth["beta"][0]))  # typical parcel: features are 0
    true_median_days = truth["scale_days"] * np.log(2) ** (1 / truth["shape"])
    print("E2 small-data engine demo  (truth from data/ground_truth.json)")
    print(f"  true median cost of a 5 kg / 300 km order: ${true_median_cost:.2f}")
    print(f"  true median duration: {true_median_days:.2f} days;  true email response rate: "
          f"{truth['segment_rates']['email']:.3f}")

    for n in (5, 10, 20, 50):
        out = eng.predict(payload(n))
        o = out["orders"][0]
        c, d = o["cost_usd"], o["duration_days"]
        print(f"\n=== n = {n} observations  ({out['data_summary']['deliveries_censored']} of {n} deliveries still open) ===")
        conv = c["conventional"]
        conv_txt = iv(conv["interval"]) if conv.get("interval") else f"not available ({conv['reason']})"
        print(f"  cost      median ${c['quantiles']['q50']:.2f}  90% {iv(c['interval'])}  "
              f"-> {c['reliability']['status']}")
        print(f"            conventional OLS 90% {conv_txt}")
        dc = d["conventional"]
        dc_txt = iv(dc["interval"]) if dc.get("interval") else f"not available ({dc['reason']})"
        print(f"  duration  median {d['quantiles']['q50']:.2f} d  90% {iv(d['interval'])}  "
              f"P(<= 7 days) {d['prob_within_promised']:.2f}  -> {d['reliability']['status']}")
        print(f"            conventional (completed orders only) 90% {dc_txt}")
        for s in out["segments"]:
            r = s["response_rate"]
            print(f"  response  {s['segment']:<12} {s['observed']['responses']}/{s['observed']['offers']} observed  "
                  f"rate {r['mean']:.3f}  90% {iv(r['interval'])}  pooling weight {s['pooling_weight']:.2f}  "
                  f"-> {r['reliability']['status']}")
        for reason in c["reliability"]["reasons"] + d["reliability"]["reasons"]:
            print(f"    why: {reason}")

    print("\n=== deliberately too little data: 2 orders, both still in transit ===")
    tiny = payload(5)
    tiny["history"]["orders"] = [dict(o, delivered=False) for o in tiny["history"]["orders"][:2]]
    o = eng.predict(tiny)["orders"][0]
    for k in ("cost_usd", "duration_days"):
        rel = o[k]["reliability"]
        print(f"  {k:<14} -> {rel['status']}: {'; '.join(rel['reasons'])}")
    print("\nDEMO COMPLETE")


if __name__ == "__main__":
    main()
