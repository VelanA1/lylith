"""Generate the fictional business datasets used by E3.

    python data/generate_datasets.py        # writes data/*.json and ../sample_input.json

Each dataset contains resources, existing commitments, customer requests (with
prices, uncertain costs, cancellation and damage risks, date flexibility), shared
expenses (delivery trips, kitchen opening) and simulated statistical predictions
standing in for E2 (walk-in demand forecasts with uncertainty ranges).

The generators create realistic *structure*, not answers: small jobs that cannot
cover a delivery trip on their own, clustered by area and date, plus date
flexibility. Whether, and which, combinations are profitable is left for the
optimizer to discover.
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def forecast_block(walk_in_means, margins, cv, n=20000, seed=0):
    """Walk-in demand predictions (E2 stand-in) with 80% intervals per weekday."""
    rng = np.random.default_rng(seed)
    out = {}
    for r, wk in walk_in_means.items():
        level = rng.gamma(1 / cv ** 2, cv ** 2, n)
        lo, hi = [], []
        for m in wk:
            d = rng.poisson(level * m)
            lo.append(int(np.percentile(d, 10))); hi.append(int(np.percentile(d, 90)))
        out[r] = {"mean_units_per_day": [round(x, 2) for x in wk], "margin_per_unit_day": margins[r],
                  "interval_80_units": [[a, b] for a, b in zip(lo, hi)]}
    return {"source": "synthetic statistical predictions (stand-in for E2)",
            "weekday_order": ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"],
            "level_uncertainty_cv": cv, "walk_in": out}


def rental(seed=11):
    rng = np.random.default_rng(seed)
    H = 21
    rates = {"excavator": 520, "skid_steer": 260, "boom_lift": 300, "trencher": 220}
    units = {"excavator": 3, "skid_steer": 4, "boom_lift": 3, "trencher": 2}
    zones = ["north", "south", "east", "west", "downtown"]
    dow = np.array([0.8, 0.85, 0.9, 1.0, 1.35, 1.45, 0.5])
    util = {"excavator": 0.32, "skid_steer": 0.30, "boom_lift": 0.30, "trencher": 0.28}
    walk = {r: list(dow * util[r] * units[r]) for r in units}
    margins = {r: round(0.62 * rates[r]) for r in units}

    def cost_for(price, n_units):
        return {"mean": round(0.18 * price + 35 * n_units, 2), "cv": 0.25}

    def risk_for(items):
        worst = max(rates[r] for r in items)
        return [{"name": "equipment damage", "probability": round(float(rng.uniform(0.02, 0.05)), 3),
                 "cost_mean": round(worst * 5), "cost_cv": 0.6}]

    existing = []
    for i in range(5):
        r = rng.choice(list(units))
        s = int(rng.integers(0, H - 4)); d = int(rng.integers(2, 5))
        existing.append({"id": f"E{i + 1}", "customer": f"Booked customer {i + 1}", "items": {str(r): 1},
                         "start_day": s, "end_day": s + d, "zone": str(rng.choice(zones)),
                         "uses": ["delivery", "pickup"]})

    requests = []
    n = 0

    def add(items, start, dur, zone, price_factor, uses, cancel, deposit, flex, label):
        nonlocal n
        n += 1
        end = min(start + dur, H)
        price = sum(rates[r] * q for r, q in items.items()) * (end - start) * price_factor
        requests.append({
            "id": f"R{n:02d}", "customer": label, "items": items, "start_day": int(start), "end_day": int(end),
            "zone": zone, "price": round(float(price), 2), "cost": cost_for(price, sum(items.values())),
            "uses": uses, "cancel_prob": cancel, "deposit_fraction": deposit, "risks": risk_for(items),
            "flexibility": flex})

    def flex():
        if rng.random() < 0.35:
            return {"shifts": [], "discount_per_day": 0.0}
        opts = [-2, -1, 1, 2]
        k = int(rng.integers(1, 4))
        return {"shifts": sorted(int(x) for x in rng.choice(opts, k, replace=False)),
                "discount_per_day": round(float(rng.uniform(0.03, 0.07)), 3)}

    # large site jobs: several machines, several days, bulk discount
    for i in range(4):
        types = rng.choice(list(units), int(rng.integers(1, 3)), replace=False)
        items = {str(t): int(rng.integers(1, 3)) for t in types}
        add(items, int(rng.integers(1, H - 6)), int(rng.integers(3, 6)), str(rng.choice(zones)),
            float(rng.uniform(0.80, 0.95)), ["delivery", "pickup"], 0.05, 0.25, flex(), f"Contractor {chr(65 + i)}")
    # small jobs (homeowners, landscapers) clustered in a few area/date hot spots
    centers = [(str(rng.choice(zones)), int(rng.integers(2, H - 4))) for _ in range(3)]
    for i in range(9):
        if rng.random() < 0.8:
            zone, c = centers[int(rng.integers(0, len(centers)))]
            start = int(np.clip(c + rng.integers(-1, 2), 0, H - 2))
        else:
            zone, start = str(rng.choice(zones)), int(rng.integers(0, H - 2))
        r = str(rng.choice(["skid_steer", "boom_lift", "trencher", "skid_steer"]))
        add({r: 1}, start, int(rng.integers(1, 3)), zone, float(rng.uniform(0.95, 1.10)),
            ["delivery", "pickup"], 0.10, 0.15, flex(), f"Small job {i + 1}")
    # customers who collect themselves (no trips)
    for i in range(2):
        r = str(rng.choice(list(units)))
        add({r: 1}, int(rng.integers(0, H - 3)), int(rng.integers(1, 4)), str(rng.choice(zones)),
            float(rng.uniform(0.9, 1.05)), [], 0.08, 0.2, flex(), f"Walk-up account {i + 1}")

    return {
        "business": {"name": "Ridgeline Equipment Rental (fictional)", "industry": "equipment_rental",
                     "horizon_days": H, "start_weekday": "Mon", "currency": "USD",
                     "notes": "Day 0 is today (a Monday). end_day is exclusive."},
        "resources": units,
        "shared_costs": {
            "delivery": {"cost": 260, "capacity": 3, "key_fields": ["zone", "start_day"], "load": "units",
                         "description": "flatbed trip delivering up to 3 machines to one zone on one day"},
            "pickup": {"cost": 180, "capacity": 3, "key_fields": ["zone", "end_day"], "load": "units",
                       "description": "flatbed trip collecting up to 3 machines from one zone on one day"}},
        "requirements": {"min_expected_value": 0, "min_prob_profit": 0.65, "min_p05": -2500,
                         "min_margin_pct": 0.05, "risk_weight": 0.2},
        "forecast": forecast_block(walk, margins, 0.2, seed=seed),
        "existing_commitments": existing,
        "requests": requests,
    }


def catering(seed=5):
    rng = np.random.default_rng(seed)
    H = 14
    units = {"chef": 5, "server": 8, "van": 2}
    zones = ["campus", "downtown", "suburbs"]
    existing = []
    for d in range(H):
        if d % 7 == 0:   # closed Mondays
            continue
        existing.append({"id": f"S{d}", "customer": "Regular restaurant service", "items": {"chef": 3, "server": 4},
                         "start_day": d, "end_day": d + 1, "zone": "restaurant", "uses": ["kitchen_open"]})
    walk = {"chef": [0.0, 0.2, 0.2, 0.3, 0.6, 0.7, 0.4], "server": [0.0, 0.5, 0.5, 0.8, 1.5, 1.8, 1.0]}
    requests = []

    def add(day, guests, zone, flex_shifts, label):
        chefs = 1 + (guests >= 80)
        servers = min(4, guests // 35)
        items = {"chef": chefs, "van": 1}
        if servers:
            items["server"] = servers
        price = guests * float(rng.uniform(30, 42))
        cost = 0.36 * price + 210 * chefs + 110 * servers
        requests.append({
            "id": f"C{len(requests) + 1:02d}", "customer": label, "items": items, "start_day": day,
            "end_day": day + 1, "zone": zone, "guests": guests, "price": round(price, 2),
            "cost": {"mean": round(cost, 2), "cv": 0.15}, "uses": ["kitchen_open", "delivery_route"],
            "cancel_prob": 0.06, "deposit_fraction": 0.3,
            "risks": [{"name": "late delivery refund", "probability": 0.05, "cost_mean": round(0.3 * price),
                       "cost_cv": 0.4}],
            "flexibility": {"shifts": flex_shifts, "discount_per_day": 0.05 if flex_shifts else 0.0}})

    # weekday/weekend events competing for the 2 spare chefs
    for i in range(6):
        day = int(rng.choice([d for d in range(H) if d % 7 != 0]))
        add(day, int(rng.integers(40, 140)), str(rng.choice(zones)),
            [int(x) for x in rng.choice([-1, 1], int(rng.integers(0, 2)), replace=False)], f"Event client {i + 1}")
    # small Monday orders (kitchen normally closed)
    for i in range(4):
        add(int(rng.choice([0, 7])), int(rng.integers(25, 50)), str(rng.choice(zones)), [], f"Office lunch {i + 1}")

    return {
        "business": {"name": "Hearth & Table Catering (fictional)", "industry": "catering", "horizon_days": H,
                     "start_weekday": "Mon", "currency": "USD", "notes": "Restaurant closed Mondays."},
        "resources": units,
        "shared_costs": {
            "kitchen_open": {"cost": 650, "capacity": 1000, "key_fields": ["start_day"], "load": "count",
                             "description": "cost of opening/staffing the kitchen on a day (already paid on service days)"},
            "delivery_route": {"cost": 110, "capacity": 3, "key_fields": ["zone", "start_day"], "load": "count",
                               "description": "van route covering up to 3 drops in one zone"}},
        "requirements": {"min_expected_value": 0, "min_prob_profit": 0.7, "min_p05": -1500,
                         "min_margin_pct": 0.05, "risk_weight": 0.2},
        "forecast": forecast_block(walk, {"chef": 160, "server": 45}, 0.25, seed=seed),
        "existing_commitments": existing,
        "requests": requests,
    }


def main():
    r, c = rental(), catering()
    for name, data in (("rental_business.json", r), ("catering_business.json", c)):
        with open(os.path.join(HERE, name), "w") as f:
            json.dump(data, f, indent=2)
    with open(os.path.join(ROOT, "sample_input.json"), "w") as f:
        json.dump(r, f, indent=2)
    print(f"wrote data/rental_business.json ({len(r['requests'])} requests), "
          f"data/catering_business.json ({len(c['requests'])} requests), sample_input.json")


if __name__ == "__main__":
    main()
