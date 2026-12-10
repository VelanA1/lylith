"""Generate the fictional E4 datasets (seeded, byte-reproducible).

Writes, next to this file unless --out is given:
  decisions.json          five economic decisions with uncertain costs, customer response,
                          resource availability and profitability (the analyst's priors)
  ground_truth.json       the hidden true value of every variable (unknown to the engine)
  observations/<id>.csv   raw evidence the world returns when an information request is made:
                          rows of variable,value,source drawn from the true values
and ../sample_input.json (or --sample): the product-launch decision plus the evidence that
answers its information requests, aggregated into the observation JSON format.

The truths are chosen so that new information changes some recommendations (launch, warehouse),
changes only the validation status of another (contract), and is not worth buying for two
(campaign: already validated; lease: information costs more than it is worth).
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

SEED = 2026
HERE = Path(__file__).resolve().parent


def N(mean, sd, label, unit, status="estimate", obs_sd=None, request=None, cost=None, batch=None, **kw):
    v = {"label": label, "unit": unit, "dist": "normal", "mean": mean, "sd": sd, "status": status, **kw}
    if obs_sd is not None:
        v["obs_sd"] = obs_sd
    if request:
        v["info"] = {"request": request, "cost": cost, "batch_size": batch}
    return v


def B(alpha, beta, label, request=None, cost=None, batch=None):
    v = {"label": label, "unit": "", "dist": "beta", "alpha": alpha, "beta": beta, "status": "assumption"}
    if request:
        v["info"] = {"request": request, "cost": cost, "batch_size": batch}
    return v


def F(value, label, unit):
    return {"label": label, "unit": unit, "dist": "fixed", "value": value, "status": "known"}


DECISIONS = [
    {
        "id": "launch", "name": "Launch the Aurora smart-thermostat line",
        "description": "One production run sold at a fixed price. Demand is market size times the share "
                       "of contacted customers who buy, capped by contract-manufacturer capacity.",
        "profit_formula": "min(market_size * conversion_rate, capacity_units) * (price - unit_cost) - fixed_cost",
        "materiality": 10000,
        "variables": {
            "price": F(120, "Selling price", "$/unit"),
            "unit_cost": N(70, 10, "Landed unit cost", "$/unit", obs_sd=4, min=0,
                           request="Get firm quotes from two suppliers", cost=1500, batch=2),
            "market_size": N(50000, 8000, "Reachable customers", "customers", obs_sd=5000, min=0,
                             request="Buy a market-sizing report", cost=6000, batch=1),
            "conversion_rate": B(3, 47, "Customer purchase rate",
                                 request="Run a pilot offer to 400 target customers", cost=5000, batch=400),
            "capacity_units": N(3200, 500, "Manufacturer capacity", "units", status="estimate", obs_sd=150,
                                min=0, request="Confirm line capacity with the contract manufacturer",
                                cost=1000, batch=1),
            "fixed_cost": N(110000, 12000, "Tooling and launch marketing", "$", obs_sd=5000,
                            request="Get tooling and agency quotes", cost=2000, batch=2),
        },
    },
    {
        "id": "warehouse", "name": "Build a regional warehouse",
        "description": "Five years of per-unit freight savings against construction and added staff cost.",
        "profit_formula": "years * (annual_volume * saving_per_unit - extra_staff_cost) - construction_cost",
        "materiality": 50000,
        "variables": {
            "years": F(5, "Planning horizon", "years"),
            "annual_volume": N(200000, 10000, "Units shipped per year", "units", obs_sd=8000, min=0,
                               request="Pull two years of order history for the region", cost=3000, batch=2),
            "saving_per_unit": N(2.5, 0.15, "Freight saving per unit", "$/unit", obs_sd=0.2,
                                 request="Run a carrier rate study", cost=8000, batch=3),
            "extra_staff_cost": N(60000, 8000, "Added staff cost per year", "$/year", obs_sd=4000,
                                  request="Get HR salary benchmarks", cost=1000, batch=2),
            "construction_cost": N(2400000, 400000, "Construction cost", "$", obs_sd=50000, min=0,
                                   request="Commission fixed-price construction bids", cost=15000, batch=2),
        },
    },
    {
        "id": "campaign", "name": "Run the holiday email and social campaign",
        "description": "Orders from a known audience at a known margin, against the agency fee.",
        "profit_formula": "audience * order_rate * order_value * margin - campaign_cost",
        "materiality": 5000,
        "variables": {
            "audience": F(200000, "Opted-in audience", "contacts"),
            "margin": F(0.35, "Gross margin", ""),
            "order_rate": B(60, 1940, "Order rate per contact",
                            request="Send a test blast to 2,000 contacts", cost=4000, batch=2000),
            "order_value": N(55, 5, "Average order value", "$", obs_sd=20,
                             request="Analyse last season's basket sizes", cost=500, batch=30),
            "campaign_cost": N(60000, 3000, "Agency fee and ad spend", "$", obs_sd=1000,
                               request="Get a signed agency quote", cost=500, batch=1),
        },
    },
    {
        "id": "contract", "name": "Bid on the fixed-price IT migration contract",
        "description": "Fixed contract value. Hours beyond in-house availability are subcontracted at a premium.",
        "profit_formula": "contract_value - hours_required * labor_rate - overtime_premium * max(hours_required - available_hours, 0)",
        "materiality": 15000,
        "variables": {
            "contract_value": F(680000, "Contract value", "$"),
            "overtime_premium": F(120, "Subcontract premium", "$/hour"),
            "hours_required": N(6000, 600, "Effort required", "hours", obs_sd=300, min=0,
                                request="Hold a detailed scoping workshop with the client", cost=8000, batch=1),
            "labor_rate": N(95, 5, "Loaded labour rate", "$/hour", obs_sd=2,
                            request="Get the finance team's loaded-rate figure", cost=500, batch=1),
            "available_hours": N(5800, 900, "In-house hours available", "hours", obs_sd=100, min=0,
                                 request="Confirm staff availability with resource managers", cost=500, batch=1),
        },
    },
    {
        "id": "lease", "name": "Renew the packaging-equipment lease",
        "description": "Two years of labour savings against a fixed lease cost. Low stakes, costly information.",
        "profit_formula": "months * monthly_saving - lease_cost",
        "materiality": 1000,
        "variables": {
            "months": F(24, "Lease term", "months"),
            "lease_cost": F(22000, "Lease cost", "$"),
            "monthly_saving": N(1000, 400, "Labour saving per month", "$/month", obs_sd=300,
                                request="Run a three-month metering study", cost=9000, batch=3),
        },
    },
]

TRUTH = {
    "launch": {"price": 120, "unit_cost": 74, "market_size": 48000, "conversion_rate": 0.035,
               "capacity_units": 3100, "fixed_cost": 125000},
    "warehouse": {"years": 5, "annual_volume": 205000, "saving_per_unit": 2.45, "extra_staff_cost": 62000,
                  "construction_cost": 1900000},
    "campaign": {"audience": 200000, "margin": 0.35, "order_rate": 0.031, "order_value": 57,
                 "campaign_cost": 61000},
    "contract": {"contract_value": 680000, "overtime_premium": 120, "hours_required": 5900,
                 "labor_rate": 96, "available_hours": 7000},
    "lease": {"months": 24, "lease_cost": 22000, "monthly_saving": 1150},
}


def observations(decision, truth, rng):
    """Raw evidence rows: one batch per information request, drawn from the true values."""
    rows = []
    for name, v in decision["variables"].items():
        info = v.get("info")
        if not info:
            continue
        src = info["request"]
        if v["dist"] == "beta":
            rows += [(name, int(x), src) for x in rng.random(info["batch_size"]) < truth[name]]
        else:
            rows += [(name, round(float(x), 4), src)
                     for x in truth[name] + v["obs_sd"] * rng.standard_normal(info["batch_size"])]
    return rows


def aggregate(rows, decision):
    """Turn raw rows into the observation JSON format the feedback module accepts."""
    out = {}
    for var, val, src in rows:
        out.setdefault((var, src), []).append(val)
    obs = []
    for (var, src), vals in out.items():
        if decision["variables"][var]["dist"] == "beta":
            obs.append({"variable": var, "successes": int(sum(vals)), "trials": len(vals), "source": src})
        else:
            obs.append({"variable": var, "values": vals, "source": src})
    return obs


def main(out_dir, sample_path):
    out_dir = Path(out_dir)
    (out_dir / "observations").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    raw = {}
    for d in DECISIONS:
        raw[d["id"]] = observations(d, TRUTH[d["id"]], rng)
        with open(out_dir / "observations" / f"{d['id']}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["variable", "value", "source"])
            w.writerows(raw[d["id"]])
    dump = {"indent": 2, "ensure_ascii": False}
    (out_dir / "decisions.json").write_text(json.dumps(DECISIONS, **dump) + "\n", encoding="utf-8")
    (out_dir / "ground_truth.json").write_text(json.dumps(TRUTH, **dump) + "\n", encoding="utf-8")

    launch = DECISIONS[0]
    # The sample asks for the two cheapest decision-relevant checks a manager would commission
    # first: the pilot offer (customer response) and supplier quotes (cost).
    wanted = {"conversion_rate", "unit_cost"}
    sample = {"decision": launch,
              "new_observations": [o for o in aggregate(raw["launch"], launch) if o["variable"] in wanted]}
    Path(sample_path).write_text(json.dumps(sample, **dump) + "\n", encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(HERE))
    ap.add_argument("--sample", default=str(HERE.parent / "sample_input.json"))
    a = ap.parse_args()
    main(a.out, a.sample)
    print(f"wrote {a.out} and {a.sample}")
