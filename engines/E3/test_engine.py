"""E3 tests:  python -m pytest -q"""
import copy
import json
import math
import os

import numpy as np
import pytest

from evaluator import (Arrangement, Business, Selection, Simulator, apply_conditions, check_feasibility,
                       conditions_for_acceptance, evaluate, modify_arrangement, simulate_conditions)
from optimizer import (baselines, build_variants, counteroffers, discover, discover_bundles, exhaustive,
                       solve_cpsat)

HERE = os.path.dirname(os.path.abspath(__file__))
SAMPLE = os.path.join(HERE, "sample_input.json")
CATERING = os.path.join(HERE, "data", "catering_business.json")


# ----------------------------------------------------------------------------- fixtures
def tiny(**over):
    """A deterministic toy business: no uncertainty, no walk-in demand, one trip type."""
    d = {
        "business": {"name": "toy", "horizon_days": 10, "start_weekday": "Mon"},
        "resources": {"lift": 2, "truck": 1},
        "shared_costs": {"trip": {"cost": 300, "capacity": 3, "key_fields": ["zone", "start_day"],
                                  "load": "units"}},
        "requirements": {"min_expected_value": 0, "min_prob_profit": 0.5, "min_p05": None,
                         "min_margin_pct": 0.0},
        "forecast": {"level_uncertainty_cv": 0.0, "walk_in": {}},
        "existing_commitments": [],
        "requests": [
            {"id": "A", "customer": "a", "items": {"lift": 1}, "start_day": 2, "end_day": 4, "zone": "n",
             "price": 400, "cost": {"mean": 150, "cv": 0}, "uses": ["trip"], "cancel_prob": 0,
             "deposit_fraction": 0, "risks": [], "flexibility": {"shifts": [1], "discount_per_day": 0.1}},
            {"id": "B", "customer": "b", "items": {"lift": 1}, "start_day": 3, "end_day": 5, "zone": "n",
             "price": 380, "cost": {"mean": 130, "cv": 0}, "uses": ["trip"], "cancel_prob": 0,
             "deposit_fraction": 0, "risks": [], "flexibility": {"shifts": [-1], "discount_per_day": 0.0}},
            {"id": "C", "customer": "c", "items": {"truck": 1}, "start_day": 2, "end_day": 6, "zone": "s",
             "price": 900, "cost": {"mean": 200, "cv": 0}, "uses": [], "cancel_prob": 0,
             "deposit_fraction": 0, "risks": [], "flexibility": {"shifts": [], "discount_per_day": 0}},
            {"id": "D", "customer": "d", "items": {"truck": 1}, "start_day": 4, "end_day": 7, "zone": "s",
             "price": 800, "cost": {"mean": 200, "cv": 0}, "uses": [], "cancel_prob": 0,
             "deposit_fraction": 0, "risks": [], "flexibility": {"shifts": [], "discount_per_day": 0}},
        ],
    }
    for k, v in over.items():
        d[k] = v
    return Business(d)


@pytest.fixture(scope="module")
def rental():
    return Business.load(SAMPLE)


@pytest.fixture(scope="module")
def rental_report(rental):
    return discover(rental, n_sims=2000, seed=0)


# ----------------------------------------------------------------------------- evaluator: exact maths
def test_single_request_pays_its_own_trip():
    biz = tiny()
    ev = evaluate(biz, Arrangement([Selection("A")]), n_sims=200)
    assert ev.expected_value == pytest.approx(400 - 150 - 300)
    assert not ev.accepted  # loses money alone


def test_individually_unprofitable_requests_profitable_together():
    biz = tiny()
    a = evaluate(biz, Arrangement([Selection("A")]), n_sims=200).expected_value
    b = evaluate(biz, Arrangement([Selection("B", -1)]), n_sims=200).expected_value
    ab = evaluate(biz, Arrangement([Selection("A"), Selection("B", -1)]), n_sims=200)
    assert a < 0 and b < 0
    assert ab.expected_value == pytest.approx(250 + 250 - 300)   # one shared trip
    assert ab.accepted


def test_shift_changes_shared_cost_key_and_applies_discount():
    biz = tiny()
    # B on its requested day 3 does not share A's day-2 trip
    apart = evaluate(biz, Arrangement([Selection("A"), Selection("B")]), n_sims=200).expected_value
    assert apart == pytest.approx(250 + 250 - 600)
    shifted = evaluate(biz, Arrangement([Selection("A", 1), Selection("B")]), n_sims=200).expected_value
    assert shifted == pytest.approx((400 * 0.9 - 150) + 250 - 300)


def test_trip_capacity_needs_second_instance():
    biz = tiny(resources={"lift": 5, "truck": 1})
    reqs = []
    for i in range(4):
        reqs.append({"id": f"X{i}", "customer": "x", "items": {"lift": 1}, "start_day": 1, "end_day": 2,
                     "zone": "n", "price": 500, "cost": {"mean": 0, "cv": 0}, "uses": ["trip"],
                     "cancel_prob": 0, "deposit_fraction": 0, "risks": []})
    d = copy.deepcopy(biz.data); d["requests"] = reqs
    ev = evaluate(Business(d), Arrangement([Selection(f"X{i}") for i in range(4)]), n_sims=100)
    assert ev.expected_value == pytest.approx(4 * 500 - 2 * 300)  # 4 units, capacity 3 -> 2 trips


def test_existing_commitment_already_pays_the_trip():
    d = copy.deepcopy(tiny().data)
    d["existing_commitments"] = [{"id": "E1", "items": {"lift": 1}, "start_day": 2, "end_day": 3, "zone": "n",
                                  "uses": ["trip"]}]
    ev = evaluate(Business(d), Arrangement([Selection("A")]), n_sims=100)
    assert ev.expected_value == pytest.approx(400 - 150)


def test_cancellation_keeps_deposit_and_avoids_costs():
    d = copy.deepcopy(tiny().data)
    d["requests"][2].update(cancel_prob=0.3, deposit_fraction=0.5)
    biz = Business(d)
    ev = evaluate(biz, Arrangement([Selection("C")]), n_sims=40000, seed=1)
    expected = 0.7 * (900 - 200) + 0.3 * 0.5 * 900
    assert ev.expected_value == pytest.approx(expected, rel=0.02)
    assert ev.planning_value == pytest.approx(expected)


def test_displacement_of_walk_in_demand():
    d = copy.deepcopy(tiny().data)
    d["forecast"] = {"level_uncertainty_cv": 0.0,
                     "walk_in": {"truck": {"mean_units_per_day": [50] * 7, "margin_per_unit_day": 100}}}
    biz = Business(d)
    ev = evaluate(biz, Arrangement([Selection("C")]), n_sims=500)
    # truck fully demanded every day -> 4 days x $100 displaced
    assert ev.components["displaced_profit"] == pytest.approx(400)
    assert ev.expected_value == pytest.approx(900 - 200 - 400)


# ----------------------------------------------------------------------------- evaluator: constraints & rejection
def test_rejects_capacity_violation():
    biz = tiny()
    viol = check_feasibility(biz, Arrangement([Selection("C"), Selection("D")]))
    assert viol and "truck over capacity" in viol[0]
    ev = evaluate(biz, Arrangement([Selection("C"), Selection("D")]))
    assert not ev.feasible and not ev.accepted


def test_rejects_shift_customer_did_not_allow_and_unknown_request():
    biz = tiny()
    assert "does not accept" in check_feasibility(biz, Arrangement([Selection("C", 1)]))[0]
    assert "unknown request" in check_feasibility(biz, Arrangement([Selection("ZZ")]))[0]
    assert "more than once" in check_feasibility(biz, Arrangement([Selection("A"), Selection("A")]))[0]


def test_rejects_failing_profitability_requirements():
    biz = tiny()
    ev = evaluate(biz, Arrangement([Selection("C", 0, price=150)]))
    assert ev.feasible and not ev.accepted
    assert any("expected value" in r for r in ev.reasons)


def test_rejects_value_destroying_request_inside_profitable_plan():
    biz = tiny()
    ev = evaluate(biz, Arrangement([Selection("C"), Selection("A")]), n_sims=200)
    assert ev.expected_value > 0
    assert not ev.accepted and any("A loses" in r for r in ev.reasons)


def test_downside_floor_is_enforced(rental):
    rec = Arrangement([Selection(r) for r in ("R03",)])
    strict = apply_conditions(rental, {"requirements": {"min_p05": 10_000}})
    ev = evaluate(strict, rec, n_sims=1000)
    assert not ev.accepted and any("downside" in r for r in ev.reasons)


def test_common_random_numbers_make_results_reproducible(rental):
    arr = Arrangement([Selection("R01"), Selection("R03")])
    a = evaluate(rental, arr, n_sims=1000, seed=3)
    b = evaluate(rental, arr, n_sims=1000, seed=3)
    assert a.expected_value == b.expected_value and a.distribution == b.distribution


# ----------------------------------------------------------------------------- scenarios & conditions
def test_conditions_change_results(rental):
    arr = Arrangement([Selection("R01"), Selection("R03")])
    before, after = simulate_conditions(rental, arr, {"cost_multiplier": 1.5}, n_sims=1000)
    assert after.expected_value < before.expected_value
    broken = apply_conditions(rental, {"resource_units": {"trencher": -1}})
    assert not evaluate(broken, arr, n_sims=500).feasible
    with pytest.raises(ValueError):
        apply_conditions(rental, {"weather": 2})


def test_min_price_condition_is_exact_boundary(rental, rental_report):
    arr = Arrangement.from_dict(rental_report["recommended"]["arrangement"])
    conds = conditions_for_acceptance(rental, arr, n_sims=2000, seed=0, partners=False)
    c = next(c for c in conds if c["type"] == "min_price" and c["threshold"] and c["threshold"] > 1)
    sel = arr.get(c["request_id"])
    at = evaluate(rental, arr.with_selection(Selection(sel.request_id, sel.shift, c["threshold"])), n_sims=2000)
    below = evaluate(rental, arr.with_selection(Selection(sel.request_id, sel.shift, c["threshold"] - 1)), n_sims=2000)
    assert at.accepted and not below.accepted


def test_partner_condition_found_for_lonely_small_job():
    biz = tiny()
    conds = conditions_for_acceptance(biz, Arrangement([Selection("A")]), n_sims=200)
    partner = [c for c in conds if c["type"] == "partner"]
    assert partner and partner[0]["request_id"] == "B" and partner[0]["makes_acceptable"]


def test_manual_modification_helpers():
    arr = Arrangement([Selection("A")])
    arr = modify_arrangement(arr, sets=["A.price=500", "A.shift=1"], adds=["B:-1"], removes=[])
    assert arr.get("A").price == 500 and arr.get("A").shift == 1 and arr.get("B").shift == -1
    assert Arrangement.from_dict(json.loads(json.dumps(arr.to_dict()))) == arr


# ----------------------------------------------------------------------------- optimizer
def test_cpsat_matches_exhaustive_on_small_problem(rental):
    d = copy.deepcopy(rental.data)
    d["requests"] = [r for r in d["requests"] if r["id"] in ("R01", "R07", "R08", "R12", "R13", "R03", "R09")]
    biz = Business(d)
    sim = Simulator(biz, 1000, 0)
    vs = build_variants(biz, sim)
    best_cp = solve_cpsat(biz, sim, vs, k=1)[0]
    best_ex = exhaustive(biz, sim, vs, k=1)[0]
    assert sim.planning_value(best_cp) == pytest.approx(sim.planning_value(best_ex), abs=0.05 * len(vs))


def test_discovers_profitable_arrangement_without_hardcoding(rental_report):
    rec = rental_report["recommended"]
    assert rec is not None and rec["accepted"] and rec["expected_value"] > 0
    # better than the simple decision rules that are acceptable at all
    ok_baselines = [b["expected_value"] for b in rental_report["baselines"] if b["accepted"]]
    assert all(rec["expected_value"] > v for v in ok_baselines)


@pytest.mark.parametrize("path", [SAMPLE, CATERING])
def test_discovers_bundle_of_individually_unprofitable_requests(path):
    biz = Business.load(path)
    sim = Simulator(biz, 1000, 0)
    bundles = discover_bundles(biz, sim, build_variants(biz, sim))
    good = [b for b in bundles if b["accepted_standalone"] and b["unprofitable_alone"]]
    assert good, "expected at least one combination that is profitable only when combined"
    b = good[0]
    assert b["synergy"] > 0 and b["planning_value"] > 0 and min(b["values_alone"].values()) <= 0


def test_all_reported_plans_respect_constraints(rental, rental_report):
    for a in rental_report["arrangements"]:
        arr = Arrangement.from_dict(a["arrangement"])
        assert check_feasibility(rental, arr) == []
    assert all(not a["accepted"] for a in rental_report["arrangements"] if a["reasons"])


def test_counteroffers_are_verified(rental, rental_report):
    offers = [o for o in rental_report["counteroffers"] if o["offer"] is not None]
    assert offers
    for o in offers:
        assert o["offer"] >= o["break_even_price"]
        assert o["verified_expected_gain"] > -1  # offer at/above break-even does not lose money


def test_baselines_include_rejections(rental, rental_report):
    labels = {b["arrangement"]["label"]: b for b in rental_report["baselines"]}
    assert not labels["Baseline: accept every request"]["accepted"]


def test_sample_output_is_up_to_date(rental):
    """sample_output.json must match what the current code produces (regenerate with demo.py)."""
    with open(os.path.join(HERE, "sample_output.json")) as f:
        saved = json.load(f)
    fresh = discover(rental, saved["settings"]["n_sims"], saved["settings"]["seed"], with_conditions=False)
    assert saved["recommended"]["arrangement"]["selections"] == fresh["recommended"]["arrangement"]["selections"]
    assert saved["recommended"]["expected_value"] == pytest.approx(fresh["recommended"]["expected_value"], abs=0.01)
