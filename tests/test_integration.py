"""Integration tests: E1 -> E2 -> E3 -> E4 through the E5 adapters, on the real engines (no mocks).

    python -m pytest -q tests
"""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pipeline as pl  # noqa: E402
from adapters import e1_adapter as a1, e2_adapter as a2, e3_adapter as a3, e4_adapter as a4  # noqa: E402
from components import policy  # noqa: E402

SLUGS = list(a1.BUSINESSES)


@pytest.fixture(scope="module")
def caterer_run():
    m = a1.load_business("nittany_table")
    return m, pl.proactive(m)


@pytest.mark.parametrize("slug", SLUGS)
def test_demo_businesses_fit_e1_schema(slug):
    m = a1.load_business(slug)
    assert m.validate() == []
    assert m.data["history"]["jobs"] and m.data["economics"]["horizon_days"] > 0


def test_imported_email_becomes_plannable_request_with_labelled_assumptions():
    m = a1.load_business("nittany_table")
    text = next(iter(a1.inbox("nittany_table").values()))
    r = a1.import_document(m, text, "test email")
    c = r["items"]["commitments"][0]
    assert r["valid"] and r["method"] == "rules"
    assert c["due"]["value"] == "2027-01-16"          # E1 date defect fixed (was a Sunday, Jan 17)
    assert c["quantity"]["value"] == 85 and c["price"]["value"] == 2500
    assert c["owner_cost_estimate"]["status"] == "assumed"
    assert c["operations"]["schedulable"] and c["operations"]["start_day"] == 5
    assert any("staffing" in x for x in c["operations"]["inferred"])
    e2 = a2.predict(m)
    biz, meta = a3.to_business(m, e2)
    assert c["operations"]["e3_id"] in biz.requests     # reached the optimizer
    assert e2["requests"][c["id"]]["reliability"]["status"] != "reliable"  # assumed estimate -> not reliable


def test_e3_runs_on_e2_predicted_costs_not_hand_written_guesses():
    m = a1.load_business("nittany_table")
    e2 = a2.predict(m)
    biz, meta = a3.to_business(m, e2)
    for rid, cid in meta["idmap"].items():
        assert biz.requests[rid]["cost"]["mean"] == pytest.approx(e2["requests"][cid]["cost_mean"], rel=1e-3)


def test_e2_censoring_and_pooling_are_exercised():
    e2 = a2.predict(a1.load_business("nittany_table"))
    assert e2["summary"]["deliveries_censored"] >= 1
    ch = e2["channels"]
    small = min(ch.values(), key=lambda v: v["observed"]["offers"])
    assert 0 < small["rate"] < 1 and small["pooling_weight"] > 0


def test_discovery_beats_rules_of_thumb_and_recovers_declined_requests(caterer_run):
    _, res = caterer_run
    rec = res["e3"]["recommended"]
    assert rec["accepted"]
    for b in res["e3"]["baselines"]:
        if b["feasible"]:
            assert rec["expected_value"] >= b["expected_value"] - 1e-6
    assert res["missed"]["recovered"] and res["missed"]["value"] > 0


def test_proactive_flags_expired_agreement_and_builds_evidence_board(caterer_run):
    _, res = caterer_run
    assert any(a["feature"] == "F8" and a["level"] == "high" for a in res["alerts"])
    assert res["evidence_board"]
    assert any(r["decision_status"] == "INSUFFICIENT_EVIDENCE" for r in res["requests"])


def test_e4_decision_reproduces_e3_marginal_value(caterer_run):
    _, res = caterer_run
    for r in res["requests"]:
        if r.get("analysis") and not r["evidence_count"]:
            assert r["analysis"]["recommendation"]["expected_profit"] == pytest.approx(
                r["marginal"]["marginal_mean"], abs=max(15.0, 0.03 * abs(r["marginal"]["marginal_mean"])))


def test_evidence_updates_recommendation_and_is_deletable():
    m = a1.load_business("nittany_table")
    before = pl.proactive(m)
    t = next(r for r in before["requests"] if r["decision_status"] == "INSUFFICIENT_EVIDENCE")
    dec = t["decision"]
    sid = pl.submit_evidence(m, t["cid"], [a4.observation_from_form(dec, "cost_quote", dec["variables"]["cost"]["value"] * 1.6)],
                             "test quote")
    after = next(r for r in pl.proactive(m)["requests"] if r["cid"] == t["cid"])
    assert pl.diff_views(t, after)["changed"]
    assert m.get("commitments", t["cid"])["evidence_override"]["cost_mean"] > dec["variables"]["cost"]["value"]
    a1.remove_source(m, sid)                                  # withdraw the evidence
    pl.predict(m)
    assert "evidence_override" not in m.get("commitments", t["cid"])


def test_bad_evidence_is_rejected_before_it_is_stored():
    m = a1.load_business("nittany_table")
    cid = m.data["commitments"][-1]["id"]
    with pytest.raises(ValueError):
        pl.submit_evidence(m, cid, [{"variable": "price", "exact": 0}], "bad")
    assert not m.get("commitments", cid).get("evidence_log")


def test_reactive_changes_recalculate_with_uncertainty():
    m = a1.load_business("ridgeline_rental")
    e2, biz, meta = pl.build(m)
    plan = a3.discover(biz)["recommended"]["arrangement"]
    base = pl.investigate(biz, plan, with_sensitivity=False)["evaluation"]
    worse = pl.investigate(biz, plan, {"cost_multiplier": 1.4}, with_sensitivity=False)["evaluation"]
    assert worse["expected_value"] < base["expected_value"] and len(worse["samples"]) == a3.N_SIMS
    assert not pl.investigate(biz, plan, {"resource_units": {"trencher": -2}}, with_sensitivity=False)["evaluation"]["feasible"]


def test_deleting_history_makes_models_say_insufficient():
    m = a1.load_business("ridgeline_rental")
    rep = a1.remove_source(m, "src_hist")
    assert rep["history_jobs_removed"] > 0
    e2 = a2.predict(m)
    assert e2["summary"]["jobs"] == 0
    assert all(p["reliability"]["status"] == "insufficient" for p in e2["requests"].values())
    assert pl.proactive(m)["e3"]["settings"]["combinations"] > 0  # still runs, on priors


def test_recorded_outcome_feeds_learning_and_calibration():
    m = a1.load_business("nittany_table")
    e2 = a2.predict(m)
    cid, p = next(iter(e2["requests"].items()))
    n0 = len(m.data["history"]["jobs"])
    rec = a1.record_outcome(m, cid, p["cost_mean"], 20, True, p)
    assert rec["inside"] and len(m.data["history"]["jobs"]) == n0 + 1
    assert a2.predict(m)["summary"]["jobs"] == n0 + 1
    with pytest.raises(ValueError):
        a1.record_outcome(m, cid, -5, 1, True)


def test_policy_states_the_data_use_commitments_in_both_languages():
    en = " ".join(policy.POLICY["English"]["points"])
    es = " ".join(policy.POLICY["Español"]["points"])
    assert "only for the product you purchased" in en and "never sold" in en and "any other party" in en
    assert "solo para el producto que usted compró" in es and "nunca se venden" in es


def test_feedback_store_roundtrip(tmp_path, monkeypatch):
    from components import ui
    monkeypatch.setattr(ui, "FEEDBACK", tmp_path / "fb.jsonl")
    ui.save_feedback({"where": "test", "rating": "👍 Helpful", "comment": "ok"})
    rows = ui.load_feedback()
    assert rows[0]["where"] == "test" and json.dumps(rows)


def test_export_contains_provenance():
    out = json.loads(a1.export_json(a1.load_business("nittany_table")))
    assert out["sources"] and "missing_information" in out
