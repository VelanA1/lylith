"""End-to-end checks of both workflows on the real engines. Prints PROACTIVE_OK / REACTIVE_OK only
after every assertion passes.   usage: python tools/smoke_workflows.py proactive|reactive"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pipeline as pl  # noqa: E402
from adapters import e1_adapter as a1, e4_adapter as a4  # noqa: E402


def proactive():
    for slug in a1.BUSINESSES:
        m = a1.load_business(slug)
        # 1. import business information (E1 extraction of unseen emails)
        for name, text in a1.inbox(slug).items():
            r = a1.import_document(m, text, name)
            assert r["items_added"] >= 1 and r["valid"], (slug, name, r)
        res = pl.proactive(m)
        # 2. discover opportunities (E3) on E2-predicted costs
        rec = res["e3"]["recommended"]
        assert rec and rec["accepted"] and rec["expected_value"] > 0, slug
        fcfs = next(b for b in res["e3"]["baselines"] if "first come" in b["arrangement"]["label"])
        assert rec["expected_value"] > (fcfs["expected_value"] if fcfs["feasible"] else float("-inf")), slug
        assert any(b["unprofitable_alone"] for b in res["e3"]["bundles"]), f"{slug}: no bundle discovered"
        assert res["missed"]["recovered"], f"{slug}: no declined request recovered"
        # 3. statistical predictions with uncertainty + reliability (E2)
        preds = res["e2"]["requests"]
        assert preds and all(p["q05"] < p["cost_mean"] < p["q95"] for p in preds.values()), slug
        assert all(p["reliability"]["status"] in ("reliable", "limited", "insufficient") for p in preds.values())
        assert res["e2"]["summary"]["deliveries_censored"] > 0, f"{slug}: censoring not exercised"
        # 4. economic evaluation + validation (E4) and missing evidence / actions
        assert res["plan_validation"]["validation"]["status"] in ("VALIDATED", "INSUFFICIENT_EVIDENCE", "BEST_AVAILABLE")
        statuses = {r["decision_status"] for r in res["requests"]}
        assert "INSUFFICIENT_EVIDENCE" in statuses, f"{slug}: no decision needing evidence ({statuses})"
        assert res["evidence_board"] and res["alerts"], slug
        assert any(r["imported"] for r in res["requests"]), f"{slug}: imported request did not reach E3"
        print(f"{slug}: plan EV ${rec['expected_value']:,.0f} vs FCFS {fcfs['expected_value']}, "
              f"{len(res['missed']['recovered'])} declined requests recovered, statuses {sorted(statuses)}")
    print("PROACTIVE_OK")


def reactive():
    m = a1.load_business("nittany_table")
    e2, biz, meta = pl.build(m)
    rec = pl.proactive(m)["e3"]["recommended"]["arrangement"]
    base = pl.investigate(biz, rec, with_sensitivity=False)["evaluation"]
    assert base["feasible"] and len(base["samples"]) > 1000
    # modify price, expense, demand, capacity, requirements -> recalculated with uncertainty
    rid = rec["selections"][0]["request_id"]
    cheaper = {**rec, "selections": [{**s, "price": 100.0} if s["request_id"] == rid else s for s in rec["selections"]]}
    low_price = pl.investigate(biz, cheaper, with_sensitivity=False)["evaluation"]
    assert low_price["expected_value"] < base["expected_value"], "price cut did not lower value"
    shock = pl.investigate(biz, rec, {"cost_multiplier": 1.3, "demand_multiplier": 1.4}, with_sensitivity=True)
    assert shock["evaluation"]["expected_value"] < base["expected_value"] and shock["sensitivity"]
    broken = pl.investigate(biz, rec, {"resource_units": {"van": -2}}, with_sensitivity=False)["evaluation"]
    assert not broken["feasible"] and broken["violations"], "losing both vans should make the plan infeasible"
    strict = pl.investigate(biz, rec, {"requirements": {"min_prob_profit": 0.9999, "min_p05": 1e9}},
                            with_sensitivity=False)["evaluation"]
    assert not strict["accepted"], "impossible requirement should reject the plan"
    re_opt = pl.reoptimize(biz, {"resource_units": {"van": -1}})
    assert re_opt["recommended"] is not None
    sub = pl.reoptimize(biz, only=["C01", "C02", "C03"])
    assert set(s["request_id"] for s in sub["recommended"]["arrangement"]["selections"]) <= {"C01", "C02", "C03"}
    exp = pl.expansion(biz, "chef", 1, 200.0)
    assert exp["plan_value_after"] >= exp["plan_value_before"] - 1e-6
    # submit new evidence -> E4 update -> recommendation changes (E3 re-plan uses the posterior)
    res = pl.proactive(m)
    target = next(r for r in res["requests"] if r["decision_status"] == "INSUFFICIENT_EVIDENCE")
    dec = target["decision"]
    quote = dec["variables"]["cost"]["value"] * 1.6  # supplier comes back far higher than predicted
    pl.submit_evidence(m, target["cid"], [a4.observation_from_form(dec, "cost_quote", quote)], "Firm supplier quote")
    after = next(r for r in pl.proactive(m)["requests"] if r["cid"] == target["cid"])
    diff = pl.diff_views(target, after)
    assert diff["changed"], "evidence did not change the recommendation"
    assert m.get("commitments", target["cid"])["evidence_override"]["cost_mean"] > dec["variables"]["cost"]["value"]
    # governance: removing the history source makes E2 fall back to priors and say so
    a1.remove_source(m, "src_hist")
    e2b = pl.predict(m)
    assert e2b["summary"]["jobs"] == 0
    assert all(p["reliability"]["status"] == "insufficient" for p in e2b["requests"].values())
    print(f"reactive: base EV ${base['expected_value']:,.0f}, shock EV ${shock['evaluation']['expected_value']:,.0f}, "
          f"evidence on {target['rid']}: {'; '.join(diff['lines'])}")
    print("REACTIVE_OK")


if __name__ == "__main__":
    {"proactive": proactive, "reactive": reactive}[sys.argv[1]]()
