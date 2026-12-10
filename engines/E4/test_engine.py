"""E4 tests. Run: python -m unittest test_engine -v   (or: python -m pytest test_engine.py)"""

import io
import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy import stats

import demo
import evidence
import feedback

HERE = Path(__file__).resolve().parent
DECISIONS = {d["id"]: d for d in json.loads((HERE / "data" / "decisions.json").read_text(encoding="utf-8"))}
TRUTH = json.loads((HERE / "data" / "ground_truth.json").read_text(encoding="utf-8"))


def one_var(mean, sd, materiality=1000, cost=10, formula="x"):
    return {"id": "t", "profit_formula": formula, "materiality": materiality,
            "variables": {"x": {"dist": "normal", "mean": mean, "sd": sd, "obs_sd": sd,
                                "info": {"request": "measure x", "cost": cost}}}}


class FormulaTests(unittest.TestCase):
    def test_arithmetic_and_min_max_on_arrays(self):
        env = {"a": np.array([1.0, 5.0]), "b": 3.0}
        out = evidence.evaluate("min(a, b) * 2 - max(a, b, 4) / 2 + -a ** 2", env)
        np.testing.assert_allclose(out, [1 * 2 - 4 / 2 - 1, 3 * 2 - 5 / 2 - 25])

    def test_rejects_code_injection(self):
        for bad in ("__import__('os').system('echo hi')", "a.real", "(lambda: 1)()", "a if b else 1",
                    "abs(a)", "min(a)", "'text'"):
            with self.assertRaises(ValueError, msg=bad):
                evidence.evaluate(bad, {"a": 1.0, "b": 2.0})

    def test_unknown_variable_and_bad_decisions_rejected(self):
        with self.assertRaisesRegex(ValueError, "unknown variable 'zz'"):
            evidence.analyze(one_var(1, 1, formula="x + zz"))
        for patch in ({"dist": "lognormal"}, {"sd": -1}, {"mean": float("nan")}):
            d = one_var(1, 1)
            d["variables"]["x"].update(patch)
            with self.assertRaises(ValueError):
                evidence.analyze(d)
        d = one_var(1, 1)
        d["materiality"] = 0
        with self.assertRaises(ValueError):
            evidence.analyze(d)


class ValueOfInformationTests(unittest.TestCase):
    def test_evpi_matches_closed_form_for_normal_profit(self):
        for m, s in ((300.0, 1000.0), (-500.0, 800.0)):
            a = evidence.analyze(one_var(m, s), n_samples=200000)
            z = m / s
            exact = s * stats.norm.pdf(z) + m * stats.norm.cdf(z) - max(m, 0)
            self.assertAlmostEqual(a["validation"]["evpi"], exact, delta=0.02 * exact)
            # With one uncertain variable, EVPPI of that variable is the whole EVPI.
            self.assertAlmostEqual(a["variables"][0]["evppi"], exact, delta=0.03 * exact)
            self.assertAlmostEqual(a["recommendation"]["p_profitable"], stats.norm.cdf(z), delta=0.01)

    def test_irrelevant_and_known_variables_have_zero_value(self):
        d = one_var(100, 1000)
        d["variables"]["unused"] = {"dist": "normal", "mean": 5, "sd": 50, "info": {"request": "r", "cost": 1}}
        d["variables"]["k"] = {"dist": "fixed", "value": 3}
        a = evidence.analyze(d)
        rows = {r["variable"]: r for r in a["variables"]}
        self.assertEqual(rows["unused"]["evppi"], 0.0)
        self.assertEqual(rows["k"]["evppi"], 0.0)
        self.assertFalse(rows["unused"]["information_gap"])
        self.assertNotIn("unused", [q["variable"] for q in a["information_requests"]])

    def test_breakeven_matches_analytic_threshold(self):
        d = {"id": "b", "materiality": 100, "profit_formula": "q * (p - c) - f",
             "variables": {"q": {"dist": "fixed", "value": 1000}, "p": {"dist": "fixed", "value": 50},
                           "f": {"dist": "fixed", "value": 20000},
                           "c": {"dist": "normal", "mean": 28, "sd": 5, "info": {"request": "quote", "cost": 1}}}}
        a = evidence.analyze(d)
        row = a["variables"][0]
        self.assertAlmostEqual(row["breakeven"], 50 - 20000 / 1000, delta=0.05)  # 30
        self.assertTrue(row["decision_critical"])
        self.assertIn("flips to decline if it is above 30", a["information_requests"][0]["text"])

    def test_requests_are_ranked_by_net_value_and_only_worthwhile(self):
        a = evidence.analyze(DECISIONS["launch"])
        nets = [q["net_value"] for q in a["information_requests"]]
        self.assertEqual(nets, sorted(nets, reverse=True))
        self.assertTrue(all(n > 0 for n in nets))
        self.assertEqual([q["rank"] for q in a["information_requests"]], list(range(1, len(nets) + 1)))
        self.assertEqual(a["information_requests"][0]["variable"], "conversion_rate")

    def test_validation_statuses(self):
        expect = {"launch": "INSUFFICIENT_EVIDENCE", "warehouse": "INSUFFICIENT_EVIDENCE",
                  "campaign": "VALIDATED", "contract": "INSUFFICIENT_EVIDENCE", "lease": "BEST_AVAILABLE"}
        for did, status in expect.items():
            a = evidence.analyze(DECISIONS[did])
            self.assertEqual(a["validation"]["status"], status, did)
            v = a["validation"]
            if status == "VALIDATED":
                self.assertGreaterEqual(v["confidence"], v["required_confidence"])
                self.assertLessEqual(v["evpi"], v["materiality"])
                self.assertEqual(a["information_requests"], [])
            if status == "BEST_AVAILABLE":
                self.assertEqual(a["information_requests"], [])

    def test_scenarios_are_ordered(self):
        for d in DECISIONS.values():
            s = evidence.analyze(d)["scenarios"]
            self.assertLessEqual(s["pessimistic"], s["base"], d["id"])
            self.assertLessEqual(s["base"], s["optimistic"], d["id"])

    def test_analysis_is_deterministic(self):
        d = DECISIONS["contract"]
        self.assertEqual(json.dumps(evidence.analyze(d)), json.dumps(evidence.analyze(d)))
        self.assertNotEqual(evidence.analyze(d, seed=1)["recommendation"],
                            evidence.analyze(d)["recommendation"])


class BayesianUpdateTests(unittest.TestCase):
    def test_normal_update_matches_conjugate_formula(self):
        d = one_var(100, 20)
        d["variables"]["x"]["obs_sd"] = 10
        new, log = feedback.apply_observation(d, {"variable": "x", "values": [130, 140]})
        prec = 1 / 20 ** 2 + 2 / 10 ** 2
        self.assertAlmostEqual(new["variables"]["x"]["mean"], (100 / 400 + 270 / 100) / prec)
        self.assertAlmostEqual(new["variables"]["x"]["sd"], prec ** -0.5)
        self.assertEqual(new["variables"]["x"]["status"], "observed")
        self.assertEqual(d["variables"]["x"]["mean"], 100, "input decision must not be mutated")

    def test_beta_update_from_counts_and_from_raw_outcomes_agree(self):
        d = DECISIONS["launch"]
        a, _ = feedback.apply_observation(d, {"variable": "conversion_rate", "successes": 3, "trials": 10})
        b, _ = feedback.apply_observation(d, {"variable": "conversion_rate", "values": [1, 1, 1] + [0] * 7})
        for x in (a, b):
            self.assertEqual((x["variables"]["conversion_rate"]["alpha"], x["variables"]["conversion_rate"]["beta"]),
                             (3 + 3, 47 + 7))

    def test_sequential_updates_equal_one_batch(self):
        d = DECISIONS["launch"]
        seq, _ = feedback.apply_observations(d, [{"variable": "unit_cost", "values": [72]},
                                                 {"variable": "unit_cost", "values": [76]}])
        batch, _ = feedback.apply_observation(d, {"variable": "unit_cost", "values": [72, 76]})
        for k in ("mean", "sd"):
            self.assertAlmostEqual(seq["variables"]["unit_cost"][k], batch["variables"]["unit_cost"][k])

    def test_exact_value_makes_variable_known(self):
        new, _ = feedback.apply_observation(DECISIONS["launch"], {"variable": "fixed_cost", "exact": 125000})
        v = new["variables"]["fixed_cost"]
        self.assertEqual((v["dist"], v["value"], v["status"]), ("fixed", 125000.0, "known"))
        row = {r["variable"]: r for r in evidence.analyze(new)["variables"]}["fixed_cost"]
        self.assertEqual(row["evppi"], 0.0)

    def test_bad_observations_are_rejected(self):
        d = DECISIONS["launch"]
        bad = [{"variable": "nope", "values": [1]},
               {"variable": "conversion_rate", "successes": 5, "trials": 3},
               {"variable": "conversion_rate", "values": [0.5]},
               {"variable": "unit_cost", "values": []},
               {"variable": "unit_cost", "values": [float("nan")]},
               {"variable": "price", "values": [100]},
               {"variable": "conversion_rate", "exact": 2}]
        for o in bad:
            with self.assertRaises(ValueError, msg=o):
                feedback.apply_observation(d, o)

    def test_posterior_converges_to_truth(self):
        rng = np.random.default_rng(0)
        d = DECISIONS["warehouse"]
        truth = TRUTH["warehouse"]["saving_per_unit"]
        obs = list(truth + 0.2 * rng.standard_normal(400))
        new, _ = feedback.apply_observation(d, {"variable": "saving_per_unit", "values": obs})
        v = new["variables"]["saving_per_unit"]
        self.assertLess(abs(v["mean"] - truth), 0.03)
        self.assertLess(v["sd"], 0.15 / 5)

    def test_updating_one_variable_keeps_other_draws(self):
        d = DECISIONS["launch"]
        new, _ = feedback.apply_observation(d, {"variable": "unit_cost", "values": [90]})
        a = evidence.draw("market_size", d["variables"]["market_size"], 100, 7)
        b = evidence.draw("market_size", new["variables"]["market_size"], 100, 7)
        np.testing.assert_array_equal(a, b)


class ReevaluationTests(unittest.TestCase):
    def test_new_customer_evidence_flips_the_launch(self):
        """Completion criterion: decision-critical information changes the recommendation."""
        a0 = evidence.analyze(DECISIONS["launch"])
        self.assertEqual(a0["recommendation"]["action"], "pursue")
        self.assertIn("conversion_rate", a0["decision_critical"])
        result, _ = feedback.reevaluate(DECISIONS["launch"],
                                        [{"variable": "conversion_rate", "successes": 14, "trials": 400}])
        self.assertTrue(result["changes"]["recommendation_changed"])
        self.assertEqual(result["updated"]["recommendation"]["action"], "decline")

    def test_contract_evidence_changes_validation_without_flip(self):
        loop, _ = feedback.acquisition_loop(DECISIONS["contract"], feedback.pool_from_observations(
            feedback.load_observations(HERE / "data" / "observations" / "contract.csv")))
        c = loop["changes"]
        self.assertFalse(c["recommendation_changed"])
        self.assertEqual(c["status"], ["INSUFFICIENT_EVIDENCE", "VALIDATED"])

    def test_acquisition_loop_reaches_the_truth_on_every_decision(self):
        for did, d in DECISIONS.items():
            pool = feedback.pool_from_observations(
                feedback.load_observations(HERE / "data" / "observations" / f"{did}.csv"))
            loop, _ = feedback.acquisition_loop(d, pool)
            best = "pursue" if evidence.evaluate(d["profit_formula"], TRUTH[did]) > 0 else "decline"
            self.assertEqual(loop["final"]["recommendation"]["action"], best, did)
            self.assertNotEqual(loop["final"]["validation"]["status"], "INSUFFICIENT_EVIDENCE", did)
            for r in loop["rounds"]:  # each round bought the then-top-ranked available request
                self.assertIn("requested", r)

    def test_csv_rows_group_into_batches(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "o.csv"
            p.write_text("variable,value,source\nunit_cost,71,quote A\nunit_cost,73,quote A\n"
                         "conversion_rate,1,pilot\nconversion_rate,0,pilot\n", encoding="utf-8")
            obs = feedback.load_observations(p)
            self.assertEqual(obs, [{"variable": "unit_cost", "values": [71.0, 73.0], "source": "quote A"},
                                   {"variable": "conversion_rate", "values": [1.0, 0.0], "source": "pilot"}])
            new, _ = feedback.apply_observations(DECISIONS["launch"], obs)
            self.assertEqual(new["variables"]["conversion_rate"]["alpha"], 4)

    def test_interactive_entry(self):
        answers = iter(["bogus", "conversion_rate", "pilot", "9", "5",   # rejected: successes > trials
                        "conversion_rate", "pilot", "2", "50",
                        "unit_cost", "quote", "71, 73", "fixed_cost", "contract", "=125000", ""])
        out = io.StringIO()
        obs = feedback.prompt_observations(DECISIONS["launch"], input_fn=lambda _: next(answers),
                                           print_fn=lambda *a: print(*a, file=out))
        self.assertEqual(obs, [{"variable": "conversion_rate", "successes": 2, "trials": 50, "source": "pilot"},
                               {"variable": "unit_cost", "values": [71.0, 73.0], "source": "quote"},
                               {"variable": "fixed_cost", "exact": 125000.0, "source": "contract"}])
        self.assertIn("unknown variable", out.getvalue())
        self.assertIn("rejected", out.getvalue())


class SampleAndCliTests(unittest.TestCase):
    def test_sample_output_matches_committed_file(self):
        committed = (HERE / "sample_output.json").read_text(encoding="utf-8")
        self.assertEqual(demo.dumps(demo.sample_output()), committed)
        out = json.loads(committed)
        for k in ("initial", "observations_applied", "updated", "changes"):
            self.assertIn(k, out)
        self.assertEqual(out["initial"]["validation"]["status"], "INSUFFICIENT_EVIDENCE")
        self.assertTrue(out["changes"]["recommendation_changed"] or out["changes"]["validation_changed"])

    def test_feedback_cli_writes_reevaluation(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "r.json"
            p = subprocess.run([sys.executable, "feedback.py", "sample_input.json", "--out", str(out)],
                               cwd=HERE, capture_output=True, text=True, timeout=300)
            self.assertEqual(p.returncode, 0, p.stderr)
            self.assertIn("Recommendation changed from PURSUE to DECLINE", p.stdout)
            self.assertEqual(json.loads(out.read_text(encoding="utf-8"))["changes"],
                             demo.sample_output()["changes"])


if __name__ == "__main__":
    unittest.main()
