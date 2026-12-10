"""Tests for the E2 engine. Runs with the standard library:

    python -m unittest test_engine -v      (pytest test_engine.py also works)
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy import stats
from scipy.special import betaln

import benchmark as bm
import inference as inf
from data import generate_data as gd
from prediction import Engine, assess_cost, assess_duration, assess_rate, design_matrix

HERE = Path(__file__).resolve().parent


class TestBayesLinear(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        self.X = np.column_stack([np.ones(30), rng.normal(size=30), rng.normal(size=30)])
        self.y = self.X @ np.array([2.0, 0.5, -0.3]) + 0.3 * rng.standard_normal(30)

    def test_vague_prior_matches_ols(self):
        """With a near-flat prior the posterior mean is the OLS estimate."""
        prior = inf.RegressionPrior(np.zeros(3), np.full(3, 1e4), sigma_guess=0.3, a0=1.001)
        fit = inf.fit_bayes_linear(self.X, self.y, prior)
        ols = inf.fit_ols(self.X, self.y)
        np.testing.assert_allclose(fit.coef_mean(), ols.beta, atol=1e-5)

    def test_vague_prior_predictive_matches_ols_t_interval(self):
        """In the vague limit the posterior predictive is the classical t interval (n - p df)."""
        prior = inf.RegressionPrior(np.zeros(3), np.full(3, 1e4), a0=1e-6, b0_override=1e-8)
        X, y = self.X[:8], self.y[:8]
        xn = np.array([[1.0, 0.4, -0.7]])
        b = inf.fit_bayes_linear(X, y, prior).predictive(xn)
        o = inf.fit_ols(X, y).predictive(xn)
        b.log_scale_target = o.log_scale_target = False
        np.testing.assert_allclose(b.quantile([0.05, 0.95]), o.quantile([0.05, 0.95]), rtol=0.02)

    def test_matches_brute_force_posterior(self):
        """Grid-over-s2 posterior equals direct 2-D numerical Bayes for a one-coefficient model."""
        x = self.X[:8, 1:2]
        y = self.y[:8] - 2.0
        prior = inf.RegressionPrior(np.array([0.2]), np.array([0.5]), sigma_guess=0.4)
        fit = inf.fit_bayes_linear(x, y, prior)
        b = np.linspace(-3, 3, 1201)
        ls2 = np.linspace(np.log(1e-3), np.log(20), 1500)
        B, LS2 = np.meshgrid(b, ls2, indexing="ij")
        S2 = np.exp(LS2)
        resid = y[None, None, :] - B[..., None] * x[:, 0][None, None, :]
        lp = (-0.5 * len(y) * LS2 - 0.5 * np.sum(resid**2, -1) / S2
              + stats.norm.logpdf(B, 0.2, 0.5)
              + stats.invgamma.logpdf(S2, prior.a0, scale=prior.b0) + LS2)
        w = np.exp(lp - lp.max())
        w /= w.sum()
        self.assertAlmostEqual(float((w * B).sum()), float(fit.coef_mean()[0]), places=3)
        self.assertAlmostEqual(float((w * S2).sum()), fit.noise_var_mean(), places=3)
        self.assertAlmostEqual(float((w * (B - (w * B).sum()) ** 2).sum()), float(fit.coef_cov()[0, 0]), places=4)

    def test_prior_dominance_falls_with_data(self):
        prior = inf.RegressionPrior(np.zeros(3), np.ones(3))
        d5 = inf.fit_bayes_linear(self.X[:5], self.y[:5], prior).prior_dominance()
        d30 = inf.fit_bayes_linear(self.X, self.y, prior).prior_dominance()
        self.assertGreater(d5, d30)
        self.assertLess(d30, 0.25)

    def test_ols_not_estimable_with_too_few_rows(self):
        self.assertIsNone(inf.fit_ols(self.X[:3], self.y[:3]))

    def test_predictive_interval_calibrated(self):
        """Exact-Bayes check: when the truth is drawn from the prior, 90% predictive
        intervals must cover 90% at any n, even n = 5 with 3 coefficients."""
        rng = np.random.default_rng(6)
        prior = inf.RegressionPrior(np.array([2.0, 0.5, 0.0]), np.array([0.5, 0.3, 0.3]), sigma_guess=0.3)
        hits = []
        for _ in range(2000):
            beta = prior.m0 + rng.normal(size=3) * prior.coef_sd
            s2 = stats.invgamma.rvs(prior.a0, scale=prior.b0, random_state=rng)
            X = np.column_stack([np.ones(5), rng.normal(size=5), rng.normal(size=5)])
            y = X @ beta + np.sqrt(s2) * rng.standard_normal(5)
            xn = np.array([[1.0, rng.normal(), rng.normal()]])
            yn = xn @ beta + np.sqrt(s2) * rng.standard_normal(1)
            pred = inf.fit_bayes_linear(X, y, prior).predictive(xn)
            pred.log_scale_target = False
            lo, hi = pred.quantile([0.05, 0.95])[:, 0]
            hits.append(lo <= yn[0] <= hi)
        self.assertAlmostEqual(np.mean(hits), 0.90, delta=0.015)  # ~2.2 Monte Carlo SE


class TestCensoredWeibull(unittest.TestCase):
    def test_loglik_matches_scipy(self):
        t = np.array([1.0, 2.5, 4.0])
        ev = np.array([1, 0, 1], bool)
        k, lam = 1.7, 3.2
        expected = (stats.weibull_min.logpdf(t[ev], k, scale=lam).sum()
                    + stats.weibull_min.logsf(t[~ev], k, scale=lam).sum())
        got = inf.weibull_censored_loglik(t, ev, np.log(k), np.log(lam))
        self.assertAlmostEqual(float(got), float(expected), places=10)

    def test_recovers_parameters_under_heavy_censoring(self):
        rng = np.random.default_rng(3)
        T = 6.0 * rng.weibull(2.0, 400)
        C = rng.uniform(0, 10, 400)
        t, ev = np.minimum(T, C), T <= C
        post = inf.fit_weibull_censored(t, ev)
        k, lam = post.sample_params(rng, 4000)
        self.assertAlmostEqual(np.median(k), 2.0, delta=0.25)
        self.assertAlmostEqual(np.median(lam), 6.0, delta=0.5)
        mle = inf.fit_weibull_mle(t, ev)
        self.assertAlmostEqual(mle.shape, 2.0, delta=0.25)

    def test_ignoring_censoring_is_biased_but_model_is_not(self):
        rng = np.random.default_rng(4)
        T = 5.0 * rng.weibull(1.5, 300)
        C = rng.uniform(0, 8, 300)
        t, ev = np.minimum(T, C), T <= C
        true_mean = 5.0 * math.gamma(1 + 1 / 1.5)  # Weibull mean = scale * Gamma(1 + 1/k)
        cc = inf.fit_complete_case(t, ev)
        bayes_mean = inf.fit_weibull_censored(t, ev).sample(rng, 20000).mean()
        self.assertLess(cc.mean, 0.85 * true_mean)  # dropping open orders understates duration
        self.assertAlmostEqual(bayes_mean, true_mean, delta=0.1 * true_mean)

    def test_no_events_falls_back_to_prior_and_mle_refuses(self):
        t, ev = np.array([1.0, 2.0]), np.array([False, False])
        self.assertIsNone(inf.fit_weibull_mle(t, ev))
        self.assertIsNone(inf.fit_complete_case(t, ev))
        post = inf.fit_weibull_censored(t, ev)
        self.assertGreater(post.prior_dominance(), 0.5)


class TestPartialPooling(unittest.TestCase):
    def test_shrinks_toward_population(self):
        y, n = np.array([0, 3, 30]), np.array([3, 3, 100])
        post = inf.fit_partial_pooling(y, n)
        # 0/3 is pulled up, 3/3 is pulled down, the big segment barely moves
        self.assertGreater(post.mean(0), 0.05)
        self.assertLess(post.mean(1), 0.9)
        self.assertAlmostEqual(post.mean(2), 0.30, delta=0.03)
        self.assertGreater(post.shrinkage(0), post.shrinkage(2))

    def test_matches_brute_force_hierarchical_posterior(self):
        """Posterior mean of one segment equals a direct 3-D numerical integral."""
        y, n = np.array([1.0, 4.0]), np.array([5.0, 8.0])
        prior = inf.PoolingPrior()
        post = inf.fit_partial_pooling(y, n, prior, grid=160)
        mu = np.linspace(0.0025, 0.9975, 200)
        lk = np.linspace(prior.log_kappa_mean - 4, prior.log_kappa_mean + 4, 200)
        p = np.linspace(0.0025, 0.9975, 200)
        MU, LK, P = np.meshgrid(mu, lk, p, indexing="ij")
        K = np.exp(LK)
        lp = stats.norm.logpdf(LK, prior.log_kappa_mean, prior.log_kappa_sd)
        lp += stats.beta.logpdf(P, MU * K, (1 - MU) * K) + stats.binom.logpmf(y[0], n[0], P)
        # segment 2 integrated analytically (beta-binomial marginal)
        a, b = MU * K, (1 - MU) * K
        lp += betaln(a + y[1], b + n[1] - y[1]) - betaln(a, b)
        w = np.exp(lp - lp.max())
        self.assertAlmostEqual(float((w * P).sum() / w.sum()), post.mean(0), delta=0.005)

    def test_validation(self):
        with self.assertRaises(ValueError):
            inf.fit_partial_pooling([5], [3])

    def test_no_pooling_baseline_clips(self):
        r = inf.no_pooling_rates([0, 3], [3, 3])
        self.assertEqual(r[0], 0.01)
        self.assertEqual(r[1], 0.99)


class TestReliability(unittest.TestCase):
    def test_verdict_rules(self):
        self.assertEqual(assess_cost(2, 0.9, 2.0).to_json()["status"], "insufficient")
        self.assertEqual(assess_cost(50, 0.05, 1.05).to_json()["status"], "reliable")
        self.assertEqual(assess_cost(50, 0.05, 1.05, extrapolation=1.0).to_json()["status"], "limited")
        self.assertEqual(assess_duration(10, 1, 0.2).to_json()["status"], "insufficient")
        self.assertEqual(assess_duration(50, 40, 0.05).to_json()["status"], "reliable")
        self.assertEqual(assess_rate(0, 100, 0.2, 0.3).to_json()["status"], "limited")
        self.assertEqual(assess_rate(5, 6, 0.1, 0.2).to_json()["status"], "insufficient")

    def _payload(self, n):
        rng = np.random.default_rng(8)
        world = gd.draw_world(rng)
        o = gd.draw_orders(rng, world, n)
        c = gd.counts_by_segment(gd.draw_customers(rng, world, n))
        orders = [{"weight_kg": float(o["weight_kg"][i]), "distance_km": float(o["distance_km"][i]),
                   "cost_usd": float(o["cost_usd"][i]), "duration_days": float(o["duration_days"][i]),
                   "delivered": bool(o["delivered"][i])} for i in range(n)]
        responses = [{"segment": s, "offers": int(c[1][j]), "responses": int(c[0][j])}
                     for j, s in enumerate(gd.SEGMENTS) if c[1][j] > 0]
        return {"history": {"orders": orders, "responses": responses},
                "queries": {"orders": [{"weight_kg": 5, "distance_km": 300, "promised_days": 7}],
                            "segments": ["email"]}}

    def test_engine_flags_tiny_history_and_clears_large_one(self):
        eng = Engine(seed=0, draws=2000)
        small = eng.predict(self._payload(3))["orders"][0]
        big = eng.predict(self._payload(200))["orders"][0]
        self.assertEqual(small["cost_usd"]["reliability"]["status"], "insufficient")
        self.assertEqual(big["cost_usd"]["reliability"]["status"], "reliable")
        self.assertEqual(big["duration_days"]["reliability"]["status"], "reliable")
        self.assertGreater(small["cost_usd"]["interval"]["upper"] - small["cost_usd"]["interval"]["lower"],
                           big["cost_usd"]["interval"]["upper"] - big["cost_usd"]["interval"]["lower"])


class TestEngineIO(unittest.TestCase):
    def test_sample_output_schema(self):
        out = json.loads((HERE / "sample_output.json").read_text(encoding="utf-8"))
        for o in out["orders"]:
            for k in ("cost_usd", "duration_days"):
                d = o[k]
                self.assertLessEqual(d["interval"]["lower"], d["quantiles"]["q50"])
                self.assertLessEqual(d["quantiles"]["q50"], d["interval"]["upper"])
                self.assertAlmostEqual(sum(d["histogram"]["probabilities"]), 1.0, places=2)
                self.assertIn(d["reliability"]["status"], ("reliable", "limited", "insufficient"))
                self.assertIn("conventional", d)
        self.assertTrue(any(s["segment"] == "new_channel" for s in out["segments"]))

    def test_cli_is_deterministic_and_matches_committed_output(self):
        with tempfile.TemporaryDirectory() as td:
            outs = []
            for i in range(2):
                p = Path(td) / f"o{i}.json"
                subprocess.run([sys.executable, str(HERE / "prediction.py"), str(HERE / "sample_input.json"),
                                "-o", str(p)], check=True, cwd=HERE)
                outs.append(p.read_text(encoding="utf-8"))
        self.assertEqual(outs[0], outs[1])
        self.assertEqual(outs[0], (HERE / "sample_output.json").read_text(encoding="utf-8"))

    def test_rejects_bad_input(self):
        with self.assertRaises(ValueError):
            design_matrix([0.0], [100.0])
        with self.assertRaises(ValueError):
            inf.fit_weibull_censored([-1.0], [True])

    def test_empty_history_still_answers_with_insufficient(self):
        out = Engine(seed=0, draws=500).predict(
            {"history": {}, "queries": {"orders": [{"weight_kg": 5, "distance_km": 300}], "segments": ["x"]}})
        self.assertEqual(out["orders"][0]["cost_usd"]["reliability"]["status"], "insufficient")
        self.assertEqual(out["segments"][0]["response_rate"]["reliability"]["status"], "insufficient")


class TestBenchmark(unittest.TestCase):
    def test_crps_matches_normal_closed_form(self):
        rng = np.random.default_rng(0)
        draws = rng.standard_normal(20000)
        y = np.array([0.0, 1.0])
        exact = y * (2 * stats.norm.cdf(y) - 1) + 2 * stats.norm.pdf(y) - 1 / np.sqrt(np.pi)
        np.testing.assert_allclose(bm.crps_from_samples(draws, y), exact, atol=0.01)

    def test_benchmark_is_reproducible(self):
        a = bm.summarize(bm.run_replicated(2, 7, sizes=[5, 20], scenarios=["typical"]))
        b = bm.summarize(bm.run_replicated(2, 7, sizes=[5, 20], scenarios=["typical"]))
        self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()
