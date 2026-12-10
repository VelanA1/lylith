# E2 — Small-data statistical engine

Predicts fulfillment **cost**, fulfillment **duration** and **customer response** from as few as
5 historical observations. Every prediction comes back as a full predictive distribution and an
uncertainty interval. Each one also carries an explicit verdict on whether the data are enough
to rely on it. Each advanced method is benchmarked against the conventional approach a
practitioner would otherwise use, on held-out test data, at n = 5, 10, 20 and 50.

| Assigned capability | Where it lives |
|---|---|
| Sparse-data modeling | Informative-prior Bayesian regression (cost), hierarchical partial pooling (response) — `inference.py` |
| Predictive modeling | `prediction.py` (`Engine`), Monte Carlo predictive distributions for cost, duration, response counts |
| Missing & censored data inference | Right-censored Weibull posterior for orders still in transit — `inference.fit_weibull_censored` |
| Uncertainty assessment | Predictive intervals, posterior-vs-prior diagnostics, reliability verdicts — `prediction.assess_*`; checked for calibration in `benchmark.py` |

## Quick start

```bash
pip install -r requirements.txt          # numpy, scipy (nothing else)
python demo.py                           # walk-through at n = 5, 10, 20, 50
python prediction.py sample_input.json -o sample_output.json
python -m unittest test_engine -v        # 22 tests, ~15 s
python benchmark.py --update-readme      # full benchmark (~8 min), rewrites results/ and the table below
python data/generate_data.py             # regenerate the fixed datasets and sample_input.json
```

Everything is seeded. Running the same command twice gives byte-identical output.

## Files

```
E2/
├── inference.py        methods + conventional baselines                 (Person 1)
├── benchmark.py        replicated + fixed-dataset benchmark             (Person 1)
├── results/            benchmark output (CSV, JSON, summary.md)         (Person 1)
├── prediction.py       Engine, reliability verdicts, JSON CLI           (Person 2)
├── sample_input.json   example request (20 orders, 20 offers)           (Person 2)
├── sample_output.json  engine output for sample_input.json              (Person 2)
├── demo.py             narrated walk-through                            (Person 2)
├── test_engine.py      unit + statistical correctness tests             (Person 2)
├── data/               generator + fixed train/test CSVs + ground truth (Person 2)
├── requirements.txt                                                      (both)
└── README.md                                                             (both)
```

## Data

There is no public dataset that pairs per-order fulfillment cost, censored delivery times and
segment-level offer responses, so the data are synthetic (`data/generate_data.py`), with
**known ground truth** so that accuracy and interval coverage can be measured exactly.

* **Orders**: weight ~ lognormal around 5 kg, distance ~ lognormal around 300 km.
  `log cost = b0 + b1·log(weight/5) + b2·log(distance/300) + N(0, σ²)`.
  Duration ~ Weibull(shape k, scale λ). Each training order has an observation cutoff drawn
  uniformly between 0.5 λ and 3 λ after it was placed. Orders not delivered by then are
  **right-censored** (`delivered: false`, `duration_days` = time elapsed so far). About 20–30%
  of training orders are censored. Test orders are never censored.
* **Customer response**: six segments (email, sms, web_banner, call_center, partner_referral,
  direct_mail) get offers in fixed shares (30/25/15/12/10/8%). Segment rates come from
  Beta(μκ, (1−μ)κ). With n = 20 offers, the smallest segments see one or two offers or none.
* **Worlds.** Every benchmark replication draws its own true parameters, so the methods
  are tested across many plausible businesses, not tuned to one:
  * `typical`: parameters in the range the priors expect (but the priors are deliberately not
    centred on the truth: e.g. prior cost intercept 2.4 vs world mean 2.5).
  * `shifted`: a new market far from the priors (cost intercept ≈ 3.4, i.e. 2.7× pricier; heavy,
    slow deliveries with λ ≈ 10–16 days; response rates around 0.5). This is the stress
    test for every prior-based method.
* **Fixed dataset** (`data/*.csv`, seed 2026): 50 training orders, 500 test orders, 50 training
  and 2000 test customers, with `ground_truth.json`. The demo and sample JSON use it.
  The training draw happens to be unlucky for email (0 responses in 13 offers vs a true rate of
  0.316). That is a real illustration of small-sample noise, and it was kept on purpose.

## Methods

Three methods were chosen (the brief asks for two or three), plus Monte Carlo simulation as the
common way to turn every posterior into a predictive distribution.

### 1. Cost — Bayesian regression with informative priors (sparse-data modeling)

* Model: `log cost = Xβ + ε`, `ε ~ N(0, σ²)`, with independent priors
  `β ~ N(m0, diag(sd²))` (m0 = [2.4, 0.5, 0.25], sd = [0.6, 0.3, 0.2]) and
  `σ² ~ InvGamma(3, 2·0.35²)`.
* Inference: given σ² the posterior of β is exactly Gaussian. σ² is integrated on a two-stage
  one-dimensional grid, so the only approximation is a 1-D quadrature. The predictive is a
  mixture of normals over the grid, and quantiles come from bisection on the mixture CDF.
* Why not the textbook Normal-Inverse-Gamma conjugate prior? It was the first version, and a
  calibration test caught it. NIG scales the coefficient prior by σ². When that prior is
  broader than the truth (the usual case), it understates σ², and 90% intervals covered only
  85%. The independent prior reproduces the OLS t interval in the vague limit and is exactly
  calibrated when the truth is drawn from the prior. Both properties are unit tests.
* **Baseline:** OLS on log cost with the classical t prediction interval (needs n > 3).

### 2. Duration — Bayesian censored-data inference (missing & censored data)

* Model: Weibull(k, λ) with priors `log k ~ N(log 1.8, 0.5)`, `log λ ~ N(log 5 days, 0.7)`.
  Delivered orders contribute the density, open orders contribute the survival function
  `exp(−(t/λ)^k)`, so open orders say "it takes *at least* this long" instead of being dropped.
* Inference: exact grid posterior over (log k, log λ). A wide coarse grid finds the mass,
  then a 120×120 fine grid resolves it. Draws jitter within grid cells. Predictive
  distribution and `P(duration ≤ promised days)` come from Monte Carlo.
* **Baselines:** (a) *complete-case normal*: drop open orders, use mean ± t interval. This is
  what a spreadsheet does, and it is biased low because the slowest orders are the ones still
  open. (b) *Weibull MLE plug-in*: handles censoring correctly but ignores parameter uncertainty.
  It isolates the value of being Bayesian from the value of handling censoring.

### 3. Customer response — hierarchical partial pooling (sparse-data modeling)

* Model: `responses_j ~ Binomial(offers_j, p_j)`, `p_j ~ Beta(μκ, (1−μ)κ)`, hyperpriors
  `μ ~ Beta(1, 1)`, `log κ ~ N(log 15, 1)`.
* Inference: exact grid posterior over (μ, log κ) using the beta-binomial marginal likelihood.
  Segment rates are Beta given the hyperparameters, so their posterior is an exact mixture.
  A segment with 0/3 responses borrows strength from the others instead of being reported as 0%.
  An unseen segment (e.g. `new_channel`) gets the population predictive.
  `pooling_weight` = κ/(κ+n_j) reports how much of each estimate came from the population.
* **Baselines:** (a) *no pooling*: raw segment proportion with a Wald interval, clipped to
  [0.01, 0.99] so that 0/3 does not score infinite log loss (a generous concession); (b)
  *complete pooling*: one global proportion for every segment.

### Identifying when the data are insufficient

Every prediction carries `reliability.status` ∈ {`reliable`, `limited`, `insufficient`} plus
human-readable reasons. The rules are in `prediction.RULES`, and each one names the evidence it
uses:

| Signal | limited | insufficient |
|---|---|---|
| Posterior/prior variance ratio of the least-informed parameter (cost coefficients; Weibull k, λ). Measures how much of the answer is prior, not data | > 0.25 | > 0.5 |
| Cost: predictive interval width ÷ width if parameters were known. Separates "not enough data" from "costs are just noisy" | > 1.25 | > 1.6 |
| Fewer than 3 orders / fewer than 3 completed deliveries | | ✓ |
| More than half of the orders still open (censored) | ✓ | |
| Query outside the observed weight/distance range by > 0.5 log units (extrapolation) | ✓ | |
| Response: fewer than 10 offers in total | | ✓ |
| Response: segment never observed (pure population estimate) | ✓ | |
| Response: 90% interval for the rate wider than 0.20 / 0.35 | > 0.20 | > 0.35 |

The benchmark checks that these verdicts mean something. The table at the end of the results
compares actual error and coverage across the three verdicts.

## Interfaces

```python
import inference as inf
from prediction import Engine

fit = inf.fit_bayes_linear(X, log_cost, inf.RegressionPrior(m0, coef_sd))       # .predictive(Xq), .prior_dominance()
post = inf.fit_weibull_censored(durations, delivered)                            # .sample(rng, n), .logpdf(y, rng)
pool = inf.fit_partial_pooling(responses, offers)                                # .mean(j), .sample_rate(j, rng, n)
out = Engine(seed=0).predict({"history": {...}, "queries": {...}})               # same schema as the JSON files
```

Request (`sample_input.json`): `config` (seed, draws, interval level, optional prior
overrides under `priors.cost|duration|response`). It also holds `history.orders[]` (`weight_kg`,
`distance_km`, `cost_usd`, `duration_days`, `delivered`), `history.responses[]` (`segment`,
`offers`, `responses`), and `queries` (`orders[]` with an optional `promised_days`,
`segments[]`, `planned_offers{}`).

Response (`sample_output.json`): for each order, `cost_usd` and `duration_days`, each with
`mean`, `sd`, `quantiles` (q05…q95), `interval`, `histogram` (the predictive distribution),
`reliability`, and `conventional` (the baseline's answer for comparison). Duration adds
`prob_within_promised`. Each segment has `response_rate` (same fields), `pooling_weight`,
and, when planned offers are given, `expected_responses` (a predictive distribution of counts).

## Benchmark design

* For each scenario (`typical`, `shifted`) × replication (200) the harness draws one true world,
  a held-out test set (300 orders, 2000 customers), and for each n ∈ {5, 10, 20, 50} an independent
  training sample. Methods only see the training sample.
* Scores, all on the test set: **CRPS** (proper score for the whole predictive distribution;
  cost on the log scale, duration in days), **log score** (mean log predictive density),
  **coverage** of the 90% interval (target 0.90), interval **width**, **MAE** of the point
  forecast (predictive median for cost and duration; the rate itself, against the true rate,
  for response). Response also gets **log loss** and **Brier** on held-out customers.
* `win` is the share of paired replications where the advanced method beat that baseline on
  the primary metric. `avail` counts replications where the method could produce an answer at
  all (OLS needs n > 3; complete-case needs 2 delivered orders; the MLE needs to converge).
* A second, single-run track uses the fixed CSVs with nested training sets (first n rows).

## Results

These are the actual numbers produced by `python benchmark.py --update-readme`. Nothing was
edited by hand. The same table is in `results/summary.md`, and per-replication values are in
`results/benchmark_runs.csv`.

<!-- BENCHMARK:START -->
Settings: 200 replications per scenario and n, seed 20261206, 300 held-out orders and 2000 held-out customers per replication, 90% intervals. Means over replications (width: median). `win` = share of paired replications where the advanced method beats that baseline on the primary metric (CRPS for cost and duration, log loss for response).

#### Replicated, typical worlds

**Fulfillment cost (CRPS and log score on log-cost; width = q95/q05 ratio; MAE in $)**

| n | method | avail | crps | logscore | coverage | width | mae | win |
|---|---|---|---|---|---|---|---|---|
| 5 | bayes_regression | 200/200 | 0.233 | -0.530 | 0.901 | 3.492 | 4.831 |  |
| 5 | ols_t_interval | 200/200 | 0.334 | -0.962 | 0.916 | 9.661 | 7.806 | 0.95 |
| 10 | bayes_regression | 200/200 | 0.218 | -0.462 | 0.894 | 3.241 | 4.568 |  |
| 10 | ols_t_interval | 200/200 | 0.233 | -0.548 | 0.907 | 3.868 | 4.921 | 0.86 |
| 20 | bayes_regression | 200/200 | 0.209 | -0.410 | 0.896 | 3.158 | 4.396 |  |
| 20 | ols_t_interval | 200/200 | 0.214 | -0.439 | 0.902 | 3.390 | 4.519 | 0.77 |
| 50 | bayes_regression | 200/200 | 0.199 | -0.357 | 0.896 | 3.140 | 4.163 |  |
| 50 | ols_t_interval | 200/200 | 0.200 | -0.361 | 0.898 | 3.220 | 4.176 | 0.64 |

**Fulfillment duration in days (training data right-censored)**

| n | method | avail | crps | logscore | coverage | width | mae | win |
|---|---|---|---|---|---|---|---|---|
| 5 | bayes_censored_weibull | 200/200 | 1.758 | -2.473 | 0.927 | 11.615 | 2.436 |  |
| 5 | complete_case_normal | 196/200 | 1.839 | -2.654 | 0.888 | 11.175 | 2.449 | 0.81 |
| 5 | weibull_mle_plugin | 198/200 | 1.943 | -29728.563 | 0.751 | 6.622 | 2.600 | 0.69 |
| 10 | bayes_censored_weibull | 200/200 | 1.683 | -2.420 | 0.918 | 9.966 | 2.352 |  |
| 10 | complete_case_normal | 200/200 | 1.726 | -2.559 | 0.868 | 8.530 | 2.363 | 0.70 |
| 10 | weibull_mle_plugin | 197/200 | 1.716 | -2.583 | 0.832 | 7.473 | 2.385 | 0.60 |
| 20 | bayes_censored_weibull | 200/200 | 1.625 | -2.373 | 0.906 | 9.418 | 2.291 |  |
| 20 | complete_case_normal | 200/200 | 1.658 | -2.486 | 0.868 | 8.442 | 2.297 | 0.69 |
| 20 | weibull_mle_plugin | 199/200 | 1.634 | -2.406 | 0.859 | 8.366 | 2.299 | 0.61 |
| 50 | bayes_censored_weibull | 200/200 | 1.598 | -2.349 | 0.900 | 8.740 | 2.265 |  |
| 50 | complete_case_normal | 200/200 | 1.630 | -2.469 | 0.868 | 8.020 | 2.268 | 0.75 |
| 50 | weibull_mle_plugin | 198/200 | 1.602 | -2.356 | 0.883 | 8.213 | 2.268 | 0.53 |

**Customer response rate by segment (6 segments)**

| n | method | avail | logloss | brier | coverage | width | mae | win |
|---|---|---|---|---|---|---|---|---|
| 5 | partial_pooling | 200/200 | 0.553 | 0.184 | 0.941 | 0.622 | 0.136 |  |
| 5 | complete_pooling_wald | 200/200 | 0.664 | 0.191 | 0.607 | 0.494 | 0.151 | 0.56 |
| 5 | no_pooling_wald | 200/200 | 1.045 | 0.247 | 0.134 | 0.000 | 0.229 | 0.96 |
| 10 | partial_pooling | 200/200 | 0.537 | 0.177 | 0.921 | 0.514 | 0.116 |  |
| 10 | complete_pooling_wald | 200/200 | 0.576 | 0.179 | 0.698 | 0.408 | 0.125 | 0.59 |
| 10 | no_pooling_wald | 200/200 | 0.926 | 0.229 | 0.259 | 0.157 | 0.205 | 0.98 |
| 20 | partial_pooling | 200/200 | 0.517 | 0.168 | 0.916 | 0.413 | 0.091 |  |
| 20 | complete_pooling_wald | 200/200 | 0.530 | 0.170 | 0.726 | 0.294 | 0.096 | 0.56 |
| 20 | no_pooling_wald | 200/200 | 0.768 | 0.203 | 0.415 | 0.280 | 0.166 | 0.99 |
| 50 | partial_pooling | 200/200 | 0.499 | 0.162 | 0.923 | 0.322 | 0.068 |  |
| 50 | complete_pooling_wald | 200/200 | 0.507 | 0.164 | 0.638 | 0.189 | 0.076 | 0.69 |
| 50 | no_pooling_wald | 200/200 | 0.581 | 0.175 | 0.663 | 0.347 | 0.104 | 0.93 |

#### Replicated, shifted worlds (priors off-target)

**Fulfillment cost (CRPS and log score on log-cost; width = q95/q05 ratio; MAE in $)**

| n | method | avail | crps | logscore | coverage | width | mae | win |
|---|---|---|---|---|---|---|---|---|
| 5 | bayes_regression | 200/200 | 0.255 | -0.619 | 0.878 | 3.705 | 13.790 |  |
| 5 | ols_t_interval | 200/200 | 0.328 | -0.957 | 0.919 | 9.831 | 20.523 | 0.79 |
| 10 | bayes_regression | 200/200 | 0.232 | -0.527 | 0.881 | 3.329 | 12.614 |  |
| 10 | ols_t_interval | 200/200 | 0.241 | -0.592 | 0.898 | 3.885 | 13.390 | 0.59 |
| 20 | bayes_regression | 200/200 | 0.214 | -0.438 | 0.889 | 3.257 | 11.757 |  |
| 20 | ols_t_interval | 200/200 | 0.216 | -0.456 | 0.896 | 3.477 | 12.027 | 0.56 |
| 50 | bayes_regression | 200/200 | 0.202 | -0.364 | 0.897 | 3.126 | 11.062 |  |
| 50 | ols_t_interval | 200/200 | 0.202 | -0.367 | 0.900 | 3.197 | 11.089 | 0.55 |

**Fulfillment duration in days (training data right-censored)**

| n | method | avail | crps | logscore | coverage | width | mae | win |
|---|---|---|---|---|---|---|---|---|
| 5 | bayes_censored_weibull | 200/200 | 6.454 | -3.664 | 0.826 | 27.687 | 8.770 |  |
| 5 | complete_case_normal | 194/200 | 6.786 | -3.989 | 0.822 | 29.826 | 8.730 | 0.73 |
| 5 | weibull_mle_plugin | 198/200 | 7.689 | -278.791 | 0.752 | 25.708 | 9.540 | 0.75 |
| 10 | bayes_censored_weibull | 200/200 | 6.268 | -3.603 | 0.856 | 30.657 | 8.582 |  |
| 10 | complete_case_normal | 200/200 | 6.580 | -4.027 | 0.799 | 25.277 | 8.543 | 0.81 |
| 10 | weibull_mle_plugin | 200/200 | 6.537 | -3.824 | 0.826 | 29.430 | 8.813 | 0.68 |
| 20 | bayes_censored_weibull | 200/200 | 6.123 | -3.554 | 0.883 | 31.490 | 8.453 |  |
| 20 | complete_case_normal | 200/200 | 6.448 | -4.081 | 0.807 | 23.795 | 8.427 | 0.92 |
| 20 | weibull_mle_plugin | 200/200 | 6.176 | -3.579 | 0.872 | 31.329 | 8.494 | 0.57 |
| 50 | bayes_censored_weibull | 200/200 | 6.026 | -3.531 | 0.891 | 33.368 | 8.347 |  |
| 50 | complete_case_normal | 200/200 | 6.404 | -4.243 | 0.797 | 22.852 | 8.355 | 0.97 |
| 50 | weibull_mle_plugin | 200/200 | 6.036 | -3.538 | 0.888 | 33.438 | 8.350 | 0.59 |

**Customer response rate by segment (6 segments)**

| n | method | avail | logloss | brier | coverage | width | mae | win |
|---|---|---|---|---|---|---|---|---|
| 5 | partial_pooling | 200/200 | 0.735 | 0.266 | 0.917 | 0.686 | 0.154 |  |
| 5 | complete_pooling_wald | 200/200 | 0.859 | 0.288 | 0.769 | 0.721 | 0.197 | 0.90 |
| 5 | no_pooling_wald | 200/200 | 1.396 | 0.352 | 0.237 | 0.250 | 0.298 | 1.00 |
| 10 | partial_pooling | 200/200 | 0.711 | 0.257 | 0.911 | 0.581 | 0.134 |  |
| 10 | complete_pooling_wald | 200/200 | 0.734 | 0.266 | 0.770 | 0.510 | 0.154 | 0.76 |
| 10 | no_pooling_wald | 200/200 | 1.298 | 0.335 | 0.393 | 0.321 | 0.271 | 0.98 |
| 20 | partial_pooling | 200/200 | 0.689 | 0.247 | 0.914 | 0.489 | 0.108 |  |
| 20 | complete_pooling_wald | 200/200 | 0.701 | 0.253 | 0.746 | 0.360 | 0.121 | 0.75 |
| 20 | no_pooling_wald | 200/200 | 1.058 | 0.300 | 0.568 | 0.413 | 0.213 | 0.99 |
| 50 | partial_pooling | 200/200 | 0.674 | 0.240 | 0.902 | 0.383 | 0.088 |  |
| 50 | complete_pooling_wald | 200/200 | 0.688 | 0.247 | 0.595 | 0.231 | 0.108 | 0.72 |
| 50 | no_pooling_wald | 200/200 | 0.766 | 0.258 | 0.790 | 0.473 | 0.133 | 0.92 |

#### Fixed dataset (data/*.csv, single run)

**Fulfillment cost (CRPS and log score on log-cost; width = q95/q05 ratio; MAE in $)**

| n | method | avail | crps | logscore | coverage | width | mae | win |
|---|---|---|---|---|---|---|---|---|
| 5 | bayes_regression | 1/1 | 0.314 | -0.848 | 0.864 | 5.408 | 4.874 |  |
| 5 | ols_t_interval | 1/1 | 0.432 | -1.249 | 1.000 | 137.095 | 5.706 | 1.00 |
| 10 | bayes_regression | 1/1 | 0.308 | -0.826 | 0.944 | 7.734 | 4.884 |  |
| 10 | ols_t_interval | 1/1 | 0.502 | -1.280 | 0.860 | 11.485 | 7.852 | 1.00 |
| 20 | bayes_regression | 1/1 | 0.276 | -0.742 | 0.966 | 7.871 | 4.324 |  |
| 20 | ols_t_interval | 1/1 | 0.283 | -0.811 | 0.984 | 11.124 | 4.304 | 1.00 |
| 50 | bayes_regression | 1/1 | 0.289 | -0.758 | 0.946 | 6.578 | 4.533 |  |
| 50 | ols_t_interval | 1/1 | 0.295 | -0.782 | 0.950 | 7.233 | 4.626 | 1.00 |

**Fulfillment duration in days (training data right-censored)**

| n | method | avail | crps | logscore | coverage | width | mae | win |
|---|---|---|---|---|---|---|---|---|
| 5 | bayes_censored_weibull | 1/1 | 1.694 | -2.527 | 0.762 | 5.613 | 2.279 |  |
| 5 | complete_case_normal | 1/1 | 1.741 | -2.702 | 0.726 | 5.771 | 2.296 | 1.00 |
| 5 | weibull_mle_plugin | 1/1 | 1.841 | -4.702 | 0.530 | 3.620 | 2.315 | 1.00 |
| 10 | bayes_censored_weibull | 1/1 | 1.438 | -2.324 | 0.956 | 11.239 | 1.972 |  |
| 10 | complete_case_normal | 1/1 | 1.651 | -2.672 | 0.718 | 5.274 | 2.156 | 1.00 |
| 10 | weibull_mle_plugin | 1/1 | 1.409 | -2.277 | 0.920 | 8.784 | 1.972 | 0.00 |
| 20 | bayes_censored_weibull | 1/1 | 1.453 | -2.311 | 0.906 | 7.945 | 2.059 |  |
| 20 | complete_case_normal | 1/1 | 1.875 | -3.567 | 0.550 | 3.890 | 2.344 | 1.00 |
| 20 | weibull_mle_plugin | 1/1 | 1.462 | -2.326 | 0.866 | 7.113 | 2.070 | 1.00 |
| 50 | bayes_censored_weibull | 1/1 | 1.408 | -2.274 | 0.912 | 8.595 | 1.972 |  |
| 50 | complete_case_normal | 1/1 | 1.421 | -2.369 | 0.904 | 8.092 | 1.976 | 1.00 |
| 50 | weibull_mle_plugin | 1/1 | 1.407 | -2.273 | 0.904 | 8.175 | 1.972 | 0.00 |

**Customer response rate by segment (6 segments)**

| n | method | avail | logloss | brier | coverage | width | mae | win |
|---|---|---|---|---|---|---|---|---|
| 5 | partial_pooling | 1/1 | 0.642 | 0.225 | 1.000 | 0.680 | 0.139 |  |
| 5 | complete_pooling_wald | 1/1 | 0.623 | 0.215 | 1.000 | 0.721 | 0.114 | 0.00 |
| 5 | no_pooling_wald | 1/1 | 1.404 | 0.341 | 0.250 | 0.250 | 0.319 | 1.00 |
| 10 | partial_pooling | 1/1 | 0.611 | 0.209 | 1.000 | 0.600 | 0.098 |  |
| 10 | complete_pooling_wald | 1/1 | 0.591 | 0.201 | 1.000 | 0.477 | 0.044 | 0.00 |
| 10 | no_pooling_wald | 1/1 | 1.480 | 0.360 | 0.200 | 0.156 | 0.348 | 1.00 |
| 20 | partial_pooling | 1/1 | 0.603 | 0.204 | 1.000 | 0.434 | 0.062 |  |
| 20 | complete_pooling_wald | 1/1 | 0.606 | 0.206 | 0.833 | 0.294 | 0.087 | 1.00 |
| 20 | no_pooling_wald | 1/1 | 0.987 | 0.267 | 0.500 | 0.391 | 0.238 | 1.00 |
| 50 | partial_pooling | 1/1 | 0.637 | 0.215 | 0.833 | 0.374 | 0.120 |  |
| 50 | complete_pooling_wald | 1/1 | 0.590 | 0.200 | 1.000 | 0.204 | 0.055 | 0.00 |
| 50 | no_pooling_wald | 1/1 | 0.889 | 0.254 | 0.667 | 0.423 | 0.223 | 1.00 |

#### Reliability verdicts vs actual error (advanced methods, replicated tracks, all n pooled)

Cost and duration: one verdict per replication (typical-order query), error = CRPS. Response: one verdict per segment, error = |estimated - true rate|.

| scenario | task | verdict | count | mean error | mean coverage | n values |
|---|---|---|---|---|---|---|
| typical | cost | reliable | 408 | 0.196 | 0.894 | 5,10,20,50 |
| typical | cost | limited | 210 | 0.225 | 0.899 | 5,10,20 |
| typical | cost | insufficient | 182 | 0.245 | 0.899 | 5,10 |
| typical | duration | reliable | 455 | 1.648 | 0.905 | 10,20,50 |
| typical | duration | limited | 264 | 1.683 | 0.926 | 5,10,20 |
| typical | duration | insufficient | 81 | 1.715 | 0.910 | 5 |
| typical | response | reliable | 194 | 0.052 | 0.871 | 20,50 |
| typical | response | limited | 1203 | 0.067 | 0.930 | 10,20,50 |
| typical | response | insufficient | 3403 | 0.122 | 0.927 | 5,10,20,50 |
| shifted | cost | reliable | 389 | 0.202 | 0.887 | 10,20,50 |
| shifted | cost | limited | 220 | 0.238 | 0.882 | 5,10,20 |
| shifted | cost | insufficient | 191 | 0.260 | 0.890 | 5,10 |
| shifted | duration | reliable | 489 | 6.108 | 0.880 | 10,20,50 |
| shifted | duration | limited | 267 | 6.329 | 0.842 | 5,10 |
| shifted | duration | insufficient | 44 | 6.764 | 0.819 | 5 |
| shifted | response | reliable | 1 | 0.046 | 1.000 | 50 |
| shifted | response | limited | 413 | 0.084 | 0.877 | 10,20,50 |
| shifted | response | insufficient | 4386 | 0.129 | 0.914 | 5,10,20,50 |
<!-- BENCHMARK:END -->

## What the results say

Short version: the advanced methods help most where data are scarcest, at n = 5–10. By n = 50
they are worth little or nothing over the conventional method (except censored durations).
They also stop helping as much when their priors are wrong. Specifics, all from the tables
above:

**Cost.** At n = 5 the Bayesian regression beats OLS in 95% of typical worlds (CRPS 0.233 vs
0.334). Both cover about 90%, but the Bayesian interval spans a 3.5× cost range and OLS spans
9.7×. OLS at n = 5 has only 2 degrees of freedom, so it is honest but useless. The gap closes
as data arrive. At n = 50 the two are effectively tied (0.199 vs 0.200; the Bayesian method
wins 64% of pairs by tiny margins). **When the priors are wrong** (shifted worlds), the Bayesian
method still has the better CRPS at n = 5 (0.255 vs 0.328). But its coverage falls to
0.878–0.881 at n = 5–10, below the nominal 0.90. That is the price of an informative prior
that is off-target, and it is why the priors should be re-elicited per operator.

**Duration (censored).** The censored Bayesian Weibull has the best CRPS at every n in both
scenarios and stays near nominal coverage in typical worlds (0.90–0.93).

* Dropping open orders (complete-case) is *systematically* wrong. It does not get better with
  more data: coverage is 0.868 at n = 50 in typical worlds and 0.797 in shifted ones, and the
  Bayesian method beats it in 97% of shifted worlds at n = 50. This is the censoring bias. The
  slowest orders are the ones still open.
* The Weibull MLE handles censoring and catches up by n = 50 (CRPS 1.602 vs 1.598, a 53% win
  rate, a coin flip). At n = 5, though, it is dangerously overconfident: coverage 0.751, and a
  mean log score of −29,729, caused by a few fits with an extreme shape that put near-zero
  density on real outcomes. Most of the Bayesian gain at small n is from carrying parameter
  uncertainty, not from the censored likelihood alone.
* Weakest result: in shifted worlds at n = 5 the Bayesian coverage is 0.826 (wrong prior,
  little data). The engine flags these cases as `limited` or `insufficient` (see the last table).

**Response.** Partial pooling has the best log loss at every n in both replicated scenarios.
It is also the only method whose segment intervals stay near 90% coverage (0.90–0.94).

* No pooling (raw proportions) is the worst by far. Its intervals cover 13% of true rates at
  n = 5, because a 0/1 or 1/1 segment gets a zero-width Wald interval (median width 0.000).
* Complete pooling is the honest competitor. On point accuracy it is close (typical worlds: the
  partial-pooling win rate is only 56–69%), but its intervals undercover badly (0.60–0.77)
  because it pretends segments are identical.
* On the fixed dataset, complete pooling actually beats partial pooling at n = 5, 10 and 50.
  That world's segments are very alike (κ = 47), and email's unlucky 0/13 draw pulls the
  partial-pooling estimate down. One dataset is one draw, and that is why the replicated tracks
  exist.

**Insufficient-information verdicts.** In all six scenario × target combinations, average error
rises monotonically from `reliable` to `limited` to `insufficient`. Examples: typical cost CRPS
0.196 → 0.225 → 0.245; shifted duration 6.11 → 6.33 → 6.76; response |error| 0.052 → 0.067 →
0.122. So the verdict carries real information about how far off a prediction is likely to be.

* For cost, coverage stays about 0.90 under every verdict. There the verdict tracks precision
  (wide intervals), not miscalibration.
* For shifted durations, coverage also degrades with the verdict (0.880 → 0.842 → 0.819).
* Segment-level response rates are almost never `reliable`, even at n = 50, because 50 offers
  across six segments leave the small segments with 4–5 offers each. The engine says so
  instead of reporting a rate to three decimals.
* The verdicts are a gradient, not a guarantee. A `reliable` cost prediction in a shifted world
  still covers only 0.887.

## Assumptions and limitations

* Data are synthetic. The generator is plausible but not calibrated to any real operator.
  The methods themselves make no use of the generator beyond what the priors encode.
* The priors encode domain knowledge. In `typical` worlds they are close but off-centre; in
  `shifted` worlds they are wrong. Before using this on a real operator, re-elicit `m0`,
  `coef_sd` and the Weibull and pooling priors from that operator's history or from industry
  benchmarks, through `config.priors` in the request.
* Censoring is assumed non-informative: whether an order is still open depends only on when it
  was placed, not on anything that also affects its duration.
* Duration has no covariates. With 5–50 rows the extra parameters did not pay for themselves,
  so cost carries the covariates.
* Customers within a segment are exchangeable, and segments are exchangeable with each other.
  If segments differ systematically (e.g. email is always higher), add segment-level
  covariates before pooling.
* Reliability thresholds are judgment calls, documented and tunable in `prediction.RULES`.
  The benchmark shows how they line up with actual error. It does not prove they are optimal.
