# engines

The four engines, each with its own README, tests, demo and sample input/output. E5 uses them unchanged except for one
date fix in E1 (see the main README).

| Engine | Job |
|---|---|
| `E1/` | Business record schema and document reading (AI or offline rules) |
| `E2/` | Small-data Bayesian prediction with censoring and partial pooling |
| `E3/` | Exact CP-SAT optimisation with Monte Carlo risk, bundles and counter-offers |
| `E4/` | Evidence engine: value of information, decision validation, posterior updates |

Run all four test suites with `python tools/verify_engines.py`.
