# E4: Evidence sufficiency and value of information for economic decisions

The system checks whether the evidence behind an economic decision is strong enough to act on.
If it is not, it works out which missing information matters most and writes a specific request
for it. It then takes in the new observations, updates its beliefs and re-evaluates the decision.
This repeats until the decision is validated, or until no further information is worth its cost.

| Capability | Where | What it does |
|---|---|---|
| Information gap identification | `evidence.py` | Flags uncertain variables that could reverse the action or whose information is worth more than it costs |
| Evidence prioritisation | `evidence.py` | Ranks the gaps by expected value of information minus its cost, and writes the information requests |
| Decision validation | `evidence.py` | Labels the recommendation `VALIDATED`, `INSUFFICIENT_EVIDENCE` or `BEST_AVAILABLE` |
| Empirical learning | `feedback.py` | Updates beliefs from new observations (Bayesian), re-evaluates the decision and reports what changed |

## Quick start

```
pip install -r requirements.txt
python demo.py                      # full acquisition loop on all five decisions + sample check
python -m unittest test_engine -v   # 24 tests (pytest test_engine.py also works)
```

Other entry points:

```
python evidence.py sample_input.json                      # analyse one decision, print the report
python feedback.py sample_input.json --out result.json    # apply the sample's new observations
python feedback.py sample_input.json --obs data/observations/launch.csv  # all launch evidence, from CSV
python feedback.py sample_input.json --interactive        # type in your own observations
python demo.py --interactive                              # pick any decision, enter evidence, repeat
python demo.py --write-sample                             # regenerate sample_output.json
python data/generate_data.py                              # regenerate data/ and sample_input.json
```

(`feedback.py` accepts either a single decision object or a file with `{"decision": ..., "new_observations": [...]}`.)

## Layout and ownership

```
E4/
├── evidence.py          Person 1: gaps, sensitivity, threshold, scenarios, VOI ranking, validation
├── feedback.py          Person 2: observations in, Bayesian update, re-evaluation, acquisition loop
├── sample_input.json    Person 1: the product-launch decision + two new observations
├── sample_output.json   Person 2: exact output of re-evaluating sample_input.json
├── demo.py              Person 2: end-to-end demonstration
├── test_engine.py       Person 2: unit and integration tests
├── requirements.txt     both
├── README.md            both
└── data/                Person 1
    ├── generate_data.py     seeded generator for everything in data/ and sample_input.json
    ├── decisions.json       five fictional decisions (the analyst's priors)
    ├── ground_truth.json    the hidden true value of every variable
    └── observations/*.csv   raw evidence returned when an information request is fulfilled
```

**Interface between the two halves.** The two halves share one plain JSON shape for a decision.
`evidence.analyze(decision) -> analysis` decides what is worth obtaining.
`feedback.apply_observations(decision, observations) -> (updated decision, log)` turns new
evidence into an updated decision, using the same shape. `feedback.reevaluate` and
`feedback.acquisition_loop` combine the two, and `feedback.compare(before, after)` reports how
the conclusion changed.

## Decision format

```json
{
  "id": "launch",
  "profit_formula": "min(market_size * conversion_rate, capacity_units) * (price - unit_cost) - fixed_cost",
  "materiality": 10000,
  "variables": {
    "price":           {"dist": "fixed", "value": 120, "status": "known"},
    "unit_cost":       {"dist": "normal", "mean": 70, "sd": 10, "min": 0, "obs_sd": 4, "status": "estimate",
                        "info": {"request": "Get firm quotes from two suppliers", "cost": 1500}},
    "conversion_rate": {"dist": "beta", "alpha": 3, "beta": 47, "status": "assumption",
                        "info": {"request": "Run a pilot offer to 400 target customers", "cost": 5000}}
  }
}
```

* The action is binary. **Pursue** earns `profit_formula`; **decline** earns 0.
* `profit_formula` may use numbers, variable names, `+ - * / **`, unary minus, `min()` and
  `max()`. The engine parses and checks it before evaluating anything, and never passes it to
  `eval`, so a decision file cannot run code.
* `dist` is `normal` (`mean`, `sd`, optional `min`/`max` clipping), `beta` (`alpha`, `beta`;
  for rates such as customer response) or `fixed` (known).
* `obs_sd` is the measurement noise of one observation of the variable. `info` says how the
  information can be obtained and what it costs. A variable with no `info` can still be flagged
  as a gap, but the engine cannot write a request for it.
* `materiality` is the largest expected regret (dollars) the decision-maker is willing to accept.
  `required_confidence` defaults to 0.80, and `n_samples`, `seed` and `grid_points` can also be set.

Observations (JSON, CSV rows `variable,value,source`, or typed at the prompt):

```json
{"variable": "conversion_rate", "successes": 14, "trials": 400, "source": "pilot offer"}
{"variable": "unit_cost", "values": [73.1, 72.6], "source": "supplier quotes"}
{"variable": "fixed_cost", "exact": 125000, "source": "signed contract"}
```

## Methods

All calculations use Monte Carlo simulation (20,000 draws, fixed seed). Each variable is drawn
by inverse CDF from its own random stream, keyed by the seed and the variable's name. Updating
one variable therefore leaves every other variable's draws unchanged (common random numbers),
so any before/after difference comes from the new evidence, not from resampling noise.

1. **Recommendation.** The expected profit `E[π]` decides the action: pursue if it is positive.
   The engine also reports `P(π > 0)` and the 5th, 50th and 95th percentiles of profit.
2. **Sensitivity analysis (conditional expectation curve).** For each uncertain variable X, the
   engine fixes X at 60 quantiles of its distribution and averages profit over the draws of all
   the other variables. This gives `g(x) = E[π | X = x]`. Two things come from this curve:
   * the *swing*, which is `g` at X's 10th and 90th percentiles (a tornado-style measure);
   * the *flip probability*, which is the share of X's distribution where `g(x)` has the
     opposite sign to `E[π]`. This is the chance that learning X alone would reverse the action.
     A variable with a flip probability of at least 5% is **decision-critical**.
3. **Threshold analysis.** The *breakeven* is the value of X where `g(x)` crosses zero, found by
   linear interpolation on the quantile grid. Each information request states it, for example
   "the recommendation flips to decline if it is below 0.044".
4. **Value of information.**
   * The *EVPI*, `E[max(π, 0)] − max(E[π], 0)`, is the expected regret of deciding now: what a
     perfect forecast of everything would be worth.
   * The *EVPPI* for one variable, `E_X[max(g(X), 0)] − max(E_X[g(X)], 0)`, is the same idea for
     that variable alone. This is the sensitivity-based approximation that the brief allows.
     Because it averages over the same draws of the other variables, a variable that does not
     affect profit gets an EVPPI of exactly zero rather than a noisy positive value.
5. **Information gaps and prioritisation.** A variable is an **information gap** if it is
   uncertain and either decision-critical, or its EVPPI is above its information cost and at
   least 1% of materiality. An information request is generated for each gap with an available
   source and a positive net value (EVPPI − cost). Requests are ranked by net value. Each request
   names what to do, the current estimate and its 90% range, the value against the cost, and the
   breakeven.
6. **Decision validation.**
   * `VALIDATED`: `P(chosen action is right) ≥ required_confidence` **and** `EVPI ≤ materiality`.
   * `INSUFFICIENT_EVIDENCE`: not validated, and at least one information request has a positive
     net value. Obtain the top-ranked one first.
   * `BEST_AVAILABLE`: not validated, but no available information is worth its cost. Act on
     expected profit. Buying more evidence here would lose money on average.
7. **Scenario comparison.** Pessimistic, base and optimistic profits put every uncertain variable
   at its unfavourable 10th percentile, its median, or its favourable 90th percentile. The
   swing direction decides which tail counts as unfavourable.
8. **Bayesian updating (empirical learning).**
   * A beta variable updated with s successes in n trials becomes `Beta(α + s, β + n − s)`.
   * A normal variable updated with n measurements uses the conjugate normal–normal update, with
     `obs_sd` as the measurement noise.
   * An `exact` observation makes the variable known.

   Because the updates are conjugate, applying observations one at a time gives the same result
   as applying them in one batch (tested). Each update is logged on the variable with its source
   and the rule used.
9. **Acquisition loop.** The loop analyses the decision and, if the status is
   `INSUFFICIENT_EVIDENCE`, buys the top-ranked request whose evidence is available. It applies
   the result, re-analyses, and repeats.

## Data

`data/generate_data.py` (seed 2026) produces everything in `data/` and `sample_input.json`, byte
for byte. The five fictional decisions cover uncertain costs, customer response, resource
availability and predicted profitability:

| id | Decision | Key uncertainty |
|---|---|---|
| `launch` | Launch a smart-thermostat line | customer purchase rate, unit cost, manufacturer capacity |
| `warehouse` | Build a regional warehouse | construction cost, freight saving |
| `campaign` | Holiday marketing campaign | order rate (already well known) |
| `contract` | Fixed-price IT contract bid | effort required, in-house staff availability |
| `lease` | Renew an equipment lease | monthly saving (low stakes, costly to study) |

`ground_truth.json` holds the true value of every variable, which the engine never sees. Each
observation CSV contains the evidence the world would return for each information request,
drawn from those true values with each variable's `obs_sd` (0/1 outcomes for rates).

## Results (`python demo.py`)

| decision | action before → after | status before → after | information bought | right call (truth) |
|---|---|---|---|---|
| launch | pursue → **decline** | INSUFFICIENT_EVIDENCE → BEST_AVAILABLE | pilot offer, supplier quotes ($6,500) | decline (true profit −$47,720) |
| warehouse | decline → **pursue** | INSUFFICIENT_EVIDENCE → VALIDATED | construction bids ($15,000) | pursue (+$301,250) |
| campaign | pursue → pursue | VALIDATED → VALIDATED | nothing ($0) | pursue |
| contract | pursue → pursue | INSUFFICIENT_EVIDENCE → **VALIDATED** | scoping workshop, staff availability ($8,500) | pursue |
| lease | pursue → pursue | BEST_AVAILABLE → BEST_AVAILABLE | nothing: the study costs $9,000, information worth ≈ $2,900 | pursue |

The final recommendation matches the hidden truth for 5 of 5 decisions. Before any new
evidence, it was wrong for 2 of them: launch and warehouse.

**Completion criterion, shown in `sample_input.json` → `sample_output.json`.**

* *Before.* The launch is a marginal PURSUE: expected profit about $8,100, `P(profit > 0)`
  55%, EVPI about $17,300 against $10,000 materiality, so INSUFFICIENT_EVIDENCE. The engine
  ranks the customer purchase rate as the most valuable missing information (EVPPI about
  $13,800 for a $5,000 pilot) and says the decision flips if the rate is below 4.4%.
* *New evidence.* The pilot finds 14 buyers in 400 contacts, and two supplier quotes average
  $72.89.
* *After.* The recommendation flips to DECLINE (expected profit about −$21,800). The status
  becomes BEST_AVAILABLE: confidence is 79%, just below the 80% bar, but the remaining
  uncertainty is worth about $1,600, and another pilot costs $5,000.
* *With everything.* Applying all the launch evidence in `data/observations/launch.csv` (also
  the market report, the capacity check and the tooling quotes) turns the DECLINE into
  VALIDATED:

  ```
  python feedback.py sample_input.json --obs data/observations/launch.csv
  ```

In the contract bid, the evidence changes only the validation status. Confirming staff
availability removes most of the subcontracting risk, so PURSUE goes from unvalidated to
VALIDATED.

## Tests

`test_engine.py` has 24 tests:

* the safe formula evaluator, including a code-injection attempt;
* EVPI, EVPPI and `P(profit > 0)` checked against closed-form values for a normal profit;
* zero value for irrelevant and known variables;
* breakeven checked against an analytic threshold;
* request ranking, all three validation statuses and scenario ordering;
* determinism;
* the conjugate update formulas, beta counts versus raw 0/1 outcomes, and sequential versus
  batch updating;
* exact values, rejection of bad observations, convergence to the true value, and common
  random numbers;
* the launch flip and the contract status change;
* the acquisition loop reaching the right call on every decision;
* CSV grouping, interactive entry, the committed sample output, and the `feedback.py` CLI.

## Limitations

* **Independence.** Variables are assumed independent. EVPPI and the conditional curves would
  need joint sampling if, for example, market size and purchase rate were correlated.
* **EVPPI overstates sample value.** EVPPI is the value of *perfect* information about one
  variable. A real 400-person pilot is imperfect, so the true value of a request (EVSI) is
  lower. The engine ranks by EVPPI − cost, which can overrate expensive, noisy studies. A
  preposterior EVSI for each request's batch size would fix this. The brief marks formal
  experimental design as optional.
* **Myopic loop.** The loop buys one request at a time and does not plan sequences. It also
  cannot see that two cheap requests together might be worth buying when neither is alone.
* **Binary, risk-neutral choice.** Each decision is pursue or decline, judged on expected profit
  and with no time value beyond what the formula includes. Risk aversion would change both the
  action and the value of information.
* **Simple distributions.** Only normal, beta and fixed distributions are supported. Clipping a
  normal at `min` or `max` is applied to the draws but ignored by the conjugate update.
* **Single breakeven.** The breakeven is the first zero crossing on the grid. A non-monotone
  profit curve could have more than one.
* **Monte Carlo noise.** With 20,000 draws, a decision whose expected profit is within a few
  hundred dollars of zero can change action with the seed. Such a decision will always be
  INSUFFICIENT_EVIDENCE or BEST_AVAILABLE, never VALIDATED.
* **Fictional calibration.** The data and the materiality thresholds are invented. The truths
  were chosen so that new information changes some decisions and not others, as the brief asks.
