# E3 — Economic Decision Engine (Lylith prototype)

**Objective:** a computational engine that **discovers, constructs and evaluates** economically advantageous business opportunities for small businesses.

```bash
pip install -r requirements.txt
python demo.py                                    # full walkthrough on the rental business (~5 s)
python demo.py --data data/catering_business.json # same engine, different industry
python demo.py --interactive                      # modify the plan yourself and re-evaluate
python -m pytest -q                               # 25 tests
```

## What it does (demo results, rental business)

| | Expected value | Verdict |
|---|---|---|
| **E3 recommended plan** (10 of 15 requests, 5 moved to dates the customer allows) | **+$6,033** | accepted, profitable in 99% of futures |
| Accept every request | n/a | rejected: trencher over capacity |
| First come, first served | +$1,858 | rejected: R04, R05 lose money inside the plan |
| Only requests profitable on their own | +$3,387 | accepted |

- **Discovered combination:** R07, R08 and R12 each lose money alone (−$220, −$145, −$88) because none can cover a delivery and pickup trip by itself. Moving R12 two days earlier puts all three on the same downtown delivery and pickup trips, worth **+$440 together**. Nobody coded this in. The bundle search finds it from the data.
- **Synthesized counter-offers:** for each declined request, E3 computes the price or date at which it would be worth accepting (e.g. R13: quote $660 instead of $251), then confirms it by simulation.
- **Conditions:** "accept R12 only at $221 or more; the plan stays acceptable while trip costs are at most 121% of forecast …"
- **Reactive:** cutting R12 to $155 gets the plan rejected ("R12 loses $61 at the margin"). Adding R10 is rejected because it's infeasible. When a trencher breaks down, the old plan becomes infeasible, and E3 re-optimizes to a new accepted plan.

All data is fictional, and the forecasts are simulated stand-ins for E2. **Say so when presenting.**

## Completion criteria

| Criterion | Where |
|---|---|
| Automatically discover at least one profitable commercial arrangement | `optimizer.discover()` → `recommended`, `bundles`, `counteroffers` in `sample_output.json`; `test_discovers_profitable_arrangement_without_hardcoding`, `test_discovers_bundle_of_individually_unprofitable_requests` (both datasets) |
| User can manually modify its conditions and re-evaluate | `python demo.py --interactive`, or `python evaluator.py sample_input.json --from-output sample_output.json --set R12.price=150 --add R13 --condition demand_multiplier=1.3`, or edit an arrangement JSON |
| Reject arrangements that violate constraints | `check_feasibility()`: capacity per resource per day, horizon, dates the customer didn't agree to, duplicates; `test_rejects_*` |
| Reject arrangements that fail profitability requirements | `requirements` block in the input: minimum expected value, P(profit), 5th-percentile floor, margin, and "every request must add value"; `test_rejects_failing_profitability_requirements`, `test_downside_floor_is_enforced` |

## Assigned capabilities → code

| Capability | Implementation |
|---|---|
| **Opportunity Discovery** (find unrealized value) | `optimizer.discover_bundles`: combinatorial search over every shared expense (each trip, each kitchen-opening day), including ones reachable by moving dates, for groups worth more together than apart. `discover_piggybacks`: requests that ride on a trip an existing booking already pays for. `singles`: what each request is worth alone. |
| **Opportunity Synthesis** (build better arrangements) | `build_variants`: each request on every date the customer accepts, with the discount they ask for. `counteroffers`: break-even price and date for each declined request, verified by simulation. Top-K alternative plans. |
| **Economic Evaluation** (profitability, feasibility, consequences) | `evaluator.evaluate`: Monte Carlo over 4,000 futures. Revenue (including kept deposits) − variable costs − risk costs − shared costs − displaced walk-in profit. Downside metrics: P(loss), 5th percentile, CVaR 5%, worst case. Also each request's marginal value. |
| **Mathematical Optimization** | `optimizer.solve_cpsat`: exact constraint program in OR-Tools CP-SAT. `exhaustive` handles small datasets and cross-checks CP-SAT in the tests. Robust selection: reject failures, then rank by (1−w)·mean + w·CVaR. |
| **Conditional Commitment Engineering** | `evaluator.conditions_for_acceptance`: the minimum price per request (exact, because value is linear in price), the minimum deposit, how far costs, trip costs or demand can move before the plan fails (bisection), partner requests that make it pay, and alternative dates. |
| Simulate changes to business conditions | `apply_conditions` / `simulate_conditions` (breakdowns, cost and demand shocks, cancellations, request edits). `sensitivity()` gives a tornado of expected value across levers. |

## Architecture

```
business JSON ──► optimizer.py  (Person 1)                         evaluator.py  (Person 2)
                  build_variants ─► CP-SAT / exhaustive ─top-K──►  check_feasibility
                  discover_bundles, piggybacks, counteroffers ──►  Simulator (Monte Carlo)
                                                                   requirement checks ─► accept / reject
                  robust ranking ◄──────────── Evaluation ◄─────── conditions_for_acceptance, sensitivity
                         │
                         ▼
                  sample_output.json  ──► user edits (CLI / interactive / JSON) ──► evaluator again
```

**Interface between the two halves.** The optimizer only ever passes an `Arrangement`, and the evaluator only returns an `Evaluation`. Both are plain JSON:

```json
{"label": "Plan A", "selections": [
  {"request_id": "R12", "shift": -2},
  {"request_id": "R13", "shift": 0, "price": 660, "deposit_fraction": 0.3}]}
```

`shift` moves the request's dates, and it has to be one the customer allows. `price` overrides the quoted price. If you leave `price` out and shift the dates, the request's discount for moving applies automatically.

### Two value measures, and why both exist

- **Planning value** (`Simulator.planning_value`) is a fast, deterministic expected value. The optimizer maximizes it. It is exact, except that it assumes every customer shows up when counting shared trips.
- **Simulated value** (`evaluate`) is the full Monte Carlo. It includes cancellations that can leave a trip running for just one customer, uncertain costs, and damage risk. The final verdict comes from this.

This two-stage design is how the optimization stays robust. In the demo, CP-SAT proposes a plan containing R11 that looks good on paper. The simulation shows R11 loses $32 once cancellations are counted, so that plan is rejected.

### CP-SAT model

- Binary variable x_v for each request-date option v, with at most one option per request.
- **Objective**, in cents:
  - plus each option's expected contribution
  - minus each shared expense's cost × the number of instances needed, where instances × capacity ≥ base load + new load (so a full truck triggers a second trip)
  - minus displaced walk-in margin on every resource-day. This term is exact: an element table of expected margin by units used, computed from the demand samples.
- **Constraint:** capacity on every resource-day.
- **Alternatives:** no-good cuts on the set of accepted requests, so each alternative accepts or declines at least one request differently.

## Input data (`sample_input.json`, `data/*.json`)

```
business        name, horizon_days, start_weekday        (day 0 = today; end_day is exclusive)
resources       {"excavator": 3, ...}                    units owned
shared_costs    {"delivery": {cost, capacity, key_fields: ["zone","start_day"], load: "units"|"count"}}
                 requests whose key_fields match share one instance; capacity forces extra instances
requirements    min_expected_value, min_prob_profit, min_p05, min_margin_pct, risk_weight,
                require_marginal_profit
forecast        E2 stand-in: walk-in demand mean per weekday + margin per unit-day + 80% intervals,
                level_uncertainty_cv (uncertainty about the overall demand level)
existing_commitments   already booked: consume capacity, may already pay for shared costs
requests        id, items, start_day, end_day, zone, price, cost {mean, cv}, uses [shared costs],
                cancel_prob, deposit_fraction, risks [{probability, cost_mean, cost_cv}],
                flexibility {shifts: [-1, 2], discount_per_day}
```

`data/generate_datasets.py` regenerates both fictional businesses: an equipment rental with delivery and pickup trips, and a caterer that pays to open the kitchen on its closed day. The generator creates realistic structure, such as small jobs clustered by area and date that can't cover a trip alone. It does not plant answers.

## Output (`sample_output.json`)

`recommended`, `arrangements` (accepted plans ranked, plus rejected candidates with reasons), `baselines`, `singles`, `bundles`, `piggybacks`, `counteroffers`, `conditions`, `manual_modifications` (the demo's edited plans and their evaluations), and `settings`. Run `python demo.py` to regenerate it. `test_sample_output_is_up_to_date` fails if it goes stale.

## Assumptions and limitations

- **Simulated statistical inputs.** Walk-in demand is gamma-Poisson, costs are lognormal, cancellations and damage are Bernoulli. E2 will replace the `forecast` block and the per-request `cost`, `cancel_prob` and `risks` predictions, without any change to the engine.
- **Shared costs are step costs.** There are no routing distances, and each instance is keyed by zone and day.
- **Opportunity cost** is walk-in demand displaced on the same resource-days. Future *large* requests are not modelled separately.
- **No customer price response.** A counter-offer's acceptance probability isn't modelled, which needs quote history (C5).
- **Exhaustive search** runs automatically below 50,000 combinations. CP-SAT handles the rest: the rental dataset has 87 million combinations and solves in under 1 s.

## Files and ownership

| File | Role | Owner |
|---|---|---|
| `optimizer.py` | discovery, synthesis, optimization | Person 1 |
| `demo.py` | end-to-end walkthrough and interactive mode | Person 1 |
| `data/` | dataset generator, rental and catering datasets | Person 1 |
| `evaluator.py` | profitability, feasibility, scenarios, conditions, CLI | Person 2 |
| `sample_input.json`, `sample_output.json` | example input and output | Person 2 |
| `test_engine.py` | tests | Person 2 |
| `README.md`, `requirements.txt` | shared | Both |
