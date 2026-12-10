"""E4 feedback engine (Person 2): accept new observations, update beliefs by Bayesian updating,
re-evaluate the decision, and run the evidence-acquisition loop.

Observation format (a list of these, from JSON, a CSV file or the interactive prompt):

    {"variable": "conversion_rate", "successes": 14, "trials": 400, "source": "pilot offer"}
    {"variable": "unit_cost", "values": [73.1, 75.4], "source": "supplier quotes"}
    {"variable": "fixed_cost", "exact": 125000, "source": "signed contract"}

Update rules:
  beta variable   + successes/trials (or 0/1 values) -> Beta(alpha + s, beta + n - s)
  normal variable + values (noisy measurements)       -> normal-normal conjugate update, using the
                                                          variable's obs_sd as measurement noise
  any variable    + exact                             -> becomes known (dist fixed)
"""

import argparse
import copy
import csv
import json
import math
import sys

import evidence


# ----------------------------------------------------------------------------- loading

def load_observations(path):
    """Read observations from a .json file (a list, or {"new_observations": [...]}) or a .csv file
    with columns variable,value[,source]; CSV rows are grouped into one batch per variable+source."""
    if str(path).lower().endswith(".csv"):
        groups = {}
        with open(path, newline="", encoding="utf-8") as f:
            for i, row in enumerate(csv.DictReader(f), 2):
                if not row.get("variable") or row.get("value") in (None, ""):
                    raise ValueError(f"{path}:{i}: each row needs variable and value")
                key = (row["variable"].strip(), (row.get("source") or "csv").strip())
                groups.setdefault(key, []).append(float(row["value"]))
        return [{"variable": v, "values": vals, "source": s} for (v, s), vals in groups.items()]
    with open(path, encoding="utf-8") as f:
        obj = json.load(f)
    return obj.get("new_observations", obj) if isinstance(obj, dict) else obj


# ----------------------------------------------------------------------------- Bayesian updating

def _finite(x, what):
    x = float(x)
    if not math.isfinite(x):
        raise ValueError(f"{what} must be a finite number")
    return x


def apply_observation(decision, obs):
    """Return (updated decision copy, log entry). The input decision is not modified."""
    name = obs.get("variable")
    if name not in decision["variables"]:
        raise ValueError(f"unknown variable {name!r}; expected one of {sorted(decision['variables'])}")
    d = copy.deepcopy(decision)
    v = d["variables"][name]
    before = evidence.describe(v)
    src = obs.get("source", "user")

    if "exact" in obs:
        x = _finite(obs["exact"], f"{name} exact value")
        if v["dist"] == "beta" and not 0 <= x <= 1:
            raise ValueError(f"{name} is a rate; exact value must be in [0, 1]")
        rule, n = "replaced by an exact value", 1
        d["variables"][name] = {k: v[k] for k in ("label", "unit", "info") if k in v}
        d["variables"][name].update(dist="fixed", value=x)
        v = d["variables"][name]
    elif v["dist"] == "fixed":
        raise ValueError(f"{name} is already known; use 'exact' to replace it")
    elif v["dist"] == "beta":
        if "successes" in obs or "trials" in obs:
            s, n = obs.get("successes"), obs.get("trials")
            if not (isinstance(s, int) and isinstance(n, int)) or not 0 <= s <= n or n == 0:
                raise ValueError(f"{name}: need integers 0 <= successes <= trials, trials > 0")
        else:
            vals = [_finite(x, f"{name} value") for x in obs.get("values") or []]
            if not vals or any(x not in (0.0, 1.0) for x in vals):
                raise ValueError(f"{name} is a rate: give successes/trials or 0/1 outcomes")
            s, n = int(sum(vals)), len(vals)
        v["alpha"], v["beta"] = v["alpha"] + s, v["beta"] + n - s
        rule = f"beta-binomial: {s} of {n} successes"
    else:
        vals = [_finite(x, f"{name} value") for x in obs.get("values") or []]
        if not vals:
            raise ValueError(f"{name}: give 'values' (measurements) or 'exact'")
        n = len(vals)
        noise = float(v.get("obs_sd", v["sd"]))
        prec = 1 / v["sd"] ** 2 + n / noise ** 2
        v["mean"] = (v["mean"] / v["sd"] ** 2 + sum(vals) / noise ** 2) / prec
        v["sd"] = prec ** -0.5
        rule = f"normal-normal: {n} measurement(s), mean {sum(vals) / n:,.4g}, noise sd {noise:,.4g}"

    v["status"] = "known" if v["dist"] == "fixed" else "observed"
    v.setdefault("evidence", []).append({"source": src, "n": n, "rule": rule})
    after = evidence.describe(v)
    log = {"variable": name, "source": src, "rule": rule,
           "before": {k: round(x, 4) for k, x in before.items()},
           "after": {k: round(x, 4) for k, x in after.items()}}
    return d, log


def apply_observations(decision, observations):
    log = []
    for obs in observations:
        decision, entry = apply_observation(decision, obs)
        log.append(entry)
    return decision, log


# ----------------------------------------------------------------------------- re-evaluation

def compare(before, after):
    """What changed in the conclusion between two analyses."""
    rb, ra = before["recommendation"], after["recommendation"]
    vb, va = before["validation"], after["validation"]
    flipped = rb["action"] != ra["action"]
    status_changed = vb["status"] != va["status"]
    if flipped:
        head = f"Recommendation changed from {rb['action'].upper()} to {ra['action'].upper()}"
    else:
        head = f"Recommendation unchanged ({ra['action'].upper()})"
    head += (f"; validation {vb['status']} -> {va['status']}." if status_changed
             else f"; validation still {va['status']}.")
    return {
        "recommendation_changed": flipped,
        "validation_changed": status_changed,
        "action": [rb["action"], ra["action"]],
        "status": [vb["status"], va["status"]],
        "expected_profit": [rb["expected_profit"], ra["expected_profit"]],
        "confidence": [vb["confidence"], va["confidence"]],
        "evpi": [vb["evpi"], va["evpi"]],
        "gaps_resolved": [g for g in before["information_gaps"] if g not in after["information_gaps"]],
        "gaps_remaining": after["information_gaps"],
        "next_request": after["information_requests"][0]["variable"] if after["information_requests"] else None,
        "headline": head,
    }


def reevaluate(decision, observations, **kw):
    """Analyse, apply the observations, analyse again, and report what changed."""
    initial = evidence.analyze(decision, **kw)
    updated_decision, log = apply_observations(decision, observations)
    updated = evidence.analyze(updated_decision, **kw)
    return {"decision_id": decision["id"], "initial": initial, "observations_applied": log,
            "updated": updated, "changes": compare(initial, updated)}, updated_decision


def acquisition_loop(decision, pool, max_rounds=6, **kw):
    """The evidence-acquisition loop: analyse, request the top-ranked information, receive it
    from `pool` (variable -> list of observation batches; stands in for the real world),
    update, and repeat until the decision is no longer INSUFFICIENT_EVIDENCE."""
    pool = {k: list(v) for k, v in pool.items()}
    rounds, current = [], evidence.analyze(decision, **kw)
    first = current
    for _ in range(max_rounds):
        if current["validation"]["status"] != "INSUFFICIENT_EVIDENCE":
            break
        reqs = [q for q in current["information_requests"] if pool.get(q["variable"])]
        if not reqs:
            rounds.append({"stopped": "requested information is not available"})
            break
        q = reqs[0]
        obs = pool[q["variable"]].pop(0)
        decision, log = apply_observations(decision, [obs])
        nxt = evidence.analyze(decision, **kw)
        rounds.append({"requested": q["variable"], "request": q["request"], "cost": q["cost"],
                       "observation": log[0], "changes": compare(current, nxt)})
        current = nxt
    return {"initial": first, "rounds": rounds, "final": current,
            "changes": compare(first, current),
            "information_spend": sum(r.get("cost") or 0 for r in rounds)}, decision


def pool_from_observations(observations):
    pool = {}
    for o in observations:
        pool.setdefault(o["variable"], []).append(o)
    return pool


# ----------------------------------------------------------------------------- user entry

def prompt_observations(decision, input_fn=input, print_fn=print):
    """Ask the user for observations at the keyboard. Blank variable name finishes."""
    obs = []
    names = sorted(k for k, v in decision["variables"].items() if v["dist"] != "fixed")
    print_fn(f"Uncertain variables: {', '.join(names)}")
    while True:
        name = input_fn("Variable to report (blank to finish): ").strip()
        if not name:
            return obs
        if name not in decision["variables"]:
            print_fn(f"  unknown variable {name!r}")
            continue
        v = decision["variables"][name]
        src = input_fn("  Source of this evidence: ").strip() or "user"
        try:
            if v["dist"] == "beta":
                s = int(input_fn("  Successes: "))
                n = int(input_fn("  Trials: "))
                o = {"variable": name, "successes": s, "trials": n, "source": src}
            else:
                raw = input_fn("  Measured value(s), comma separated, or '=x' for an exact value: ").strip()
                if raw.startswith("="):
                    o = {"variable": name, "exact": float(raw[1:]), "source": src}
                else:
                    o = {"variable": name, "values": [float(x) for x in raw.split(",") if x.strip()], "source": src}
            apply_observation(decision, o)  # validate now so the user can retry
        except ValueError as e:
            print_fn(f"  rejected: {e}")
            continue
        obs.append(o)
        print_fn("  recorded.")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Update a decision with new observations and re-evaluate it.")
    ap.add_argument("decision", help="decision JSON (or sample_input.json, which carries its own observations)")
    ap.add_argument("--obs", help="observations .json or .csv")
    ap.add_argument("--interactive", action="store_true", help="type observations at the prompt")
    ap.add_argument("--out", help="write the full re-evaluation JSON here")
    a = ap.parse_args(argv)
    with open(a.decision, encoding="utf-8") as f:
        obj = json.load(f)
    decision = obj.get("decision", obj)
    obs = load_observations(a.obs) if a.obs else list(obj.get("new_observations", []))
    if a.interactive:
        print(evidence.report(evidence.analyze(decision)))
        obs += prompt_observations(decision)
    result, _ = reevaluate(decision, obs)
    print(evidence.report(result["updated"]))
    print("\n" + result["changes"]["headline"])
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
            f.write("\n")


if __name__ == "__main__":
    sys.exit(main())
