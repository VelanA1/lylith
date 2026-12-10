"""
E3 end-to-end demo.

    python demo.py                                   # rental business (sample_input.json)
    python demo.py --data data/catering_business.json
    python demo.py --interactive                     # modify the plan yourself and re-evaluate

1. PROACTIVE  - the optimizer discovers profitable arrangements, combination
                opportunities, counter-offers and the conditions for acceptance
2. REACTIVE   - the arrangement is modified (price, dates, extra requests, business
                conditions) and re-evaluated; bad modifications are rejected
3. writes sample_output.json (for sample_input.json) with everything above
"""
import argparse
import json
import os
import shlex

from evaluator import (Arrangement, Business, Selection, apply_conditions, check_feasibility,
                       conditions_for_acceptance, evaluate, modify_arrangement, parse_assignment, sensitivity,
                       _merge)
from optimizer import discover

HERE = os.path.dirname(os.path.abspath(__file__))
LINE = "=" * 78


def h(title):
    print(f"\n{LINE}\n{title}\n{LINE}")


def tag(sel: dict) -> str:
    return sel["request_id"] + (f"{sel['shift']:+d}d" if sel.get("shift") else "")


def show_report(biz: Business, rep: dict) -> None:
    h(f"BUSINESS: {biz.name}")
    print(f"  Resources: {', '.join(f'{q} {r}' for r, q in biz.resources.items())}")
    print(f"  Existing commitments: {len(biz.existing)}   Open requests: {len(biz.requests)}   "
          f"Horizon: {biz.horizon} days")
    print(f"  Shared expenses: " + "; ".join(f"{k} ${v['cost']:,.0f} (up to {v['capacity']} per instance)"
                                          for k, v in biz.shared_costs.items()))
    print(f"  Forecasts: {biz.forecast.get('source', 'n/a')}")
    r = biz.requirements
    print(f"  Requirements: E[value] >= ${r['min_expected_value']:,.0f}, P(profit) >= {r['min_prob_profit']:.0%}, "
          f"5th pct >= ${r['min_p05']:,.0f}, every request must add value" if r.get("min_p05") is not None else "")

    h("1. PROACTIVE: OPPORTUNITY DISCOVERY")
    singles = rep["singles"]
    bad = [s for s in singles if not s["profitable_alone"]]
    print(f"  {len(singles) - len(bad)} of {len(singles)} requests are profitable on their own. "
          f"Unprofitable alone: {', '.join(s['request_id'] for s in bad)}")
    print(f"  Search: {rep['settings']['method']} over {rep['settings']['combinations']:,} possible arrangements "
          f"({rep['settings']['variants']} request/date options), {rep['settings']['n_sims']:,} simulated futures each")

    print("\n  Combination opportunities (worth more together than apart):")
    for b in rep["bundles"][:4]:
        alone = ", ".join(f"{k} {v:+,.0f}" for k, v in b["values_alone"].items())
        flag = "ALL unprofitable alone" if b["all_unprofitable_alone"] else \
            f"{len(b['unprofitable_alone'])} unprofitable alone"
        status = "ok" if b["accepted_standalone"] else "fails requirements: " + b["rejection_reasons"][0]
        print(f"   * {' + '.join(b['requests'])}  -> together ${b['expected_value_mc']:+,.0f} "
              f"(synergy ${b['synergy']:,.0f}; {flag})")
        print(f"       alone: {alone}")
        print(f"       shared: {', '.join(b['shares'])}   [{status}]")
    for p in rep["piggybacks"][:2]:
        print(f"   * {p['request']} rides on a trip an existing booking already pays for "
              f"({', '.join(p['rides_on'])}): ${p['value_if_paying_own_trips']:+,.0f} -> ${p['planning_value']:+,.0f}")

    rec = rep["recommended"]
    if not rec:
        print("\n  No arrangement meets the requirements.")
        return
    print("\n  RECOMMENDED PLAN")
    ev = evaluate(biz, Arrangement.from_dict(rec["arrangement"]), n_sims=rep["settings"]["n_sims"],
                  seed=rep["settings"]["seed"])
    ev.arrangement.label = "A"
    print("  " + ev.to_text(biz).replace("\n", "\n  "))

    print("\n  Alternative plans (differences from Plan A):")
    a_sh = {s["request_id"]: s.get("shift", 0) for s in rec["arrangement"]["selections"]}
    for a in rep["arrangements"][1:]:
        b_sh = {s["request_id"]: s.get("shift", 0) for s in a["arrangement"]["selections"]}
        diff = " ".join([f"+{r}" for r in sorted(set(b_sh) - set(a_sh))] +
                        [f"-{r}" for r in sorted(set(a_sh) - set(b_sh))] +
                        [f"{r} " + ("on requested dates" if b_sh[r] == 0 else f"moved {b_sh[r]:+d}d")
                         for r in sorted(set(a_sh) & set(b_sh)) if a_sh[r] != b_sh[r]])
        state = "ok      " if a["accepted"] else "REJECTED"
        why = "" if a["accepted"] else f"  ({a['reasons'][0]})"
        print(f"   {state} {a['arrangement']['label']:<12} E[value] ${a['expected_value']:>8,.0f}   {diff}{why}")

    print("\n  Versus simpler decision rules:")
    for b in rep["baselines"]:
        ev_txt = f"${b['expected_value']:>8,.0f}" if b["feasible"] else "     n/a"
        state = "ok      " if b["accepted"] else "REJECTED"
        why = "" if b["accepted"] else f"  ({b['reasons'][0]})"
        print(f"   {state} {b['arrangement']['label'][10:]:<38} {ev_txt}{why}")

    print("\n  Counter-offers for declined requests (synthesized, then verified by simulation):")
    for o in rep["counteroffers"]:
        if o["offer"] is None:
            print(f"   {o['request_id']}: {o['reason']} ({o['conflicts'][0] if o['conflicts'] else ''})")
        else:
            sh = f", move {o['shift']:+d}d to {o['dates']}" if o["shift"] else ""
            print(f"   {o['request_id']}: quote ${o['offer']:,.0f} instead of ${o['requested_price']:,.0f}{sh} "
                  f"-> adds ${o['verified_expected_gain']:,.0f}, plan still {'accepted' if o['plan_still_accepted'] else 'REJECTED'}")

    print("\n  Conditions under which Plan A stays acceptable:")
    for c in rep["conditions"]:
        print(f"   [{'x' if c['satisfied'] else ' '}] {c['text']}")


def walkthrough(biz: Business, rep: dict, sims: int, seed: int) -> list:
    """Scripted manual modifications. Each is re-evaluated; returns results for the JSON output."""
    h("2. REACTIVE: MODIFY CONDITIONS AND RE-EVALUATE")
    results = []
    base = Arrangement.from_dict(rep["recommended"]["arrangement"])

    def run(title, b, arr, note=""):
        ev = evaluate(b, arr, n_sims=sims, seed=seed)
        verdict = "ACCEPTED" if ev.accepted else "REJECTED"
        val = f"E[value] ${ev.expected_value:,.0f}, P(profit) {ev.distribution['prob_profit']:.0%}" if ev.feasible else "infeasible"
        print(f"\n  > {title}\n    {verdict}: {val}")
        for r in ev.reasons[:3]:
            print(f"      - {r}")
        if note:
            print(f"    {note}")
        results.append({"modification": title, "evaluation": ev.to_dict()})
        return ev

    # (a) price below / at the computed minimum for one of the bundled requests
    mins = {c["request_id"]: c for c in rep["conditions"] if c["type"] == "min_price" and c["threshold"]}
    bundled = [x.split()[0] for b in rep["bundles"] if b["accepted_standalone"] for x in b["unprofitable_alone"]]
    rid = next((r for r in bundled if r in mins), next(iter(mins)))
    thr = mins[rid]["threshold"]
    sel = base.get(rid)
    low = round(0.7 * thr)
    run(f"Customer {rid} negotiates the price down to ${low:,.0f} (computed minimum: ${thr:,.0f})", biz,
        base.with_selection(Selection(rid, sel.shift, low)))
    run(f"{rid} counter-offered at the computed minimum, ${thr:,.0f}", biz,
        base.with_selection(Selection(rid, sel.shift, thr)))

    # (b) add a request that does not fit
    conflict = next((o for o in rep["counteroffers"] if o["offer"] is None), None)
    if conflict:
        run(f"Also accept {conflict['request_id']} as requested", biz,
            base.with_selection(Selection(conflict["request_id"])))
    # a date the customer never agreed to
    req0 = biz.requests[base.selections[0].request_id]
    bad_shift = next(s for s in (3, -3, 4, 5) if s not in req0.get("flexibility", {}).get("shifts", []))
    run(f"Move {req0['id']} by {bad_shift:+d} days without asking", biz,
        base.with_selection(Selection(req0["id"], bad_shift)))

    # (c) business conditions change
    changes = {"shared_cost_multiplier": 1.25, "demand_multiplier": 1.2}
    run("Fuel/driver costs +25% and walk-in demand +20% (same plan)", apply_conditions(biz, changes), base)
    busiest = max(biz.resources, key=lambda r: sum(
        biz.requests[s.request_id]["items"].get(r, 0) for s in base.selections) / biz.resources[r])
    broken = apply_conditions(biz, {"resource_units": {busiest: -1}})
    ev = run(f"One {busiest} breaks down for the whole horizon (same plan)", broken, base)
    if not ev.accepted:
        new = discover(broken, sims, seed, k=4, with_conditions=False)["recommended"]
        if new:
            arr = Arrangement.from_dict(new["arrangement"])
            run(f"Re-optimized after the breakdown: {arr.describe()}", broken, arr)

    print("\n  Sensitivity of Plan A (expected value at low / high setting):")
    for r in sensitivity(biz, base, n_sims=min(sims, 2000), seed=seed):
        print(f"   {r['lever']:<24} x{r['low']:<5} ${r['value_at_low']:>8,.0f}{'' if r['accepted_at_low'] else ' (rejected)':<11}"
              f"  x{r['high']:<5} ${r['value_at_high']:>8,.0f}{'' if r['accepted_at_high'] else ' (rejected)'}")
    return results


HELP = """commands:
  show                          evaluate the current plan
  add R09 [shift]               accept another request (optionally on shifted dates)
  remove R02                    drop a request
  price R05 400                 negotiated price          shift R05 -2     move dates
  deposit R05 0.3               non-refundable deposit fraction
  cond demand_multiplier 1.3    change business conditions (also: cost_multiplier,
  cond resource_units.excavator -1     shared_cost_multiplier, cancel_prob_add)
  conditions                    what must be true for the plan to be acceptable
  reset | save plan.json | help | quit"""


def interactive(biz0: Business, start: Arrangement, sims: int, seed: int) -> None:
    h("INTERACTIVE MODE  (type 'help')")
    arr, changes, biz = start, {}, biz0
    print(evaluate(biz, arr, n_sims=sims, seed=seed).to_text(biz))
    while True:
        try:
            line = input("\nE3> ").strip()
        except EOFError:
            break
        if not line:
            continue
        p = shlex.split(line)
        cmd, args = p[0].lower(), p[1:]
        try:
            if cmd in ("quit", "exit", "q"):
                break
            elif cmd == "help":
                print(HELP); continue
            elif cmd == "reset":
                arr, changes, biz = start, {}, biz0
            elif cmd == "add":
                arr = modify_arrangement(arr, adds=[args[0] + (":" + args[1] if len(args) > 1 else "")])
            elif cmd == "remove":
                arr = modify_arrangement(arr, removes=[args[0]])
            elif cmd in ("price", "shift", "deposit"):
                arr = modify_arrangement(arr, sets=[f"{args[0]}.{cmd}={args[1]}"])
            elif cmd == "cond":
                k, v = parse_assignment(f"{args[0]}={args[1]}")
                _merge(changes, {k: v})
                biz = apply_conditions(biz0, changes)
                print(f"conditions now: {json.dumps(changes)}")
            elif cmd == "conditions":
                for c in conditions_for_acceptance(biz, arr, sims, seed):
                    print(f"  [{'x' if c['satisfied'] else ' '}] {c['text']}")
                continue
            elif cmd == "save":
                with open(args[0], "w") as f:
                    json.dump(arr.to_dict(), f, indent=2)
                print(f"saved {args[0]} (evaluate later with: python evaluator.py <business.json> --arrangement {args[0]})")
                continue
            elif cmd != "show":
                print("unknown command; type 'help'"); continue
            print(evaluate(biz, arr, n_sims=sims, seed=seed).to_text(biz))
        except (IndexError, ValueError, KeyError) as e:
            print(f"error: {e}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(HERE, "sample_input.json"))
    ap.add_argument("--out", default=None, help="output JSON (default: sample_output.json for the sample input)")
    ap.add_argument("--sims", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--interactive", action="store_true")
    a = ap.parse_args(argv)

    biz = Business.load(a.data)
    rep = discover(biz, a.sims, a.seed)
    show_report(biz, rep)
    if rep["recommended"]:
        rep["manual_modifications"] = walkthrough(biz, rep, a.sims, a.seed)
    out = a.out or (os.path.join(HERE, "sample_output.json")
                    if os.path.abspath(a.data) == os.path.join(HERE, "sample_input.json") else None)
    if out:
        with open(out, "w") as f:
            json.dump(rep, f, indent=2, default=float)
        print(f"\n[wrote {os.path.relpath(out)}; runtime {rep['settings']['runtime_s']}s for discovery]")
    if a.interactive and rep["recommended"]:
        interactive(biz, Arrangement.from_dict(rep["recommended"]["arrangement"]), a.sims, a.seed)


if __name__ == "__main__":
    main()
