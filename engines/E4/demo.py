"""E4 demo: run the evidence-acquisition and re-evaluation loop on every fictional decision.

    python demo.py                  # all decisions, plus the sample_input -> sample_output check
    python demo.py --write-sample   # regenerate sample_output.json from sample_input.json
    python demo.py --interactive    # pick a decision and type in your own observations
"""

import argparse
import json
import sys
from pathlib import Path

import evidence
import feedback

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"


def sample_output():
    """The committed sample: sample_input.json re-evaluated with its new observations."""
    obj = json.loads((HERE / "sample_input.json").read_text(encoding="utf-8"))
    result, _ = feedback.reevaluate(obj["decision"], obj["new_observations"])
    return result


def dumps(obj):
    return json.dumps(obj, indent=2) + "\n"


def run_all():
    decisions = json.loads((DATA / "decisions.json").read_text(encoding="utf-8"))
    truth = json.loads((DATA / "ground_truth.json").read_text(encoding="utf-8"))
    summary = []
    for d in decisions:
        print("=" * 100)
        pool = feedback.pool_from_observations(
            feedback.load_observations(DATA / "observations" / f"{d['id']}.csv"))
        loop, final_decision = feedback.acquisition_loop(d, pool)
        print("BEFORE NEW EVIDENCE")
        print(evidence.report(loop["initial"]))
        for i, r in enumerate(loop["rounds"], 1):
            if "stopped" in r:
                print(f"\n  Round {i}: stopped, {r['stopped']}.")
                continue
            o = r["observation"]
            print(f"\n  Round {i}: requested '{r['requested']}' ({r['request']}, ${r['cost']:,}).")
            print(f"    received {o['rule']}; {o['variable']} {o['before']['mean']:,.4g} -> {o['after']['mean']:,.4g}, "
                  f"90% range now {o['after']['p05']:,.4g} to {o['after']['p95']:,.4g}")
            print(f"    {r['changes']['headline']}")
        if loop["rounds"]:
            print("\nAFTER NEW EVIDENCE")
            print(evidence.report(loop["final"]))
        true_profit = float(evidence.evaluate(d["profit_formula"], truth[d["id"]]))
        best = "pursue" if true_profit > 0 else "decline"
        before, after = loop["initial"]["recommendation"]["action"], loop["final"]["recommendation"]["action"]
        print(f"\nOUTCOME: {loop['changes']['headline']} Information spend ${loop['information_spend']:,}.")
        print(f"  Hidden truth: profit if pursued = ${true_profit:,.0f}, so the right call is {best.upper()}. "
              f"Before evidence: {'right' if before == best else 'WRONG'}; after: {'right' if after == best else 'WRONG'}.")
        summary.append((d["id"], loop["changes"], loop["information_spend"], best, before, after))

    print("=" * 100)
    print("SUMMARY")
    print(f"  {'decision':<10} {'action before -> after':<26} {'status before -> after':<50} {'spend':>8}  truth")
    for did, c, spend, best, before, after in summary:
        print(f"  {did:<10} {c['action'][0] + ' -> ' + c['action'][1]:<26} "
              f"{c['status'][0] + ' -> ' + c['status'][1]:<50} ${spend:>7,}  {best}")
    flips = [s[0] for s in summary if s[1]["recommendation_changed"]]
    status_only = [s[0] for s in summary if s[1]["validation_changed"] and not s[1]["recommendation_changed"]]
    print(f"  Recommendation flipped by new information: {', '.join(flips) or 'none'}")
    print(f"  Validation status changed without a flip: {', '.join(status_only) or 'none'}")
    print(f"  Final recommendation matches the hidden truth: {sum(s[5] == s[3] for s in summary)}/{len(summary)}")


def interactive():
    decisions = json.loads((DATA / "decisions.json").read_text(encoding="utf-8"))
    for i, d in enumerate(decisions, 1):
        print(f"  {i}. {d['name']}")
    d = decisions[int(input("Choose a decision: ")) - 1]
    while True:
        print(evidence.report(evidence.analyze(d)))
        obs = feedback.prompt_observations(d)
        if not obs:
            return
        result, d = feedback.reevaluate(d, obs)
        print("\n" + result["changes"]["headline"] + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--write-sample", action="store_true")
    ap.add_argument("--interactive", action="store_true")
    a = ap.parse_args()
    if a.interactive:
        return interactive()
    if a.write_sample:
        (HERE / "sample_output.json").write_text(dumps(sample_output()), encoding="utf-8")
        print("wrote sample_output.json")
        return
    run_all()
    committed = (HERE / "sample_output.json")
    fresh = dumps(sample_output())
    same = committed.is_file() and committed.read_text(encoding="utf-8") == fresh
    print(f"\nsample_input.json -> sample_output.json reproduces the committed file: {'yes' if same else 'NO'}")
    print("Sample headline: " + json.loads(fresh)["changes"]["headline"])


if __name__ == "__main__":
    sys.exit(main())
