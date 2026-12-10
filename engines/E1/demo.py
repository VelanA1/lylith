"""
demo.py - shows E1 working end to end.

    python demo.py            # uses Claude if an Anthropic credential is set, else offline rules
    python demo.py --offline  # force the offline rule-based extractor

Steps:
 1. Load three different businesses and check they all fit the SAME schema.
 2. Show what is known vs missing for each.
 3. Extract a never-before-seen customer request into the model.
 4. Remove that document again (data governance) and show it is gone.
"""
import argparse
import json
from pathlib import Path

from business_model import BusinessModel
from data_processing import extract, ingest_document, read_document, to_model_items

HERE = Path(__file__).parent
BUSINESSES = {"caterer": "caterer_request.txt", "contractor": "contractor_request.txt",
              "machine_shop": "machine_shop_request.txt"}


def line(title=""):
    print("\n" + "=" * 70 + (f"\n{title}\n" + "=" * 70 if title else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true", help="don't call Claude; use the rule-based extractor")
    args = ap.parse_args()
    use_ai = False if args.offline else None

    line("1. Three business types, one structure")
    models = {}
    for folder in BUSINESSES:
        m = BusinessModel.from_file(HERE / "data" / folder / "business.json")
        errors = m.validate()
        models[folder] = m
        print(m.summary())
        print("  schema check:", "OK" if not errors else errors)

    line("2. Known vs missing (first 4 gaps per business)")
    for folder, m in models.items():
        print(m.data["business"]["name"])
        for gap in m.find_missing()[:4]:
            print(f"  - {gap['path']}: {gap['reason']}")

    line("3. AI extraction from an unseen customer request")
    sample = json.loads((HERE / "sample_input.json").read_text())
    m = models[sample["business"]]
    print(f"Business: {m.data['business']['name']}\nDocument:\n{sample['text']}\n")
    raw = extract(sample["text"], sample["doc_type"], use_ai=use_ai)
    print(f"(extracted with: {raw['method']})")
    sid = m.add_source(sample["doc_type"], "Unseen request (sample_input.json)")
    items = to_model_items(raw, sid, id_prefix="demo")
    m.import_items(items, sid)
    for c in items["commitments"]:
        print(f"New commitment {c['id']} from {c['counterparty']}: {c['description']}")
        for field in ("due", "quantity", "price"):
            f = c.get(field, {})
            val = f.get("value", "-")
            print(f"  {field:9} {str(val):12} {f.get('unit') or '':14} [{f.get('status')}]")
    if raw.get("missing_questions"):
        print("Questions to ask the customer:")
        for q in raw["missing_questions"]:
            print("  ?", q)
    print("Model still valid:", "OK" if not m.validate() else m.validate())
    (HERE / "sample_output.json").write_text(json.dumps(
        {"method": raw["method"], "extraction": raw, "model_items": items}, indent=2))
    print("Saved full result to sample_output.json")

    print("\nThe other two businesses' unseen requests:")
    for folder in ("contractor", "machine_shop"):
        r = ingest_document(models[folder], HERE / "data" / "unseen_requests" / BUSINESSES[folder],
                            doc_type="email", use_ai=use_ai)
        c = r["items"]["commitments"][0]
        summary = ", ".join(f"{k}={c[k].get('value', 'MISSING')}" for k in ("due", "quantity", "price") if k in c)
        print(f"  {models[folder].data['business']['name']}: {summary}")

    line("4. Data governance: remove the imported request")
    before = len(m.data["commitments"])
    report = m.remove_source(sid)
    print(f"Removed {sid}: {report}. Commitments {before} -> {len(m.data['commitments'])}")
    print("Removing the supplier agreement (src_002) instead:")
    report = m.remove_source("src_002")
    print(f"  {report}  -> the supplier deal, its produce expense and delivery rule are gone")
    print(f"  gaps to fill now: {len(m.find_missing())}")


if __name__ == "__main__":
    main()
