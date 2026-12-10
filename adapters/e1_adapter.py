"""E1 adapter: load businesses, import documents into the model, data governance, outcomes."""
from __future__ import annotations

import copy
import json
import math
import re
from datetime import date, datetime, timezone
from pathlib import Path

from .engines import ROOT, e1_extract, e1_model

DEMO = ROOT / "demo_data"
BUSINESSES = {"nittany_table": "Nittany Table Catering", "ridgeline_rental": "Ridgeline Equipment Rental"}


def load_business(slug: str) -> "e1_model.BusinessModel":
    model = e1_model.BusinessModel.from_file(DEMO / f"{slug}.json")
    errors = model.validate()
    if errors:  # trust boundary: a broken record must not reach the engines
        raise ValueError(f"{slug}: E1 schema errors: {errors[:3]}")
    return model


def fval(f, default=None):
    """Value of an E1 fact, or default when missing."""
    if isinstance(f, dict) and f.get("status") != "missing" and f.get("value") is not None:
        return f["value"]
    return default


def inbox(slug: str) -> dict[str, str]:
    d = DEMO / "inbox" / slug
    return {p.name: p.read_text(encoding="utf-8") for p in sorted(d.glob("*.txt"))} if d.exists() else {}


def source_text(model, sid: str) -> str | None:
    src = next((s for s in model.data["sources"] if s["id"] == sid), None)
    if src and src.get("raw_text_path"):
        p = DEMO / src["raw_text_path"]
        if p.exists():
            return p.read_text(encoding="utf-8")
    return src.get("raw_text") if src else None


def horizon_day(model, iso: str) -> int | None:
    try:
        d = date.fromisoformat(str(iso)[:10])
    except ValueError:
        return None
    return (d - date.fromisoformat(model.data["economics"]["horizon_start"])).days


def _next_id(model) -> str:
    used = {c.get("operations", {}).get("e3_id") for c in model.data["commitments"]}
    i = 1
    while f"N{i}" in used:
        i += 1
    return f"N{i}"


def enrich_request(model, item: dict, text: str) -> list[str]:
    """Turn an extracted customer request into something E3 can schedule.

    Every value inferred here (not stated in the document) is recorded as an *assumed* E1 fact
    and listed in operations.inferred, so the UI and E4 treat it as an assumption, not a fact.
    Returns the list of reasons it could not be scheduled (empty = schedulable).
    """
    eco = model.data["economics"]
    defaults = eco["import_defaults"]
    low = text.lower()
    sid = item["source_ids"][0]
    inferred, problems = [], []

    start = fval(item.get("due")) or fval(item.get("start"))
    day = horizon_day(model, start) if start else None
    if day is None:
        problems.append("no event date found in the document")
    elif not 0 <= day < eco["horizon_days"]:
        problems.append(f"date {str(start)[:10]} is outside the {eco['horizon_days']}-day planning window")

    size = fval(item.get("quantity"))
    keys = [r["operations"]["key"] for r in model.data["resources"] if r.get("operations", {}).get("key")]
    items: dict[str, int] = {}
    staffing = eco.get("staffing_per_units") or {}
    if staffing:
        if size is None:
            problems.append("guest count missing")
        else:
            for k, (per, minimum) in staffing.items():
                n = max(int(minimum), math.ceil(float(size) / per)) if per < 10000 else int(minimum)
                if n:
                    items[k] = n
            inferred.append("staffing (from guest count)")
    else:  # equipment rental: look for the machine names in the text
        for k in keys:
            if k.replace("_", " ") in low or k.replace("_", "-") in low:
                items[k] = 1
        if not items:
            problems.append("could not tell which equipment is requested")
        days = 1 if re.search(r"\bone day\b|\b1 day\b", low) else None
        if days is None:
            days = 1
            inferred.append("rental length (1 day)")
        size = sum(items.values()) * days
        item["quantity"] = e1_model.make_fact(size, "assumed", "equipment-days", [sid], 0.5)

    zones = [z for z in eco["zone_distance_miles"] if z != "restaurant"]
    zone = next((z for z in zones if z in low), None)
    if zone is None:
        zone = defaults["zone"]
        inferred.append(f"delivery zone ({zone})")

    price = fval(item.get("price"))
    unit = (item.get("price") or {}).get("unit") or ""
    if price is not None and re.search(r"person|head|guest", unit) and size:
        price = float(price) * float(size)
        inferred.append("total price (per-person budget x guests)")
    if price is None:
        problems.append("no price or budget in the document")

    est = round(defaults["cost_per_unit"] * float(size or 0), 2)
    item["owner_cost_estimate"] = e1_model.make_fact(est, "assumed", "USD", [sid], 0.4)
    inferred.append("owner cost estimate (rule of thumb per unit)")

    ops = {"e3_id": _next_id(model), "items": items, "zone": zone, "uses": list(defaults["uses"]),
           "cancel_prob": defaults["cancel_prob"], "deposit_fraction": defaults["deposit_fraction"],
           "risks": copy.deepcopy(defaults["risks"]), "flexibility": {"shifts": [], "discount_per_day": 0.0},
           "channel": defaults["channel"], "distance_miles": eco["zone_distance_miles"].get(zone, 5.0),
           "inferred": inferred, "imported": True}
    if day is not None:
        ops["start_day"], ops["end_day"] = day, day + 1
    if price is not None:
        ops["price_total"] = round(float(price), 2)
    ops["schedulable"] = not problems
    ops["problems"] = problems
    item["operations"] = ops
    return problems


def import_document(model, text: str, title: str, use_ai: bool = False) -> dict:
    """E1 extraction (Claude if enabled and available, else E1's offline rules) -> model."""
    text = text.strip()
    if not text:
        raise ValueError("document is empty")
    doc_type = e1_extract.guess_doc_type(text)
    b = model.data["business"]
    warning = None
    try:
        raw = e1_extract.extract(text, doc_type, f"{b['name']}, a {b['business_type']} business", use_ai=use_ai)
    except Exception as exc:  # AI unavailable or failed: never lose the import, fall back to rules
        warning = f"AI extraction unavailable ({type(exc).__name__}); used offline rules instead."
        raw = e1_extract.extract(text, doc_type, use_ai=False)
    sid = model.add_source(doc_type if doc_type in ("email", "agreement", "business_description") else "manual_entry",
                           title, source_id=_free_source_id(model))
    model.data["sources"][-1]["raw_text"] = text
    items = e1_extract.to_model_items(raw, sid, id_prefix=sid.replace("src_", "s"))
    problems = {}
    for c in items["commitments"]:
        if c["kind"] == "customer_request":
            problems[c["id"]] = enrich_request(model, c, text)
    added = model.import_items(items, sid)
    return {"source_id": sid, "method": raw.get("method"), "items_added": added, "items": items,
            "missing_questions": raw.get("missing_questions", []), "problems": problems, "warning": warning,
            "valid": not model.validate()}


def _free_source_id(model) -> str:
    used = {s["id"] for s in model.data["sources"]}
    i = len(used) + 1
    while f"src_{i:03d}" in used:
        i += 1
    return f"src_{i:03d}"


def remove_source(model, sid: str) -> dict:
    """E1 governance removal, extended to the E5 history and evidence that cite the source."""
    report = model.remove_source(sid)
    hist = model.data.get("history")
    if hist and hist.get("source_id") == sid:
        report["history_jobs_removed"] = len(hist.get("jobs", []))
        report["quote_records_removed"] = len(hist.get("quotes", []))
        model.data["history"] = {"source_id": None, "jobs": [], "quotes": []}
    if hist:
        before = len(model.data["history"].get("jobs", []))
        model.data["history"]["jobs"] = [j for j in model.data["history"].get("jobs", []) if j.get("source_id") != sid]
        report["history_jobs_removed"] = report.get("history_jobs_removed", 0) + before - len(model.data["history"]["jobs"])
    for c in model.data["commitments"]:
        log = c.get("evidence_log")
        if log:
            c["evidence_log"] = [e for e in log if e.get("source_id") != sid]
    return report


def add_evidence(model, commitment_id: str, observations: list[dict], title: str) -> str:
    """Register user-submitted evidence as an E1 source (so it can be audited and deleted)."""
    c = model.get("commitments", commitment_id)
    if c is None:
        raise KeyError(commitment_id)
    sid = model.add_source("manual_entry", title, source_id=_free_source_id(model))
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    c.setdefault("evidence_log", []).extend({"observation": o, "source_id": sid, "at": stamp} for o in observations)
    return sid


def record_outcome(model, commitment_id: str, actual_cost: float, days_to_payment: float, paid: bool,
                   predicted: dict | None = None) -> dict:
    """F16 learning loop: a finished job becomes history that E2 learns from, plus a calibration record."""
    c = model.get("commitments", commitment_id)
    if c is None:
        raise KeyError(commitment_id)
    if not (actual_cost > 0 and days_to_payment >= 0):
        raise ValueError("actual cost must be positive and days to payment non-negative")
    sid = model.add_source("manual_entry", f"Outcome of {c.get('description', commitment_id)}",
                           source_id=_free_source_id(model))
    ops = c.get("operations", {})
    hist = model.data.setdefault("history", {"source_id": None, "jobs": [], "quotes": []})
    est = fval(c.get("owner_cost_estimate"))
    hist["jobs"].append({"job_id": f"J-{commitment_id}", "date": str(fval(c.get("start"), ""))[:10],
                         "size": fval(c.get("quantity"), 0), "distance_miles": ops.get("distance_miles", 5.0),
                         "owner_estimate_usd": est, "actual_cost_usd": float(actual_cost),
                         "days_to_payment": float(days_to_payment), "paid": bool(paid),
                         "channel": ops.get("channel", "email"), "source_id": sid})
    c["status"] = "completed"
    c["actual_cost"] = e1_model.make_fact(float(actual_cost), "known", "USD", [sid])
    rec = {"commitment_id": commitment_id, "actual": float(actual_cost), "source_id": sid}
    if predicted:
        rec.update(predicted=predicted["cost_mean"], lower=predicted["q05"], upper=predicted["q95"],
                   inside=predicted["q05"] <= actual_cost <= predicted["q95"])
    hist.setdefault("calibration", []).append(rec)
    return rec


def export_json(model) -> str:
    return json.dumps(model.to_dict(), indent=2, default=str)


def facts_table(model) -> list[dict]:
    """Every fact with where it came from, for the transparency view."""
    names = {s["id"]: s.get("title", s["id"]) for s in model.data["sources"]}
    rows = []
    for path, f in model.iter_facts():
        rows.append({"where": path, "value": f.get("value", ""), "unit": f.get("unit", ""), "status": f["status"],
                     "source": ", ".join(names.get(s, s) for s in f.get("source_ids", [])),
                     "quote": f.get("evidence_quote", "")})
    return rows
