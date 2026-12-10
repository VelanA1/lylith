"""
data_processing.py - turns raw business text into E1 model items (Information
Integration + Information Extraction).

Main entry point:

    items = extract(text, doc_type="email")

returns {"commitments": [...], "resources": [...], "expenses": [...],
         "constraints": [...], "missing_questions": [...], "method": "ai" | "rules"}

in the same shape business_model.BusinessModel.import_items() expects.

Two extractors:
  * AI (Claude) - used when an Anthropic credential is available. Handles emails,
    agreements and business descriptions.
  * rules (regex) - offline fallback so the demo and tests run with no API key.
    Only handles simple customer requests; it is NOT meant to be good.
"""

from __future__ import annotations

import json
import os
import re
from datetime import date
from pathlib import Path
from typing import Any

from business_model import make_fact

MODEL = "claude-opus-5-5"
DOC_TYPES = ("email", "agreement", "business_description", "historical_record", "schedule")

# ---------------------------------------------------------------- reading files


def read_document(path: str | Path) -> str:
    return Path(path).read_text(encoding="utf-8").strip()


def guess_doc_type(text: str) -> str:
    """Very rough guess of what kind of document this is."""
    head = text[:300].lower()
    if head.startswith("from:") or "subject:" in head:
        return "email"
    if any(w in head for w in ("agreement", "contract", "terms")):
        return "agreement"
    return "business_description"


# ---------------------------------------------------------------- AI extraction

_FACT_OUT = {
    "type": "object",
    "properties": {
        "value": {"anyOf": [{"type": "string"}, {"type": "number"}, {"type": "null"}]},
        "unit": {"anyOf": [{"type": "string"}, {"type": "null"}]},
        "status": {"type": "string", "enum": ["known", "estimated", "assumed", "missing"]},
        "confidence": {"type": "number"},
        "evidence_quote": {"anyOf": [{"type": "string"}, {"type": "null"}]},
    },
    "required": ["value", "unit", "status", "confidence", "evidence_quote"],
    "additionalProperties": False,
}

EXTRACTION_SCHEMA = {
    "type": "object",
    "properties": {
        "commitments": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "kind": {"type": "string", "enum": ["customer_order", "customer_request", "supplier_agreement",
                                                    "lease", "service_contract", "other"]},
                "counterparty": {"type": "string"},
                "description": {"type": "string"},
                "start": _FACT_OUT, "due": _FACT_OUT, "price": _FACT_OUT, "quantity": _FACT_OUT,
                "obligations": {"type": "array", "items": {"type": "string"}},
                "rights": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["kind", "counterparty", "description", "start", "due", "price", "quantity",
                         "obligations", "rights"],
            "additionalProperties": False}},
        "resources": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "kind": {"type": "string", "enum": ["employee", "equipment", "material", "space", "vehicle", "other"]},
                "name": {"type": "string"},
                "capacity": _FACT_OUT, "cost_rate": _FACT_OUT,
            },
            "required": ["kind", "name", "capacity", "cost_rate"],
            "additionalProperties": False}},
        "expenses": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "category": {"type": "string"},
                "amount": _FACT_OUT,
                "frequency": {"type": "string", "enum": ["one_time", "daily", "weekly", "monthly", "yearly"]},
            },
            "required": ["category", "amount", "frequency"],
            "additionalProperties": False}},
        "constraints": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "kind": {"type": "string", "enum": ["capacity", "time", "legal", "contractual", "policy", "budget"]},
                "rule": {"type": "string"},
                "hard": {"type": "boolean"},
            },
            "required": ["kind", "rule", "hard"],
            "additionalProperties": False}},
        "missing_questions": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["commitments", "resources", "expenses", "constraints", "missing_questions"],
    "additionalProperties": False,
}

SYSTEM_PROMPT = """You extract structured business data for a small-business decision tool.
Read the document and return every commitment, resource, expense and constraint it states.

Rules for each fact (value + status):
- known: the document states it exactly ("120 people", "$24,500").
- estimated: the document gives an approximation ("about 120", "roughly $30k", "by Memorial Day").
- assumed: you inferred it and the document does not say it. Use sparingly.
- missing: the document does not give it. Set value to null. Never invent a value.
Put the exact words you relied on in evidence_quote (null if missing).
confidence is 0-1: how sure you are the value is right.
Write dates as ISO (YYYY-MM-DD, or YYYY-MM-DDTHH:MM if a time is given). If the year is
not stated, use the next occurrence after today's date. Write money as a number and put the
basis in unit ("USD/person", "USD total", "USD/piece").
An email from a customer asking for work is a commitment of kind customer_request.
In missing_questions, list the questions the business should ask to fill the gaps that matter
for deciding whether to accept and how to price it."""


def _has_credentials() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")
                or os.environ.get("ANTHROPIC_PROFILE")
                or Path.home().joinpath(".config", "anthropic").exists())


def extract_with_ai(text: str, doc_type: str, business_context: str = "", client: Any = None) -> dict:
    """Call Claude and return the raw extraction (EXTRACTION_SCHEMA shape)."""
    if client is None:
        import anthropic
        client = anthropic.Anthropic()
    user = (f"Today's date: {date.today().isoformat()}\nDocument type: {doc_type}\n"
            + (f"About the business receiving it: {business_context}\n" if business_context else "")
            + f"\n<document>\n{text}\n</document>")
    response = client.beta.messages.create(
        model=MODEL,
        max_tokens=16000,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user}],
        output_config={"effort": "medium",
                       "format": {"type": "json_schema", "schema": EXTRACTION_SCHEMA}},
        # If the model declines, the API retries on a fallback model automatically.
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
    )
    if response.stop_reason == "refusal":
        raise RuntimeError("Claude declined to process this document")
    if response.stop_reason == "max_tokens":
        raise RuntimeError("Extraction was cut off (max_tokens)")
    text_out = next(b.text for b in response.content if b.type == "text")
    return json.loads(text_out)


# ---------------------------------------------------------------- offline rule-based extraction

_MONTHS = {m: i for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july", "august",
     "september", "october", "november", "december"], start=1)}
_APPROX = re.compile(r"\b(about|around|roughly|approximately|approx\.?|~|ideally|hoping|target)\b", re.I)


def _out_fact(value=None, unit=None, status="missing", confidence=0.0, quote=None) -> dict:
    return {"value": value, "unit": unit, "status": status, "confidence": confidence, "evidence_quote": quote}


def _sentence_around(text: str, start: int, end: int) -> str:
    left = max(text.rfind(".", 0, start), text.rfind("\n", 0, start)) + 1
    right_candidates = [i for i in (text.find(".", end), text.find("\n", end)) if i != -1]
    right = min(right_candidates) if right_candidates else len(text)
    return text[left:right].strip()


def _find_date(text: str, today: date) -> dict:
    names = "|".join(f"{m[:3]}(?:{m[3:]})?" for m in _MONTHS)  # "jan(?:uary)?" etc.
    m = re.search(r"\b(" + names + r")\.?\s+(\d{1,2})(?:st|nd|rd|th)?\b(?:,?\s+(\d{4}))?", text, re.I)
    if not m:
        return _out_fact()
    month = next(i for name, i in _MONTHS.items() if name.startswith(m.group(1).lower()[:3]))
    day = int(m.group(2))
    year = int(m.group(3)) if m.group(3) else today.year
    if not m.group(3) and date(year, month, day) < today:
        year += 1
    quote = _sentence_around(text, m.start(), m.end())
    status = "known" if m.group(3) else "estimated"
    return _out_fact(date(year, month, day).isoformat(), None, status, 0.9 if m.group(3) else 0.7, quote)


def _find_quantity(text: str) -> dict:
    m = re.search(r"(\d[\d,]*)\s*(?:pcs|pieces|parts|people|guests|persons|attendees|square feet|sq\.? ?ft|"
                  r"brackets|units|boxed lunches|meals)\b", text, re.I)
    if not m:
        return _out_fact()
    unit_word = m.group(0)[len(m.group(1)):].strip().lower()
    quote = _sentence_around(text, m.start(), m.end())
    approx = bool(_APPROX.search(quote))
    return _out_fact(int(m.group(1).replace(",", "")), unit_word, "estimated" if approx else "known",
                     0.6 if approx else 0.85, quote)


def _find_price(text: str) -> dict:
    m = re.search(r"\$\s?(\d[\d,]*(?:\.\d+)?)\s*(k\b)?(\s*(?:per|/|a)\s*(person|head|pc|piece|part|guest))?", text, re.I)
    if not m:
        return _out_fact()
    value = float(m.group(1).replace(",", "")) * (1000 if m.group(2) else 1)
    unit = f"USD/{m.group(4).lower()}" if m.group(4) else "USD total"
    quote = _sentence_around(text, m.start(), m.end())
    approx = bool(_APPROX.search(quote)) or "budget" in quote.lower()
    return _out_fact(value, unit, "estimated" if approx else "known", 0.6 if approx else 0.8, quote)


def extract_with_rules(text: str, doc_type: str, today: date | None = None) -> dict:
    """Offline fallback: pulls date, quantity and price from a customer request email."""
    today = today or date.today()
    out = {"commitments": [], "resources": [], "expenses": [], "constraints": [], "missing_questions": []}
    if doc_type != "email":
        out["missing_questions"].append(f"Rule-based extractor cannot read {doc_type} documents; use AI mode.")
        return out
    sender = re.search(r"^From:\s*(.+)$", text, re.I | re.M)
    subject = re.search(r"^Subject:\s*(.+)$", text, re.I | re.M)
    body = re.sub(r"^(From|Subject):.*$", "", text, flags=re.I | re.M).strip()
    c = {
        "kind": "customer_request",
        "counterparty": sender.group(1).strip() if sender else "unknown",
        "description": (subject.group(1).strip() if subject else body[:80]),
        "start": _out_fact(), "due": _find_date(body, today),
        "price": _find_price(body), "quantity": _find_quantity(body),
        "obligations": [], "rights": [],
    }
    out["commitments"].append(c)
    for field, q in (("due", "When exactly is it needed?"), ("price", "What budget or price do they expect?"),
                     ("quantity", "How many units / guests / parts?")):
        if c[field]["status"] == "missing":
            out["missing_questions"].append(q)
        elif c[field]["status"] == "estimated":
            out["missing_questions"].append(f"Confirm the {field}: '{c[field]['evidence_quote']}'")
    return out


# ---------------------------------------------------------------- convert to model items

def _to_fact(f: dict, source_id: str) -> dict:
    status = f.get("status", "missing")
    if status != "missing" and f.get("value") is None:
        status = "missing"
    return make_fact(f.get("value"), status=status, unit=f.get("unit"), source_ids=[source_id] if status != "missing" else [],
                     confidence=f.get("confidence") if status != "missing" else None,
                     evidence_quote=f.get("evidence_quote") if status != "missing" else None)


def to_model_items(raw: dict, source_id: str, id_prefix: str = "new") -> dict:
    """Convert an extraction into items that BusinessModel.import_items accepts."""
    items: dict[str, list] = {"commitments": [], "resources": [], "expenses": [], "constraints": []}
    for i, c in enumerate(raw.get("commitments", []), 1):
        item = {"id": f"com_{id_prefix}_{i}", "kind": c["kind"],
                "status": "requested" if c["kind"] == "customer_request" else "accepted",
                "counterparty": c["counterparty"], "description": c["description"], "source_ids": [source_id]}
        for field in ("start", "due", "price", "quantity"):
            if field in c and not (field == "start" and c[field]["status"] == "missing"):
                item[field] = _to_fact(c[field], source_id)
        if c.get("obligations"):
            item["obligations"] = [make_fact(o, source_ids=[source_id]) for o in c["obligations"]]
        if c.get("rights"):
            item["rights"] = [make_fact(r, source_ids=[source_id]) for r in c["rights"]]
        items["commitments"].append(item)
    for i, r in enumerate(raw.get("resources", []), 1):
        items["resources"].append({"id": f"res_{id_prefix}_{i}", "kind": r["kind"], "name": r["name"],
                                   "capacity": _to_fact(r["capacity"], source_id),
                                   "cost_rate": _to_fact(r["cost_rate"], source_id), "source_ids": [source_id]})
    for i, e in enumerate(raw.get("expenses", []), 1):
        items["expenses"].append({"id": f"exp_{id_prefix}_{i}", "category": e["category"],
                                  "amount": _to_fact(e["amount"], source_id), "frequency": e["frequency"],
                                  "source_ids": [source_id]})
    for i, k in enumerate(raw.get("constraints", []), 1):
        items["constraints"].append({"id": f"con_{id_prefix}_{i}", "kind": k["kind"], "rule": k["rule"],
                                     "hard": k["hard"], "source_ids": [source_id]})
    return items


def extract(text: str, doc_type: str | None = None, business_context: str = "",
            use_ai: bool | None = None, client: Any = None) -> dict:
    """Extract structured data from one document.

    use_ai=None picks AI when credentials exist, otherwise the offline rules.
    Returns the raw extraction plus "method".
    """
    doc_type = doc_type or guess_doc_type(text)
    if use_ai is None:
        use_ai = client is not None or _has_credentials()
    if use_ai:
        raw = extract_with_ai(text, doc_type, business_context, client=client)
        raw["method"] = "ai"
    else:
        raw = extract_with_rules(text, doc_type)
        raw["method"] = "rules"
    return raw


def ingest_document(model, path: str | Path, doc_type: str | None = None,
                    use_ai: bool | None = None, client: Any = None) -> dict:
    """Read a file, extract it, register it as a source and add the items to the model."""
    text = read_document(path)
    doc_type = doc_type or guess_doc_type(text)
    b = model.data["business"]
    context = f"{b['name']}, a {b['business_type']} business"
    raw = extract(text, doc_type, context, use_ai=use_ai, client=client)
    source_id = model.add_source(doc_type, Path(path).name, raw_text_path=str(path))
    items = to_model_items(raw, source_id, id_prefix=source_id.replace("src_", "s"))
    added = model.import_items(items, source_id)
    return {"source_id": source_id, "method": raw["method"], "items_added": added,
            "items": items, "missing_questions": raw.get("missing_questions", [])}
