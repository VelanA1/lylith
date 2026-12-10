"""
business_model.py - the shared computational representation of a business (E1).

Every business (caterer, contractor, manufacturer, ...) is stored in the SAME
structure, defined in business_schema.json:

    business      who the business is
    resources     people, equipment, materials, space, vehicles
    expenses      what it costs to run
    commitments   orders, contracts, customer requests (incl. rejected ones)
    constraints   rules that limit what is possible
    sources       every document the user imported (for data governance)

Every important value is a "fact": {value, unit, status, confidence, source_ids,
evidence_quote}. status is one of known / estimated / assumed / missing, which is
how the system tells known information apart from missing information.

Other engines (E2 statistics, E3 optimization, E4 evidence) should only read
businesses through this class, never through raw files.
"""

from __future__ import annotations

import copy
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import jsonschema

SCHEMA_PATH = Path(__file__).parent / "business_schema.json"
FACT_STATUSES = ("known", "estimated", "assumed", "missing")
SECTIONS = ("resources", "expenses", "commitments", "constraints")

# Facts each kind of item should have before E2/E3 can reason about it.
# GUESS: a first list; the other engines should tell us what they really need.
REQUIRED_FACTS = {
    "resources": ["capacity", "cost_rate"],
    "expenses": ["amount"],
    "commitments": ["due", "price", "quantity"],
    "constraints": [],
}


def load_schema() -> dict:
    with open(SCHEMA_PATH, encoding="utf-8") as f:
        return json.load(f)


def make_fact(value: Any = None, status: str = "known", unit: str | None = None,
              source_ids: list[str] | None = None, confidence: float | None = None,
              evidence_quote: str | None = None) -> dict:
    """Build a fact. A missing fact has no value."""
    if status not in FACT_STATUSES:
        raise ValueError(f"status must be one of {FACT_STATUSES}, got {status!r}")
    fact: dict[str, Any] = {"status": status}
    if status != "missing":
        fact["value"] = value
    if unit:
        fact["unit"] = unit
    if confidence is not None:
        fact["confidence"] = confidence
    fact["source_ids"] = list(source_ids or [])
    if evidence_quote:
        fact["evidence_quote"] = evidence_quote
    return fact


def is_fact(obj: Any) -> bool:
    return isinstance(obj, dict) and obj.get("status") in FACT_STATUSES


class BusinessModel:
    """A business in the standard E1 structure."""

    def __init__(self, data: dict):
        self.data = data
        self.data.setdefault("schema_version", "0.1")
        for key in (*SECTIONS, "sources"):
            self.data.setdefault(key, [])

    # ---------- loading and saving ----------

    @classmethod
    def from_file(cls, path: str | Path) -> "BusinessModel":
        with open(path, encoding="utf-8") as f:
            return cls(json.load(f))

    def to_dict(self) -> dict:
        out = copy.deepcopy(self.data)
        out["missing_information"] = self.find_missing()
        return out

    def save(self, path: str | Path) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    # ---------- checking ----------

    def validate(self) -> list[str]:
        """Return a list of schema errors (empty list = valid)."""
        validator = jsonschema.Draft202012Validator(load_schema())
        return [f"{'/'.join(map(str, e.path)) or '(root)'}: {e.message}"
                for e in validator.iter_errors(self.to_dict())]

    # ---------- known vs missing ----------

    def iter_facts(self) -> Iterator[tuple[str, dict]]:
        """Yield (path, fact) for every fact anywhere in the model."""
        def walk(obj: Any, path: str):
            if is_fact(obj):
                yield path, obj
            elif isinstance(obj, dict):
                for k, v in obj.items():
                    yield from walk(v, f"{path}.{k}" if path else k)
            elif isinstance(obj, list):
                for i, v in enumerate(obj):
                    yield from walk(v, f"{path}[{i}]")
        for key in ("business", *SECTIONS):
            yield from walk(self.data.get(key), key)

    def find_missing(self) -> list[dict]:
        """List every gap: facts marked missing, plus required facts that are absent."""
        gaps = []
        for path, fact in self.iter_facts():
            if fact["status"] == "missing":
                gaps.append({"path": path, "reason": "marked missing"})
        for section, needed in REQUIRED_FACTS.items():
            for i, item in enumerate(self.data.get(section, [])):
                if section == "commitments" and item.get("status") in ("rejected", "cancelled", "completed"):
                    continue  # closed items don't block decisions
                for field in needed:
                    if field not in item:
                        gaps.append({"path": f"{section}[{i}].{field}",
                                     "reason": f"{item.get('name') or item.get('id')} has no {field}"})
        return gaps

    def status_counts(self) -> dict[str, int]:
        counts = {s: 0 for s in FACT_STATUSES}
        for _, fact in self.iter_facts():
            counts[fact["status"]] += 1
        return counts

    # ---------- lookups other engines will use ----------

    def get(self, section: str, item_id: str) -> dict | None:
        return next((x for x in self.data[section] if x["id"] == item_id), None)

    def resources_of_kind(self, kind: str) -> list[dict]:
        return [r for r in self.data["resources"] if r["kind"] == kind]

    def commitments_with_status(self, *statuses: str) -> list[dict]:
        return [c for c in self.data["commitments"] if c["status"] in statuses]

    # ---------- data governance: import and remove ----------

    def add_source(self, source_type: str, title: str, raw_text_path: str | None = None,
                   source_id: str | None = None) -> str:
        """Register an imported document and return its id."""
        source_id = source_id or f"src_{len(self.data['sources']) + 1:03d}"
        if any(s["id"] == source_id for s in self.data["sources"]):
            raise ValueError(f"source {source_id} already exists")
        src = {"id": source_id, "type": source_type, "title": title,
               "imported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "user_consented": True}
        if raw_text_path:
            src["raw_text_path"] = raw_text_path
        self.data["sources"].append(src)
        return source_id

    def import_items(self, items: dict[str, list[dict]], source_id: str) -> int:
        """Add extracted items (e.g. from data_processing.extract) to the model.

        Items whose id already exists are skipped. Returns the number added.
        """
        if not any(s["id"] == source_id for s in self.data["sources"]):
            raise ValueError(f"unknown source {source_id}; call add_source first")
        added = 0
        for section in SECTIONS:
            existing = {x["id"] for x in self.data[section]}
            for item in items.get(section, []):
                if item["id"] in existing:
                    continue
                item.setdefault("source_ids", [source_id])
                self.data[section].append(item)
                added += 1
        return added

    def remove_source(self, source_id: str) -> dict[str, int]:
        """Delete a source and everything that came ONLY from it.

        - Items (resources, commitments, ...) whose only source is this one are deleted.
        - Facts supported only by this source become 'missing'.
        - Facts with other sources just lose this source id.
        Returns counts of what changed.
        """
        if not any(s["id"] == source_id for s in self.data["sources"]):
            raise KeyError(source_id)
        report = {"items_removed": 0, "facts_cleared": 0}

        for section in SECTIONS:
            kept = []
            for item in self.data[section]:
                ids = item.get("source_ids", [])
                if ids == [source_id]:
                    report["items_removed"] += 1
                    continue
                if source_id in ids:
                    item["source_ids"] = [s for s in ids if s != source_id]
                kept.append(item)
            self.data[section] = kept

        for _, fact in self.iter_facts():
            ids = fact.get("source_ids", [])
            if source_id not in ids:
                continue
            fact["source_ids"] = [s for s in ids if s != source_id]
            if not fact["source_ids"]:
                fact.clear()
                fact.update({"status": "missing", "source_ids": []})
                report["facts_cleared"] += 1

        self.data["sources"] = [s for s in self.data["sources"] if s["id"] != source_id]
        return report

    # ---------- display ----------

    def summary(self) -> str:
        b = self.data["business"]
        counts = self.status_counts()
        lines = [
            f"{b['name']} ({b['business_type']})",
            f"  resources:   {len(self.data['resources'])} "
            f"({', '.join(sorted({r['kind'] for r in self.data['resources']}))})",
            f"  expenses:    {len(self.data['expenses'])}",
            f"  commitments: {len(self.data['commitments'])} "
            f"({len(self.commitments_with_status('requested'))} open requests, "
            f"{len(self.commitments_with_status('rejected'))} rejected)",
            f"  constraints: {len(self.data['constraints'])}",
            f"  sources:     {len(self.data['sources'])}",
            "  facts: " + ", ".join(f"{v} {k}" for k, v in counts.items()),
            f"  gaps to fill: {len(self.find_missing())}",
        ]
        return "\n".join(lines)
