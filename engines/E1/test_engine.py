"""Tests for E1. Run:  python -m pytest -q
No API key needed: the AI path is tested with a fake Claude client."""
import copy
import json
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pytest

from business_model import BusinessModel, make_fact
from data_processing import (EXTRACTION_SCHEMA, extract, extract_with_rules, ingest_document,
                             to_model_items)

DATA = Path(__file__).parent / "data"
BUSINESSES = ["caterer", "contractor", "machine_shop"]


def load(name):
    return BusinessModel.from_file(DATA / name / "business.json")


# ---------- one structure for every business ----------

@pytest.mark.parametrize("name", BUSINESSES)
def test_every_business_fits_the_same_schema(name):
    assert load(name).validate() == []


def test_business_types_are_different():
    types = {load(n).data["business"]["business_type"] for n in BUSINESSES}
    assert len(types) == 3


@pytest.mark.parametrize("name", BUSINESSES)
def test_each_business_has_all_parts(name):
    m = load(name)
    for section in ("resources", "commitments", "constraints", "sources"):
        assert m.data[section], f"{name} has no {section}"


# ---------- known vs missing ----------

def test_make_fact_rejects_unknown_status():
    with pytest.raises(ValueError):
        make_fact(1, status="probably")


def test_missing_fact_has_no_value():
    assert "value" not in make_fact(5, status="missing")


def test_find_missing_reports_marked_and_absent_facts():
    m = load("caterer")
    paths = {g["path"] for g in m.find_missing()}
    assert "resources[4].capacity" in paths            # marked missing
    del m.data["resources"][0]["cost_rate"]
    assert "resources[0].cost_rate" in {g["path"] for g in m.find_missing()}  # absent


def test_closed_commitments_skip_required_field_check():
    m = load("machine_shop")
    del m.data["commitments"][1]["price"]       # rejected RFQ with no price field at all
    gaps = [g for g in m.find_missing() if g["path"] == "commitments[1].price"]
    assert gaps == []
    # but a price explicitly marked missing is still reported, since E3 may revive the request
    assert any(g["path"] == "commitments[2].price" for g in m.find_missing())


# ---------- data governance ----------

def test_remove_source_deletes_items_from_only_that_source():
    m = load("caterer")
    report = m.remove_source("src_002")
    assert report["items_removed"] == 3
    assert m.get("commitments", "com_keystone") is None
    assert all(s["id"] != "src_002" for s in m.data["sources"])
    assert m.validate() == []


def test_remove_source_clears_facts_but_keeps_shared_items():
    m = load("caterer")
    van = m.get("resources", "res_van")
    van["source_ids"] = ["src_001", "src_003"]       # item known from two documents
    van["capacity"]["source_ids"] = ["src_003"]      # but this fact only from one
    m.remove_source("src_003")
    van = m.get("resources", "res_van")
    assert van is not None and van["source_ids"] == ["src_001"]
    assert van["capacity"] == {"status": "missing", "source_ids": []}


def test_remove_unknown_source_fails():
    with pytest.raises(KeyError):
        load("caterer").remove_source("src_999")


# ---------- offline extraction ----------

TODAY = date(2026, 12, 8)


def test_rules_extract_catering_request():
    text = (DATA / "unseen_requests" / "caterer_request.txt").read_text()
    c = extract_with_rules(text, "email", today=TODAY)["commitments"][0]
    assert c["due"]["value"] == "2027-01-16"
    assert c["quantity"]["value"] == 85 and c["quantity"]["status"] == "estimated"
    assert c["price"]["value"] == 2500 and c["price"]["unit"] == "USD total"


def test_rules_extract_per_piece_price_and_short_month():
    text = (DATA / "unseen_requests" / "machine_shop_request.txt").read_text()
    c = extract_with_rules(text, "email", today=TODAY)["commitments"][0]
    assert c["due"]["value"] == "2027-02-10"
    assert c["quantity"]["value"] == 12
    assert c["price"]["unit"] == "USD/pc"


def test_rules_mark_unclear_date_as_missing():
    text = (DATA / "unseen_requests" / "contractor_request.txt").read_text()
    c = extract_with_rules(text, "email", today=TODAY)["commitments"][0]
    assert c["due"]["status"] == "missing"     # "before September 2027" is not a date


@pytest.mark.parametrize("name", BUSINESSES)
def test_unseen_request_keeps_model_valid(name):
    m = load(name)
    before = len(m.data["commitments"])
    file = {"caterer": "caterer_request.txt", "contractor": "contractor_request.txt",
            "machine_shop": "machine_shop_request.txt"}[name]
    r = ingest_document(m, DATA / "unseen_requests" / file, doc_type="email", use_ai=False)
    assert r["items_added"] == 1 and len(m.data["commitments"]) == before + 1
    assert m.validate() == []
    m.remove_source(r["source_id"])
    assert len(m.data["commitments"]) == before


# ---------- AI extraction (fake client) ----------

def fact(value, unit=None, status="known", quote=None):
    return {"value": value, "unit": unit, "status": status, "confidence": 0.9, "evidence_quote": quote}


FAKE_AI_RESULT = {
    "commitments": [{"kind": "customer_request", "counterparty": "Amy Chen", "description": "Retirement party buffet",
                     "start": fact(None, status="missing"), "due": fact("2027-01-16T18:00"),
                     "price": fact(2500, "USD total", "estimated", "Our budget is $2,500 total"),
                     "quantity": fact(85, "guests", "estimated", "roughly 85 guests"),
                     "obligations": ["Include gluten-free dishes"], "rights": []}],
    "resources": [], "expenses": [], "constraints": [],
    "missing_questions": ["Is the ballroom booked, or do we need to arrange the venue?"],
}


class FakeClient:
    def __init__(self, payload, stop_reason="end_turn"):
        self.calls = []
        msg = SimpleNamespace(stop_reason=stop_reason,
                              content=[SimpleNamespace(type="text", text=json.dumps(payload))])
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=lambda **kw: self.calls.append(kw) or msg))


def test_ai_extraction_request_and_conversion():
    client = FakeClient(FAKE_AI_RESULT)
    raw = extract("From: amy...", "email", client=client)
    assert raw["method"] == "ai"
    call = client.calls[0]
    assert call["model"] == "claude-opus-5-5"
    assert call["output_config"]["format"]["schema"] == EXTRACTION_SCHEMA
    items = to_model_items(raw, "src_x")
    c = items["commitments"][0]
    assert c["status"] == "requested"
    assert c["quantity"]["status"] == "estimated"
    assert "start" not in c                     # missing start is left out, not invented
    m = load("caterer")
    m.add_source("email", "test", source_id="src_x")
    m.import_items(items, "src_x")
    assert m.validate() == []


def test_ai_refusal_raises():
    with pytest.raises(RuntimeError):
        extract("x", "email", client=FakeClient(FAKE_AI_RESULT, stop_reason="refusal"))


def test_extraction_schema_is_strict():
    """Structured outputs need every object closed and every property required."""
    def walk(node):
        if isinstance(node, dict):
            if node.get("type") == "object":
                assert node["additionalProperties"] is False
                assert set(node["required"]) == set(node["properties"])
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)
    walk(EXTRACTION_SCHEMA)
