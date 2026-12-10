"""Build the E5 demo businesses (seeded, reproducible).

Each business is ONE E1-schema record (engines/E1/business_schema.json) that every engine reads:

  E1 facts     identity, resources, expenses, constraints, commitments, sources
  operations   per-commitment / per-resource extension E3 needs (items, days, zones, flexibility)
  economics    shared costs, requirements, walk-in forecast, horizon (E3) and prior beliefs (E2)
  history      past jobs and quote outcomes, tied to a source id so data-governance removal works

Inputs reused, not reinvented: E1's caterer identity, documents and constraints; E3's catering and
rental request sets (structure, prices, flexibility, owner cost estimates). The past-job history is
synthetic with a known ground truth (written to *_truth.json) so E2's learning can be checked.

    python demo_data/build_demo_data.py
"""
from __future__ import annotations

import copy
import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ENG = HERE.parent / "engines"
HORIZON_START = date(2027, 1, 11)  # a Monday; "today" in the demo
IMPORTED_AT = "2027-01-11T08:00:00+00:00"


def fact(value=None, status="known", unit=None, src=("src_001",), quote=None, confidence=None):
    f = {"status": status}
    if status != "missing":
        f["value"] = value
    if unit:
        f["unit"] = unit
    if confidence is not None:
        f["confidence"] = confidence
    f["source_ids"] = list(src) if status != "missing" else []
    if quote:
        f["evidence_quote"] = quote
    return f


def source(sid, typ, title, path=None):
    s = {"id": sid, "type": typ, "title": title, "imported_at": IMPORTED_AT, "user_consented": True}
    if path:
        s["raw_text_path"] = path
    return s


def day_date(d: int) -> str:
    return (HORIZON_START + timedelta(days=d)).isoformat()


def history(rng, cfg, src):
    """Past jobs: owner's cost estimate vs actual cost, and days until the invoice was paid
    (right-censored when still unpaid). Quote outcomes per inquiry channel."""
    t = cfg["truth"]
    jobs = []
    n = cfg["n_jobs"]
    for i in range(n):
        est = float(np.clip(rng.lognormal(np.log(cfg["ref_estimate"]), 0.55), *cfg["estimate_range"]))
        dist = float(np.clip(rng.lognormal(np.log(cfg["ref_distance"]), 0.6), 0.5, 60))
        log_actual = (t["intercept"] + t["estimate_elasticity"] * np.log(est / cfg["ref_estimate"])
                      + t["distance_elasticity"] * np.log(dist / cfg["ref_distance"])
                      + rng.normal(0, t["noise_sd"]))
        pay = float(t["pay_scale"] * rng.weibull(t["pay_shape"]))
        # recent jobs are denser (busy season), so the newest invoices are often still unpaid
        days_ago = int(4 + 326 * ((n - 1 - i) / (n - 1)) ** 2)
        paid = pay <= days_ago
        jobs.append({"job_id": f"J{i + 1:03d}", "date": (HORIZON_START - timedelta(days=days_ago)).isoformat(),
                     "size": round(est / cfg["ref_estimate"] * cfg["ref_size"]),
                     "distance_miles": round(dist, 1), "owner_estimate_usd": round(est, 2),
                     "actual_cost_usd": round(float(np.exp(log_actual)), 2),
                     "days_to_payment": round(pay if paid else float(days_ago), 1), "paid": bool(paid),
                     "channel": cfg["channels"][int(rng.integers(len(cfg["channels"])))]})
    quotes = []
    for ch, offers in cfg["quote_offers"].items():
        quotes.append({"channel": ch, "quotes_sent": offers,
                       "quotes_accepted": int(rng.binomial(offers, t["accept_rate"][ch]))})
    return {"source_id": src, "jobs": jobs, "quotes": quotes}


def commitment_from_e3(req, status, src, names, channel, distance, kind="customer_request"):
    rid = req["id"]
    name, who = names.get(rid, (req.get("customer", rid), f"{rid.lower()}@example.org"))
    ops = {k: copy.deepcopy(req[k]) for k in ("items", "start_day", "end_day", "zone", "uses",
                                              "cancel_prob", "deposit_fraction", "risks", "flexibility")
           if k in req}
    ops.update({"e3_id": rid, "channel": channel, "distance_miles": distance})
    c = {"id": f"com_{rid.lower()}", "kind": kind, "status": status, "counterparty": who,
         "description": name, "source_ids": [src],
         "start": fact(day_date(req["start_day"]), src=[src]),
         "due": fact(day_date(req["end_day"] - 1), src=[src]),
         "price": fact(round(req["price"], 2), unit="USD total", src=[src]),
         "owner_cost_estimate": fact(round(req["cost"]["mean"], 2), "estimated", "USD", src=[src],
                                     confidence=0.6),
         "operations": ops}
    if req.get("guests"):
        c["quantity"] = fact(req["guests"], unit="guests", src=[src])
    else:
        units = sum(req["items"].values()) * (req["end_day"] - req["start_day"])
        c["quantity"] = fact(units, unit="equipment-days", src=[src])
    return c


def existing_from_e3(e, src, price, quantity, unit):
    return {"id": f"com_{e['id'].lower()}", "kind": "customer_order", "status": "accepted",
            "counterparty": e.get("customer", "existing booking"), "description": e.get("customer", e["id"]),
            "source_ids": [src], "start": fact(day_date(e["start_day"]), src=[src]),
            "due": fact(day_date(e["end_day"] - 1), src=[src]), "price": fact(price, unit="USD total", src=[src]),
            "quantity": fact(quantity, unit=unit, src=[src]),
            "operations": {k: copy.deepcopy(e[k]) for k in ("items", "start_day", "end_day", "zone", "uses")
                           if k in e} | {"e3_id": e["id"]}}


# ---------------------------------------------------------------- Nittany Table Catering

CATER_NAMES = {
    "C01": ("College of Engineering awards dinner", "events@engr.example.edu"),
    "C02": ("Stadium club reception", "suites@athletics.example.edu"),
    "C03": ("Graduate seminar lunch", "gradschool@example.edu"),
    "C04": ("Downtown Rotary breakfast", "rotary.sc@example.org"),
    "C05": ("IST alumni gala", "alumni@ist.example.edu"),
    "C06": ("Allen St. gallery opening", "hello@allenstgallery.example.com"),
    "C07": ("Boalsburg law office lunch", "admin@boalsburglaw.example.com"),
    "C08": ("Student society Monday lunch", "officers@studentsociety.example.edu"),
    "C09": ("Downtown bank staff lunch", "hr@centrebank.example.com"),
    "C10": ("Pine Grove clinic staff lunch", "office@pinegroveclinic.example.com"),
}
CATER_CHANNEL = {"C01": "university_portal", "C02": "university_portal", "C03": "email", "C04": "phone",
                 "C05": "referral", "C06": "website", "C07": "email", "C08": "website", "C09": "phone",
                 "C10": "email"}
CATER_DIST = {"campus": 2.5, "downtown": 1.5, "suburbs": 9.0, "restaurant": 0.0}
CATER_DESCRIPTION = """Nittany Table Catering is a family-run caterer in State College, PA.
We cook in a rented commercial kitchen on Atherton St and serve weddings, university
department events and corporate lunches. Our kitchen can prepare about 250 plated meals
a day. We have five cooks (Maria and Dev full-time, three part-time, $22/hour), one event
lead (Sam, $26/hour) and a pool of part-time servers at $16/hour, usually about eight.
We own two refrigerated vans. Kitchen rent is $2,800 a month. On weekdays and weekends
the kitchen runs our standing university dining lunch contract. We are closed Mondays;
opening the kitchen on a Monday costs us about $650 in staff and utilities.
We don't do events over 300 guests."""


def build_caterer(rng):
    e1 = json.loads((ENG / "E1/data/caterer/business.json").read_text(encoding="utf-8"))
    e3 = json.loads((ENG / "E3/data/catering_business.json").read_text(encoding="utf-8"))
    docs = ENG / "E1/data/caterer/documents"
    biz = {"schema_version": "0.1", "business": copy.deepcopy(e1["business"])}
    biz["business"]["id"] = "biz_nittany_table"
    biz["business"]["operating_hours"] = fact("Tue-Sun (Mondays closed)")

    biz["resources"] = [
        {"id": "res_kitchen", "kind": "space", "name": "Commercial kitchen (Atherton St)",
         "capacity": fact(250, unit="plated meals/day", quote="about 250 plated meals a day"),
         "cost_rate": fact(2800, unit="USD/month", quote="Kitchen rent is $2,800 a month"), "source_ids": ["src_001"]},
        {"id": "res_cooks", "kind": "employee", "name": "Cooks (Maria, Dev + 3 part-time)", "skills": ["cooking"],
         "capacity": fact(5, unit="cooks/day", quote="We have five cooks"),
         "cost_rate": fact(22, unit="USD/hour"), "source_ids": ["src_001"], "operations": {"key": "chef"}},
        {"id": "res_servers", "kind": "employee", "name": "Part-time server pool", "skills": ["serving"],
         "capacity": fact(8, "assumed", "servers/day", quote="usually about eight", confidence=0.5),
         "cost_rate": fact(16, unit="USD/hour"), "source_ids": ["src_001"], "operations": {"key": "server"}},
        {"id": "res_lead_sam", "kind": "employee", "name": "Sam (event lead)", "skills": ["event management"],
         "capacity": fact(40, "assumed", "hours/week"), "cost_rate": fact(26, unit="USD/hour"), "source_ids": ["src_001"]},
        {"id": "res_vans", "kind": "vehicle", "name": "Refrigerated vans",
         "capacity": fact(2, unit="vans", quote="We own two refrigerated vans"),
         "cost_rate": fact(None, "missing"), "source_ids": ["src_001"], "operations": {"key": "van"}},
    ]
    biz["expenses"] = [
        {"id": "exp_rent", "category": "rent", "amount": fact(2800, unit="USD/month"), "frequency": "monthly",
         "fixed_or_variable": "fixed", "source_ids": ["src_001"]},
        {"id": "exp_produce", "category": "ingredients", "amount": fact(1500, unit="USD/month minimum", src=["src_002"],
         quote="at least $1,500 of produce per month"), "frequency": "monthly", "fixed_or_variable": "variable",
         "source_ids": ["src_002"]},
        {"id": "exp_kitchen_open", "category": "kitchen opening on a closed day", "frequency": "daily",
         "amount": fact(e3["shared_costs"]["kitchen_open"]["cost"], "estimated", "USD/day",
                        quote="opening the kitchen on a Monday costs us about $650"),
         "fixed_or_variable": "variable", "source_ids": ["src_001"], "operations": {"shared_cost": "kitchen_open"}},
        {"id": "exp_delivery_route", "category": "van delivery route", "frequency": "one_time",
         "amount": fact(e3["shared_costs"]["delivery_route"]["cost"], "estimated", "USD/route"),
         "fixed_or_variable": "variable", "source_ids": ["src_001"], "operations": {"shared_cost": "delivery_route"}},
    ]
    biz["constraints"] = copy.deepcopy(e1["constraints"])

    hist_src = "src_hist"
    biz["sources"] = [source("src_001", "business_description", "Owner's business description", "documents/nittany_description.txt"),
                      source("src_002", "agreement", "Keystone Produce supply agreement", "documents/nittany_supplier_agreement.txt"),
                      source("src_004", "email", "Kelly wedding inquiry", "documents/nittany_kelly_wedding.txt"),
                      source("src_sched", "schedule", "Booking calendar export (standing contract + open requests)"),
                      source(hist_src, "historical_record", "Past invoices and quote log, 2026 (accounting export)")]
    commits = [c for c in copy.deepcopy(e1["commitments"]) if c["id"] in ("com_keystone", "com_kelly_wedding")]
    for e in e3["existing_commitments"]:
        e = {**e, "customer": "University dining standing lunch contract"}
        commits.append(existing_from_e3(e, "src_sched", 1850, 160, "meals"))
    rejected = {"C08", "C09", "C10"}  # Monday lunches the owner declined: "we're closed Mondays"
    for r in e3["requests"]:
        commits.append(commitment_from_e3(r, "rejected" if r["id"] in rejected else "requested", "src_sched",
                                          CATER_NAMES, CATER_CHANNEL[r["id"]], CATER_DIST[r["zone"]]))
    for c in commits:
        if c["id"] in ("com_c08", "com_c09", "com_c10"):
            c["rejection_reason"] = "Declined by owner: kitchen is closed on Mondays and one lunch cannot cover opening it."
    biz["commitments"] = commits

    cfg = {"n_jobs": 18, "ref_estimate": 1200.0, "ref_distance": 4.0, "ref_size": 80,
           "estimate_range": (350, 3200), "channels": list(dict.fromkeys(CATER_CHANNEL.values())),
           "quote_offers": {"email": 40, "website": 28, "phone": 18, "referral": 10, "university_portal": 22, "walk_in": 5},
           "truth": {"intercept": float(np.log(1.08 * 1200)), "estimate_elasticity": 1.05,
                     "distance_elasticity": 0.04, "noise_sd": 0.11, "pay_shape": 1.5, "pay_scale": 24.0,
                     "accept_rate": {"email": 0.35, "website": 0.25, "phone": 0.5, "referral": 0.7,
                                     "university_portal": 0.45, "walk_in": 0.3}}}
    biz["history"] = history(rng, cfg, hist_src)
    biz["economics"] = economics(e3, cfg, size_label="guests",
                                 staffing={"chef": [60, 1], "server": [40, 0], "van": [10000, 1]},
                                 import_defaults={"zone": "downtown", "uses": ["kitchen_open", "delivery_route"],
                                                  "cancel_prob": 0.06, "deposit_fraction": 0.3,
                                                  "risks": e3["requests"][0]["risks"],
                                                  "cost_per_unit": 18.0, "channel": "email"})
    biz["economics"]["business_name_e3"] = "Nittany Table Catering"
    docs_out = {"nittany_description.txt": CATER_DESCRIPTION,
                "nittany_supplier_agreement.txt": (docs / "agreement_supplier.txt").read_text(encoding="utf-8"),
                "nittany_kelly_wedding.txt": (docs / "email_request_2.txt").read_text(encoding="utf-8")}
    inbox = {"01_retirement_party.txt": (ENG / "E1/data/unseen_requests/caterer_request.txt").read_text(encoding="utf-8"),
             "02_chamber_mixer.txt": ("From: events@centrecountychamber.example.org\nSubject: Networking mixer catering\n"
                                      "Hi! The Chamber is hosting a networking mixer on Thursday, January 21, 2027 downtown.\n"
                                      "We expect about 60 attendees, heavy hors d'oeuvres. Our budget is $1,900 total.\n"
                                      "Please let us know if you are available.")}
    return biz, cfg, docs_out, inbox


# ---------------------------------------------------------------- Ridgeline Equipment Rental

RENT_NAMES = {
    "R01": ("Keystone Builders: excavators + skid steer", "dispatch@keystonebuilders.example.com"),
    "R02": ("Bald Eagle Landscaping: trencher + boom lift", "ops@baldeaglelandscape.example.com"),
    "R03": ("Centre Utilities: trench line", "fleet@centreutilities.example.com"),
    "R04": ("Northside Fence: trencher", "jobs@northsidefence.example.com"),
    "R05": ("Homeowner: drainage trench", "j.miller@example.net"),
    "R06": ("Homeowner: patio prep", "s.ortiz@example.net"),
    "R07": ("Homeowner: sprinkler line", "k.nguyen@example.net"),
    "R08": ("Homeowner: driveway grading", "d.patel@example.net"),
    "R09": ("Painter: boom lift", "office@brightcoatpainting.example.com"),
    "R10": ("Homeowner: cable trench", "r.brown@example.net"),
    "R11": ("Sign shop: boom lift", "install@valleysigns.example.com"),
    "R12": ("Gutter crew: boom lift", "crew@guttergurus.example.com"),
    "R13": ("Homeowner: yard cleanup", "m.lee@example.net"),
    "R14": ("Walk-up account: boom lift", "walkup1@example.net"),
    "R15": ("Walk-up account: trencher", "walkup2@example.net"),
}
RENT_DIST = {"downtown": 3.0, "east": 8.0, "south": 11.0, "north": 7.0, "west": 12.0}
RENT_DESCRIPTION = """Ridgeline Equipment Rental rents heavy equipment to contractors and homeowners
around State College, PA. Fleet: 3 excavators, 4 skid steers, 3 boom lifts and 2 trenchers.
We deliver and pick up with our own trailer truck; each delivery or pickup trip costs about $185
and can carry up to 3 machines to one area on one day. Walk-in customers rent machines too,
so every machine-day we commit to a booking is a machine-day we cannot rent at the counter."""


def build_rental(rng):
    e3 = json.loads((ENG / "E3/data/rental_business.json").read_text(encoding="utf-8"))
    biz = {"schema_version": "0.1",
           "business": {"id": "biz_ridgeline", "name": "Ridgeline Equipment Rental", "business_type": "equipment_rental",
                        "description": fact("Heavy-equipment rental for contractors and homeowners"),
                        "location": fact("State College, PA"), "operating_hours": fact("Mon-Sat")}}
    labels = {"excavator": "Excavators", "skid_steer": "Skid steers", "boom_lift": "Boom lifts", "trencher": "Trenchers"}
    biz["resources"] = [{"id": f"res_{k}", "kind": "equipment", "name": labels[k],
                         "capacity": fact(v, unit="machines"), "cost_rate": fact(None, "missing"),
                         "source_ids": ["src_001"], "operations": {"key": k}} for k, v in e3["resources"].items()]
    biz["expenses"] = [{"id": f"exp_{k}", "category": f"{k} trip", "frequency": "one_time",
                        "amount": fact(v["cost"], "estimated", "USD/trip"), "fixed_or_variable": "variable",
                        "source_ids": ["src_001"], "operations": {"shared_cost": k}}
                       for k, v in e3["shared_costs"].items()]
    biz["constraints"] = [{"id": "con_trip_cap", "kind": "capacity", "rule": "One trailer trip carries at most 3 machines",
                           "hard": True, "machine_form": {"metric": "machines_per_trip", "operator": "<=", "limit": 3,
                                                          "unit": "machines"}, "source_ids": ["src_001"]}]
    biz["sources"] = [source("src_001", "business_description", "Owner's business description", "documents/ridgeline_description.txt"),
                      source("src_sched", "schedule", "Rental calendar export"),
                      source("src_hist", "historical_record", "Past rental invoices and quote log, 2026")]
    commits = [existing_from_e3(e, "src_sched", 175 * sum(e["items"].values()) * (e["end_day"] - e["start_day"]),
                               sum(e["items"].values()) * (e["end_day"] - e["start_day"]), "equipment-days")
               for e in e3["existing_commitments"]]
    rejected = {"R07", "R08", "R12"}  # small downtown jobs the owner declined: none covers a trip alone
    channels = ["phone", "website", "contractor_account", "walk_in"]
    for r in e3["requests"]:
        ch = "contractor_account" if r["customer"].startswith("Contractor") else (
            "walk_in" if "Walk-up" in r["customer"] else channels[int(r["id"][1:]) % 2])
        c = commitment_from_e3(r, "rejected" if r["id"] in rejected else "requested", "src_sched",
                               RENT_NAMES, ch, RENT_DIST[r["zone"]])
        if r["id"] in rejected:
            c["rejection_reason"] = "Declined by owner: a small job alone cannot pay for a delivery and a pickup trip."
        commits.append(c)
    biz["commitments"] = commits
    cfg = {"n_jobs": 24, "ref_estimate": 150.0, "ref_distance": 7.0, "ref_size": 3,
           "estimate_range": (50, 1400), "channels": channels,
           "quote_offers": {"phone": 45, "website": 30, "contractor_account": 24, "walk_in": 6},
           "truth": {"intercept": float(np.log(0.97 * 150)), "estimate_elasticity": 1.02,
                     "distance_elasticity": 0.08, "noise_sd": 0.18, "pay_shape": 1.3, "pay_scale": 14.0,
                     "accept_rate": {"phone": 0.45, "website": 0.3, "contractor_account": 0.75, "walk_in": 0.6}}}
    biz["history"] = history(rng, cfg, "src_hist")
    biz["economics"] = economics(e3, cfg, size_label="equipment-days",
                                 staffing={},
                                 import_defaults={"zone": "downtown", "uses": ["delivery", "pickup"],
                                                  "cancel_prob": 0.1, "deposit_fraction": 0.15,
                                                  "risks": e3["requests"][0]["risks"],
                                                  "cost_per_unit": 80.0, "channel": "phone"})
    biz["economics"]["business_name_e3"] = "Ridgeline Equipment Rental"
    inbox = {"01_skid_steer.txt": ("From: t.walker@example.net\nSubject: skid steer rental\n"
                                   "Hi, I need a skid steer downtown on Thursday, January 21, 2027 for one day "
                                   "to clear a lot. Hoping to pay around $300. Thanks, Tom")}
    return biz, cfg, {"ridgeline_description.txt": RENT_DESCRIPTION}, inbox


def economics(e3, cfg, size_label, staffing, import_defaults):
    return {"horizon_start": HORIZON_START.isoformat(), "horizon_days": e3["business"]["horizon_days"],
            "start_weekday": e3["business"]["start_weekday"], "currency": "USD",
            "industry": e3["business"]["industry"], "notes": e3["business"].get("notes", ""),
            "shared_costs": e3["shared_costs"], "requirements": e3["requirements"], "forecast": e3["forecast"],
            "zone_distance_miles": {**CATER_DIST, **RENT_DIST},
            "size_label": size_label, "staffing_per_units": staffing, "import_defaults": import_defaults,
            "e2": {"ref_estimate": cfg["ref_estimate"], "ref_distance": cfg["ref_distance"],
                   "payment_terms_days": 30,
                   "priors": {"cost": {"coef_mean": [float(np.log(cfg["ref_estimate"])), 1.0, 0.0],
                                       "coef_sd": [0.3, 0.2, 0.15], "sigma_guess": 0.15},
                              "duration": {"log_shape_mean": float(np.log(1.4)), "log_shape_sd": 0.5,
                                           "log_scale_mean": float(np.log(20.0)), "log_scale_sd": 0.6}}}}


def main():
    (HERE / "documents").mkdir(exist_ok=True)
    (HERE / "inbox").mkdir(exist_ok=True)
    for slug, builder, seed in (("nittany_table", build_caterer, 2027), ("ridgeline_rental", build_rental, 2028)):
        biz, cfg, docs, inbox = builder(np.random.default_rng(seed))
        (HERE / f"{slug}.json").write_text(json.dumps(biz, indent=1), encoding="utf-8")
        (HERE / f"{slug}_truth.json").write_text(json.dumps(cfg["truth"], indent=1), encoding="utf-8")
        for name, text in docs.items():
            (HERE / "documents" / name).write_text(text.strip() + "\n", encoding="utf-8")
        (HERE / "inbox" / slug).mkdir(exist_ok=True)
        for name, text in inbox.items():
            (HERE / "inbox" / slug / name).write_text(text.strip() + "\n", encoding="utf-8")
        print(f"wrote {slug}.json: {len(biz['commitments'])} commitments, {len(biz['history']['jobs'])} past jobs")


if __name__ == "__main__":
    main()
