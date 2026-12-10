"""
generate_data.py - builds the fictional sample businesses used by E1.

All businesses, people and numbers are made up. Run:  python data/generate_data.py
It writes data/<business>/business.json (the structured model) and
data/<business>/documents/*.txt (the raw text the model was built from).

Three business types share ONE structure: a caterer, a contractor and a
small machine shop.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
from business_model import BusinessModel, make_fact as F  # noqa: E402


def src(id_, type_, title, path):
    return {"id": id_, "type": type_, "title": title, "imported_at": "2026-11-15T12:00:00+00:00",
            "user_consented": True, "raw_text_path": path}


# ---------------------------------------------------------------- caterer
CATERER_DOCS = {
    "description.txt": """Nittany Table Catering is a family-run caterer in State College, PA.
We cook in a rented commercial kitchen on Atherton St and serve weddings, university
department events and corporate lunches. Our kitchen can prepare about 250 plated meals
a day, or around 400 boxed lunches. We have two full-time cooks (Maria and Dev, $22/hour),
one event lead (Sam, $26/hour) and a pool of part-time servers at $16/hour.
We own one refrigerated van. Kitchen rent is $2,800 a month. We are closed Mondays.
We don't do events over 300 guests.""",
    "agreement_supplier.txt": """SUPPLY AGREEMENT between Keystone Produce Co. ("Supplier") and
Nittany Table Catering ("Buyer"). Term: Jan 1 2026 - Dec 31 2026.
1. Buyer agrees to purchase at least $1,500 of produce per month.
2. Orders over $800 placed 5 days in advance receive a 7% discount.
3. Supplier delivers Tuesday and Friday mornings only.
4. Late payment (over 30 days) incurs a 2% monthly fee.""",
    "email_request_1.txt": """From: events@psu-geosci.example
Subject: Catering for Dec 12 holiday lunch
Hi, we're looking for boxed lunches for about 120 people on Friday December 12,
delivered to Deike Building by 11:30am. Budget is around $15 per person.
We need at least 20 vegetarian options. Can you do it?""",
    "email_request_2.txt": """From: kelly.r@example.com
Subject: Wedding inquiry
We are getting married on June 20, 2027 and expect 340 guests. Plated dinner, two
entree options. Can you quote us? We were hoping for under $60 a head.""",
}

caterer = {
    "business": {"id": "biz_caterer", "name": "Nittany Table Catering", "business_type": "catering",
                 "description": F("Family-run caterer for weddings, university and corporate events", source_ids=["src_001"]),
                 "location": F("State College, PA", source_ids=["src_001"]),
                 "operating_hours": F("Tue-Sun", source_ids=["src_001"])},
    "resources": [
        {"id": "res_kitchen", "kind": "space", "name": "Commercial kitchen",
         "capacity": F(250, unit="plated meals/day", source_ids=["src_001"], evidence_quote="about 250 plated meals a day"),
         "cost_rate": F(2800, unit="USD/month", source_ids=["src_001"]), "source_ids": ["src_001"]},
        {"id": "res_cook_maria", "kind": "employee", "name": "Maria (cook)", "skills": ["cooking"],
         "capacity": F(40, unit="hours/week", status="assumed", source_ids=["src_001"]),
         "cost_rate": F(22, unit="USD/hour", source_ids=["src_001"]), "source_ids": ["src_001"]},
        {"id": "res_cook_dev", "kind": "employee", "name": "Dev (cook)", "skills": ["cooking"],
         "capacity": F(40, unit="hours/week", status="assumed", source_ids=["src_001"]),
         "cost_rate": F(22, unit="USD/hour", source_ids=["src_001"]), "source_ids": ["src_001"]},
        {"id": "res_lead_sam", "kind": "employee", "name": "Sam (event lead)", "skills": ["event management"],
         "capacity": F(40, unit="hours/week", status="assumed", source_ids=["src_001"]),
         "cost_rate": F(26, unit="USD/hour", source_ids=["src_001"]), "source_ids": ["src_001"]},
        {"id": "res_servers", "kind": "employee", "name": "Part-time server pool", "skills": ["serving"],
         "capacity": F(status="missing"), "cost_rate": F(16, unit="USD/hour", source_ids=["src_001"]),
         "source_ids": ["src_001"]},
        {"id": "res_van", "kind": "vehicle", "name": "Refrigerated van",
         "capacity": F(2, unit="deliveries/day", status="estimated", confidence=0.6, source_ids=["src_001"]),
         "cost_rate": F(status="missing"), "source_ids": ["src_001"]},
    ],
    "expenses": [
        {"id": "exp_rent", "category": "rent", "amount": F(2800, unit="USD", source_ids=["src_001"]),
         "frequency": "monthly", "fixed_or_variable": "fixed", "linked_resource_id": "res_kitchen", "source_ids": ["src_001"]},
        {"id": "exp_produce", "category": "ingredients", "amount": F(1500, unit="USD", status="known", source_ids=["src_002"],
         evidence_quote="purchase at least $1,500 of produce per month"),
         "frequency": "monthly", "fixed_or_variable": "variable", "source_ids": ["src_002"]},
    ],
    "commitments": [
        {"id": "com_keystone", "kind": "supplier_agreement", "status": "accepted", "counterparty": "Keystone Produce Co.",
         "description": "Produce supply for 2026",
         "start": F("2026-01-01", source_ids=["src_002"]), "due": F("2026-12-31", source_ids=["src_002"]),
         "price": F(status="missing"), "quantity": F(1500, unit="USD/month minimum", source_ids=["src_002"]),
         "obligations": [F("Buy at least $1,500 of produce per month", source_ids=["src_002"]),
                         F("Pay within 30 days or pay 2% monthly late fee", source_ids=["src_002"])],
         "rights": [F("7% discount on orders over $800 placed 5 days ahead", source_ids=["src_002"])],
         "source_ids": ["src_002"]},
        {"id": "com_geosci_lunch", "kind": "customer_request", "status": "requested", "counterparty": "PSU Geosciences dept",
         "description": "Boxed holiday lunch, 20+ vegetarian, delivered to Deike Building by 11:30",
         "due": F("2026-12-12T11:30", source_ids=["src_003"]), "price": F(15, unit="USD/person", status="estimated",
         confidence=0.7, source_ids=["src_003"], evidence_quote="Budget is around $15 per person"),
         "quantity": F(120, unit="boxed lunches", status="estimated", confidence=0.8, source_ids=["src_003"],
         evidence_quote="about 120 people"),
         "resources_needed": [{"resource_id": "res_van", "amount": F(1, unit="delivery", source_ids=["src_003"])}],
         "source_ids": ["src_003"]},
        {"id": "com_kelly_wedding", "kind": "customer_request", "status": "rejected", "counterparty": "Kelly R.",
         "description": "Wedding plated dinner, two entrees; rejected because over 300-guest limit",
         "due": F("2027-06-20", source_ids=["src_004"]), "price": F(60, unit="USD/person", status="estimated",
         source_ids=["src_004"]), "quantity": F(340, unit="guests", source_ids=["src_004"]),
         "source_ids": ["src_004"]},
    ],
    "constraints": [
        {"id": "con_max_guests", "kind": "policy", "rule": "No events over 300 guests", "hard": False,
         "machine_form": {"metric": "guests_per_event", "operator": "<=", "limit": 300, "unit": "guests"},
         "source_ids": ["src_001"]},
        {"id": "con_closed_monday", "kind": "time", "rule": "Closed on Mondays", "hard": True, "source_ids": ["src_001"]},
        {"id": "con_delivery_days", "kind": "contractual", "rule": "Produce arrives Tuesday and Friday mornings only",
         "applies_to": ["com_keystone"], "hard": True, "source_ids": ["src_002"]},
        {"id": "con_kitchen_cap", "kind": "capacity", "rule": "Kitchen makes at most 250 plated meals a day",
         "applies_to": ["res_kitchen"], "hard": True,
         "machine_form": {"metric": "plated_meals_per_day", "operator": "<=", "limit": 250, "unit": "meals"},
         "source_ids": ["src_001"]},
    ],
    "sources": [
        src("src_001", "business_description", "Owner's business description", "caterer/documents/description.txt"),
        src("src_002", "agreement", "Keystone Produce supply agreement", "caterer/documents/agreement_supplier.txt"),
        src("src_003", "email", "Geosciences holiday lunch request", "caterer/documents/email_request_1.txt"),
        src("src_004", "email", "Kelly wedding inquiry", "caterer/documents/email_request_2.txt"),
    ],
}

# ---------------------------------------------------------------- contractor
CONTRACTOR_DOCS = {
    "description.txt": """Ridge Line Renovations is a small residential contractor in Bellefonte, PA.
We do kitchen and bathroom remodels and decks. Crew: a lead carpenter (Tom, $38/hour),
two carpenters ($28/hour) and one apprentice ($18/hour). Everyone works 45 hours a week
April-November and 35 hours in winter. We own a dump trailer and a work truck, and rent
a skid steer when needed ($310/day). Insurance is $900/month, truck payment $650/month.
We don't start exterior work between Dec 15 and Mar 1.""",
    "agreement_client.txt": """CONSTRUCTION CONTRACT - Hendricks residence bathroom remodel.
Contract price: $24,500. Deposit 30% on signing, 40% at rough-in inspection, 30% at completion.
Start: November 3, 2026. Substantial completion: December 19, 2026.
Contractor pays $100 per day for completion after Dec 19 unless delay is caused by owner
change orders or backordered fixtures. Owner supplies tile.""",
    "email_request_1.txt": """From: j.alvarez@example.com
Subject: Deck project
Looking for a quote on a 16x20 composite deck behind our house in Boalsburg. Ideally
done by Memorial Day. We have about $30k set aside.""",
}

contractor = {
    "business": {"id": "biz_contractor", "name": "Ridge Line Renovations", "business_type": "general_contractor",
                 "description": F("Residential remodels and decks", source_ids=["src_001"]),
                 "location": F("Bellefonte, PA", source_ids=["src_001"]),
                 "operating_hours": F(status="missing")},
    "resources": [
        {"id": "res_tom", "kind": "employee", "name": "Tom (lead carpenter)", "skills": ["carpentry", "project lead"],
         "capacity": F(45, unit="hours/week (Apr-Nov)", source_ids=["src_001"]),
         "cost_rate": F(38, unit="USD/hour", source_ids=["src_001"]), "source_ids": ["src_001"]},
        {"id": "res_carpenters", "kind": "employee", "name": "Carpenters (2)", "skills": ["carpentry"],
         "capacity": F(90, unit="hours/week (Apr-Nov)", source_ids=["src_001"]),
         "cost_rate": F(28, unit="USD/hour", source_ids=["src_001"]), "source_ids": ["src_001"]},
        {"id": "res_apprentice", "kind": "employee", "name": "Apprentice", "skills": ["labor"],
         "capacity": F(45, unit="hours/week (Apr-Nov)", source_ids=["src_001"]),
         "cost_rate": F(18, unit="USD/hour", source_ids=["src_001"]), "source_ids": ["src_001"]},
        {"id": "res_truck", "kind": "vehicle", "name": "Work truck", "capacity": F(status="missing"),
         "cost_rate": F(650, unit="USD/month", source_ids=["src_001"]), "source_ids": ["src_001"]},
        {"id": "res_trailer", "kind": "equipment", "name": "Dump trailer", "capacity": F(status="missing"),
         "cost_rate": F(status="missing"), "source_ids": ["src_001"]},
        {"id": "res_skid", "kind": "equipment", "name": "Skid steer (rented)",
         "capacity": F(1, unit="units", status="assumed", source_ids=["src_001"]),
         "cost_rate": F(310, unit="USD/day", source_ids=["src_001"]), "source_ids": ["src_001"]},
    ],
    "expenses": [
        {"id": "exp_ins", "category": "insurance", "amount": F(900, unit="USD", source_ids=["src_001"]),
         "frequency": "monthly", "fixed_or_variable": "fixed", "source_ids": ["src_001"]},
        {"id": "exp_truck", "category": "vehicle loan", "amount": F(650, unit="USD", source_ids=["src_001"]),
         "frequency": "monthly", "fixed_or_variable": "fixed", "linked_resource_id": "res_truck", "source_ids": ["src_001"]},
    ],
    "commitments": [
        {"id": "com_hendricks", "kind": "service_contract", "status": "in_progress", "counterparty": "Hendricks family",
         "description": "Bathroom remodel", "start": F("2026-11-03", source_ids=["src_002"]),
         "due": F("2026-12-19", source_ids=["src_002"]), "price": F(24500, unit="USD", source_ids=["src_002"]),
         "quantity": F(1, unit="project", source_ids=["src_002"]),
         "obligations": [F("Pay $100/day if completion is after Dec 19 (except owner changes or backorders)", source_ids=["src_002"])],
         "rights": [F("30% deposit, 40% at rough-in, 30% at completion", source_ids=["src_002"]),
                    F("Owner supplies tile", source_ids=["src_002"])],
         "source_ids": ["src_002"]},
        {"id": "com_alvarez_deck", "kind": "customer_request", "status": "requested", "counterparty": "J. Alvarez",
         "description": "16x20 composite deck in Boalsburg",
         "due": F("2027-05-31", status="estimated", confidence=0.7, source_ids=["src_003"], evidence_quote="by Memorial Day"),
         "price": F(30000, unit="USD", status="estimated", confidence=0.5, source_ids=["src_003"],
                    evidence_quote="about $30k set aside"),
         "quantity": F(320, unit="sq ft", source_ids=["src_003"]), "source_ids": ["src_003"]},
    ],
    "constraints": [
        {"id": "con_winter_exterior", "kind": "time", "rule": "No exterior starts between Dec 15 and Mar 1", "hard": True,
         "source_ids": ["src_001"]},
        {"id": "con_crew_hours", "kind": "capacity", "rule": "Crew has 180 hours/week Apr-Nov, 140 in winter",
         "hard": True, "machine_form": {"metric": "crew_hours_per_week", "operator": "<=", "limit": 180, "unit": "hours"},
         "source_ids": ["src_001"]},
    ],
    "sources": [
        src("src_001", "business_description", "Owner's business description", "contractor/documents/description.txt"),
        src("src_002", "agreement", "Hendricks bathroom contract", "contractor/documents/agreement_client.txt"),
        src("src_003", "email", "Alvarez deck inquiry", "contractor/documents/email_request_1.txt"),
    ],
}

# ---------------------------------------------------------------- machine shop
SHOP_DOCS = {
    "description.txt": """Valley Precision Machining is a 9-person job shop in Lewistown, PA making
small-batch aluminum and steel parts. Equipment: two 3-axis CNC mills (each ~18 spindle
hours/day on two shifts), one CNC lathe (~16 hours/day), one manual mill. Machinists earn
$27/hour. Shop overhead (building, power, insurance) is about $14,000 a month.
Typical setup is 3 hours per job, so we usually turn down orders under 25 parts.""",
    "agreement_supplier.txt": """Material supply terms - Allegheny Metals Supply. Price for 6061 aluminum
bar is fixed at $4.10/lb through March 31, 2027 for orders over 500 lb. Lead time 4 business days.
Rush orders (2 days) add 12%.""",
    "email_request_1.txt": """From: purchasing@example-robotics.com
Subject: RFQ bracket
Please quote 15 pcs of bracket BR-220, 6061 aluminum, drawing attached. Need in 3 weeks.""",
    "email_request_2.txt": """From: ops@example-agequip.com
Subject: RFQ bracket
Need a price on 20 brackets, similar to your BR-220 family, 6061, 4 week lead time OK.""",
}

shop = {
    "business": {"id": "biz_shop", "name": "Valley Precision Machining", "business_type": "small_manufacturer",
                 "description": F("Small-batch CNC job shop for aluminum and steel parts", source_ids=["src_001"]),
                 "location": F("Lewistown, PA", source_ids=["src_001"]),
                 "operating_hours": F("Two shifts, Mon-Fri", status="assumed", source_ids=["src_001"])},
    "resources": [
        {"id": "res_mill_1", "kind": "equipment", "name": "CNC mill #1",
         "capacity": F(18, unit="spindle hours/day", status="estimated", confidence=0.8, source_ids=["src_001"]),
         "cost_rate": F(status="missing"), "source_ids": ["src_001"]},
        {"id": "res_mill_2", "kind": "equipment", "name": "CNC mill #2",
         "capacity": F(18, unit="spindle hours/day", status="estimated", confidence=0.8, source_ids=["src_001"]),
         "cost_rate": F(status="missing"), "source_ids": ["src_001"]},
        {"id": "res_lathe", "kind": "equipment", "name": "CNC lathe",
         "capacity": F(16, unit="spindle hours/day", status="estimated", confidence=0.8, source_ids=["src_001"]),
         "cost_rate": F(status="missing"), "source_ids": ["src_001"]},
        {"id": "res_machinists", "kind": "employee", "name": "Machinists (9)", "skills": ["CNC", "setup", "inspection"],
         "capacity": F(360, unit="hours/week", status="assumed", source_ids=["src_001"]),
         "cost_rate": F(27, unit="USD/hour", source_ids=["src_001"]), "source_ids": ["src_001"]},
        {"id": "res_alu", "kind": "material", "name": "6061 aluminum bar", "capacity": F(status="missing"),
         "cost_rate": F(4.10, unit="USD/lb", source_ids=["src_002"]), "source_ids": ["src_002"]},
    ],
    "expenses": [
        {"id": "exp_overhead", "category": "overhead", "amount": F(14000, unit="USD", status="estimated",
         source_ids=["src_001"]), "frequency": "monthly", "fixed_or_variable": "fixed", "source_ids": ["src_001"]},
    ],
    "commitments": [
        {"id": "com_allegheny", "kind": "supplier_agreement", "status": "accepted", "counterparty": "Allegheny Metals Supply",
         "description": "6061 aluminum price lock", "due": F("2027-03-31", source_ids=["src_002"]),
         "price": F(4.10, unit="USD/lb", source_ids=["src_002"]), "quantity": F(500, unit="lb minimum per order", source_ids=["src_002"]),
         "obligations": [F("Orders must be over 500 lb for the fixed price", source_ids=["src_002"])],
         "rights": [F("Fixed $4.10/lb through Mar 31 2027", source_ids=["src_002"]),
                    F("Rush 2-day delivery for +12%", source_ids=["src_002"])],
         "source_ids": ["src_002"]},
        {"id": "com_robotics_br220", "kind": "customer_request", "status": "rejected", "counterparty": "Example Robotics",
         "description": "15 pcs BR-220 bracket, 6061; rejected (under 25-part minimum)",
         "due": F("2026-12-29", status="estimated", source_ids=["src_003"]), "price": F(status="missing"),
         "quantity": F(15, unit="parts", source_ids=["src_003"]), "source_ids": ["src_003"]},
        {"id": "com_agequip_br220", "kind": "customer_request", "status": "rejected", "counterparty": "Example AgEquip",
         "description": "20 brackets similar to BR-220, 6061; rejected (under 25-part minimum)",
         "due": F("2027-01-05", status="estimated", source_ids=["src_004"]), "price": F(status="missing"),
         "quantity": F(20, unit="parts", source_ids=["src_004"]), "source_ids": ["src_004"]},
    ],
    "constraints": [
        {"id": "con_min_batch", "kind": "policy", "rule": "Turn down orders under 25 parts (3-hour setup)", "hard": False,
         "machine_form": {"metric": "parts_per_order", "operator": ">=", "limit": 25, "unit": "parts"},
         "source_ids": ["src_001"]},
        {"id": "con_lead_time", "kind": "time", "rule": "Aluminum takes 4 business days to arrive (2 with rush)",
         "applies_to": ["com_allegheny"], "hard": True, "source_ids": ["src_002"]},
    ],
    "sources": [
        src("src_001", "business_description", "Owner's business description", "machine_shop/documents/description.txt"),
        src("src_002", "agreement", "Allegheny Metals supply terms", "machine_shop/documents/agreement_supplier.txt"),
        src("src_003", "email", "Robotics bracket RFQ", "machine_shop/documents/email_request_1.txt"),
        src("src_004", "email", "AgEquip bracket RFQ", "machine_shop/documents/email_request_2.txt"),
    ],
}

# ---------------------------------------------------------------- unseen requests (for the demo)
UNSEEN = {
    "caterer_request.txt": """From: amy.chen@example.org
Subject: Retirement party catering?
Hello! Our office is throwing a retirement party for our director on Saturday, January 16, 2027
around 6pm at the Nittany Lion Inn ballroom. We're thinking roughly 85 guests, buffet style,
with a few gluten-free dishes. Our budget is $2,500 total. Could you send a quote?
Thanks, Amy""",
    "contractor_request.txt": """From: pat.morrison@example.net
Subject: basement finishing
Hi there - we'd like to finish about 600 square feet of our basement in State College (framing,
drywall, a half bath). No rush, sometime before September 2027 works. Budget roughly $40,000.""",
    "machine_shop_request.txt": """From: buyer@example-drones.com
Subject: RFQ - motor mounts
Can you quote 12 pcs of motor mount MM-40 in 6061-T6 aluminum? Need delivery by Feb 10, 2027.
Target price $45/pc.""",
}


def write_business(folder: str, data: dict, docs: dict) -> None:
    out = HERE / folder
    (out / "documents").mkdir(parents=True, exist_ok=True)
    for name, text in docs.items():
        (out / "documents" / name).write_text(text + "\n", encoding="utf-8")
    model = BusinessModel(data)
    errors = model.validate()
    if errors:
        raise SystemExit(f"{folder} does not match the schema:\n" + "\n".join(errors))
    model.save(out / "business.json")
    print(f"wrote {folder}: {model.summary().splitlines()[0]}")


if __name__ == "__main__":
    write_business("caterer", caterer, CATERER_DOCS)
    write_business("contractor", contractor, CONTRACTOR_DOCS)
    write_business("machine_shop", shop, SHOP_DOCS)
    unseen = HERE / "unseen_requests"
    unseen.mkdir(exist_ok=True)
    for name, text in UNSEEN.items():
        (unseen / name).write_text(text + "\n", encoding="utf-8")
    print(f"wrote {len(UNSEEN)} unseen requests")
