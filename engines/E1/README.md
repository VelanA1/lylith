# E1: Data & Business Infrastructure

E1 turns messy business information (emails, agreements, descriptions) into one
standard structure that the rest of Lylith (E2 statistics, E3 optimization, E4 evidence)
can read. It covers Information Integration, Information Extraction, Adaptive
Business Representation and Data Governance.

## Quick start

```bash
pip install -r requirements.txt
python demo.py --offline      # runs with no API key (rule-based extraction)
python -m pytest -q           # 23 tests, no API key needed
```

To use Claude for the extraction, sign in with `ant auth login` (or set
`ANTHROPIC_API_KEY`) and run `python demo.py`. To rebuild the sample data:
`python data/generate_data.py`.

## How it works, in plain words

**1. One structure for every business** (`business_schema.json`, `business_model.py`).
A business is described by six lists: resources (people, equipment, materials, space,
vehicles), expenses, commitments (orders, contracts, customer requests, including
rejected ones), constraints (rules like "max 300 guests"), sources (every imported
document), and a generated list of missing information. A caterer, a contractor and a
machine shop all fit this same structure. That is the "adaptive" part: new business
types need new data, not new code.

**2. Every value is a "fact" that knows how sure it is.** Instead of storing `120`,
we store:

```json
{"value": 120, "unit": "boxed lunches", "status": "estimated",
 "confidence": 0.8, "source_ids": ["src_003"], "evidence_quote": "about 120 people"}
```

`status` is one of **known**, **estimated**, **assumed** or **missing**. This is how E1
separates known information from missing information, and `find_missing()` lists
every gap. The quote and source let anyone check where a number came from.

**3. AI extraction** (`data_processing.py`). `extract(text)` sends the document to
Claude (`claude-opus-5-5`) with a strict JSON format, so the answer always matches our
structure. The prompt tells Claude never to invent values: anything not in the text
comes back as `missing`, and it also returns the questions the business should ask the
customer. If no API key is set, a simple regex extractor runs instead, so the demo
still works. It only handles customer-request emails and misses things like "before
September 2027", which shows why the AI is needed.

**4. Data governance.** Every item and fact remembers which source it came from.
`remove_source("src_002")` deletes the document and everything that came only from
it. Facts that were supported only by that document become `missing`.

## Files

| File | What it does |
|---|---|
| `business_schema.json` | The standard structure (JSON Schema) |
| `business_model.py` | `BusinessModel`: load, validate, find missing info, import, remove sources |
| `data_processing.py` | Read documents, AI extraction, offline fallback, convert to model items |
| `demo.py` | End-to-end demo (see below) |
| `test_engine.py` | Tests, including a fake Claude client |
| `sample_input.json` | An unseen customer request for the caterer |
| `sample_output.json` | What extraction produced for it (rewritten by `demo.py`) |
| `data/generate_data.py` | Builds the three fictional businesses |
| `data/<business>/` | `business.json` plus the raw `documents/` it was built from |
| `data/unseen_requests/` | Requests the system has never seen, one per business |

## The demo, step by step

1. Loads the three businesses and checks each passes the same schema (completion criterion 1).
2. Prints the known vs missing facts for each.
3. Extracts a new, unseen customer request into the caterer's model and lists the
   questions to ask (completion criterion 2), then does the same for the other two.
4. Removes the imported request, then a supplier agreement, to show data control.

## Interface for E2, E3 and E4

Read businesses only through `BusinessModel`:

- `model.data[...]`: the six lists
- `model.find_missing()`: gaps, for E4 to decide what to ask for
- `model.get(section, id)`, `resources_of_kind(kind)`, `commitments_with_status(...)`
- `constraint["machine_form"]`: `{metric, operator, limit, unit}` so E3 can check feasibility

## Known limits and open choices

- All data is fictional. There are no live integrations, logins or databases, as the brief requires.
- `REQUIRED_FACTS` in `business_model.py` is a first guess at what E2/E3 need.
- Confidence scores from the AI are not calibrated yet (E2 could do that).
- The AI path has been tested only with a fake client so far. It needs one real run with an API key.
