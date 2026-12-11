# Lylith: commercial intelligence for small businesses (E5 integrated prototype)

> You don't need corporate-grade data for corporate-grade intelligence.

Lylith watches a small business's requests, bookings, agreements and job history. It finds money the owner is
leaving on the table, says how sure it is, and tells the owner what evidence would change the answer. This
prototype integrates the four engines (E1–E4) into one product with a **proactive** workflow (Lylith finds things
for you) and a **reactive** workflow (you ask your own what-if questions). It runs on a laptop, and a live demo
runs on a public HTTPS site.

All business data in the demo are fictional: two businesses generated from a known ground truth, so accuracy
can be measured.

## Run it

**One file per computer.** Both need Python 3.11 or newer from python.org (3.11 is the tested version). The
first run installs the packages, which takes a few minutes; after that the app starts in seconds and opens your
browser. Close the window to stop the app.

| Computer | Double-click | Packages are installed to |
|---|---|---|
| Windows | `Run Lylith (Windows).bat` | `%LOCALAPPDATA%\Lylith\venv` |
| Mac | `Run Lylith (Mac).command` | `~/Library/Application Support/Lylith/venv` |

Packages go outside the project folder so OneDrive or Dropbox does not sync thousands of library files.

**Mac notes.** Share the project as `Lylith_prototype.zip` (built by `python tools/make_share_zip.py`) and unzip
it on the Mac by double-clicking. The zip keeps the launcher's "executable" permission; copying single files
through a cloud drive can drop it. The first time, macOS may say the file "cannot be opened". If it does,
right-click (or Control-click) it, choose **Open**, then **Open** again. After that a double-click works.
macOS's built-in `python3` is often too old (3.9), so install Python 3.11 from python.org first.

**By hand** (Python 3.11+ on Windows, macOS or Linux):

```bash
cd E5
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The app opens at http://localhost:8501. The first screen is the data-use policy, and nothing else loads until you
accept it. The first analysis of a business takes about 5–10 seconds. After that, results are cached until
something changes.

**Optional AI document reading.** Set `ANTHROPIC_API_KEY` and turn on "Use AI document reading" under *Your data &
privacy* or in the import box. It is off by default. If it is off or fails, Lylith uses E1's offline rule-based reader,
so imports never fail because of the AI path.

**Rebuild the demo data** (deterministic, seeded): `python demo_data/build_demo_data.py`

### Verify it

```bash
python tools/verify_engines.py           # each engine's own test suite  -> ENGINES_OK 4/4
python -m pytest -q tests                # E5 integration tests, real engines, no mocks
python tools/smoke_workflows.py proactive
python tools/smoke_workflows.py reactive
python tools/apptest_pages.py            # every page, both businesses, key interactions -> PAGES_OK
python tools/apptest_pages.py consent    # policy gate holds before consent -> CONSENT_GATE_OK
python tools/serve_check.py              # real `streamlit run` over HTTP -> SERVER_OK
python tools/check_readme.py             # this file -> README_OK
python tools/apptest_pages.py public     # safe for a shared public server -> PUBLIC_SAFE_OK
python tools/check_repository.py         # tracked files: no secrets or private data -> REPOSITORY_OK
```

CI runs these on every push (`.github/workflows/ci.yml`). Every script is described in `tools/README.md`.

## What is in the repository

| Path | What it is |
|---|---|
| `Run Lylith (Windows).bat` | Windows one-click launcher: sets up packages on first run, then starts the app |
| `Run Lylith (Mac).command` | Mac one-click launcher: same steps, for macOS Terminal |
| `app.py` | Entry point: consent gate, sidebar (business, accessibility), page navigation |
| `pipeline.py` | The integration layer: proactive run, reactive investigation, evidence updates, alerts |
| `adapters/` | One thin adapter per engine (`e1_adapter.py` … `e4_adapter.py`) plus `engines.py` (import paths) |
| `views/` | The pages: `overview.py`, `research.py`, `evidence.py`, `data_privacy.py`, `about.py` |
| `components/` | `state.py` (session + caching), `ui.py` (labels, accessibility, feedback), `charts.py`, `policy.py` |
| `demo_data/` | Two fictional businesses in E1's schema, their ground truth, source documents and an inbox of new emails |
| `engines/E1…E4` | The four engines, unchanged except for the E1 date fix below |
| `tests/` | 16 integration tests over the real engines |
| `tools/` | Verification scripts listed above |
| `docs/` | Architecture and decision records, governance (data use, responsible AI), deployment |
| `.github/` | CI workflow, issue and pull-request templates, Dependabot, code owners |
| `SECURITY.md` | How to report a problem, and how the public site is protected |
| `CONTRIBUTING.md` | Branches, reviews, and the rules that protect users |
| `CHANGELOG.md` | Release history |

**Why `views/` and not `pages/`.** E5.docx suggests `pages/overview.py` and similar. Streamlit treats a folder named
`pages/` as a legacy multipage app: every file in it becomes a URL that runs *without* `app.py`. In testing, a deep
link such as `/research` showed business data **before the user had accepted the data-use policy**. Renaming
the folder to `views/` and registering pages explicitly with `st.navigation` closes that hole. Every page also checks for
consent itself. The pages are otherwise the ones E5.docx asks for (overview, research, evidence), plus *Your data &
privacy* and *About*.

## Architecture

```
documents / emails ─► E1 business record ─► E2 small-data predictions ─► E3 optimiser + Monte Carlo
   (import, AI or rules)  (facts: known/estimated/      (job cost, payment time,    (arrangements, bundles,
                           assumed/missing + source)      quote win rate + ranges)     counter-offers, conditions)
                                     ▲                                                          │
                                     │                                                          ▼
                       evidence & outcomes ◄──────────── E4 evidence engine (EVPI/EVPPI, VALIDATED /
                       (user submits, Lylith learns)          NEEDS EVIDENCE / BEST AVAILABLE, info requests)
```

How the engines are connected (the integration is the product):

- **E1 → E2.** Completed jobs and quote outcomes in the business record train E2's Bayesian cost model, censored
  payment-time model and partially pooled win rates per inquiry channel.
- **E2 → E3.** E3's guessed job costs are replaced by E2's predicted mean and spread. When a request extrapolates
  beyond the data, or rests on an *assumed* owner estimate, E3 sees the extra uncertainty, so the optimiser cannot be
  falsely confident.
- **E3 → E4.** Each request's contribution to the recommended plan (price, deposit, cancellation risk, cost and
  shared costs) becomes an E4 decision. E4 says whether the call is validated and which missing fact is worth buying.
- **E4 → E3.** Submitted evidence (a firm quote, a paid deposit, calendar records) updates E4's posteriors. Those
  posteriors flow back into E3 and re-price counter-offers and the plan.
- **Outcomes → E1/E2.** Recording a finished job adds it to history and a calibration record. E2 learns from it on
  the next run.
- **Deletion → everything.** Deleting a source removes its facts, history and evidence. The models forget what they
  learned from it.

**Engine fix.** E1's demo email said "Saturday, January 17, 2027", but that date is a Sunday. It was corrected to
January 16 in the data generator, the sample input/output, the unseen-request text and E1's test. All 94 engine tests
pass (`tools/verify_engines.py`). No other engine code was changed. E5 adds adapters, not rewrites.

## The 16 features, and where to see them

| Feature | Where in the app |
|---|---|
| F1 Rights & Opportunity Intelligence | Overview → Rights & agreements |
| F2 Missed Opportunity Intelligence | Overview → Missed opportunity recovered |
| F3 Intelligent Quotation | Overview → Counter-offers; Investigate → Should we accept? |
| F4 Alternative Generator | Investigate → What if conditions change? → re-plan |
| F5 Economic Capacity Calendar | Overview → Capacity calendar |
| F6 Portfolio Optimizer | Investigate → Build my own plan → Find the best plan |
| F7 Commitment Evaluator | Overview requests table; Investigate → Should we accept? |
| F8 Agreement Evaluator | Overview → Risk monitor (expired agreement) |
| F9 Expansion Evaluator | Investigate → Would more capacity pay off? |
| F10 Scenario Simulator | Investigate → What if conditions change? |
| F11 Risk Monitor | Overview → Risk monitor |
| F12 Decision Validation | Decision Validation → Validate a decision |
| F13 Evidence Construction | Overview → Missing evidence & recommended next actions |
| F14 Information Acquisition | Decision Validation → Information worth getting |
| F15 Experimentation | Decision Validation → How reliable are the models? → Plan a quote test |
| F16 Performance & Learning | Decision Validation → Learn from outcomes; model benchmark |

## Rubric mapping

| Criterion | How the prototype addresses it |
|---|---|
| **Innovation & technical merit** | Small-data Bayesian inference (E2 beats standard regression in 95% of benchmark tests at 5 records), censoring-aware payment model, partial pooling, exact CP-SAT optimisation with Monte Carlo risk, combinatorial bundle discovery, value-of-information evidence acquisition. All four engines feed each other (see Architecture). |
| **Impact & relevance** | 36.2 million U.S. small businesses employ 45.9% of private-sector workers (SBA Office of Advocacy, 2026). Same engine, two industries, no industry-specific code. Gains are shown against the owner's own rules of thumb (first come first served, only jobs profitable alone). |
| **User experience & accessibility** | Plain-language explanations on by default; dark mode, larger-text and high-contrast modes (charts re-coloured for dark mode, not just inverted); visible keyboard focus; every chart has a text description and data; statuses use icon + word, never colour alone; colour-vision-safe palette; policy in English and Spanish; "Was this helpful?" feedback on every page, summarised on the About page (comments and export in the team's own copy). |
| **Ethical considerations** | Consent before any data is shown; the policy says data trains models **only for the product the user purchased** and is **never sold or given away to any other party or organization**; every fact shows its source and status; deletion removes learned history; human approval for every action; no personal attributes in pricing; usage telemetry off; AI reading opt-in. See *Responsible AI* below. |
| **Feasibility & implementation** | Runs on a laptop in seconds with open-source tools. Roadmap and economic, infrastructural and regulatory challenges are below. |

## Responsible AI

- **Data use (our policy, shown to every user before use):** your data trains AI and statistical models only for the
  product you purchased. It is never sold, and never given away to any other party or organization.
- **Misuse.** Lylith cannot send, sign or change anything itself; it recommends and the owner approves.
- **Fairness.** Pricing uses job size, distance, dates and inquiry channel, never personal attributes of customers.
  Planned before launch: audit counter-offer rates across customer groups and zones and publish the results.
- **Transparency.** Every number is labelled known, estimated, assumed or missing, with its source and quote.
- **Honest uncertainty.** Every prediction has a 90% range and a reliability verdict. When data are too thin, Lylith
  says "needs evidence" instead of guessing.
- **Unintended consequences.** Optimising profit could crowd out small customers. Every declined request is shown
  with its reason, and the owner can override any recommendation.
- **Ongoing evaluation.** Recorded outcomes check whether 90% ranges contain the truth about 90% of the time.

## Roadmap

| Phase | What |
|---|---|
| 1. Pilot (0–6 months) | 5–10 local businesses (catering, rental, trades); weekly feedback sessions; measure profit vs owner decisions on the same requests |
| 2. Integrations (6–12) | Read-only connectors for accounting, email and calendar; AI extraction with human review; encrypted per-tenant storage |
| 3. Launch (12–18) | Subscription priced for small firms; security review; privacy compliance; WCAG 2.2 AA accessibility audit; Spanish UI |
| 4. Scale (18+) | More industries via templates (no new code); partnerships with Small Business Development Centers and university extension programmes |

**Challenges.** *Economic:* small firms churn if value is not visible, so the app always shows profit against the
owner's own rule. *Infrastructure:* data is scattered, so Lylith starts from a few documents and past jobs and runs
offline. *Regulatory:* customer data is personal data, so we use consent, purpose limitation, deletion, an audit
trail and no personal attributes in pricing.

## Limitations

- All demo data are fictional; past jobs are simulated from a known ground truth.
- Counter-offer acceptance uses each channel's base win rate; price-specific customer response is not yet modelled.
- Shared costs are step costs per zone and day; there are no routing distances.
- The offline reader handles simple customer emails. Agreements need the optional AI reader. The AI path has not
  been exercised with live credentials in this build; it falls back to the offline reader on any error.
- The prototype keeps state in the browser session (no accounts or database). *Reset demo data* restores it.
- Causal questions ("did my price increase work?") are on the roadmap, not in this prototype.

## 5-minute demo script

Before recording: start the app and accept the policy once to warm the cache, then click *Reset demo data*. Use
*Nittany Table Catering*. Times are cumulative.

| Time | Screen | Say / do |
|---|---|---|
| 0:00–0:30 | Welcome (consent) | "Big companies have data teams. Small ones have a spreadsheet and gut feel. Lylith gives them the same intelligence from the few records they already have." Show the policy: data trains models only for the product you purchased; never sold or given away. Flip to Español. Click *I understand and agree*. |
| 0:30–1:30 | Proactive intelligence | Proactive workflow. Expected profit about $8.5k, ahead of first come first served. *Missed opportunity recovered:* two Monday lunches the owner had declined add about $1,071, and the shared kitchen opening makes a bundle work. *Risk monitor:* the Keystone produce agreement expired, so a 7% discount is lost. Point at the requests table: every price has a predicted cost **range**. |
| 1:30–2:05 | Proactive → import | Open *New information*, click `01_retirement_party.txt`. Lylith reads it and marks what it assumed. Result: **No room**, short one cook on Saturday. Click `02_chamber_mixer.txt`: accepted, about +$589. |
| 2:05–3:05 | Investigate a decision | Reactive workflow. *Would more capacity pay off?* Resource *chef*, 1 extra unit, $300: the retirement party now fits, adding about $736 of expected profit (about +$436 after the cost). *What if conditions change?* Raise costs 15% and capacity down, then recalculate: the plan and its uncertainty update. *Should we accept?* Drag the price slider and watch value added and the chance of profit move. |
| 3:05–4:00 | Decision Validation & Reliability | The Boalsburg counter-offer at $1,800 is **Needs evidence**: a firm quote is worth more than it costs. Enter a high quote and submit. The recommendation updates and shows a before/after. Open *How reliable are the models?*: E2 beats standard regression on small data. |
| 4:00–4:30 | Your data & privacy | Every fact with its source. Delete the past-invoices record: predictions become "insufficient". The models forget what they learned. Export all data as JSON. |
| 4:30–4:50 | Sidebar → Ridgeline Equipment Rental | Same engine, different industry, no new code: the plan earns about $5.5k vs $1.7k for first come first served. |
| 4:50–5:00 | About | Flip *Dark mode* in the sidebar: the whole app, tables and charts follow. Feedback on every page. "You don't need corporate-grade data for corporate-grade intelligence." |

## Sources

- U.S. SBA Office of Advocacy, [Frequently Asked Questions About Small Business (2026)](https://advocacy.sba.gov/2026/02/03/frequently-asked-questions-about-small-business-2026/)
  and [Advocacy infographic (June 2026)](https://advocacy.sba.gov/wp-content/uploads/2026/06/Infographic_Celebrating-250-Years_062526_FINAL.pdf):
  36.2 million small businesses; 45.9% of private-sector employment.
- OECD, [Data analytics in SMEs](https://www.oecd.org/economics/data-analytics-in-smes_1de6c6a7-en): barriers to
  analytics adoption (skills, cost, data).
