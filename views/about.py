"""About, impact & roadmap: rubric map, feature coverage, architecture, ethics plan, limitations, feedback."""
import pandas as pd
import streamlit as st

import pipeline as pl
from components import state, ui

state.require_consent()

ui.header("🧭 About Lylith", "**You don't need corporate-grade data for corporate-grade intelligence.** Large companies "
          "have data teams to find opportunities and test decisions. Lylith gives a small business the same "
          "capability from the few records it already has.")

st.subheader("Why it matters")
c = st.columns(3)
c[0].metric("U.S. small businesses", "36.2 million", help="SBA Office of Advocacy, 2026")
c[1].metric("Share of U.S. workers they employ", "45.9%", help="SBA Office of Advocacy, 2026")
c[2].metric("Records Lylith needs to start", "~5–20 past jobs", help="E2 benchmark: advantage is largest at n = 5–10")
st.markdown("Small firms face the same pricing, capacity and contract decisions as large ones, but the OECD notes "
            "they struggle to hire analytics specialists and to afford the tools. Lylith's research objective is "
            "**maximum decision quality per unit of available information**: extract more from scarce data, "
            "acquire missing data only when it pays, and engineer decisions that stay good under uncertainty.")
st.caption("Sources: [SBA Office of Advocacy, Small Business FAQ 2026](https://advocacy.sba.gov/2026/02/03/frequently-asked-questions-about-small-business-2026/) · "
           "[SBA Advocacy infographic, June 2026](https://advocacy.sba.gov/wp-content/uploads/2026/06/Infographic_Celebrating-250-Years_062526_FINAL.pdf) · "
           "[OECD, Data analytics in SMEs](https://www.oecd.org/economics/data-analytics-in-smes_1de6c6a7-en)")

res = state.results()
st.subheader("What the prototype shows on this demo business")
rec = res["e3"]["recommended"]
fcfs = next((b for b in res["e3"]["baselines"] if "first come" in b["arrangement"]["label"]), None)
lines = [f"Recommended plan: **{ui.money(rec['expected_value'])}** expected profit"
         + (f" vs **{ui.money(fcfs['expected_value'])}** for first-come-first-served" if fcfs and fcfs["feasible"] else ""),
         f"Requests the owner had declined that Lylith recovers: **{len(res['missed']['recovered'])}** worth "
         f"**{ui.money(res['missed']['value'])}**",
         f"Decisions flagged as needing evidence before acting: "
         f"**{sum(1 for r in res['requests'] if r['decision_status'] == 'INSUFFICIENT_EVIDENCE')}**",
         f"Alerts raised without being asked: **{len(res['alerts'])}**"]
for l in lines:
    st.markdown(f"- {l}")
st.caption("All business data are fictional and generated with known ground truth so accuracy can be measured. "
           "Real-world impact must be confirmed in pilots (see roadmap).")

st.subheader("How it works")
_box, _edge, _ink, _plain = (("#1d2a3a", "#338ced", "#efefef", "#191919") if st.session_state.get("dark_mode")
                              else ("#eef5fd", "#257de0", "#191919", "#ffffff"))
st.graphviz_chart(f"""
digraph G {{ rankdir=LR; bgcolor="transparent";
 node [shape=box, style="rounded,filled", fillcolor="{_box}", color="{_edge}", fontcolor="{_ink}", fontname="Helvetica"];
 edge [color="{_edge}", fontcolor="{_ink}"];
 docs [label="Emails, agreements,\\nbookings, invoices", fillcolor="{_plain}"];
 E1 [label="E1 Data & Business\\nInfrastructure\\n(extraction, facts, governance)"];
 E2 [label="E2 Statistical Intelligence\\n(Bayesian small-data,\\ncensoring, partial pooling)"];
 E3 [label="E3 Economic Computation\\n(CP-SAT optimisation,\\nMonte Carlo, bundles)"];
 E4 [label="E4 Evidence & Validation\\n(value of information,\\nBayesian updating)"];
 UI [label="E5 Proactive + Reactive\\nworkflows (this app)", fillcolor="{_plain}"];
 docs -> E1 -> E2 -> E3 -> E4 -> UI; E1 -> E3; UI -> E1 [label="new evidence,\\noutcomes", fontsize=10]; E4 -> E3 [label="posterior\\ncosts", fontsize=10];
}}""")
st.caption("Diagram description: documents flow into E1, which feeds E2 predictions into E3's optimizer; E4 checks "
           "whether the evidence supports each recommendation; user evidence and outcomes flow back into E1 and E3.")

st.subheader("All 16 product features, where to see them")
where = {"F1": "Overview → Rights & agreements", "F2": "Overview → Missed opportunity recovered",
         "F3": "Overview → Counter-offers; Investigate → Should we accept?", "F4": "Investigate → Re-plan",
         "F5": "Overview → Capacity calendar", "F6": "Investigate → Build my own plan → Find the best plan",
         "F7": "Overview table; Investigate → Should we accept?", "F8": "Overview → Risk monitor (expired agreement)",
         "F9": "Investigate → Would more capacity pay off?", "F10": "Investigate → What if conditions change?",
         "F11": "Overview → Risk monitor", "F12": "Evidence → Validate a decision; Investigate → conditions",
         "F13": "Overview → Missing evidence & actions", "F14": "Evidence → Information worth getting",
         "F15": "Evidence → Plan a quote test", "F16": "Evidence → Learn from outcomes; model benchmark"}
st.dataframe(pd.DataFrame([{"Feature": f"{k} {v}", "Where": where[k]} for k, v in pl.FEATURES.items()]),
             hide_index=True, width="stretch")

st.subheader("How we address the judging criteria")
st.table(pd.DataFrame([  # st.table wraps long text; st.dataframe truncates it
    {"Criterion": "Innovation & technical merit",
     "In the prototype": "Small-data Bayesian inference (beats standard regression in 95% of tests at 5 records), "
                         "censoring-aware payment model, partial pooling, exact CP-SAT optimisation with Monte Carlo "
                         "risk checks, combinatorial bundle discovery, value-of-information evidence acquisition. All "
                         "four engines are connected: E2 replaces E3's guessed costs; E4 posteriors re-price E3's offers."},
    {"Criterion": "Impact & relevance",
     "In the prototype": "36.2M U.S. small businesses employ 45.9% of workers. Same engine, two industries, no "
                         "industry-specific code. Gains are measured against the owner's own rules of thumb."},
    {"Criterion": "User experience & accessibility",
     "In the prototype": "Plain-language mode, dark mode, larger text, high contrast, keyboard focus outlines, text descriptions "
                         "and tables for every chart, icon+word statuses, English/Spanish policy, feedback on every page."},
    {"Criterion": "Ethics",
     "In the prototype": "Consent before any data; data trains models only for the purchased product and is never sold "
                         "or shared; provenance for every fact; one-click deletion that also unlearns history; human "
                         "approval for every action; no personal attributes in pricing; telemetry off."},
    {"Criterion": "Feasibility",
     "In the prototype": "Runs on a laptop in seconds with open-source tools (Python, OR-Tools, Streamlit). Roadmap below."},
]).set_index("Criterion"))

st.subheader("Responsible AI plan")
st.markdown("""
- **Unintended consequences.** Optimising profit could push out small or low-margin customers. The owner sees every
  declined request with its reason, can override any recommendation, and can set minimum-service rules as requirements.
- **Misuse.** Lylith cannot send messages, sign agreements or change prices by itself. Pricing never uses personal
  attributes of customers, only job size, distance, dates and channel.
- **Fairness monitoring (planned).** Before launch: audit counter-offer rates across customer groups and zones and
  publish the results.
- **Transparency.** Every number is labeled known, estimated, assumed or missing, with its source.
- **Ongoing evaluation.** Each recorded outcome checks whether 90% ranges contain the truth ~90% of the time; if not,
  models are recalibrated, and the calibration record is visible to the user.
""")

st.subheader("Roadmap: prototype to deployment")
st.table(pd.DataFrame([
    {"Phase": "1. Pilot (0–6 months)", "What": "5–10 State College businesses (catering, rental, trades); weekly feedback "
                                               "sessions; measure profit vs owner decisions on the same requests."},
    {"Phase": "2. Integrations (6–12)", "What": "Read-only connectors for accounting (QuickBooks/Xero), email and calendar; "
                                                "AI extraction with human review; encrypted per-tenant storage."},
    {"Phase": "3. Launch (12–18)", "What": "Subscription priced for small firms; security review (SOC 2 path); privacy "
                                           "compliance (e.g. CCPA); accessibility audit (WCAG 2.2 AA); Spanish UI."},
    {"Phase": "4. Scale (18+)", "What": "More industries via templates (no new code), partnerships with Small Business "
                                        "Development Centers and university extension programmes."},
]).set_index("Phase"))

st.subheader("Deployment challenges and how we meet them")
st.table(pd.DataFrame([
    {"Challenge": "Economic", "Risk": "Small firms are price-sensitive and churn if value is not visible quickly.",
     "Response": "Every page shows profit vs the owner's own rule of thumb, so value is measured, not claimed; "
                 "low compute cost (a laptop runs the full engine in seconds) keeps the price low."},
    {"Challenge": "Infrastructure", "Risk": "Business data is scattered across email, spreadsheets and paper.",
     "Response": "Works from a handful of documents and past jobs; read-only connectors come before any write access; "
                 "the core runs offline, and AI reading is optional."},
    {"Challenge": "Regulatory", "Risk": "Customer data is personal data; pricing advice must not discriminate.",
     "Response": "Consent and purpose limitation (models serve only the purchased product), deletion on request, no "
                 "personal attributes in pricing, audit trail of every source; privacy and fairness review before launch."},
    {"Challenge": "Trust & adoption", "Risk": "Owners will not follow advice they cannot check.",
     "Response": "Ranges instead of single numbers, 'needs evidence' when data are thin, and the owner approves every action."},
]).set_index("Challenge"))

st.subheader("Known limitations (honest)")
st.markdown("""
- All demo data are fictional; past jobs are simulated from a known ground truth.
- Counter-offer acceptance uses each channel's base win rate; price-specific customer response is not yet modelled.
- Shared costs are step costs per zone/day; no routing distances.
- Rule-based document reading handles simple customer emails; agreements need the optional AI reader.
- Causal questions ("did my price increase work?") are on the roadmap, not in this prototype.
""")

st.subheader("What users told us")
fb = ui.load_feedback()
if fb:
    df = pd.DataFrame(fb)
    k = st.columns(3)
    k[0].metric("Responses", len(df))
    k[1].metric("Helpful", int(df.rating.str.contains("Helpful").sum() - df.rating.str.contains("Not helpful").sum()))
    k[2].metric("Not helpful", int(df.rating.str.contains("Not helpful").sum()))
    if ui.owner_view():
        st.dataframe(df[["at", "where", "rating", "comment"]].iloc[::-1], hide_index=True, width="stretch")
        st.download_button("⬇ Export feedback (CSV)", df.to_csv(index=False), "lylith_feedback.csv", "text/csv")
    else:
        st.caption("Written comments are private to the Lylith team and are not shown on the public site.")
else:
    st.info("No feedback yet. Every page has a 'Was this helpful?' box at the bottom.")
ui.feedback("about")
