"""About: why it matters, what the prototype shows, how it works, feedback."""
import pandas as pd
import streamlit as st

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
           "Real-world impact must be confirmed in pilots.")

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
