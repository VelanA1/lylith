# Architecture

```
app.py ─► views/ (pages) ─► pipeline.py ─► adapters/ ─► engines/E1 … E4
   │          │                                │
   │          └─ components/ (state, ui, charts, policy)
   └─ consent gate: nothing below runs until the data-use policy is accepted
```

| Layer | Responsibility |
|---|---|
| `app.py` | Page config, theme, consent gate, sidebar, `st.navigation` |
| `views/` | One file per page; presentation only |
| `pipeline.py` | Integration: proactive run, reactive investigation, evidence updates, alerts |
| `adapters/` | Thin translation between E5's business model and each engine's own input/output format |
| `engines/` | E1 business record and document reading, E2 small-data Bayesian prediction, E3 CP-SAT optimisation with Monte Carlo risk, E4 value-of-information evidence engine |
| `components/` | Session state and caching, accessible UI helpers, charts, the bilingual policy text |

State is per browser session (`st.session_state`). The only server-side write is the optional feedback file.

The engine-to-engine data flow is described in the main README under *Architecture*.

## Decisions

Lasting design choices are recorded as short decision records in [decisions/](decisions/).
