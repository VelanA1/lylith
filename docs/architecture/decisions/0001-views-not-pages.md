# 0001: Pages live in `views/`, not `pages/`

Status: accepted (2026-12-09)

## Context

Streamlit treats a folder named `pages/` as a legacy multipage app: every file becomes a URL that runs without
`app.py`. In testing, a deep link such as `/research` showed business data before the visitor had accepted the
data-use policy.

## Decision

Pages live in `views/` and are registered explicitly with `st.navigation`. Before consent, only the consent page is
registered. Every page also checks consent itself.

## Consequences

Deep links land on the consent gate. Adding a page means registering it in `app.py`.
