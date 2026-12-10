# 0002: Dark mode sets Streamlit's real theme; the public site is hardened for sharing

Status: accepted (2026-12-10)

## Context

CSS-only dark mode leaves Streamlit's data tables (drawn on a canvas) and widgets light. Streamlit's theme is a
server-wide configuration value that is sent to the browser at the start of each run.

## Decision

`components/ui.apply_theme()` sets the theme options for the visitor's choice and re-runs once so the browser
receives them. A session flag allows at most one re-sync per run, so two visitors with different choices cannot make
each other loop. On the public site, written feedback comments are hidden (owner view only), the AI reader is locked
without a key, error details are off, and free-text inputs are length-capped.

## Consequences

Tables, widgets and charts all follow dark mode. Two visitors on the shared server toggling at the same moment can
briefly see the other's theme until their next interaction; this is cosmetic and carries no data. A per-session
theme API in Streamlit would remove the shared setting.
