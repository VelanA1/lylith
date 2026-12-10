# Governance: data use and responsible AI

## Our data-use policy

Every user is told, before any business data is shown, that:

- their data is used to train AI and statistical models **only for the product they purchased**;
- their data is **never sold, and never given away to any other party or organization**.

The full text, in English and Spanish, is in `components/policy.py`. The app does not open until the user accepts it
(`app.py`), and the acceptance time and language are recorded in the session.

## How the promise is kept in code

| Commitment | Where it is enforced |
|---|---|
| Consent before use | Consent gate in `app.py`; each page re-checks consent; deep links land on the gate (decision 0001) |
| Transparency about sources | Every fact carries its source and status (known, estimated, assumed, missing) |
| Right to delete | *Your data & privacy* deletes a source and everything learned from it, then shows a deletion report |
| Right to export | *Your data & privacy* exports the full business record as JSON |
| No hidden AI | AI document reading is off by default, explained in the switch, and falls back to an offline reader |
| Honest uncertainty | Predictions show 90% ranges; E4 labels each decision VALIDATED, NEEDS EVIDENCE or BEST AVAILABLE |
| Privacy of feedback | Written comments are visible only to the team, never on the public site |

## Responsibilities

The repository owner approves changes to the policy text and to anything that changes what data is stored or sent.
These checks run in CI: `python tools/apptest_pages.py consent` and `python tools/apptest_pages.py public`.
