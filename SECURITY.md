# Security and sensitive data

## Reporting a problem

Do not put credentials, personal records or exploit details in a public issue. Contact the repository owner
privately through an established team channel, or use GitHub's private vulnerability reporting if it is enabled
for this repository. Share only what is needed to reproduce the problem.

If a secret is committed, revoke or rotate it first, then tell the owner. Deleting a file or adding it to
`.gitignore` does not remove it from Git history.

## How the public demo site is protected

The live site is a demonstration with fictional businesses. It is configured for a shared public server:

| Risk | Control |
|---|---|
| Visitors seeing each other's data | All business data lives in the visitor's own browser session. Nothing a visitor imports or submits is written to disk or shared, except the optional feedback form. |
| Visitors reading other visitors' comments | Written feedback comments and the CSV export are shown only in the team's local copy (`LYLITH_OWNER_VIEW=1`, set by the launchers). The public site shows counts only. |
| AI cost abuse | The public site has no AI key. The AI document reader is switched off and locked; the offline reader is used. |
| Information leaks in errors | `client.showErrorDetails = "none"` and `client.toolbarMode = "viewer"`: no stack traces, file paths or developer menu. |
| Cross-site request forgery | `server.enableXsrfProtection = true`. |
| Oversized input | Free-text boxes are capped (pasted email 5,000 characters, evidence note 200, feedback comment 1,000). |
| Tracking | `browser.gatherUsageStats = false`. |
| Transport | Served only over HTTPS by Streamlit Community Cloud. |
| Supply chain | Exact dependency pins; CI actions pinned to commit SHAs with read-only permissions; Dependabot updates. |

These checks run in CI (`python tools/apptest_pages.py public`).

## Secrets

Keep credentials in ignored local files (`.streamlit/secrets.toml`, `.env`) or the hosting provider's secret store.
`tools/check_repository.py` rejects credential files, common token formats and non-example email addresses in
tracked content. It cannot prove every file is safe; review what you stage.

## Scope

This is a student prototype. No security support or service-level commitment is implied. Before a pilot with real
customer data, assign an incident contact, a data-retention period and a hosting agreement.
