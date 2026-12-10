# Deployment

## Local (team copy)

Double-click `Run Lylith (Windows).bat` or `Run Lylith (Mac).command`. The first run creates a private Python
environment outside the project folder and installs the pinned packages; later runs start in seconds. The launchers
set `LYLITH_OWNER_VIEW=1`, so the team's copy shows written feedback comments and the CSV export.

## Live site

| Item | Value |
|---|---|
| Host | Streamlit Community Cloud (free tier), HTTPS with a managed certificate |
| Source | `main` branch of this repository, entry point `app.py` |
| Python | 3.11 (chosen in the app's advanced settings at deploy time) |
| Secrets | None. The public site runs without an AI key by design (see SECURITY.md) |
| Owner view | Off (`LYLITH_OWNER_VIEW` is not set on the host) |

Every push to `main` redeploys the site automatically. CI runs on the same push; check that it is green.

### Deploying from scratch

1. Sign in at <https://share.streamlit.io> with the GitHub account that owns this repository.
2. Create an app from this repository, branch `main`, main file `app.py`.
3. Under *Advanced settings*, pick Python 3.11 and leave *Secrets* empty.
4. Optionally choose the custom subdomain `lylith`.
5. Record the URL in the README (*Live demo*), then run `python tools/check_live.py`.

### Notes

- A free-tier app sleeps after a period without visitors and wakes on the next visit (about a minute).
- The feedback file on the host is ephemeral: it resets when the app restarts. Collect feedback from the team copy.
- Theme options are server-wide in Streamlit; see decision record 0002.
