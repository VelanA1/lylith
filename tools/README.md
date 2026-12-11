# tools

Verification and packaging scripts. Each prints a success token only after every assertion passes.

| Script | Checks | Token |
|---|---|---|
| `verify_engines.py` | All four engine test suites | `ENGINES_OK 4/4` |
| `smoke_workflows.py proactive\|reactive` | Both workflows end to end | `PROACTIVE_OK` / `REACTIVE_OK` |
| `apptest_pages.py [consent\|dark\|brand\|public]` | Every page; consent gate; dark mode; product name; public-server safety | `PAGES_OK` ... `PUBLIC_SAFE_OK` |
| `serve_check.py` | Real `streamlit run` over HTTP | `SERVER_OK` |
| `browser_check.py` | Real browser (Edge via Playwright), light and dark | `BROWSER_OK` |
| `check_readme.py` | README structure, paths, demo-script timing | `README_OK` |
| `check_brand.py` | No old product name anywhere | `BRAND_OK` |
| `check_launchers.py windows\|mac\|mac-wheels` | One-file launchers from a clean environment | `WIN_LAUNCHER_OK` ... |
| `check_repository.py` | Tracked content: no secrets or private data, launcher endings and modes, required files | `REPOSITORY_OK` |
| `check_deploy.py` | Linux wheels, hardened config, CI pins | `DEPLOY_READY_OK` |
| `check_remote.py` | GitHub repository public, in sync, CI green, every commit by VelanA1 alone | `REMOTE_OK`, `SOLE_AUTHOR_OK` |
| `check_live.py` | Live site over HTTPS lands on the consent gate | `LIVE_OK` |
| `make_share_zip.py [--check]` | Builds the teammate share bundle | `SHARE_ZIP_OK` |
