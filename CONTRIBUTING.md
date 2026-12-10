# Contributing

Start with the [README](README.md). Keep changes small enough for a teammate to review.

## Workflow

1. Update your local `main`, then create a short-lived `feat/`, `fix/` or `docs/` branch.
2. Discuss substantial changes in an issue first. Record lasting design choices in
   [`docs/architecture/decisions/`](docs/architecture/decisions/).
3. Implement and test. Engine logic belongs in `engines/`; the app talks to engines only through `adapters/`.
4. Run the checks listed in the README (`python -m pytest -q tests` and the `tools/` scripts).
5. Stage specific paths, read `git diff --cached`, then run `python tools/check_repository.py`.
6. Open a pull request using the template. Request a teammate's review and fix CI failures before merging.

Never force-push a shared branch or merge your own substantial change without review.

## Rules that protect users

- The data-use policy text in `components/policy.py` is a product promise. Change it only with team agreement and
  keep the English and Spanish versions identical in meaning.
- Use the fictional demo businesses or synthetic data in tests and issues. Never commit real customer records,
  collected feedback (`feedback/`) or credentials.
- Keep keyboard access, labels, contrast and dark mode working. Charts use the validated palettes in
  `components/charts.py`.

## Dependencies

Pin exact versions in `requirements.txt` and test them on Python 3.11. Add a dependency only for a demonstrated need,
and check its license and maintenance. Dependabot proposes weekly updates; review them like any other change.

## Launchers

`Run Lylith (Windows).bat` must keep CRLF line endings and `Run Lylith (Mac).command` LF endings and its executable
bit (`git update-index --chmod=+x`). `.gitattributes` and `tools/check_repository.py` enforce both.
