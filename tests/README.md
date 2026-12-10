# tests

`test_integration.py` runs E1 -> E2 -> E3 -> E4 through the adapters on the real engines, with no mocks.

```
python -m pytest -q tests
```

Each engine's own tests live next to it in `engines/E*/test_engine.py`. UI and deployment checks are in `tools/`.
