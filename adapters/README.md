# adapters

One thin adapter per engine. The app never calls an engine directly; it goes through these, so an engine can change
its internals without touching the pages.

| File | Bridges |
|---|---|
| `engines.py` | Puts E1-E4 on the import path (their module names do not collide) |
| `e1_adapter.py` | Business records, document import (AI or offline rules), deletion, export, outcomes |
| `e2_adapter.py` | Small-data predictions: job cost, payment time, quote win rate, with ranges |
| `e3_adapter.py` | Plans, bundles, counter-offers and scenarios from the optimiser and Monte Carlo |
| `e4_adapter.py` | Decision validation, value of information, evidence updates |
