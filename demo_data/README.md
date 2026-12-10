# demo_data

Two fictional businesses in E1's schema: Nittany Table Catering and Ridgeline Rental. Every person, company and email
address is invented; addresses use reserved example domains.

| Item | Contents |
|---|---|
| `*.json` | The business records the app loads |
| `*_truth.json` | Ground truth used to check that predictions are calibrated |
| `documents/` | Source documents the records were built from |
| `inbox/` | New customer emails to import during the demo |
| `build_demo_data.py` | Regenerates everything above deterministically |
