"""Single place that puts E1-E4 on the import path. Their module names do not collide."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENGINES = ROOT / "engines"
for name in ("E1", "E2", "E3", "E4"):
    p = str(ENGINES / name)
    if p not in sys.path:
        sys.path.insert(0, p)

import business_model as e1_model  # noqa: E402  (E1)
import data_processing as e1_extract  # noqa: E402  (E1)
import inference as e2_inference  # noqa: E402  (E2)
import prediction as e2_prediction  # noqa: E402  (E2)
import evaluator as e3_eval  # noqa: E402  (E3)
import optimizer as e3_opt  # noqa: E402  (E3)
import evidence as e4_evidence  # noqa: E402  (E4)
import feedback as e4_feedback  # noqa: E402  (E4)

__all__ = ["e1_model", "e1_extract", "e2_inference", "e2_prediction", "e3_eval", "e3_opt",
           "e4_evidence", "e4_feedback", "ROOT", "ENGINES"]
