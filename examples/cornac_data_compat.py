"""Run Cornac MF + RatioSplit with the local 9h53 Dataset implementation."""

from pathlib import Path
import sys
from unittest.mock import patch

import cornac.eval_methods.base_method as cornac_base_method
from cornac.eval_methods import RatioSplit
from cornac.metrics import Recall
from cornac.models import MF

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from data import Dataset

rows = [
    ("u1", "i1", 5.0), ("u1", "i2", 1.0), ("u1", "i3", 5.0),
    ("u2", "i1", 4.0), ("u2", "i3", 5.0), ("u2", "i2", 4.0),
    ("u3", "i2", 4.0), ("u3", "i3", 1.0), ("u3", "i1", 5.0),
]

# Cornac's evaluation method imports Dataset internally. Replace that binding
# with our implementation to check the intended drop-in integration point.
with patch.object(cornac_base_method, "Dataset", Dataset):
    evaluation = RatioSplit(
        data=rows,
        test_size=0.33,
        rating_threshold=4.0,
        seed=7,
        exclude_unknowns=True,
        verbose=False,
    )

assert isinstance(evaluation.train_set, Dataset)
assert isinstance(evaluation.test_set, Dataset)
result, _ = evaluation.evaluate(
    model=MF(k=3, max_iter=2, seed=7, verbose=False),
    metrics=[Recall(k=1)],
    user_based=True,
)
print(f"Cornac compatibility OK: {result.metric_avg_results}")
