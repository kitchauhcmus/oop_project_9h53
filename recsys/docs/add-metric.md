# Add a Ranking Metric: Precision@K

[Back to the index](README.md)

This example adds `Precision`, a subclass of `RankingMetric`. The class is exported for use with Experiment. API registration below is optional; the appendix example does not change the serving layer's metric allowlist.

## 1. Define the Formula and Edge Cases

For a set of positive items `P` and a ranked list `L`:

```text
K > 0: Precision@K = number of positive items in L[:K] / K
K = -1: Precision@-1 = number of positive items in L / len(L)
```

For positive K, the denominator remains K even when the ranking is shorter than K, following [Cornac Precision](https://github.com/PreferredAI/cornac/blob/master/cornac/metrics/ranking.py). For example, `P=[2]`, `L=[1,2]`, and `K=10` yield `0.1`, not `0.5`.

Precision divides by the number of recommendation slots, whereas Recall divides by the number of positive items. With `P=[2,4]` and `L=[1,2,4]`, Precision@2 is `1/2` and Precision@3 is `2/3`.

| Input | Contract |
| --- | --- |
| `gt_pos`, `pd_rank` | One-dimensional arrays of internal IDs; `pd_rank` is ranked and contains each item once |
| K | A positive integer or `-1`; the parent class rejects booleans, zero, and other negative values |
| Positive K with no positives or an empty ranking | `0.0` |
| K=-1 with an empty ranking | `NaN` because the denominator is zero; Experiment/API JSON uses `null` |
| Missing required arguments | `TypeError` |
| `None` or arrays with invalid dimensions | `ValueError` |
| K is a list | Expand it with `BaseMethod.organize_metrics()` before computing |

## 2. Create a Python File with a RankingMetric Subclass

Implementation: [precision.py](../metrics/precision.py).

```python
"""Precision at K, with the fixed-K denominator used by Cornac."""

from numbers import Integral

import numpy as np

from .ranking import RankingMetric


class Precision(RankingMetric):
    """Fraction of requested recommendation slots occupied by positive items."""

    def __init__(self, k=-1):
        super().__init__(name=f"Precision@{k}", k=k, higher_better=True)

    def compute(self, gt_pos, pd_rank, **kwargs):
        if gt_pos is None or pd_rank is None:
            raise ValueError("gt_pos and pd_rank are required")
        positives, ranking = np.asarray(gt_pos), np.asarray(pd_rank)
        if positives.ndim != 1 or ranking.ndim != 1:
            raise ValueError("gt_pos and pd_rank must be one-dimensional")
        if not isinstance(self.k, Integral):
            raise ValueError("compute requires a scalar K; expand K lists with BaseMethod")
        top_items = ranking[:self.k] if self.k > 0 else ranking
        denominator = self.k if self.k > 0 else len(top_items)
        if denominator == 0:
            return float("nan")
        return float(np.count_nonzero(np.isin(top_items, positives)) / denominator)
```

`**kwargs` accepts shared evaluator arguments such as `pd_scores`, `item_indices`, and `gt_neg`; Precision uses only positive items and the ranking. For score-based metrics such as AUC, `pd_scores` follows `item_indices` order, not `pd_rank` order.

`BaseMethod.organize_metrics()` creates one instance per K using `metric.__class__(k=k)`, so the constructor must accept `k`. Calling `Precision(k=[1,2]).compute(...)` directly raises an error; pass that instance to Experiment so the evaluator can expand the K values.

## 3. Export and Register the Metric

Add the following to `recsys/metrics/__init__.py`, preserving existing exports:

```python
from .precision import Precision

__all__ += ["Precision"]
```

Experiment accepts instances of any `RankingMetric` subclass, so its algorithm needs no changes. To support the metric over HTTP later, you can add the following to `recsys/serving/app.py`:

```python
from recsys.metrics import Precision

ALLOWED_METRIC_NAMES["Precision"] = Precision
```

Keep the AST parser and allowlist; do not replace them with `eval()`.

## 4. Use the Metric and Write Tests

```python
import numpy as np
from recsys.eval_methods import BaseMethod
from recsys.metrics import Precision

assert Precision(2).compute(gt_pos=[2,4], pd_rank=[1,2,4]) == 0.5
assert Precision(10).compute(gt_pos=[2], pd_rank=[1,2]) == 0.1
assert np.isnan(Precision(-1).compute(gt_pos=[2], pd_rank=[]))
metrics = BaseMethod.organize_metrics([Precision(k=[2,1,2])])
assert [metric.name for metric in metrics] == ["Precision@1", "Precision@2"]
```

```python
import pytest
from recsys.metrics import Precision

@pytest.mark.parametrize("k,positive,ranking,expected", [
    (2, [2,4], [1,2,4], 0.5),
    (10, [2], [1,2], 0.1),
    (2, [], [1,2], 0.0),
    (2, [2], [], 0.0),
])
def test_precision_formula(k, positive, ranking, expected):
    assert Precision(k).compute(positive, ranking) == pytest.approx(expected)

def test_missing_input():
    with pytest.raises(TypeError):
        Precision().compute()
    with pytest.raises(ValueError):
        Precision().compute(None, [1])
```

The complete tests in [test_precision.py](../../tests/metrics/test_precision.py) cover hand-calculated values, K larger than the ranking, K=-1, empty data, missing arguments, `None`, invalid dimensions, invalid K, NumPy arrays, and K-list expansion. The [Netflix tests](../../tests/datasets/test_netflix.py) also cover Experiment integration. If you register the metric for HTTP use, add JSON, multiple-K, and invalid-K HTTP 400 tests while retaining rejection tests for names outside the allowlist.

Example `/evaluate` body **after the optional Precision registration**, with a loaded model and IDs present in the training set. The current API rejects Precision because it has not been registered:

```json
{
  "metrics": ["Precision(k=[2, 10])"],
  "data": [["u", "b", 5]],
  "rating_threshold": 4.0
}
```

```powershell
python -m pytest tests/metrics/test_precision.py -q
python -m pytest tests/metrics tests/eval_methods tests/experiment tests/serving -q
```
