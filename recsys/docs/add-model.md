# Add a Recommendation Model: GlobalAvg

[Back to the index](README.md)

This example implements the [Cornac GlobalAvg baseline](https://cornac.readthedocs.io/en/latest/api_ref/models.html#module-cornac.models.global_avg) as `GlobalAvgRecommender`, using this repository's model interface. It computes the mean rating across the training set and uses that value for every known user-item pair.

```text
mean = sum(training_ratings) / number_of_training_interactions
score(user, item) = mean
```

This is a lightweight model: it needs no SGD, epochs, random seed, or similarity matrix. Computing the mean takes linear time in the number of interactions. It provides no personalization, and all items receive tied scores, making it useful as an extension example and a sanity-check baseline rather than a strong ranking model. Equal prediction scores do not imply identical Top-K results across libraries because tie handling may differ.

## 1. Create a Python File with a BaseRecommender Subclass

Implementation: [global_avg.py](../models/global_avg.py).

```python
"""A global-rating-average baseline, also available as Cornac GlobalAvg."""

import numpy as np

from .base import BaseRecommender
from ..exceptions import DataError


class GlobalAvgRecommender(BaseRecommender):
    """Predict the training-rating mean for every known user-item pair."""

    def __init__(self, name="GlobalAvgRecommender"):
        super().__init__(name=name)
        self._mean = 0.0

    def _fit_internal(self, train_set):
        _, _, ratings = self._extract_triplets(train_set)
        if ratings.ndim != 1 or not np.isfinite(ratings).all():
            raise DataError("ratings must be a finite one-dimensional array")
        self._mean = float(np.mean(ratings, dtype=np.float64))

    def _score_all_items(self, inner_uid):
        return np.full(self._train_set.num_items, self._mean, dtype=float)
```

| Method | Responsibility |
| --- | --- |
| `_fit_internal(train_set)` | Recompute the training-rating mean; reject invalid dimensions or NaN/Inf ratings with `DataError` |
| `_score_all_items(inner_uid)` | Return a one-dimensional vector in internal-item-ID order, with one entry per item, each equal to the learned mean |

The parent class supplies `fit`, `score`, `rank`, `predict`, `recommend`, `save`, `load`, and state/ID validation. `GlobalAvgRecommender` still requires known users and items even though its formula does not depend on their IDs.

If internal training fails during a refit, the parent clears the fitted flag. Predictions then raise `ModelNotFittedError` until another fit completes successfully, preventing use of partially updated parameters.

`fit()` accepts `val_set` but does not currently pass it to `_fit_internal()`. GlobalAvg needs neither validation nor early stopping; models that do need them require an appropriate extension to this mechanism.

## 2. Export through __init__.py

Add the following to `recsys/models/__init__.py`, preserving existing exports:

```python
from .global_avg import GlobalAvgRecommender

__all__ += ["GlobalAvgRecommender"]
```

You can then import the class from `recsys.models`, add an instance to Experiment's `models` list, and use the serving layer's model-loading mechanism. No changes to Experiment's algorithm are required.

## 3. Try Prediction, Ranking, and Save/Load

```python
import numpy as np
from recsys.data import Dataset
from recsys.models import GlobalAvgRecommender

train = Dataset.from_uir([
    ("u1", "i1", 5), ("u1", "i2", 1),
    ("u2", "i1", 3), ("u2", "i3", 4),
])
model = GlobalAvgRecommender().fit(train)
np.testing.assert_allclose(model.score(0), [3.25, 3.25, 3.25])
assert model.predict("u1", "i3") == 3.25
assert model.recommend("u1", top_k=10, remove_seen=True) == [("i3", 3.25)]
ranked, scores = model.rank(0, item_indices=[2,0])
assert set(ranked) == {0,2}
np.testing.assert_allclose(scores, [3.25, 3.25])

saved_path = model.save("data/examples/global-avg")
restored = GlobalAvgRecommender.load(saved_path)
np.testing.assert_allclose(restored.score(0), model.score(0))
```

`ranked` contains ranked item IDs; `scores` follows the input candidate order. Since GlobalAvg gives all candidates equal scores, the test checks the candidate set and scores without depending on tie order. For a model with distinct scores, also verify ranking order and score-array alignment.

The [dataset guide](add-dataset.md#4-try-a-small-file-and-run-experiment) demonstrates the Netflix → BaseMethod → GlobalAvg → Precision → Experiment workflow.

## 4. Test Predictions, Missing Data, and Exception Handling

```python
import numpy as np
import pytest
from recsys.data import Dataset
from recsys.exceptions import DataError, ModelNotFittedError, UnknownEntityError
from recsys.models import GlobalAvgRecommender

def test_mean_and_refit():
    first = Dataset.from_uir([("u", "a", 5), ("v", "b", 3)])
    second = Dataset.from_uir([("x", "p", 1), ("y", "q", 3)])
    model = GlobalAvgRecommender().fit(first)
    np.testing.assert_allclose(model.score(0), [4,4])
    model.fit(second)
    np.testing.assert_allclose(model.score(0), [2,2])
    with pytest.raises(UnknownEntityError):
        model.recommend("u")

def test_missing_training_data():
    with pytest.raises(DataError):
        GlobalAvgRecommender().fit(None)
    with pytest.raises(ModelNotFittedError):
        GlobalAvgRecommender().score(0)
```

Complete tests: [test_global_avg.py](../../tests/models/test_global_avg.py).

| Scenario | Expected behavior |
| --- | --- |
| Small example | Match the hand-calculated mean and give every user the same scores |
| Prediction before fitting | `ModelNotFittedError` |
| Training set is `None`, structurally invalid, or empty | `DataError` through the parent-class interface |
| Training ratings contain NaN/Inf or have invalid dimensions | `DataError` from the new class |
| Unknown user/item or internal index out of range | `UnknownEntityError` |
| Invalid recommendation K | `InvalidParameterError` |
| K exceeds the number of unseen items | Return only the remaining items |
| Caller modifies the returned score vector | Subsequent predictions remain unchanged |
| Refit | Recompute the mean and use the new ID mappings |
| Save/load | Restore the class, mappings, and predictions |
| Integration | Run through Experiment and serving with a saved model |

To test empty training data, create a dataset-like object with empty interaction arrays as shown in the complete tests: `Dataset.build([])` already fails before the model receives data. For a stochastic model, add a seed and reproducibility tests. For a model that uses features, test missing features, invalid dimensions, and mismatched IDs.

```powershell
python -m pytest tests/models/test_global_avg.py -q
python -m pytest tests/models tests/eval_methods tests/experiment tests/serving -q
```

Neither the example nor the required tests need Cornac installed. If you compare against Cornac, use the separate benchmark environment and compare **prediction scores** on the same interactions and mappings without assuming identical Top-K tie ordering. Exporting a class does not automatically add the model to the runner or replace the pinned benchmark results.
