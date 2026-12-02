# Ranking and Rating Metrics

The metric layer measures ranking quality with AUC, NDCG@K, Recall@K, and Precision@K, and rating prediction error with MAE, MSE, and RMSE. The evaluation method supplies the predictions and decides how to aggregate the results.

## What this layer contains

```text
recsys/metrics/
├── __init__.py   # Public metric exports
├── ranking.py    # RankingMetric, AUC, NDCG, and Recall
├── precision.py  # Precision@K extension example
├── rating.py     # RatingMetric, MAE, MSE, and RMSE
└── README.md     # Architecture, scoring rules, and usage documentation
```

### `RankingMetric`

`RankingMetric` is an abstract base class defining `compute()` and shared metric configuration:

- `type`: the value `"ranking"`;
- `name`: the label used in evaluation results;
- `k`: the ranking cutoff, or `-1` for the complete ranking;
- `higher_better`: whether larger scores indicate better quality.

Its constructor validates K immediately. Concrete subclasses implement the scoring formula; the abstract base class cannot be instantiated directly.

### `Recall`

`Recall.compute()` measures the fraction of ground-truth positive items found in the predicted Top-K. It uses positive item IDs and ranked item IDs.

### `NDCG`

`NDCG.compute()` measures whether positive items appear near the beginning of the ranking. It divides discounted cumulative gain by the gain of an ideal ordering. `dcg_score()` is a static helper used for both the predicted and ideal rankings.

### `Precision`

`Precision.compute()` divides the number of positive items in Top-K by K, even when fewer recommendations are available. K=-1 uses the complete ranking length; an empty complete ranking returns NaN. The [extension guide](../docs/add-metric.md) covers exports, boundary cases, and tests.

### `AUC`

`AUC.compute()` compares predicted scores for positive-negative item pairs across all candidates. Each pair with a higher positive score counts as one. Ties count as zero by default. Use `AUC(tie_weight=0.5)` for half credit on ties.

### `RatingMetric`, `MAE`, `MSE`, and `RMSE`

`RatingMetric.compute()` takes one-dimensional arrays of observed and predicted ratings in matching order. `MAE` averages the absolute errors, `MSE` averages the squared errors, and `RMSE` takes the square root of MSE. All three accept optional `weights` and set `higher_better=False`. In a `RatioSplit` or `TimestampSplit` experiment, pass rating and ranking metrics in the same list, for example `[Recall(k=10), MAE(), MSE(), RMSE()]`.

Metric constructors create configuration; they do not calculate evaluation results. Dataset preparation, positive-item selection, and user averaging belong to [Evaluation Methods](../eval_methods/README.md). [Experiment](../experiment/README.md) collects model results and exports reports.

## What problem this layer solves

Recommendation quality has several aspects: retrieving relevant items, placing them near the top, and separating positives from negatives. Mixing these formulas into model or API code makes comparison and extension difficult.

This layer provides reusable scoring objects so that:

- models can be compared with the same mathematical definitions;
- callers select different measures through one `compute()` interface;
- ranking cutoffs are validated consistently;
- metric formulas remain independent of fitting, splitting, and HTTP handling;
- new ranking metrics can be added through the shared base class;
- undefined scores remain distinguishable from valid scores of zero.

## How the layer works

```text
Metric configuration: AUC(), NDCG(k=10), Recall(k=10)
                          │
                          ▼
             RankingMetric validates K
                          │
                          ▼
       BaseMethod.organize_metrics() expands multiple K values
                          │
                          ▼
             ranking_eval() handles each user
                          ├── selects positive/negative item IDs
                          └── obtains ranked items and candidate scores
                          │
                          ▼
                  metric.compute(...)
                          ├── Recall: fraction retrieved in Top-K
                          ├── NDCG: position-discounted relevance
                          └── AUC: positive-negative score comparisons
                          │
                          ▼
             one scalar score per metric per user
                          │
                          ▼
        evaluation aggregates users and creates Result objects
```

### Ground truth and prediction inputs

For interaction rankings, the evaluation method defines positives using `rating >= rating_threshold`. Basket ranking uses the items in the target basket as positives. NDCG uses binary relevance in both cases.

| Input | Meaning | Used by |
| --- | --- | --- |
| `gt_pos` | IDs of ground-truth positive items for one user | All ranking metrics |
| `pd_rank` | Predicted item IDs, ordered from highest to lowest score | Recall, NDCG, and Precision |
| `item_indices` | Candidate item IDs in the scoring order | AUC |
| `pd_scores` | Scores in exactly the same order as `item_indices` | AUC |
| `gt_neg` | Optional negative item IDs; omitted means candidates outside `gt_pos` | AUC |

The `pd_scores` array follows candidate order, not sorted ranking order. Pass aligned NumPy arrays for `item_indices` and `pd_scores` when computing AUC.

Items treated as computational negatives are not necessarily items the user actually dislikes. Candidate selection is defined by the evaluation protocol.

### Per-user calculation and aggregation

For ranking metrics, the evaluation method stores scores per user and computes their mean. For rating metrics, it computes per-user scores and applies the same metric to all held-out ratings for the aggregate. For example, aggregate RMSE is the square root of the overall mean squared error.

The evaluation loop skips users without eligible target positives. If no users can be scored, it warns and returns undefined averages. An undefined score for a scored user can propagate into the mean.

## OOP principles used

### Abstraction

`RankingMetric` inherits from `ABC`, and `compute()` is marked with `@abstractmethod`. Callers depend on a shared scoring contract while concrete classes supply different formulas.

### Encapsulation

Each metric object keeps its name, cutoff, and score-direction metadata together with its scoring behavior. Constructor validation centralizes K rules before evaluation starts. These attributes are public under Python's normal conventions.

### Inheritance

`AUC`, `NDCG`, and `Recall` inherit shared configuration and validation from `RankingMetric`. Their constructors call `super().__init__()` and establish their result names.

### Polymorphism

Evaluation calls `metric.compute(...)` for every metric in the same loop. Recall/NDCG use ranked IDs, while AUC uses candidate scores. Their `**kwargs` parameters accept additional evaluation inputs so the caller can use the common invocation shape.

### Composition

An evaluation or experiment receives a collection of metric objects. It combines those objects with a model and datasets instead of embedding metric formulas into the model implementation.

### Separation of responsibilities

- Models generate rankings and prediction scores.
- Evaluation methods define ground truth, candidates, and aggregation.
- Metrics calculate ranking quality or rating prediction error from the supplied data.
- Result and experiment objects package, display, and export the scores.

## Design patterns used

### Strategy

Each metric object is an interchangeable scoring strategy implementing `RankingMetric.compute()`. The evaluation loop can add or replace strategies without changing its fitting or ranking workflow.

### Dependency Injection

Callers construct metric objects and pass them to the evaluation method or experiment. This allows the requested measures and cutoffs to be configured independently of model code.

## Requirements

Install the runtime dependencies from the repository root:

```powershell
python -m pip install -r requirements.txt
```

The metric implementations use NumPy and Python's standard library. Cornac is not required to calculate these project metrics.

## Basic usage

The following example uses item IDs `0, 1, 2, 3, 4` for A, B, C, D, E. Positives are A, C, E; negatives are B, D. Scores decrease without ties:

```python
import numpy as np

from recsys.metrics import AUC, NDCG, Recall

inputs = {
    "gt_pos": np.array([0, 2, 4]),
    "gt_neg": np.array([1, 3]),
    "pd_rank": np.array([0, 1, 2, 3, 4]),
    "item_indices": np.array([0, 1, 2, 3, 4]),
    "pd_scores": np.array([5.0, 4.0, 3.0, 2.0, 1.0]),
}

for metric in [Recall(k=3), NDCG(k=3), AUC()]:
    score = metric.compute(**inputs)
    print(f"{metric.name}: {score:.4f}")
```

Output:

```text
Recall@3: 0.6667
NDCG@3: 0.7039
AUC: 0.5000
```

## Scoring rules and worked example

| Metric | Calculation | Meaning |
| --- | --- | --- |
| Recall@K | Positives in Top-K / total ground-truth positives | How many relevant items were retrieved |
| NDCG@K | DCG / IDCG, with position discounts | How highly relevant items were ranked |
| AUC | Strictly winning positive-negative pairs / all comparable pairs | How well positives score above negatives |

### Recall@K

For positive set `P` and predicted Top-K `L`:

```text
Recall@K = |P intersect L| / |P|
```

In the example, Top-3 is A, B, C. Two of the three positives are retrieved:

```text
Recall@3 = 2 / 3 ≈ 0.6667
```

Recall measures retrieval coverage of a user's positives. It does not distinguish positions within the selected Top-K.

### NDCG@K

Positions start at 1. Each positive contributes `1 / log2(position + 1)` within Top-K; each non-positive contributes zero. IDCG places the positives first, using up to K positions.

In the example, A is at position 1 and C at position 3:

```text
DCG@3  = 1 / log2(2) + 1 / log2(4) = 1.5
IDCG@3 = 1 + 1 / log2(3) + 1 / log2(4) ≈ 2.1309
NDCG@3 = 1.5 / 2.1309 ≈ 0.7039
```

NDCG rewards putting positives near the top. `dcg_score()` calculates discounted gain; `compute()` calculates both actual and ideal gain, then divides them.

### AUC

AUC uses all supplied positive and negative candidate scores, regardless of K:

```text
AUC = (count(score(positive) > score(negative)) + tie_weight × count(tied pairs))
      / (number of positives × number of negatives)
```

The example has `3 × 2 = 6` pairs. A outranks B and D, and C outranks D, giving three winning pairs:

```text
AUC = 3 / 6 = 0.5
```

With one equal-score positive-negative pair, `AUC()` returns `0.0` and `AUC(tie_weight=0.5)` returns `0.5`. `tie_weight` must be between 0 and 1 inclusive.

For valid rankings without duplicate item IDs, the three measures are between 0 and 1, and higher is better. An undefined score is different from a valid zero.

## Configuration

```python
from recsys.metrics import AUC, MAE, MSE, NDCG, Precision, Recall, RMSE

metrics = [AUC(), NDCG(k=10), Recall(k=10), Precision(k=10), MAE(), MSE(), RMSE()]
```

| Constructor | Default | Description |
| --- | --- | --- |
| `Recall(k=-1)` | Full ranking | Recall over Top-K, or all ranked items with `k=-1` |
| `NDCG(k=-1)` | Full ranking | NDCG over Top-K, or all ranked items with `k=-1` |
| `Precision(k=-1)` | Full ranking | Precision over Top-K, or all ranked items with `k=-1` |
| `AUC(tie_weight=0.0)` | All supplied candidates | Pairwise score comparison with an optional tie weight |
| `MAE()`, `MSE()`, `RMSE()` | All supplied ratings | Error over corresponding true and predicted ratings |

Ranking metrics set `higher_better=True`. Recall, NDCG, and Precision include K in their names, including `-1` for the full ranking. AUC with a nonzero tie weight includes the weight in its result name.

### Multiple K values

Recall and NDCG accept a non-empty list, tuple, or one-dimensional NumPy array of valid cutoffs. Normalize these configurations before calling `compute()`:

```python
from recsys.eval_methods import BaseMethod
from recsys.metrics import AUC, NDCG, Recall

metrics = [AUC(), Recall(k=[5, 10]), NDCG(k=[5, 10])]
ranking_metrics = BaseMethod.organize_metrics(metrics)

print([metric.name for metric in ranking_metrics])
```

`organize_metrics()` creates one metric object per distinct K within each configuration and sorts the objects by name. `BaseMethod.evaluate()` performs this normalization automatically. Each Recall/NDCG `compute()` call evaluates a single cutoff; it does not return a vector of scores for a list of K values.

## Validation and error handling

K must be a positive Python/NumPy integer or `-1`. Lists of K must be non-empty and one-dimensional. Boolean values, floats such as `10.0`, strings, zero, and integers below `-1` are rejected with `ValueError` during construction.

`compute()` expects compatible item-ID collections and correctly aligned prediction arrays. It does not perform comprehensive validation of every malformed input.

Undefined cases:

- Recall and NDCG can return `NaN` and emit NumPy warnings when there are no ground-truth positives.
- AUC explicitly returns `NaN` if no positive or no negative candidate scores remain.
- Empty rankings with non-empty positives can produce a valid Recall/NDCG score of zero.

The experiment exporter and serving layer convert undefined scores to JSON `null`. That conversion is separate from metric calculation.

## Testing

Run the metric tests from the repository root:

```powershell
python -m pytest tests/metrics -v
```

The tests verify:

- the abstract scoring contract;
- valid and invalid K configurations;
- DCG and NDCG calculations;
- Recall at different cutoffs;
- AUC with aligned candidate scores;
- AUC with both tie conventions or no comparable positive-negative pairs;
- MAE, MSE, and RMSE on aligned rating arrays.

The complete repository suite can be run with:

```powershell
python -m pytest tests -q
```

## Cornac comparison scope

When comparing libraries, align the ground truth, candidates, cutoffs, tie weight, and aggregation. Record the selected AUC tie weight in the report.
