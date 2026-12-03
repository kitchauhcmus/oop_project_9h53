# Evaluation Methods

The evaluation-method layer prepares train, test, and optional validation datasets, fits a recommender, and computes metrics. It supports random, chronological, and predefined splits, plus basket and next-item evaluation.

## What this layer contains

```text
recsys/eval_methods/
├── __init__.py                 # Public evaluation-method exports
├── base_method.py              # Dataset preparation and evaluation helpers
├── ratio_split.py              # Random interaction splitting
├── timestamp_split.py          # Global chronological splitting
├── next_item_evaluation.py     # Predict each held-out item from earlier interactions
├── next_basket_evaluation.py   # Predict the last basket from earlier baskets
├── within_basket_evaluation.py # Predict hidden items in a partial basket
└── _context_ranking.py         # Shared ranking with interaction history
```

### `BaseMethod`

`BaseMethod` stores the evaluation configuration, random-number generator, ID mappings, and prepared datasets.

Its responsibilities are:

- build train, test, and optional validation datasets;
- validate split boundaries;
- keep internal IDs consistent without mutating training mappings;
- validate and normalize ranking and rating metrics;
- coordinate model fitting, evaluation, and timing;
- return aggregate and per-user results for one model.

`total_users` and `total_items` are properties returning the sizes of the evaluation mappings. With unknown entities retained, these totals can exceed the training dataset's counts.

`validate_size()` converts split sizes to counts. `_check_unique_pairs()` validates interaction rows, `_check_split_overlap()` checks interaction splits, and `_extract_timestamp()` parses timestamps. `TimestampSplit._resolve_cutoffs()` handles chronological boundaries.

### `RatioSplit`

`RatioSplit` inherits from `BaseMethod`. Its constructor validates the interactions and split sizes, initializes the shared evaluation state through `super().__init__()`, and calls `_split()` to prepare datasets immediately.

Creating a split prepares the data. Fitting starts when `evaluate()` is called.

### `TimestampSplit`

Use `TimestampSplit` with `(user, item, rating, timestamp)` rows. Pass `test_timestamp` and optionally `val_timestamp`, or pass `test_size` and `val_size` to choose global cutoffs from the sorted rows. Rows at a cutoff go into the later split, so ties may change the realized split sizes. `RatioSplit` and `TimestampSplit` accept ranking and rating metrics in the same run.

### `NextItemEvaluation`

Pass `UIRT` rows in the form `(user, item, rating, timestamp)`. The evaluator orders each user's interactions by timestamp and preserves input order for ties. It reserves the latest events for test, the preceding events for optional validation, and at least one event per user for training. The defaults are `test_size=0.2` and `val_size=0.0`. A fraction rounds up against each user's event count, and a whole number requests that many events per user. With `from_splits()`, provide train, validation, and test windows in chronological order for each user.

Each held-out event supplies one target regardless of its rating. For each prediction, the model sees the user's training history and earlier events in the current split. Test predictions also include the user's validation history. Repeated items stay in the sequence and can be predicted again. With the default `exclude_unknowns=True` on automatic splits, held-out events are filtered to training users and items, and the full training item catalog supplies the candidates. Set `exclude_unknowns=True` explicitly if you want the same filtering with predefined splits.

The evaluator calls `rank_next_item()` on sequential models such as FPMC and falls back to `rank()` for other models. It accepts ranking metrics and averages each metric across predictions for a user, then across users.

```python
from recsys.eval_methods import NextItemEvaluation
from recsys.metrics import NDCG, Recall
from recsys.models import FPMC

rows = [
    ("u1", "a", 5.0, 1),
    ("u1", "b", 4.0, 2),
    ("u1", "a", 5.0, 3),
    ("u1", "b", 4.0, 4),
]

evaluation = NextItemEvaluation(rows, test_size=1, val_size=1, seed=123)
test_result, validation_result = evaluation.evaluate(
    model=FPMC(n_epochs=2, random_state=123),
    metrics=[Recall(k=1), NDCG(k=1)],
)
print(test_result)
print(validation_result)
```

### `NextBasketEvaluation`

Use basket rows in `UBI`, `UBIT`, or `UBITJson` format. The default `split_by='basket'` holds out recent baskets per user and keeps at least one basket for training. `split_by='user'` assigns entire user histories to disjoint splits. Basket order follows timestamps when supplied and input order otherwise. Evaluation scores the last basket per user in the target split using the user's earlier baskets. It calls the model's `rank_basket()` when implemented and uses ordinary ranking as a fallback.

### `WithinBasketEvaluation`

Use the same split options as `NextBasketEvaluation`. The evaluator reveals the first half of the target basket as context, withholds the rest as ground truth, and removes the visible items from the candidates. It skips baskets with fewer than two items. It calls `rank_within_basket()` when implemented and supports the ordinary ranking fallback.

Both basket evaluators accept ranking metrics. With `exclude_unknowns=True` they filter held-out items against the training catalog. User-based splits keep held-out users so models that support new users can be evaluated.

### Evaluation helpers

- `ranking_eval()` constructs candidate items, calls the fitted model's `rank()`, and calculates each metric for each eligible user.
- `rating_eval()` compares the held-out ratings with the fitted model's `score()` predictions. It returns a score over all held-out ratings and individual user scores for each metric.

Dataset construction belongs to [Data](../data/README.md), scoring belongs to the model layer, and metric formulas belong to [Metrics](../metrics/README.md). [Experiment](../experiment/README.md) coordinates multiple models and exports their results.

## What problem this layer solves

A ranking score depends on more than the model: splitting, ID mappings, the positive threshold, candidate selection, and aggregation must also be consistent.

This layer provides one workflow so that:

- models can be evaluated against the same prepared datasets;
- a user or item keeps the same internal ID across splits;
- each evaluator checks that its splits follow the evaluation protocol;
- positive and negative candidates follow an explicit policy;
- multiple metric configurations use the same ranking output;
- test and validation results remain separate;
- callers receive both average scores and detailed per-user scores.

## How the layer works

The diagram shows the workflow for random and predefined rating-based splits.

```text
Raw interactions                       Predefined interaction splits
       │                                             │
       ▼                                             ▼
   RatioSplit                           BaseMethod.from_splits()
       ├── validate sizes and duplicates              │
       └── shuffle and split                         │
       │                                             │
       └──────────────────┬──────────────────────────┘
                          ▼
                  build_datasets()
                          ├── reject overlapping user-item pairs
                          ├── build training Dataset and ID mappings
                          └── build test/validation with mapping copies
                          │
                          ▼
                    evaluate(model, metrics)
                          ├── normalize metrics and reset evaluation state
                          ├── model.fit(train_set, val_set)
                          ├── eval(test_set) ──► test Result and timings
                          └── eval(val_set)  ──► optional validation Result
```

### Random splitting

`validate_size()` converts fractions or absolute interaction counts into `(train_size, val_size, test_size)`. `_split()` permutes interaction indexes using the configured generator, selects rows with `safe_indexing()`, and passes them to `build_datasets()`.

For 100 interactions, `test_size=0.2` and `val_size=0.1` produce 70 training, 20 test, and 10 validation interactions before unknown filtering. Fractions are rounded up independently. The split is interaction-based: it does not guarantee that every user or item appears in training.

The same integer seed reproduces the split when the input interactions and their order remain unchanged. UIRT timestamps are retained by the data layer; `RatioSplit` still shuffles randomly rather than splitting chronologically.

### Dataset construction and ID mappings

`build_datasets()` validates the split before filtering unknown entities. Rating-based splits reject pairs shared across splits. Next-item splits check chronological order and preserve repeated events. The method builds training mappings first, copies them into an evaluation namespace, and gives each evaluation dataset its own mapping copy. If unknown entities are retained, their IDs are added consistently after the training IDs.

An internal user ID from `0` to `train_set.num_users - 1` identifies a known training user. Larger IDs represent users added outside training. Items follow the same rule. These are internal indexes, not the original user or movie identifiers.

New datasets and mappings are assigned to the evaluation object only after every build succeeds. If rebuilding fails, the previously prepared datasets and mappings remain available. `Dataset.build()` handles duplicate interactions within an individual split; `RatioSplit` requires duplicate user-item pairs to be resolved before random splitting.

### Fitting and scoring

`evaluate()` fits a model, scores test data, optionally scores validation data, and adds execution times. It returns `(test_result, validation_result)`; the second value is `None` when validation is absent or disabled.

`eval()` scores an already fitted model. One call evaluates the target dataset supplied as `test_set`. The training and optional validation datasets provide context for candidate selection, item sequences, or basket history.

`_reset()` resets the evaluation generator and test-dataset state. It does not change the prepared split or reset model weights. Each model's `fit()` controls training behavior.

### Candidate selection and aggregation for rating-based ranking

For each user present in the target dataset:

1. Find target, training, and optional validation items whose ratings are at least `rating_threshold`.
2. Keep target positives as ground truth and remove training/validation positives from negative candidates.
3. Restrict to training user/item IDs when `exclude_unknowns=True`.
4. Rank all remaining candidates with `model.rank()`; no negative sampling is used.
5. Call each metric's `compute()` and store its score under the internal user ID.
6. Average user scores separately for each metric.

Low-rated training or validation items can remain negative candidates. An unobserved item used as a computational negative does not necessarily mean that the user dislikes it.

Users without eligible target positives are skipped. With no eligible users, evaluation emits a warning and returns `NaN` averages. An undefined score for an individual user can also propagate to its metric average.

`ranked_items` is ordered by predicted score. `predicted_scores` follows the original `candidate_items` order. AUC requires the latter alignment; Recall and NDCG use the ranked item IDs.

## OOP principles used

### Abstraction

Evaluation calls the model's `fit()` and `rank()` interfaces and each `RankingMetric.compute()` interface without knowing their algorithms. `RankingMetric` is an abstract base class; `BaseMethod` itself is a regular base class.

### Encapsulation

`BaseMethod` groups datasets, mappings, split configuration, and evaluation operations in one object. Callers prepare data through `RatioSplit`, `from_splits()`, or `build_datasets()` and obtain `Result` objects through evaluation. Public attributes remain accessible under Python's normal conventions.

### Inheritance

`RatioSplit` inherits dataset preparation, metric normalization, and scoring from `BaseMethod`. It adds random splitting and size validation instead of duplicating the common evaluation code.

### Polymorphism

The same evaluation loop can fit and rank with different compatible project models. The same metric loop can call AUC, NDCG, Recall, or another `RankingMetric` subclass through `compute()`.

### Composition

An evaluation method holds training, test, and optional validation `Dataset` objects. During execution it coordinates a supplied model, supplied metrics, and newly created `Result` objects.

### Separation of responsibilities

- The data layer parses interactions and builds dataset representations.
- The evaluation-method layer prepares splits, selects candidates, and aggregates scores.
- Models learn parameters and produce rankings.
- Metrics implement mathematical scoring rules.
- The experiment layer coordinates multi-model comparison and report export.

## Design patterns used

### Facade

`evaluate()` provides a single entry point for fitting, test scoring, optional validation scoring, timing, and result packaging. Callers can use this operation instead of coordinating those steps manually.

### Strategy

Model and metric objects supply interchangeable fitting, ranking, and scoring behavior. Evaluation delegates through their common interfaces while keeping its candidate-selection and aggregation workflow unchanged.

### Dependency Injection

Models and metrics are passed into evaluation rather than constructed as concrete algorithms inside `BaseMethod`. Tests can supply small compatible models to verify evaluation behavior independently.

### Pipeline / Orchestrator

The layer coordinates a sequence of specialized operations: dataset construction, metric normalization, fitting, candidate ranking, metric calculation, and result creation. `RatioSplit` reuses this sequence after preparing its random splits.

## Requirements

Install the runtime dependencies from the repository root:

```powershell
python -m pip install -r requirements.txt
```

The layer uses the project's own `Dataset`, models, and metrics. Cornac is not required to run this evaluation workflow.

## Basic usage

```python
from recsys.datasets import movielens
from recsys.eval_methods import RatioSplit
from recsys.metrics import AUC, NDCG, Recall
from recsys.models import PopularityRecommender

ratings = movielens.load_feedback()

evaluation = RatioSplit(
    data=ratings,
    test_size=0.2,
    val_size=0.1,
    rating_threshold=4.0,
    seed=123,
    exclude_unknowns=True,
)

test_result, validation_result = evaluation.evaluate(
    model=PopularityRecommender(),
    metrics=[AUC(), NDCG(k=10), Recall(k=10)],
    show_validation=True,
)

print(test_result)
if validation_result is not None:
    print(validation_result)
```

### Use predefined splits

Pass interaction rows, not already constructed `Dataset` objects:

```python
from recsys.eval_methods import BaseMethod

train_rows = [
    ("u1", "i1", 5.0),
    ("u1", "i2", 2.0),
    ("u2", "i2", 5.0),
    ("u2", "i3", 2.0),
    ("u3", "i3", 5.0),
    ("u3", "i1", 2.0),
]
test_rows = [
    ("u1", "i3", 5.0),
    ("u2", "i1", 4.0),
    ("u3", "i2", 5.0),
]

evaluation = BaseMethod.from_splits(
    train_data=train_rows,
    test_data=test_rows,
    rating_threshold=4.0,
    exclude_unknowns=True,
    seed=123,
)
```

Use `val_data=validation_rows` when a separate validation split is available. For multi-model runs and report export, pass the prepared method to [Experiment](../experiment/README.md).

## RatioSplit configuration

| Argument | Required | Default | Description |
| --- | --- | --- | --- |
| `data` | Yes | — | Non-empty sized collection of UIR or UIRT interactions |
| `test_size` | No | `0.2` | Test fraction below 1, or whole interaction count from 1 upward |
| `val_size` | No | `0.0` | Validation fraction or count; `None` also means no validation |
| `rating_threshold` | No | `1.0` | Minimum rating treated as positive |
| `seed` | No | `None` | Random-state configuration; use a fixed integer for a reproducible split |
| `exclude_unknowns` | No | `True` | Filter evaluation interactions containing unknown training users/items |
| `fmt` | No | `"UIR"` | `"UIR"` or `"UIRT"`; forwarded through `RatioSplit` keyword arguments |
| `show_validation` | No, on `evaluate()` | `True` | Score validation when a validation dataset exists |

`BaseMethod.from_splits()` defaults to `exclude_unknowns=False`, unlike `RatioSplit`. Set it explicitly when using predefined splits with the current models, which score known training entities.

Size rules:

- `0 <= size < 1` is a fraction, converted with `ceil(size * len(data))`.
- `size >= 1` is an absolute count and must be whole, such as `2` or `2.0`.
- Negative, non-finite, boolean, and fractional counts such as `1.5` are rejected.
- Training and test must each retain data; validation may be absent.
- An optional `data_size` must equal `len(data)`.
- Unknown filtering may reduce the final dataset sizes or leave no usable evaluation data.

## Accessing results

```python
print(test_result.model_name)
print(test_result.metric_avg_results)   # {metric name: average, plus timings}
print(test_result.metric_user_results)  # {metric name: {internal user ID: score}}
```

`ranking_eval()` and `rating_eval()` each return `(avg_results, user_results)`. Both lists have one entry per supplied metric, in the same order. Each entry in `user_results` maps internal user IDs to scores. `BaseMethod.eval()` converts these lists into name-keyed mappings inside a `Result`.

`organize_metrics()` expands configurations such as `NDCG([5, 10])`, removes repeated K values within that configuration, and sorts the resulting metrics by name. `evaluate()` calls it automatically. A direct `eval()` call takes a fitted model, a normalized `ranking_metrics` list, and an optional `rating_metrics` list. Basket and next-item evaluators require an empty rating list.

Test results include `Train (s)` and `Test (s)`. Validation results include `Time (s)`. JSON conversion and report files are handled by the experiment layer.

## Validation and error handling

The layer rejects:

- missing or empty interaction collections;
- invalid split fractions/counts or splits leaving no training/test interactions;
- duplicate user-item pairs before random splitting;
- user-item pairs shared between predefined rating-based splits;
- next-item splits with interactions that go backward in time for a user;
- missing prepared datasets when `evaluate()` is called;
- metric collections that are not lists of `RankingMetric` or `RatingMetric` objects;
- rating metrics supplied to a basket or next-item evaluator;
- unknown evaluation IDs outside the training range for regular interaction evaluation when filtering is disabled.

Dataset parsing/building, model fitting, and metric errors propagate to the caller. Invalid configuration is reported as an error; undefined metric values remain `NaN` rather than being replaced with a successful score of zero.

## Testing

Run the evaluation-method tests from the repository root:

```powershell
python -m pytest tests/eval_methods -v
```

The tests verify:

- split-size validation and complete, disjoint random splits;
- duplicate and overlapping user-item rejection;
- predefined splits and optional validation datasets;
- preservation of previous datasets after a failed rebuild;
- protection of training mappings from unknown evaluation IDs;
- chronological cutoffs, tied timestamps, and integration with the project's CSV reader;
- mixed ranking/rating results, metric validation, and basket ranking;
- chronological next-item history, repeated targets, and model compatibility;
- missing datasets and users without positive target items.

The complete repository suite can be run with:

```powershell
python -m pytest tests -q
```

## Cornac comparison scope

Using the same seed in two frameworks does not by itself guarantee the same split. For an external comparison, share the actual interaction splits and verify mappings, positive thresholds, candidate rules, and metric definitions. Reuse the prepared datasets across models and record the protocol in the experimental report.
