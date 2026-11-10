# Extending RecSys

These guides explain how to add datasets, metrics, and models using the following workflow:

1. Create a Python file containing a new class that inherits from an appropriate existing class.
2. Implement the required methods and define how missing or invalid data is handled.
3. Import the class or loader module in the corresponding package's `__init__.py`; update `__all__` when the package defines it.
4. Write tests for normal behavior, edge cases, exception handling, and integration.
5. Run the new component's tests, followed by related test groups and the full suite when all dependencies are available.

## Choose a guide

| Component | Existing base class | Example location | Guide |
| --- | --- | --- | --- |
| Netflix Prize | `recsys.data.Dataset`, existing `Reader` | `recsys/datasets/netflix.py` | [Add a dataset](add-dataset.md) |
| Precision@K | `recsys.metrics.RankingMetric` | `recsys/metrics/precision.py` | [Add a metric](add-metric.md) |
| GlobalAvg baseline, also available in Cornac | `recsys.models.BaseRecommender` | `recsys/models/global_avg.py` | [Add a model](add-model.md) |

The examples are **implemented and publicly exported** as `netflix.load_feedback()`, `NetflixPrizeDataset`, `Precision`, and `GlobalAvgRecommender`, with tests for each component and their integration. The guides explain files, inheritance, exports, and tests. Runnable examples use synthetic Netflix-shaped records; required tests do not download datasets or require Cornac.

`Dataset` is a concrete class, not an abstract base class (ABC). The repository does not define a `BaseDatasetLoader`; MovieLens and Netflix expose loader functions. Netflix delegates CSV parsing to the existing `recsys.data.Reader`. An optional thin subclass calls `Dataset.build()` to illustrate inheritance without duplicating parsing or ID mapping.

The dataset guide uses [Netflix Prize on Kaggle](https://www.kaggle.com/netflix-inc/netflix-prize-data/) and follows [Cornac's Netflix loader interface](https://github.com/PreferredAI/cornac/blob/master/cornac/datasets/netflix.py). It explains converting Kaggle's movie blocks to CSV and loading via `netflix.load_feedback(path=...)`. Remote variants are `small` (the example's default) and `original`; the mirror returned HTTP 403 during verification, so required examples use local files. Reader loads the selected CSV into memory. GlobalAvg follows the [Cornac baseline](https://cornac.readthedocs.io/en/latest/api_ref/models.html#module-cornac.models.global_avg); it predicts the global training-rating mean and does not personalize rankings.

## Documentation structure

```text
recsys/docs/
├── README.md
├── add-dataset.md
├── add-metric.md
└── add-model.md
```

Export the class from its own package, for example, `from recsys.models import GlobalAvgRecommender`. The current `recsys/__init__.py` does not re-export every class, so no import needs to be added there for this usage. Adding a name to `__all__` must be accompanied by an actual import statement.

## Error handling and tests

Choose exceptions according to the layer handling the input. Assert the specific exception type with `pytest.raises(...)`. Avoid `except Exception: pass` or treating invalid input as a successful result.

| Layer / scenario | Existing behavior or behavior to define |
| --- | --- |
| Reader: missing columns, invalid IDs or ratings | `DataFormatError`, including information about the offending line |
| Nonexistent path | `FileNotFoundError` |
| Dataset: empty data or non-finite ratings | `ValueError` |
| Dataset: duplicate pairs | Keep the first row and issue a warning; `RatioSplit` rejects duplicates before splitting |
| Evaluation: unknown IDs when filtering is disabled | `EvaluationDataError`, also catchable as `DataError` or `ValueError` |
| Model: training set is `None`, structurally invalid, or empty | `DataError` through `BaseRecommender.fit()` |
| Model: prediction before fitting | `ModelNotFittedError` |
| Model: unknown user or item | `UnknownEntityError` |
| Model: invalid model-specific parameters | `InvalidParameterError` |
| Metric: invalid K | `ValueError` through `RankingMetric.__init__()` |
| Metric: missing required arguments | `TypeError` from Python's call interface |
| Metric: insufficient data to define the metric | Explicitly define whether to return `NaN`, return another meaningful value, or raise an exception, then test that behavior |

For example, `Dataset.build([])` fails before a model receives the data. To test how a model handles an empty training set, use a dataset-like object with empty interaction arrays, as shown in the model guide.

All project-defined exceptions inherit from `RecSysException`. `DataFormatError` also retains compatibility with `RecommendationError` and `ValueError`. HTTP status codes belong to the serving layer: input errors are distinct from unexpected failures during model or metric execution.

## Run the tests

From the repository root, with your Python environment activated:

```powershell
python -m pip install -r requirements.txt -r requirements-test.txt

# Run the implemented examples' tests:
python -m pytest tests/datasets/test_netflix.py -q
python -m pytest tests/metrics/test_precision.py -q
python -m pytest tests/models/test_global_avg.py -q

# Run related test groups and the full suite:
python -m pytest tests/data tests/datasets tests/metrics tests/models tests/eval_methods tests/experiment -q
python -m pytest tests -q
```

Before finishing, verify that the class can be imported from its public package, that small examples match hand-calculated results, that missing data follows the defined behavior, and that the class works with `BaseMethod`/`Experiment` where applicable.
