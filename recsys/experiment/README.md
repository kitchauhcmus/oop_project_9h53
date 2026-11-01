# Experiment Layer

The experiment layer coordinates fair evaluation of one or more recommendation models. It runs every model through the same evaluation method and metrics, prints a comparison table, and exports reproducible JSON and text reports.

## What this layer contains

```text
recsys/experiment/
├── __init__.py     # Public exports
├── experiment.py   # Experiment orchestration and report export
├── result.py       # Result objects and text-table formatting
└── README.md       # Architecture and usage documentation
```

### `Experiment`

`Experiment` is the layer's main public class. It stores an evaluation method, a collection of models, ranking metrics, validation-display configuration, and an optional output directory.

Its responsibilities are:

- validate model and metric collections before execution;
- run each model with the same evaluation configuration;
- collect test and optional validation results;
- print aligned model-comparison tables;
- serialize results and evaluation metadata to JSON;
- save the human-readable table to a text file.

`Experiment` does not split datasets, train algorithms directly, or calculate metric formulas. Those responsibilities belong to the evaluation, model, and metric layers.

### `Result`

`Result` represents the evaluation output for one model. It stores:

- the model name;
- average metric and timing values;
- detailed per-user metric values.

Its string representation produces a one-row comparison table.

### `ExperimentResult`

`ExperimentResult` is a list-like collection of `Result` objects. It can:

- render multiple models as one aligned table;
- convert results into JSON-compatible records;
- convert undefined values such as `NaN` into `None`, which becomes JSON `null`.

## What problem this layer solves

Evaluating recommendation models manually creates several consistency problems: models may receive different splits, metrics may be configured differently, outputs may use incompatible formats, and experimental metadata may be lost.

This layer provides one controlled workflow so that:

- every model uses the same train/test/validation datasets;
- every model is measured with the same ranking metrics;
- timing and scores are collected consistently;
- optional validation results remain separate from test results;
- results can be read by people and other programs;
- important settings such as the seed and rating threshold are saved with the results.

The result is a repeatable model-comparison pipeline rather than a collection of unrelated training scripts.

## How the layer works

```text
Evaluation method + models + metrics
                 │
                 ▼
        Experiment validation
                 │
                 ▼
       create result containers
                 │
                 ▼
     for each model, in list order
                 │
                 ├── eval_method.evaluate(model, metrics)
                 │      ├── fit model
                 │      ├── evaluate test set
                 │      └── evaluate validation set when enabled
                 │
                 └── append Result objects
                 │
                 ▼
      ExperimentResult comparison tables
                 │
                 ├── print table
                 ├── save JSON report
                 └── save text report
```

### Construction and validation

The constructor checks configuration before any model is trained:

- `models` must be a non-empty sized collection;
- every model must have a non-empty string `name`;
- every model must provide callable `fit()` and `rank()` methods;
- every metric must inherit from `RankingMetric`.

The validated collections are copied into lists so later changes to the caller's original collections do not change the experiment configuration.

### Execution

`run()` resets the experiment's result state and evaluates models sequentially. It calls the supplied evaluation method for each model with the same metric collection and `show_validation` setting.

The evaluation method is responsible for fitting each model and producing `(test_result, validation_result)`. The experiment layer only coordinates and stores those results.

Calling `run()` does not call `model.save()`. Model persistence remains an explicit responsibility of the caller, as demonstrated in `main.py`.

### Result export

After evaluation, `run()` creates two files with the same timestamp:

```text
evaluation-YYYY-MM-DD_HH-MM-SS-microseconds.json
evaluation-YYYY-MM-DD_HH-MM-SS-microseconds.txt
```

When `save_dir` is omitted, files are written to:

```text
data/experiment/
```

When `save_dir="output/demo"`, files are written to:

```text
output/demo/experiment/
```

The JSON exporter preserves full floating-point precision and uses strict JSON. Undefined metric values are stored as `null`, never non-standard `NaN` tokens.

## OOP principles used

### Abstraction

`Experiment` depends on behavioral contracts instead of algorithm details. It requires an evaluation object with `evaluate()` and models with common `name`, `fit()`, and `rank()` behavior. It does not know how MatrixFactorization, UserKNN, or Popularity calculate scores.

Metrics are accepted through the abstract `RankingMetric` type, allowing the experiment to treat AUC, NDCG, and Recall uniformly.

### Encapsulation

Experiment configuration and execution state are stored together in the `Experiment` object. Callers interact through `run()` and inspect `result`, `val_result`, and `output_file` instead of coordinating individual training and export steps.

`Result` encapsulates one model's aggregate and per-user values. `ExperimentResult` encapsulates multi-model formatting and JSON conversion, preventing serialization rules from spreading through the evaluation code.

### Inheritance

`ExperimentResult` inherits from `list`, so it supports normal ordered collection operations while adding domain-specific `to_records()` and table-formatting behavior.

Ranking metrics passed into the layer inherit from `RankingMetric`. This allows validation through the shared base type.

### Polymorphism

Different recommender subclasses can be placed in the same `models` list and processed through the same loop. Each model supplies its own fitting and ranking behavior behind the common interface.

Different metric subclasses are also processed uniformly. The concrete metric decides how a ranking is scored while the experiment workflow remains unchanged.

### Composition

An `Experiment` is composed from:

- one evaluation method;
- one or more model objects;
- one or more ranking metrics;
- `Result` and `ExperimentResult` output objects;
- an optional output-path configuration.

The layer reuses these objects instead of inheriting from or duplicating their implementations.

### Separation of responsibilities

- Models learn parameters and produce scores.
- Evaluation methods own datasets, fitting, timing, and metric execution.
- Metrics calculate ranking quality.
- The experiment layer coordinates comparison and report export.
- The serving layer exposes trained models through HTTP.

## Design patterns used

### Facade

`Experiment.run()` is a facade for the complete comparison workflow. A caller provides an evaluation method, models, and metrics, then makes one call instead of manually training, timing, evaluating, formatting, and exporting every model.

### Strategy

Models are interchangeable recommendation strategies. Metrics are interchangeable scoring strategies. The evaluation method is an interchangeable evaluation strategy. Constructor composition selects these strategies without changing `Experiment.run()`.

### Dependency Injection

The constructor receives the evaluation method, model objects, and metric objects from the caller. `Experiment` does not construct concrete algorithms internally. This makes the class configurable and allows tests to supply lightweight mock objects.

### Pipeline / Orchestrator

`run()` implements a fixed orchestration pipeline: validate configuration, evaluate models, collect results, render tables, and export files. Each stage delegates specialized work to the appropriate object.

### Data Transfer Object

`Result` acts as a data-transfer object between the evaluation and reporting layers. It carries model identity, aggregate scores, and per-user scores without implementing recommendation logic.

### Adapter / Serializer

`ExperimentResult.to_records()` adapts internal NumPy/Python numerical results into strict JSON-compatible dictionaries. It also normalizes undefined numerical values to `None`.

## Basic usage

This is the same experiment workflow used by the repository's `main.py`:

```python
from recsys.datasets import movielens
from recsys.eval_methods import RatioSplit
from recsys.experiment import Experiment
from recsys.metrics import AUC, NDCG, Recall
from recsys.models import MatrixFactorization
from recsys.models import PopularityRecommender
from recsys.models import UserKNNRecommender

ratings = movielens.load_feedback()

evaluation = RatioSplit(
    data=ratings,
    test_size=0.2,
    rating_threshold=4.0,
    seed=123,
)

models = [
    MatrixFactorization(k_factors=10, n_epochs=100, random_state=42),
    PopularityRecommender(),
    UserKNNRecommender(k_neighbors=10),
]

metrics = [Recall(k=10), NDCG(k=10), AUC()]

experiment = Experiment(
    eval_method=evaluation,
    models=models,
    metrics=metrics,
)
results = experiment.run()

print(experiment.output_file)

for model in models:
    model.save()
```

Run the repository workflow directly:

```powershell
python main.py
```

## Configuration

```python
Experiment(
    eval_method=evaluation,
    models=models,
    metrics=metrics,
    show_validation=True,
    save_dir=None,
)
```

| Argument | Required | Default | Description |
| --- | --- | --- | --- |
| `eval_method` | Yes | — | Prepared evaluation method such as `RatioSplit` or `BaseMethod.from_splits()` |
| `models` | Yes | — | Non-empty collection of compatible named models |
| `metrics` | Yes | — | Collection of `RankingMetric` objects |
| `show_validation` | No | `True` | Calculate and export validation results when a validation dataset exists |
| `save_dir` | No | Project `data/` directory | Parent directory under which the `experiment/` output folder is created |

`show_validation=True` has no effect when the evaluation method has no validation dataset.

## Accessing results

`run()` returns the test `ExperimentResult` and also stores it on the experiment:

```python
results = experiment.run()

for result in results:
    print(result.model_name)
    print(result.metric_avg_results)
    print(result.metric_user_results)
```

Validation results are available separately:

```python
if experiment.val_result is not None:
    for result in experiment.val_result:
        print(result.model_name, result.metric_avg_results)
```

The generated JSON path is available after execution:

```python
print(experiment.output_file)
print(experiment.output_file.with_suffix(".txt"))
```

## JSON report schema

Example report:

```json
{
  "schema_version": 1,
  "evaluation_method": "RatioSplit",
  "rating_threshold": 4.0,
  "exclude_unknowns": true,
  "seed": 123,
  "undefined_value": null,
  "test": [
    {
      "model": "PopularityRecommender",
      "metrics": {
        "AUC": 0.71,
        "NDCG@10": 0.42,
        "Recall@10": 0.36,
        "Train (s)": 0.01,
        "Test (s)": 0.12
      }
    }
  ],
  "validation": []
}
```

The report intentionally contains aggregate values rather than potentially large per-user dictionaries. Detailed per-user values remain available through each in-memory `Result.metric_user_results`.

## Validation and error handling

The layer rejects:

- a missing or unsized model collection;
- an empty model collection;
- models without a non-empty name;
- models without callable `fit()` and `rank()` methods;
- a missing or unsized metric collection;
- metric objects that do not inherit from `RankingMetric`.

Errors raised during fitting, evaluation, or file writing are allowed to propagate so the caller receives the original failure instead of a misleading partial success. The output directory is created recursively before writing files.

## Testing

Run the experiment-layer tests from the repository root:

```powershell
python -m pytest tests/experiment -v
```

The tests verify:

- execution with `RatioSplit` and `BaseMethod.from_splits()`;
- integration with all three project models;
- common metrics and optional validation results;
- invalid models and metrics before training begins;
- unknown-entity behavior from the evaluation layer;
- output-directory creation;
- JSON and text report creation;
- Python and NumPy integer seeds;
- full-precision metric export;
- conversion of undefined values to JSON `null`;
- confirmation that experiments do not save models implicitly.

The complete repository suite can be run with:

```powershell
python -m pytest tests -q
```

## Cornac comparison scope

This layer compares project models that follow the project's evaluation contract. It does not automatically run a Cornac model or guarantee identical candidate-selection behavior across external frameworks.

For a formal Cornac benchmark, use the same raw interactions, split, seed, positive-rating threshold, candidate-item rules, and metric definitions. Save the resulting comparison in the experimental report rather than treating library compatibility as proof of equivalent evaluation.
