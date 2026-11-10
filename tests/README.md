# Test Suite

This directory contains the unit and integration tests for the recommendation system. The suite uses `pytest` and verifies every project layer, from reading interaction data to serving recommendations through FastAPI.

## Setup

Install the project and test dependencies from the repository root:

```powershell
python -m pip install -r requirements.txt
python -m pip install -r requirements-test.txt
```

## Run the tests

Run the complete suite:

```powershell
python -m pytest tests -q
```

Show individual test names:

```powershell
python -m pytest tests -v
```

Stop at the first failure and display a short traceback:

```powershell
python -m pytest tests -x --tb=short
```

Run one project area:

```powershell
python -m pytest tests/data -v
python -m pytest tests/datasets -v
python -m pytest tests/eval_methods -v
python -m pytest tests/experiment -v
python -m pytest tests/metrics -v
python -m pytest tests/models -v
python -m pytest tests/serving -v
python -m pytest tests/utils -v
```

Run the command above to check your checkout and environment. The suite includes regression tests for failed-refit recovery as well as the dataset, metric, model, and serving contracts described below.

## Structure

```text
tests/
├── data/
│   ├── conftest.py              # Shared invalid-interaction fixture
│   ├── test_dataset.py          # Dataset construction and persistence
│   └── test_reader.py           # Delimited-file parsing and validation
├── datasets/
│   ├── test_movielens_loaders.py # MovieLens variants and metadata loading
│   └── test_netflix.py           # Reader reuse, local CSV, cache, and exceptions
├── eval_methods/
│   ├── test_base_method.py      # Dataset maps and evaluation workflow
│   ├── test_data_integration.py # Reader-to-evaluation integration
│   └── test_ratio_split.py      # Split sizes, reproducibility, and validation
├── experiment/
│   ├── test_evaluation_contract.py
│   ├── test_experiment.py
│   ├── test_model_integration.py
│   └── test_result_export.py
├── fixtures/
│   ├── data.txt                 # Small valid interaction dataset
│   └── invalid_ratings.csv      # Named valid and malformed rows
├── metrics/
│   ├── test_ranking.py          # AUC, NDCG, and Recall
│   └── test_precision.py        # Precision@K and boundary cases
├── models/
│   ├── test_error_handling.py   # Required invalid and pre-training cases
│   ├── test_models.py           # Model training and recommendations
│   └── test_global_avg.py       # Global mean, missing data, and persistence
├── serving/
│   └── test_app.py              # FastAPI endpoints and model loading
├── test_exceptions.py           # Exception hierarchy and compatibility
└── utils/
    ├── test_common.py           # Formatting, indexing, and random state
    └── test_download.py         # Secure download and cache behavior
```

## Coverage by project layer

| Area | Main behavior verified |
| --- | --- |
| Data | `UIR`/`UIRT` parsing, headers, separators, missing values, duplicate interactions, mappings, sparse matrices, save/load |
| Datasets | MovieLens variants, Netflix CSV, Reader injection, archive members, separators, metadata, isolated caches, network errors |
| Evaluation | Train/test/validation isolation, unknown filtering, split sizes, deterministic seeds, non-overlapping interactions |
| Experiments | Multiple models, validation results, timing, JSON/TXT export, JSON-safe undefined values |
| Metrics | AUC, NDCG@K, Recall@K, Precision@K, invalid K values, undefined metric cases |
| Models | Fit/refit, failed-refit recovery, predict, rank, recommend, GlobalAvg, `remove_seen`, save/load, invalid hyperparameters |
| Serving | Recommendations, feedback, evaluation, schemas, status codes, embedded training data |
| Utilities | Safe indexing, random-state handling, verified TLS, cache reuse, archive extraction, path traversal rejection |

## Required failure cases

The project specification requires normal and invalid cases. The suite explicitly checks:

- unknown users and items;
- invalid `top_k` and `remove_seen` parameters;
- recommendations and predictions requested before training;
- empty, incomplete, or malformed interaction data;
- missing and `N/A` user IDs, item IDs, ratings, and timestamps;
- `NaN` and infinite ratings;
- invalid model and split configurations;
- duplicate user-item interactions;
- evaluation data that becomes empty after filtering unknown entities;
- missing model or training state in the service;
- undefined ranking metrics, represented as JSON `null` when exported or served.

## Test fixtures

### `fixtures/data.txt`

A small deterministic interaction dataset shared by evaluation and experiment tests. It avoids network access and keeps model tests fast.

### `fixtures/invalid_ratings.csv`

A named fixture containing one valid row and representative invalid rows. Tests select rows by case name so failures identify the exact condition being checked.

Covered cases include:

- `N/A` rating;
- missing rating;
- invalid text rating;
- missing or `N/A` user ID;
- missing or `N/A` item ID;
- invalid or missing timestamp;
- `NaN`, positive infinity, and negative infinity.

## MovieLens and download isolation

Automated tests must not depend on the public MovieLens service. MovieLens loader tests use temporary files and mocked download functions to verify URL selection, separators, archive paths, metadata parsing, and cache behavior.

The download tests confirm that the production downloader:

- uses certificate and hostname verification;
- uses the `certifi` CA bundle;
- writes through a temporary `.part` file;
- removes partial files after failures;
- rejects unsafe cache and ZIP-member paths;
- reuses valid cached files.

Use `main.py` for a real MovieLens download and end-to-end experiment. `python -m examples.movielens_experiment --data <path-to-u.data>` reads an existing local file and does not download it.

## Adding tests

- Put tests in the directory matching the production layer.
- Name files `test_*.py` and test functions or methods `test_*`.
- Use `tmp_path` or `tempfile` for generated files.
- Mock network requests in automated tests.
- Use fixed random seeds for repeatable splits and trainable models.
- Check both the exception type and a meaningful part of its message.
- Add a regression test whenever fixing a defect.
- Ensure the complete suite still passes before committing.
