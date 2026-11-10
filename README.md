# Object-Oriented Recommendation System

A recommendation-system project for the HCMUS CS10003 Object-Oriented Programming course, developed by the 9h53 team. The repository implements interaction loading, recommendation models, ranking metrics, experiment orchestration, persistence, and a FastAPI service.

## Team

9h53 Team, 25TNT1, HCMUS:

| Member | Student ID | Responsibility |
| --- | --- | --- |
| Nguyễn Xuân Hoàng | 25122021 | Team leader and serving layer |
| Nguyễn Châu Tuấn Kiệt | 25122026 | Evaluation layer |
| Đặng Lê Hưng Thịnh | 25122042 | Data layer |
| Ngô Phạm Hồng Thức | 25122044 | Recommendation models |

## Start Here

| Task | Entry point |
| --- | --- |
| Run a small offline experiment | `python -m examples.evaluation_demo` |
| Train, evaluate, and save the three main models on MovieLens 100K | `python main.py` |
| Compare the repository with Cornac | [Benchmark guide](benchmark/README.md) |
| Serve a saved model over HTTP | [Serving guide](recsys/serving/README.md) |
| Add a dataset, metric, or model | [Extension guides](recsys/docs/README.md) |
| Run unit and integration tests | [Test guide](tests/README.md) |
| Read the submitted report and slides | [Report](submission/report.pdf), [slides](submission/slide.pdf) |

Run commands from the repository root. The source package is used directly from this checkout; there is no package-installation step such as `pip install -e .`.

## Features and Scope

- Read UIR `(user, item, rating)` and UIRT `(user, item, rating, timestamp)` interactions through `Reader`.
- Load and cache MovieLens small, 100K, 1M, 10M, and 20M variants.
- Build ID mappings and sparse interaction matrices, prepare predefined splits, or create reproducible random splits.
- Train Popularity, UserKNN with cosine similarity, and Matrix Factorization with Python/NumPy SGD.
- Evaluate AUC, NDCG@K, and Recall@K through a shared ranking interface.
- Print Experiment tables and export full-precision JSON plus text reports.
- Save models together with their training datasets and expose them through FastAPI.

The appendix examples also implement a Netflix Prize loader, Precision@K, and a GlobalAvg model. They illustrate extension points and have their own tests. They are not added to the main MovieLens benchmark. Precision is available in Python/Experiment but is not registered in the HTTP metric allowlist.

## Repository Structure

```text
oop_project_9h53/
├── recsys/
│   ├── data/              # Reader, Dataset, mappings, sparse matrices, persistence
│   ├── datasets/          # MovieLens and Netflix Prize loaders
│   ├── docs/              # English dataset/metric/model extension guides
│   ├── eval_methods/      # BaseMethod, RatioSplit, ranking evaluation
│   ├── experiment/        # Experiment runner and result tables/exports
│   ├── metrics/           # AUC, NDCG, Recall, and Precision
│   ├── models/            # BaseRecommender, Popularity, UserKNN, MF, GlobalAvg
│   ├── serving/           # FastAPI application
│   ├── utils/             # Random state, indexing, download and cache helpers
│   └── exceptions.py      # Domain exceptions
├── benchmark/
│   ├── run_benchmark.py   # Two native Experiment pipelines on identical splits
│   ├── requirements.txt   # Additional Cornac benchmark dependency
│   ├── selected-run.json  # Pinned run ID and artifact hashes
│   ├── update_report.py   # Generate shared LaTeX tables from the selected run
│   ├── report/            # Generated benchmark table/data fragments
│   └── results/           # Tracked summaries; detailed generated files stay local
├── examples/              # Offline examples and local MovieLens/MF utilities
├── tests/                 # Unit and integration tests by layer
├── submission/            # Submitted report.pdf and slide.pdf
├── data/                  # Ignored local datasets, models, feedback, and results
├── main.py                # Main MovieLens 100K workflow
├── requirements.txt       # Runtime dependencies
└── requirements-test.txt  # Additional test dependencies
```

The current submission contains compiled PDFs. The LaTeX source directories are not part of the current working tree. `benchmark/report/` contains benchmark fragments, not a standalone report document.

## Setup

The benchmark environment was verified with Python 3.12.12. The following Windows PowerShell commands use Python 3.12:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt -r requirements-test.txt
```

On other platforms, create a virtual environment with your Python 3.12 interpreter and activate it using the platform's usual command. If PowerShell activation is unavailable, invoke `.\.venv\Scripts\python.exe` directly in place of `python`.

Runtime dependencies include NumPy, SciPy, tqdm, certifi, FastAPI, Uvicorn, and Pydantic. Tests additionally use pytest and HTTPX. Cornac is only needed for the comparison benchmark.

## Run Examples and Experiments

### Offline examples

These use synthetic interactions and require no dataset download:

```powershell
python -m examples.evaluation_demo
python -m examples.example_models
```

The evaluation example prints a table and writes reports to `data/experiment/`. The model example prints predictions and recommendations.

### MovieLens 100K workflow

```powershell
python main.py
```

On first use, `movielens.load_feedback()` downloads MovieLens 100K over verified HTTPS. `main.py` uses an 80/20 split, split seed 123, and positive-rating threshold 4.0. It evaluates MF (10 factors, 100 epochs, model seed 42), Popularity, and UserKNN (10 neighbors), then saves each fitted model.

| Output | Default location |
| --- | --- |
| MovieLens 100K ratings | `data/movielens/100K/u.data` |
| Experiment JSON and text | `data/experiment/evaluation-<timestamp>.json` and `.txt` |
| Saved models | `data/model_weights/<model-name>/<timestamp>.pkl` |

The main example and Cornac benchmark have separate configurations. In particular, the benchmark uses 20 neighbors and model seed 123; its results should not be inferred from `main.py`.

To use a local MovieLens 100K file with the configurable example:

```powershell
python -m examples.movielens_experiment --data "C:\data\ml-100k\u.data" --iterations 1 --output data/local-experiment
```

That example uses 70/10/20 train/validation/test splits. It writes Experiment exports under `<output>/experiment/` and a summary to `<output>/ratio-results.json`.

For a standalone timing measurement of the current MF implementation:

```powershell
python -m examples.benchmark_mf_training --data data/movielens/100K/u.data --epochs 100 --repeats 3
```

This measures Python/NumPy SGD and writes `data/benchmarks/mf-training.json`. It does not use a Numba backend or replace the Cornac comparison.

### Basic Python usage

```python
from recsys.eval_methods import BaseMethod
from recsys.experiment import Experiment
from recsys.metrics import NDCG, Recall
from recsys.models import PopularityRecommender

evaluation = BaseMethod.from_splits(
    train_data=[("u1", "a", 5), ("u2", "b", 4)],
    test_data=[("u1", "b", 5), ("u2", "a", 5)],
    rating_threshold=4.0,
    exclude_unknowns=True,
)
model = PopularityRecommender()
results = Experiment(
    eval_method=evaluation,
    models=[model],
    metrics=[NDCG(k=10), Recall(k=10)],
    show_validation=False,
).run()
print(model.recommend("u1", top_k=10, remove_seen=True))
saved_path = model.save()
```

## Repository vs. Cornac

The benchmark runs each framework's own `Experiment`, evaluator, models, and metrics on the same prepared train/test interactions. Use a separate environment:

```powershell
py -3.12 -m venv .venv-benchmark
.\.venv-benchmark\Scripts\Activate.ps1
python -m pip install -r requirements.txt -r benchmark/requirements.txt
python -c "from recsys.datasets import movielens; movielens.load_feedback(variant='100K')"
python benchmark/run_benchmark.py --data data/movielens/100K/u.data
```

See [benchmark/README.md](benchmark/README.md) for configuration and output details. Each invocation creates a new UTC run directory. It does not automatically change the selected result.

The submitted comparison uses the pinned run [`20261109T155557_675802Z`](benchmark/results/20261109T155557_675802Z/results.json), selected by [`selected-run.json`](benchmark/selected-run.json): MF 100 epochs, 10 factors, UserKNN 20 neighbors, seed 123, an 80/20 split, and threshold 4.0. After filtering unknown IDs, evaluation uses 80,000 training interactions, 19,962 test interactions, and 919 eligible test users.

| Framework | Model | AUC | NDCG@10 | Recall@10 | Train (s) | Test (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| RecSys | Popularity | 0.8706 | 0.1465 | 0.1154 | 0.0010 | 0.2677 |
| RecSys | UserKNN | 0.8988 | 0.2317 | 0.1959 | 0.0203 | 0.3223 |
| RecSys | MF | 0.7175 | 0.0415 | 0.0295 | 77.3702 | 0.7734 |
| Cornac | MostPop | 0.8706 | 0.1465 | 0.1154 | 0.0030 | 0.7540 |
| Cornac | UserKNN | 0.7181 | 0.0003 | 0.0003 | 0.1411 | 5.6665 |
| Cornac | MF | 0.7234 | 0.0430 | 0.0303 | 0.3099 | 0.6761 |

Values are rounded for display; use the run's JSON for full precision. Matching configuration names do not make the UserKNN implementations equivalent. Timings describe one run on the recorded environment, with no separate warm-up; `Test (s)` includes ranking and metric computation over eligible users, not HTTP request latency. New runs save configuration and Git metadata without copying source files. Git tracks compact summaries; generated splits, per-user scores, saved weights, and raw logs stay local.

To validate the pinned artifact hashes and regenerate its shared LaTeX data:

```powershell
python benchmark/update_report.py
```

## Recommendation Service

After running `main.py` or otherwise saving a fitted model:

```powershell
$env:MODEL_PATH = "data/model_weights/PopularityRecommender"
python -m uvicorn recsys.serving.app:app --host 127.0.0.1 --port 8080
```

Open [Swagger UI](http://127.0.0.1:8080/docs). A model directory selects the latest timestamped `.pkl` filename. `TRAIN_SET` optionally supplies a serialized dataset with matching ID mappings; otherwise the model's embedded training set is used. `FEEDBACK_PATH` defaults to `data/feedback.csv`.

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | `/recommend?uid=1&k=10&remove_seen=true` | Recommend items to a known user |
| POST | `/feedback?uid=1&iid=50&rating=5` | Append feedback without retraining |
| POST | `/evaluate` | Evaluate using AUC, NDCG, or Recall |

Schema/query failures return 422, unknown recommendation users 404, unavailable model state 503, unusable evaluation input 400, and unexpected internal failures 500. See the [serving guide](recsys/serving/README.md) for JSON examples and the full error contract.

## Testing and Extension

```powershell
python -m pytest tests -q
python -m pytest tests/models tests/serving -q
```

Tests use local fixtures, temporary files, and mocked downloads. They cover success paths, missing/invalid data, duplicate pairs, split isolation, ranking metrics, persistence, and HTTP error handling. See [tests/README.md](tests/README.md) for the suite structure.

The extension guides provide implemented examples and their tests:

- [Add a dataset: Netflix Prize](recsys/docs/add-dataset.md), reusing `Reader` and `Dataset.build()`.
- [Add a metric: Precision@K](recsys/docs/add-metric.md), extending `RankingMetric`.
- [Add a model: GlobalAvg](recsys/docs/add-model.md), extending `BaseRecommender`.
