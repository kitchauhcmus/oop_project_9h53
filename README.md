# Object-Oriented Recommendation System

A recommendation-system project for the HCMUS CS10003 Object-Oriented Programming course, developed by the 9h53 team. The repository implements interaction/basket/session loading, general and sequential recommendation models, ranking and rating metrics, experiment orchestration, persistence, and a FastAPI recommendation service.

## Team

9h53 Team, 25TNT1, HCMUS:

| Member | Student ID | Responsibility |
| --- | --- | --- |
| Nguyễn Xuân Hoàng | 25122021 | Team leader and serving layer |
| Nguyễn Châu Tuấn Kiệt | 25122026 | Evaluation and metrics layer |
| Đặng Lê Hưng Thịnh | 25122042 | Data layer |
| Ngô Phạm Hồng Thức | 25122044 | Recommendation models |

## Start Here

| Task | Entry point |
| --- | --- |
| Run a small offline experiment | `python -m examples.evaluation_demo` |
| Train, evaluate, and save models on MovieLens 100K | `python main.py` |
| Run temporal UIRT experiment (all metrics) | `python -m examples.timestamp_uirt_experiment` |
| Run Next-Basket / Within-Basket / Next-Item experiments | `python -m examples.tafeng_ubitjson_experiment`, `within_basket_experiment`, `next_item_experiment` |
| Compare the repository with Cornac | [Benchmark guide](benchmark/README.md) |
| Serve a saved model over HTTP | [Serving guide](recsys/serving/README.md) |
| Add a dataset, metric, or model | [Extension guides](recsys/docs/README.md) |
| Read experiment and evaluation guide | [Experiments & Eval Methods](recsys/docs/experiments-and-eval-methods.md) |
| Run unit and integration tests | [Test guide](tests/README.md) |
| Read the submitted report and slides | [Report](submission/report.pdf), [slides](submission/slide.pdf) |

Run commands from the repository root. The source package is used directly from this checkout; there is no package-installation step such as `pip install -e .`.

## Features and Scope

- **Streaming Data Layer (`recsys.data`, `recsys.datasets`):**
  - Read `UIR`, `UIRT`, `UBI`, `UBIT`, `UBITJson`, `USIT`, `USITJson`, `SIT`, and `SITJson` files through `Reader` with streaming I/O and optional frequency/basket filtering.
  - Load and cache **MovieLens** (`small`, `100K`, `1M`, `10M`, `20M`), **Netflix Prize**, and **Ta Feng Grocery** (`tafeng.load_basket()`).
  - Build ID mappings, sparse matrices, chronological sequences, and typed basket/sequential datasets via `Dataset`, `BasketDataset`, and `SequentialDataset`.
- **Evaluation Layer (`recsys.eval_methods`):**
  - Predefined splits (`BaseMethod.from_splits()`), random splits (`RatioSplit`), global temporal splits (`TimestampSplit`), user-level next-basket (`NextBasketEvaluation`), cart completion (`WithinBasketEvaluation`), and sequential next-item (`NextItemEvaluation`).
- **Models (`recsys.models`):**
  - **Baselines & Neighborhood:** `GlobalAvgRecommender`, `PopularityRecommender`, sparse `UserKNNRecommender`.
  - **Latent Factor:** vectorized `MatrixFactorization` (SGD), `NMF` (with optional bias), and `BPR` — all supporting optional `EarlyStopping`.
  - **Basket & Sequential:** `UPCF` (Next-Basket, `rank_basket`), `BasketItemKNN` (Within-Basket, `rank_within_basket`), and `FPMC` (Next-Item, `rank_next_item`).
  - **Online updates:** incremental `partial_fit()` on all 9 models (`GlobalAvgRecommender`, `PopularityRecommender`, `UserKNNRecommender`, `MatrixFactorization`, `NMF`, `BPR`, `UPCF`, `FPMC`, and `BasketItemKNN`).
- **Metrics & Experiments (`recsys.metrics`, `recsys.experiment`):**
  - **Ranking metrics:** `AUC` (with optional `tie_weight`, $O((P+N)\log N)$ via `searchsorted`), `NDCG@K`, `Precision@K`, `Recall@K`.
  - **Rating metrics:** `MAE`, `MSE`, `RMSE`.
  - Print `Experiment` comparison tables and export full-precision JSON plus text reports.
- **Serving (`recsys.serving`):**
  - FastAPI service exposing `/recommend` (with optional `fallback_popular=true` cold-start fallback), `/recommend/within-basket`, `/recommend/next-item`, `/feedback` (live seen filtering, 9/9 `partial_fit()`, optional `basket_id`), `/retrain` (context-preserving atomic model swap + optional `persist=true`), and `/evaluate` (all 7 metrics).

## Repository Structure

```text
oop_project_9h53/
├── recsys/
│   ├── data/                   # Streaming Reader (UIR/UIRT/UBI/UBIT/UBITJson/USIT/SIT), Dataset, BasketDataset, SequentialDataset
│   ├── datasets/               # MovieLens, Netflix Prize, and Ta Feng Grocery loaders
│   ├── docs/                   # Extension guides and experiment/evaluation reference
│   ├── eval_methods/           # BaseMethod, RatioSplit, TimestampSplit, NextBasketEvaluation, WithinBasketEvaluation, NextItemEvaluation
│   ├── experiment/             # Experiment runner and result tables/exports
│   ├── metrics/                # Ranking (AUC, NDCG, Recall, Precision) and Rating (MAE, MSE, RMSE)
│   ├── models/                 # BaseRecommender, base_sequential, GlobalAvg, Popularity, UserKNN, MF, NMF, BPR, UPCF, FPMC, BasketItemKNN
│   ├── serving/                # FastAPI application (recommend, within-basket, next-item, feedback, retrain, evaluate)
│   ├── utils/                  # Random state, indexing, download and cache helpers
│   └── exceptions.py           # Domain exceptions
├── benchmark/
│   ├── benchmark.py            # Two native Experiment pipelines on identical splits
│   ├── selected-run.json       # Pinned run ID and artifact hashes
│   └── results/                # Tracked summaries; detailed generated files stay local
├── examples/                   # Offline demos and UIRT / Ta Feng / Next-Item / Within-Basket experiments
├── tests/                      # Unit and integration tests by layer (685 tests, 63 subtests)
├── submission/                 # Submitted report.pdf and slide.pdf
├── data/                       # Ignored local datasets, models, feedback, and results
├── main.py                     # Main MovieLens 100K workflow
├── requirements.txt            # Runtime dependencies
├── requirements-benchmark.txt  # Benchmark dependencies
└── requirements-test.txt       # Additional test dependencies
```

## Setup

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Runtime dependencies include NumPy, SciPy, tqdm, certifi, FastAPI, Uvicorn, and Pydantic. Tests additionally use pytest and HTTPX. Cornac is only needed for the comparison benchmark.

## Run Examples and Experiments

### Offline examples

These use synthetic interactions and require no dataset download:

```powershell
python -m examples.evaluation_demo
python -m examples.example_models
```

### Multi-paradigm experiments

```powershell
# MovieLens 100K — UIRT + TimestampSplit (all ranking & rating metrics)
python -m examples.timestamp_uirt_experiment

# MovieLens 100K — Next-Item evaluation (FPMC + baselines)
python -m examples.next_item_experiment

# Ta Feng Grocery — Next-Basket evaluation (UBIT / UBITJson, UPCF + baselines)
python -m examples.tafeng_ubit_experiment
python -m examples.tafeng_ubitjson_experiment

# Ta Feng Grocery — Within-Basket cart completion (BasketItemKNN + baselines)
python -m examples.within_basket_experiment
```

### Multi-Paradigm Experiment Highlights

| Experiment | Dataset | Evaluation Method | Best Model | Key Test Metrics |
| :--- | :--- | :--- | :--- | :--- |
| Temporal Rating & Ranking | MovieLens 100K (`UIRT`) | `TimestampSplit` | `MatrixFactorization` / `BPR` | MF `RMSE=1.0187`, `Recall@10=0.1179`; BPR `AUC=0.7936`, `NDCG@10=0.1245` |
| Next-Item | MovieLens 100K (`UIRT`) | `NextItemEvaluation` | **`FPMC`** | `AUC=0.8678`, `NDCG@10=0.0370`, `Recall@10=0.0798` *(vs. BPR `0.0436`)* |
| Next-Basket | Ta Feng (`UBITJson`, 817K rows) | `NextBasketEvaluation` | **`UPCF`** | `AUC=0.8643`, `NDCG@10=0.1021`, `Precision@10=0.0543`, `Recall@10=0.1148` *(0.43s train)* |
| Within-Basket | Ta Feng (`UBITJson`, 817K rows) | `WithinBasketEvaluation` | **`BasketItemKNN`** / **`UPCF`** | BasketItemKNN `AUC=0.8644` *(14.97s test)*; UPCF `Recall@10=0.0888` |

See [Experiments & Evaluation Methods](recsys/docs/experiments-and-eval-methods.md) for full per-model tables and analysis.

### Main MovieLens 100K workflow (`main.py`)

```python
# main.py
from recsys.datasets import movielens
from recsys.eval_methods import RatioSplit
from recsys.models import PopularityRecommender as PR
from recsys.models import MatrixFactorization as MF
from recsys.models import UserKNNRecommender as UserKNN
from recsys.metrics import AUC, NDCG, Recall
from recsys.experiment import Experiment

# Load MovieLens 100K and create an 80/20 split.
ml_100k = movielens.load_feedback()
rs = RatioSplit(
    data=ml_100k,
    test_size=0.2,
    rating_threshold=4.0,
    seed=123,
)

# Initialize the project models.
mf = MF(k_factors=10, n_epochs=100, random_state=42)
pr = PR()
knn = UserKNN(k_neighbors=10)
models = [mf, pr, knn]

# Evaluate every model with the same ranking metrics.
metrics = [Recall(k=10), NDCG(k=10), AUC()]
experiment = Experiment(eval_method=rs, models=models, metrics=metrics)
experiment.run()

# Save every fitted model.
for model in models:
    model.save()
```

```powershell
python main.py
```

On first use, `movielens.load_feedback()` downloads MovieLens 100K over verified HTTPS.

| Output | Default location |
| --- | --- |
| MovieLens 100K ratings | `data/movielens/100K/u.data` |
| Ta Feng Grocery baskets | `data/tafeng/basket.txt` |
| Experiment JSON and text | `data/experiment/evaluation-<timestamp>.json` and `.txt` |
| Saved models | `data/model_weights/<model-name>/<timestamp>.pkl` |

## Repository vs. Cornac

The benchmark runs each framework's own `Experiment`, evaluator, models, and metrics on the same prepared train/test interactions.

```powershell
python -m pip install -r requirements.txt -r requirements-benchmark.txt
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

Values are rounded for display; use the run's JSON for full precision. Matching configuration names do not make the UserKNN implementations equivalent. Timings describe one run on the recorded environment, with no separate warm-up; `Test (s)` includes ranking and metric computation over eligible users.

## Recommendation Service

After running `main.py` or saving any fitted `BaseRecommender` model:

```powershell
$env:MODEL_PATH = "data/model_weights/PopularityRecommender"
python -m uvicorn recsys.serving.app:app --host 127.0.0.1 --port 8080
```

Open [Swagger UI](http://127.0.0.1:8080/docs). A model directory selects the latest timestamped `.pkl` filename. `TRAIN_SET` optionally supplies a serialized dataset with matching ID mappings; otherwise the model's embedded training set is used. `FEEDBACK_PATH` defaults to `data/feedback.csv`.

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | `/recommend?uid=1&k=10&remove_seen=true` | Recommend items to a user (basket-aware for `UPCF`, respects live feedback when `remove_seen=true`, optional `fallback_popular=true` for unknown users) |
| POST | `/recommend/within-basket` | Cart completion given `current_basket` (`BasketItemKNN` or static fallback) |
| POST | `/recommend/next-item` | Sequential next-item recommendation given `recent_items` (`FPMC` or static fallback) |
| POST | `/feedback?uid=1&iid=50&rating=5` | Log feedback (optional `basket_id`), update `live_seen`, and apply `partial_fit()` across all 9 models |
| POST | `/retrain?persist=false` | Retrain on base `train_set` + `feedback.csv` (preserving `BasketDataset`/`UIRT`), atomically swap live, and optionally persist to `MODEL_PATH` |
| POST | `/evaluate` | Evaluate using `AUC`, `NDCG`, `Recall`, `Precision`, `MAE`, `MSE`, or `RMSE` |

Schema/query failures return 422, unknown recommendation users 404, unavailable model state 503, unusable evaluation input 400, and unexpected internal failures 500. See the [serving guide](recsys/serving/README.md) for JSON examples and the full error contract.

## Testing and Extension

```powershell
python -m pytest tests -q
python -m pytest tests/models tests/serving -q
```

Tests use local fixtures, temporary files, and mocked downloads (**685 tests, 63 subtests**). They cover success paths, missing/invalid data, duplicate pairs, split isolation, ranking & rating metrics, sequential/basket evaluation, `partial_fit()`, persistence, and HTTP error handling. See [tests/README.md](tests/README.md) for the suite structure.

The documentation under `recsys/docs/` includes:

- [Add a dataset: Netflix Prize](recsys/docs/add-dataset.md), reusing `Reader` and `Dataset.build()`.
- [Add a metric: Precision@K](recsys/docs/add-metric.md), extending `RankingMetric`.
- [Add a model: GlobalAvg](recsys/docs/add-model.md), extending `BaseRecommender`.
- [Experiments & Evaluation Methods](recsys/docs/experiments-and-eval-methods.md).
