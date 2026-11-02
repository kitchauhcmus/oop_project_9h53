# Object-Oriented Recommendation System

A recommendation-system project for the HCMUS CS10003 Object-Oriented Programming course. The repository implements its own data pipeline, recommendation models, ranking evaluation, experiment runner, and HTTP serving layer.

## Team

9h53 Team, 25TNT1, HCMUS:

- Nguyễn Xuân Hoàng — 25122021 — Team leader and recommendation system
- Nguyễn Châu Tuấn Kiệt — 25122026 — Evaluation layer
- Đặng Lê Hưng Thịnh — 25122042 — Data layer
- Ngô Phạm Hồng Thức — 25122044 — Recommendation models

## Features

- Load and validate user-item-rating interactions in `UIR` or `UIRT` format.
- Download and cache MovieLens Small, 100K, 1M, 10M, and 20M datasets over verified HTTPS.
- Split interactions reproducibly into training, validation, and test datasets.
- Train three project models:
  - popularity-based recommendation;
  - user-based K-nearest neighbours;
  - matrix factorization trained with stochastic gradient descent.
- Evaluate recommendations using AUC, NDCG@K, and Recall@K.
- Run comparable multi-model experiments and export JSON and text results.
- Save and load trained models with their training datasets.
- Serve recommendations, feedback collection, and evaluation through FastAPI.
- Handle invalid data, unknown users/items, invalid configurations, and requests made before training.

## Project structure

```text
oop_project_9h53/
├── recsys/
│   ├── data/              # Interaction readers, datasets, mappings, and persistence
│   ├── datasets/          # MovieLens dataset loaders
│   ├── eval_methods/      # Dataset construction, splitting, and evaluation
│   ├── experiment/        # Experiment runner and result export
│   ├── metrics/           # AUC, NDCG, and Recall
│   ├── models/            # Base recommender, Popularity, UserKNN, and MF
│   ├── serving/           # FastAPI recommendation service
│   ├── utils/             # Random-state, cache, and secure download helpers
│   └── exceptions.py      # Project-specific exceptions
├── examples/              # Small model and evaluation examples
├── tests/                 # Unit and integration tests by project layer
├── data/                  # Ignored local datasets, models, feedback, and results
├── main.py                # End-to-end MovieLens experiment
├── requirements.txt       # Runtime dependencies
└── requirements-test.txt  # Test dependencies
```

## Installation

Create and activate a virtual environment from the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Install the additional test dependencies when developing:

```powershell
python -m pip install -r requirements-test.txt
```

## Run an experiment

The main program downloads MovieLens 100K on first use, creates a reproducible split, evaluates all three project models, and saves them:

```powershell
python main.py
```

Dataset files are cached under `data/movielens/`. Experiment reports are written under `data/experiment/`, and trained models are stored under `data/model_weights/`.

For a quick experiment that does not download data:

```powershell
python -m examples.evaluation_demo
```

To evaluate a local MovieLens 100K `u.data` file:

```powershell
python -m examples.movielens_experiment --data "C:\data\ml-100k\u.data" --iterations 1
```

## Basic Python usage

The complete basic workflow is available in `main.py`:

```python
import recsys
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

Run the same workflow directly with:

```powershell
python main.py
```

## Experiment Result

## Our result and Cornac's result


## Recommendation service

First run `main.py` or otherwise save a fitted project model. Then provide either a model `.pkl` file or a directory containing saved models:

```powershell
$env:MODEL_PATH = "data/model_weights/PopularityRecommender"
python -m uvicorn recsys.serving.app:app --host 127.0.0.1 --port 8080
```

Open Swagger UI at <http://127.0.0.1:8080/docs>.

The service exposes:

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/recommend` | Return top-K recommendations for a known user |
| `POST` | `/feedback` | Append user-item feedback to a CSV file |
| `POST` | `/evaluate` | Evaluate the loaded model with ranking metrics |

Configuration:

| Environment variable | Required | Default | Purpose |
| --- | --- | --- | --- |
| `MODEL_PATH` | Yes | None | Saved model file or directory |
| `TRAIN_SET` | No | Dataset embedded in the model | Optional compatible serialized dataset |
| `FEEDBACK_PATH` | No | `data/feedback.csv` | Feedback storage and default evaluation input |

## Testing

Run the complete suite from the repository root:

```powershell
python -m pytest tests -q
```

The latest verified result is:

```text
227 passed, 50 subtests passed
```

Run one area independently, for example:

```powershell
python -m pytest tests/data -v
python -m pytest tests/eval_methods -v
python -m pytest tests/models -v
python -m pytest tests/serving -v
```

The suite covers normal behavior and required failure cases, including malformed or incomplete data, `N/A` values, unknown users/items, invalid recommendation parameters, invalid configurations, empty datasets, non-finite ratings, and use before model training.