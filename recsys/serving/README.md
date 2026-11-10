# Recommendation Service

This package exposes a fitted project recommender through a FastAPI HTTP API. The service can return top-K recommendations, store feedback, and evaluate the loaded model with AUC, NDCG@K, and Recall@K.

## What this layer contains

```text
recsys/serving/
├── app.py      # FastAPI application, schemas, lifecycle, and endpoints
└── README.md   # Architecture and usage documentation
```

`app.py` contains:

- the FastAPI application and startup/shutdown lifecycle;
- configuration through environment variables;
- model and optional training-dataset loading;
- request validation schemas;
- safe ranking-metric construction;
- recommendation, feedback, and evaluation endpoints;
- conversion of project exceptions into HTTP responses;
- a process-local lock protecting feedback-file writes.

The serving layer does not implement recommendation algorithms. Those belong to `recsys/models`. It also does not implement metric formulas or dataset construction; it delegates those responsibilities to `recsys/metrics`, `recsys/data`, and `recsys/eval_methods`.

## What problem this layer solves

The model layer exposes Python objects and methods, but an external client should not need to import project classes, understand internal user/item indexes, or know which recommendation algorithm is loaded.

The serving layer provides a stable HTTP interface that:

- hides model implementation details from clients;
- loads a previously trained model once when the application starts;
- validates input before it reaches domain code;
- translates user IDs and recommendation parameters into model calls;
- stores new feedback without modifying model internals;
- exposes the existing evaluation pipeline through JSON requests;
- returns consistent status codes and JSON-safe results.

This separation allows the recommendation algorithm to change without changing the public endpoint contract.

## How the layer works

```text
Environment configuration
        │
        ▼
FastAPI lifespan ──► load saved BaseRecommender ──► obtain training Dataset
        │
        ├── GET /recommend
        │      └── validate query ──► model.recommend() ──► JSON response
        │
        ├── POST /feedback
        │      └── validate rating ──► lock file ──► append CSV row
        │
        └── POST /evaluate
               └── validate body ──► construct metrics
                    ──► build test Dataset ──► BaseMethod.eval()
                    ──► JSON-safe aggregate and per-user results
```

### Application lifecycle

FastAPI's lifespan context calls `load_model()` before accepting requests. The model is loaded from `MODEL_PATH`, checked to ensure that it is a project `BaseRecommender`, and paired with its embedded training dataset. If `TRAIN_SET` is supplied, its mappings must match the model's mappings. Application state is cleared during shutdown.

### Recommendation flow

`GET /recommend` verifies that a fitted model with embedded training data exists and that the raw user ID is known. It delegates ranking to `model.recommend()`. The model itself handles internal ID conversion, scoring, sorting, and optional removal of previously seen items.

### Feedback flow

`POST /feedback` accepts a finite rating and appends the raw user ID, item ID, rating, and UTC timestamp to a CSV file. A lock prevents concurrent requests within the same process from interleaving writes. Feedback is stored for later evaluation and does not retrain the model.

### Evaluation flow

`POST /evaluate` accepts an allowlisted metric description and optional interaction data. It verifies model readiness before inspecting the data, including when no users have positive evaluation items. It constructs project metric objects, builds an evaluation `Dataset` using copies of the training mappings, and delegates calculation to `BaseMethod.eval()`. Undefined floating-point results from a ready model are converted to JSON `null`.

### Error translation

Domain exceptions share the `RecSysException` base and remain independent from FastAPI. The serving layer translates them according to where the failure occurs:

- `UnknownEntityError` becomes `404` for recommendation requests;
- `InvalidParameterError` becomes `422` for invalid recommendation parameters;
- `ModelNotFittedError` becomes `503` through a shared exception handler;
- invalid metric expressions and errors while preparing evaluation input become `400`;
- `EvaluationDataError` from the evaluator becomes `400`, for example when evaluation IDs are unknown and filtering is disabled;
- schema/type failures are handled automatically by FastAPI as `422`.

Unexpected model, metric, or filesystem errors become `500` with `{"detail": "Internal server error."}`. The handler logs the exception and traceback. Execution errors such as an MF matrix-shape `ValueError` are not classified as invalid request data. A `DataError` during model execution is also a server failure; the same exception during input preparation represents unusable input.

`DataFormatError` inherits from `DataError`, `RecommendationError`, and `ValueError`, preserving existing reader error handlers. `EvaluationDataError` also remains catchable as `ValueError` for existing evaluator callers. Startup failures still stop application startup rather than producing request-level HTTP responses.

## OOP principles used

### Abstraction

The service works with the `BaseRecommender` abstraction instead of implementing or directly selecting an algorithm. Endpoint code calls the common `recommend()` interface regardless of whether the loaded object is Popularity, UserKNN, or MatrixFactorization.

### Encapsulation

Model parameters, score arrays, internal user/item IDs, and seen-item history remain inside the model and dataset objects. HTTP handlers use public operations such as `recommend()` and `BaseMethod.eval()` instead of modifying those internal structures.

The serving layer also encapsulates its loaded model, training dataset, feedback path, metric parsing, and exception-to-HTTP conversion behind the API endpoints.

### Inheritance and polymorphism

Concrete recommenders inherit from `BaseRecommender`. Because each subclass follows the same interface, the service can load and use any project recommender without algorithm-specific endpoint branches. This is runtime polymorphism: the same endpoint call produces behavior from the concrete model stored in `MODEL_PATH`.

### Composition

The serving application is composed from existing project objects rather than reimplementing their work:

- a `BaseRecommender` supplies predictions and recommendations;
- a `Dataset` supplies mappings and interaction data;
- `RankingMetric` implementations calculate evaluation measures;
- `BaseMethod` coordinates evaluation;
- FastAPI supplies routing, validation, lifecycle, and HTTP serialization.

### Separation of responsibilities

The folder is responsible only for the transport boundary and application lifecycle. Training stays in the model/experiment layers, parsing stays in the data layer, and ranking mathematics stays in the metric layer.

## Design patterns used

### Facade

The three endpoints form a small facade over several internal subsystems. Clients receive simple HTTP operations instead of coordinating datasets, mappings, models, metrics, and evaluation objects themselves.

### Strategy

`BaseRecommender` defines the common strategy interface, while Popularity, UserKNN, and MatrixFactorization provide interchangeable recommendation strategies. The service selects a strategy through the saved model configured by `MODEL_PATH`.

Ranking metrics are also interchangeable strategies during evaluation: the request may select AUC, NDCG, or Recall while the surrounding evaluation flow remains unchanged.

### Adapter

The HTTP handlers act as adapters between FastAPI types and the project's domain API. They convert query parameters and JSON data into calls on `BaseRecommender`, `Dataset`, and `BaseMethod`, then convert domain results and exceptions back into HTTP responses.

### Simple Factory

`_safe_eval()` is a constrained metric factory. It parses an allowlisted constructor name and literal arguments, then creates the requested `AUC`, `NDCG`, or `Recall` object. It rejects unsupported names and executable expressions.

### Context Manager / Lifecycle pattern

The FastAPI lifespan context manages acquisition and release of application-level model state. Requests are accepted only after loading succeeds, and state is cleared when the application shuts down.

## Requirements

Install the runtime dependencies from the repository root:

```powershell
python -m pip install -r requirements.txt
```

The service requires a model produced by `BaseRecommender.save()`. A saved model already contains its training dataset, user/item mappings, and seen-item history. A separate `.train_set` file is therefore optional.

## Create a model

The repository's main program trains and saves the three project models:

```powershell
python main.py
```

By default, saved models are placed in directories such as:

```text
data/model_weights/MatrixFactorization/
data/model_weights/PopularityRecommender/
data/model_weights/UserKNNRecommender/
```

Each directory can contain multiple timestamped `.pkl` files. When `MODEL_PATH` points to a directory, the service loads the latest filename.

## Run the service

Select a saved model and start Uvicorn:

```powershell
$env:MODEL_PATH = "data/model_weights/PopularityRecommender"
python -m uvicorn recsys.serving.app:app --host 127.0.0.1 --port 8080
```

After startup, open:

- Swagger UI: <http://127.0.0.1:8080/docs>
- OpenAPI schema: <http://127.0.0.1:8080/openapi.json>

The application loads and validates the model during startup. Startup fails clearly if `MODEL_PATH` is missing, does not exist, contains no saved model, or points to an unsupported object.

## Configuration

| Environment variable | Required | Default | Purpose |
| --- | --- | --- | --- |
| `MODEL_PATH` | Yes | None | Project model `.pkl` file or directory containing saved models |
| `TRAIN_SET` | No | Dataset embedded in the model | Optional serialized `Dataset`; its user and item mappings must match the model |
| `FEEDBACK_PATH` | No | `data/feedback.csv` | CSV file used to store feedback and as the default evaluation input |

Example with all options:

```powershell
$env:MODEL_PATH = "data/model_weights/MatrixFactorization"
$env:TRAIN_SET = "data/train_set.pkl"
$env:FEEDBACK_PATH = "data/service/feedback.csv"
python -m uvicorn recsys.serving.app:app --host 127.0.0.1 --port 8080
```

Do not set `TRAIN_SET` unless you intentionally saved a separate compatible dataset. The model's embedded dataset is sufficient for normal use and for `remove_seen=true`.

## API overview

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/recommend` | Return top-K recommendations for a known user |
| `POST` | `/feedback` | Append user-item feedback to a CSV file |
| `POST` | `/evaluate` | Evaluate the loaded model with ranking metrics |

## Get recommendations

```http
GET /recommend?uid=1&k=10&remove_seen=true
```

Query parameters:

| Parameter | Required | Default | Description |
| --- | --- | --- | --- |
| `uid` | Yes | — | Raw user ID present in the model's training dataset |
| `k` | No | `10` | Positive number of recommendations requested |
| `remove_seen` | No | `false` | Exclude items the user interacted with during training |

PowerShell example:

```powershell
Invoke-RestMethod `
  -Uri "http://127.0.0.1:8080/recommend?uid=1&k=3&remove_seen=true" `
  -Method Get
```

Example response:

```json
{
  "recommendations": [
    ["50", 1.0],
    ["181", 0.95],
    ["258", 0.91]
  ],
  "query": {
    "uid": "1",
    "k": 3,
    "remove_seen": true
  }
}
```

If fewer than `k` eligible items exist, the response contains only the available items.

## Add feedback

```http
POST /feedback?uid=1&iid=50&rating=5
```

PowerShell example:

```powershell
Invoke-RestMethod `
  -Uri "http://127.0.0.1:8080/feedback?uid=1&iid=50&rating=5" `
  -Method Post
```

Example response:

```json
{
  "message": "Feedback added",
  "data": {
    "uid": "1",
    "iid": "50",
    "rating": 5.0,
    "time": "2026-11-02T12:00:00+00:00"
  }
}
```

The endpoint appends `uid,iid,rating,timestamp` to `FEEDBACK_PATH`. Ratings must be finite. Feedback is stored for later evaluation; adding feedback does not retrain or update the loaded model.

## Evaluate the model

```http
POST /evaluate
Content-Type: application/json
```

Request body:

```json
{
  "metrics": ["Recall(k=10)", "NDCG(k=10)", "AUC()"],
  "data": [
    ["1", "50", 5.0],
    ["2", "181", 4.0]
  ],
  "exclude_unknowns": true,
  "rating_threshold": 4.0
}
```

Fields:

| Field | Required | Default | Description |
| --- | --- | --- | --- |
| `metrics` | Yes | None | Non-empty list of `AUC()`, `NDCG(k=...)`, or `Recall(k=...)` |
| `data` | No | Stored feedback | User-item-rating rows used as evaluation data |
| `exclude_unknowns` | No | `true` | Remove rows containing users or items absent from training |
| `rating_threshold` | No | `1.0` | Minimum rating treated as a positive interaction |

PowerShell example:

```powershell
$body = @{
  metrics = @("Recall(k=10)", "NDCG(k=10)", "AUC()")
  data = @(
    @("1", "50", 5.0),
    @("2", "181", 4.0)
  )
  exclude_unknowns = $true
  rating_threshold = 4.0
} | ConvertTo-Json -Depth 4

Invoke-RestMethod `
  -Uri "http://127.0.0.1:8080/evaluate" `
  -Method Post `
  -ContentType "application/json" `
  -Body $body
```

Example response:

```json
{
  "result": {
    "AUC": 0.75,
    "NDCG@10": 0.86,
    "Recall@10": 1.0
  },
  "user_result": {
    "AUC": {"1": 0.75},
    "NDCG@10": {"1": 0.86},
    "Recall@10": {"1": 1.0}
  }
}
```

When `data` is omitted, the endpoint reads `FEEDBACK_PATH`. Passing an explicit empty list does not fall back to the file and returns a clear error. Undefined metric values are represented as JSON `null`.

Metric strings are parsed with an allowlist and literal arguments. Arbitrary Python expressions are not executed.

## Error responses

| Status | Typical cause |
| --- | --- |
| `400` | Invalid metric, unusable evaluation data, or unknown evaluation IDs when filtering is disabled |
| `404` | Recommendation requested for an unknown user |
| `422` | Missing fields, invalid types, non-finite ratings, non-positive `k`, or invalid query values |
| `503` | Model or training dataset is not loaded/fitted |
| `500` | Unexpected model/metric failure or feedback-storage error; details are logged on the server |

FastAPI validation errors include structured details describing the invalid field.

## Test the service

Install test dependencies and run the serving tests from the repository root:

```powershell
python -m pip install -r requirements-test.txt
python -m pytest tests/serving -v
```

The tests use temporary model and feedback files. They cover:

- application startup and shutdown;
- loading a saved model with its embedded training dataset;
- optional compatible and incompatible `TRAIN_SET` files;
- known and unknown users;
- `remove_seen` behavior;
- invalid recommendation parameters;
- finite and non-finite feedback;
- valid and invalid metric expressions;
- empty, malformed, known, and unknown evaluation data;
- JSON `null` for undefined metrics;
- model readiness even when evaluation has no positive items;
- internal model failures and feedback-file read/write failures returning JSON `500` responses with server-side logs.

## Limitations and safety

- The service loads pickle files. Only use models and datasets from trusted sources.
- Feedback does not automatically retrain the model.
- Model state is loaded once during application startup.
- The feedback lock protects writes inside one Python process; it is not a distributed lock for multiple server processes.
- This service is intended as a simple project interface, not a production deployment with authentication, authorization, monitoring, or distributed storage.
