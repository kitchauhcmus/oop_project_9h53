# Recommendation Service

This package exposes a trained recommender through a FastAPI HTTP API. It can
return recommendations, collect feedback, and evaluate the loaded model with
ranking metrics.

## Requirements

Install the project dependencies from the repository root:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The service requires a fitted model saved by `BaseRecommender.save()`. Saved
models contain their training dataset, which is used to map user and item IDs.

## Run the service

The included launcher uses the latest saved `PopularityRecommender` model in
`data/model_weights/PopularityRecommender`:

```powershell
.\.venv\Scripts\python.exe deploy.py
```

Alternatively, select a model and start Uvicorn directly:

```powershell
$env:MODEL_PATH = "data/model_weights/PopularityRecommender"
.\.venv\Scripts\python.exe -m uvicorn recsys.serving.app:app --host 127.0.0.1 --port 8080
```

After startup, open the interactive API documentation at:

- Swagger UI: <http://127.0.0.1:8080/docs>
- OpenAPI schema: <http://127.0.0.1:8080/openapi.json>

## Configuration

| Environment variable | Required | Default | Purpose |
| --- | --- | --- | --- |
| `MODEL_PATH` | Yes | Set by `deploy.py` | Model `.pkl` file or a model directory. When a directory is provided, the latest filename is loaded. |
| `TRAIN_SET` | No | Training set embedded in the model | Optional serialized `Dataset`. Its user and item mappings must match the model's embedded dataset. |
| `FEEDBACK_PATH` | No | `data/feedback.csv` | CSV file used to store feedback and as the default evaluation input. |

## API endpoints

### Get recommendations

```http
GET /recommend?uid=1&k=10&remove_seen=true
```

Query parameters:

| Parameter | Required | Default | Description |
| --- | --- | --- | --- |
| `uid` | Yes | — | Raw user ID present in the training set. |
| `k` | No | `10` | Number of recommendations. Must be a positive integer. |
| `remove_seen` | No | `false` | Exclude items the user interacted with during training. |

Example response:

```json
{
  "recommendations": [
    ["50", 1.0],
    ["181", 0.95]
  ],
  "query": {
    "uid": "1",
    "k": 2,
    "remove_seen": true
  }
}
```

An unknown user returns `404`. Invalid query values return `422`.

### Add feedback

```http
POST /feedback?uid=1&iid=50&rating=5
```

The endpoint appends a row containing the user ID, item ID, rating, and UTC
timestamp to the configured feedback CSV file. Ratings must be finite numbers.
Feedback is stored for later evaluation; it does not retrain the loaded model.

Example response:

```json
{
  "message": "Feedback added",
  "data": {
    "uid": "1",
    "iid": "50",
    "rating": 5.0,
    "time": "2026-10-25T12:00:00+00:00"
  }
}
```

### Evaluate the model

```http
POST /evaluate
Content-Type: application/json
```

Example request body:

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

Request fields:

| Field | Required | Default | Description |
| --- | --- | --- | --- |
| `metrics` | Yes | — | Non-empty list containing `AUC()`, `NDCG(k=...)`, or `Recall(k=...)`. |
| `data` | No | Feedback CSV | User-item-rating rows. When omitted, stored feedback is used. |
| `exclude_unknowns` | No | `true` | Remove rows containing users or items absent from training. |
| `rating_threshold` | No | `1.0` | Minimum rating treated as a positive interaction. |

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

When a metric cannot be calculated, its result is returned as JSON `null`.
Malformed metrics or unusable evaluation data return `400`.

## Test the service

Install the test dependencies and run the serving tests:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-test.txt
.\.venv\Scripts\python.exe -m pytest tests/serving -q
```
