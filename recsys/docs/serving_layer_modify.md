# Serving Layer — Modifications & Checklist Status

Tracks all modifications made to [`recsys/serving/app.py`](../serving/app.py) and [`tests/serving/test_app.py`](../../tests/serving/test_app.py), compared against [`serving-layer-improvements.md`](serving-layer-improvements.md).

---

## Modifications Applied

### 1. Live Feedback Updates & Retraining (`app.py`)
- Added thread-safe `_model_lock` (`RLock`) and in-memory `_live_seen` (replayed from `feedback.csv` on `lifespan` startup).
- **`POST /feedback`**: accepts optional `basket_id`, appends to `feedback.csv`, records `_live_seen[uid].add(iid)` (immediately excluded when `remove_seen=true`), and invokes `model.partial_fit(uid, iid, rating)` when supported (reporting `"partial_fit_applied"` in the response).
- **`POST /retrain`**: merges base `train_set` + `feedback.csv` (keep-latest policy), builds a fresh `Dataset`, fits a deep-copied model off to the side, and atomically swaps `model, train_set` under `_model_lock` (clearing `_live_seen`).

### 2. Multi-Paradigm Recommendation Endpoints (`app.py`)
- **`GET /recommend`**: now basket-aware when the loaded model implements `rank_basket()` and `train_set.baskets` is present, and filters `_live_seen[uid]` when `remove_seen=true`.
- **`POST /recommend/within-basket`**: accepts `{"uid": ..., "current_basket": [...], "k": 10}`, delegates to `model.recommend_within_basket()` (or falls back to static `recommend()` excluding `current_basket`).
- **`POST /recommend/next-item`**: accepts `{"uid": ..., "recent_items": [...], "k": 10, "remove_seen": false}`, delegates to `model.recommend_next_item()` (or falls back to static `recommend()`).

### 3. Expanded `/evaluate` Metric Allowlist (`app.py`)
- Registered `Precision`, `MAE`, `MSE`, and `RMSE` in `ALLOWED_METRIC_NAMES` alongside `AUC`, `NDCG`, and `Recall`.
- Split `BaseMethod.organize_metrics()` into `ranking_metrics` and `rating_metrics` and forwarded both to `BaseMethod.eval()`.

---

## Improvement Checklist Status (`serving-layer-improvements.md`)

| # | Task | Status |
| :--- | :--- | :--- |
| 1 | Immediate `live_seen` filtering + `POST /retrain` atomic swap | **Done** |
| 2 | Support `model.partial_fit()` on `POST /feedback` | **Done** |
| 3 | Add `POST /recommend/within-basket` endpoint | **Done** |
| 4 | Add `POST /recommend/next-item` endpoint | **Done** |
| 5 | Basket-aware `/recommend` & optional `basket_id` on `/feedback` | **Done** |
| 6 | Register `Precision`, `MAE`, `MSE`, `RMSE` in `/evaluate` allowlist | **Done** |
