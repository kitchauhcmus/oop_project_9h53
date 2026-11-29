# Serving Layer — Known Problems & Proposed Solutions

This document is a handoff checklist for improving [`recsys/serving/app.py`](../serving/app.py) to support live feedback updates, new recommendation paradigms (next-basket, within-basket, next-item), and the newly added metrics.

---

## Summary Table

| # | Priority | Area | Target File(s) |
| :--- | :--- | :--- | :--- |
| 1 | **P0** | Immediate `live_seen` filtering + background `POST /retrain` with atomic model swap | `recsys/serving/app.py`, `tests/serving/test_app.py` |
| 2 | **P1** | Support `model.partial_fit()` on `POST /feedback` for instant weight updates | `recsys/serving/app.py`, `recsys/models/base.py` |
| 3 | **P1** | Add `POST /recommend/within-basket` endpoint (cart completion) | `recsys/serving/app.py`, `tests/serving/test_app.py` |
| 4 | **P1** | Add `POST /recommend/next-item` endpoint (sequential / session-based) | `recsys/serving/app.py`, `tests/serving/test_app.py` |
| 5 | **P1** | Support `rank_basket()` in `/recommend` and optional `basket_id` in `/feedback` | `recsys/serving/app.py`, `tests/serving/test_app.py` |
| 6 | **P2** | Register `Precision`, `MAE`, `MSE`, `RMSE` in `ALLOWED_METRIC_NAMES` on `/evaluate` | `recsys/serving/app.py`, `tests/serving/test_app.py` |

---

## Detailed Problems & Solutions

### 1. `/feedback` Does Not Affect `/recommend` (`P0`)
- **Files:** [`recsys/serving/app.py`](../serving/app.py) (lines 124–171), [`tests/serving/test_app.py`](../../tests/serving/test_app.py)
- **Problem:**
  - `POST /feedback` appends `(uid, iid, rating, time)` to `data/feedback.csv`, but the live in-memory `model` and `train_set` never see those new interactions.
- **Solution:**
  - **Immediate seen-item filtering:** Maintain an in-memory `live_seen: dict[str, set[str]]` (guarded by `_feedback_lock`, replayed from `feedback.csv` on `lifespan` startup). Update `live_seen[uid].add(iid)` on `POST /feedback` and exclude `live_seen[uid]` in `GET /recommend?remove_seen=true`.
  - **Background retrain + atomic swap (`POST /retrain`, or auto-triggered every `N` feedback rows):**
    1. Merge original `train_set` interactions with `feedback.csv` (deduplicating with keep-latest policy).
    2. Build a new `Dataset` and fit a **fresh model copy** off to the side so live `/recommend` calls are never blocked or left half-fitted.
    3. Persist with `new_model.save()` and atomically swap `model, train_set = new_model, new_dataset` under a lock.
- **Done when:** A newly submitted feedback item is immediately excluded when `remove_seen=true`, and `POST /retrain` updates predictions cleanly (including new users/items) without breaking concurrent `/recommend` requests.

---

### 2. Optional Online Updates via `model.partial_fit()` (`P1`)
- **Files:** [`recsys/serving/app.py`](../serving/app.py), [`recsys/models/base.py`](../models/base.py)
- **Problem:**
  - Full retraining on every feedback event is too slow for large datasets like Ta Feng, while waiting for a batch retrain delays personalization.
- **Solution:**
  - When a model implements `partial_fit(raw_uid, raw_iid, rating)` (e.g., `PopularityRecommender`, `GlobalAvgRecommender`, `UserKNNRecommender`, `MatrixFactorization`, `BPR`), call it inside `POST /feedback` under a `threading.RLock()` right after writing to `feedback.csv`.
  - Fall back gracefully to Pattern #1 (`live_seen` + periodic `/retrain`) for models without `partial_fit()` (such as `NMF`).
- **Done when:** Models implementing `partial_fit()` reflect new feedback immediately in `/recommend` without waiting for a full `/retrain`.

---

### 3. Add `POST /recommend/within-basket` for Cart Completion (`P1`)
- **Files:** [`recsys/serving/app.py`](../serving/app.py), [`tests/serving/test_app.py`](../../tests/serving/test_app.py)
- **Problem:**
  - `GET /recommend` only takes `uid`, `k`, and `remove_seen` — it cannot accept a live partial cart (`current_basket`) for within-basket recommendation (`BasketItemKNN`).
- **Solution:**
  - Add a Pydantic request schema and endpoint:
    ```json
    POST /recommend/within-basket
    {
      "uid": "1104905",
      "current_basket": ["4710199010372", "84501297329"],
      "k": 10
    }
    ```
  - Map known `current_basket` IDs via `train_set.iid_map`, exclude them from `candidates`, call `model.rank_within_basket(...)` (or fall back to `model.rank(...)`), and return the top-`k` raw item IDs with scores.
- **Done when:** Items already in `current_basket` are never returned, unknown `current_basket` items are handled gracefully, and unit tests pass.

---

### 4. Add `POST /recommend/next-item` for Sequential / Session Recommendation (`P1`)
- **Files:** [`recsys/serving/app.py`](../serving/app.py), [`tests/serving/test_app.py`](../../tests/serving/test_app.py)
- **Problem:**
  - `GET /recommend` returns `404` for unknown users and cannot accept an ordered `recent_items` sequence for sequential models like `FPMC` or session-based models.
- **Solution:**
  - Add `POST /recommend/next-item` accepting `{"uid": "1", "recent_items": ["10", "25", "50"], "k": 10, "remove_seen": true}` (with `uid` optional for anonymous session models).
  - Map `recent_items` to inner IDs, call `model.rank_next_item(inner_uid, candidates, item_history)` (falling back to `model.rank(...)` when `uid` is known), and return top-`k` recommendations.
- **Done when:** Sequential models like `FPMC` use `recent_items` in `/recommend/next-item`, and invalid/empty inputs return clean `422`/`404` responses.

---

### 5. Basket-Aware `/recommend` & `basket_id` on `/feedback` (`P1`)
- **Files:** [`recsys/serving/app.py`](../serving/app.py), [`tests/serving/test_app.py`](../../tests/serving/test_app.py)
- **Problem:**
  - When serving a true next-basket model (`UPCF` / `TIFUKNN` implementing `rank_basket()`), `GET /recommend` currently calls static `model.recommend()` instead of passing `train_set.baskets[inner_uid]`.
  - `POST /feedback` logs `(uid, iid, rating, time)` without an optional `basket_id`, so new grocery transactions cannot be grouped into baskets.
- **Solution:**
  - If the loaded model overrides `rank_basket()` and `train_set` has `.baskets`, use `rank_basket(inner_uid, candidates, train_set.baskets[inner_uid])` inside `/recommend` (with `remove_seen=false` default already matching repeat-purchase behavior).
  - Add an optional `basket_id: str | None = None` query parameter to `POST /feedback` and include it in the persisted feedback log when provided.
- **Done when:** Both static models (MovieLens / Ta Feng `BPR`) and basket-sequence models (`UPCF`) work seamlessly through `/recommend`.

---

### 6. Expand `/evaluate` Metric Allowlist (`P2`)
- **Files:** [`recsys/serving/app.py`](../serving/app.py) (line 31), [`tests/serving/test_app.py`](../../tests/serving/test_app.py)
- **Problem:**
  - `ALLOWED_METRIC_NAMES` currently only includes `{"AUC": AUC, "NDCG": NDCG, "Recall": Recall}`, excluding `Precision`, `MAE`, `MSE`, and `RMSE`.
- **Solution:**
  - Register `Precision`, `MAE`, `MSE`, and `RMSE` in `ALLOWED_METRIC_NAMES` and pass `rating_metrics` through `BaseMethod.eval()` (splitting ranking vs. rating metrics just like `BaseMethod.evaluate()`).
- **Done when:** `POST /evaluate` accepts `["Precision(k=10)", "MAE()", "RMSE()"]` alongside existing metrics without breaking existing error contracts.

---

## Verification Commands
```powershell
python -m pytest tests/serving -q
python -m pytest tests -q
```
