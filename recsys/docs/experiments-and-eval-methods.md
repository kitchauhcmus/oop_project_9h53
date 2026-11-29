# Experiments, Evaluation Methods, and Data Parsers

This document describes the experiments implemented in `examples/`, compares every evaluation method in `recsys/eval_methods/`, and explains how each parsed data field (`UIR`, `UIRT`, `UBIT`, `UBITJson`) flows through the pipeline.

---

## 1. Implemented Experiment Scripts

| Script | Dataset (default) | Parser (`fmt`) | Evaluation Method | Models | Metrics |
| :--- | :--- | :--- | :--- | :--- | :--- |
| [`main.py`](../../main.py) | MovieLens 100K | `UIR` | `RatioSplit` | MF, Popularity, UserKNN | Recall@10, NDCG@10, AUC |
| [`examples/timestamp_uirt_experiment.py`](../../examples/timestamp_uirt_experiment.py) | MovieLens 100K | `UIRT` | `TimestampSplit` | All 6 models | All 7 metrics (4 ranking + 3 rating) |
| [`examples/tafeng_ubit_experiment.py`](../../examples/tafeng_ubit_experiment.py) | Ta Feng Grocery | `UBIT` | `NextBasketEvaluation` | All 6 models | All 4 ranking metrics |
| [`examples/tafeng_ubitjson_experiment.py`](../../examples/tafeng_ubitjson_experiment.py) | Ta Feng Grocery | `UBITJson` | `NextBasketEvaluation` | All 6 models | All 4 ranking metrics |

**All 6 implemented models:** `GlobalAvgRecommender`, `PopularityRecommender`, `UserKNNRecommender`, `MatrixFactorization`, `NMF`, `BPR`.

**All 7 implemented metrics:**
- **Ranking (4):** `AUC`, `NDCG@K`, `Precision@K`, `Recall@K`
- **Rating (3):** `MAE`, `MSE`, `RMSE` *(supported by `BaseMethod`, `RatioSplit`, and `TimestampSplit`; intentionally rejected by `NextBasketEvaluation`)*

**Supporting fixes enabled for these experiments:**
- [`recsys/experiment/experiment.py`](../experiment/experiment.py): Updated `Experiment._validate_metrics()` to accept `(RankingMetric, RatingMetric)` so rating metrics run through `Experiment` alongside ranking metrics.
- [`recsys/utils/download.py`](../utils/download.py): Added a standard `User-Agent` header in `_download()` so Cloudflare-hosted Cornac mirrors (including Ta Feng's `basket.zip`) return `200 OK` instead of `403 Forbidden`.

### Running the Experiments

```powershell
python -m examples.timestamp_uirt_experiment
python -m examples.tafeng_ubit_experiment
python -m examples.tafeng_ubitjson_experiment
```

All three scripts also support `--data <path>`, `--test-size`, `--val-size`, `--k`, `--epochs`, `--seed`, and `--output`.

---

## 2. Differences Between Evaluation Methods

All evaluation methods inherit from [`BaseMethod`](../eval_methods/base_method.py), which owns ID mapping, dataset construction, metric normalization, model fitting, timing, and result packaging.

| Aspect | `BaseMethod.from_splits` | `RatioSplit` | `TimestampSplit` | `NextBasketEvaluation` |
| :--- | :--- | :--- | :--- | :--- |
| **Input `fmt`** | `UIR`, `UIRT` | `UIR`, `UIRT` | `UIRT` only | `UBI`, `UBIT`, `UBITJson` |
| **How data is split** | Caller supplies pre-split `train_data`, `test_data`, `val_data` | Random permutation of all interactions (`seed`-reproducible) | Chronological sort by timestamp; split by explicit `val_timestamp`/`test_timestamp` cutoffs or `val_size`/`test_size` | Per-user chronological basket sequence split (each user keeps ≥ 1 training basket; test allocated before val) |
| **Duplicate `(user, item)` pairs** | Rejected across splits (`_allow_pair_overlap = False`); deduplicated within a split by `Dataset.build` | Rejected before splitting (`_check_unique_pairs`) | Rejected before splitting (`_check_unique_pairs`) | **Allowed across splits** (`_allow_pair_overlap = True`) because users routinely re-purchase items in later baskets |
| **Empty eval split after unknown filtering** | Raises `ValueError` | Raises `ValueError` | Allowed (`_allow_empty_eval = True` → `_EmptyEvaluationDataset`) | Allowed (`_allow_empty_eval = True` → `_EmptyEvaluationDataset`) |
| **Supported metrics** | Ranking + Rating | Ranking + Rating | Ranking + Rating | **Ranking only** (`RatingMetric` raises `ValueError`) |
| **Candidate set during ranking** | All known items excluding user's train/val positives | Same as `BaseMethod` | Same as `BaseMethod` | **Full training catalog** (`np.arange(train_set.num_items)`), since previously bought items can be bought again in the next basket |
| **Evaluation granularity** | One ranking per test user | One ranking per test user | One ranking per test user | One ranking **per target basket** (averaged per user, then across users); calls `model.rank_basket(user, candidates, history)` if available |
| **Best suited for** | Fixed external benchmarks | Standard offline rating/ranking comparison | Realistic temporal train-past / test-future evaluation | Sequential grocery / e-commerce repeat-purchase recommendation |

---

## 3. How Each Parsed Field Is Used in the Pipeline

`Reader.read()` in [`recsys/data/reader.py`](../data/reader.py) parses raw delimited files into typed tuples. Below is how every field is consumed downstream.

### 3.1 `UIR` — `(user_id, item_id, rating)`
- **`user_id`, `item_id` (str):** Validated as non-missing, then mapped to contiguous integer IDs (`uid_map`, `iid_map`) in `Dataset.build()`.
- **`rating` (float):**
  - Stored in `Dataset.uir_tuple[2]` and `Dataset.csr_matrix` for model training (`MF`, `NMF`, `UserKNN`, `GlobalAvg`, `BPR`).
  - Compared against `rating_threshold` (e.g., `4.0` on MovieLens) in `ranking_eval()` to separate positive ground-truth items from negatives.
  - Compared directly against `model.score()` in `rating_eval()` for `MAE`, `MSE`, and `RMSE`.

### 3.2 `UIRT` — `(user_id, item_id, rating, timestamp)`
- **`user_id`, `item_id`, `rating`:** Same as `UIR`.
- **`timestamp` (int):**
  - Parsed as an integer Unix timestamp by `Reader.read(..., fmt="UIRT")` and stored on `Dataset.timestamps`.
  - **In `RatioSplit`:** Stored on the `Dataset` but **not** used for splitting (rows are shuffled randomly).
  - **In `TimestampSplit` (`examples/timestamp_uirt_experiment.py`):** Actively drives the split — interactions are sorted ascending by `timestamp`, cutoff timestamps are resolved via `bisect_left`, and all interactions at or after a cutoff belong to the later split (preventing future-to-past data leakage).

### 3.3 `UBIT` — `(user_id, basket_id, item_id, timestamp)`
Parsed by `ubit_parser()` in [`recsys/data/reader.py`](../data/reader.py) and loaded from Ta Feng via `tafeng.load_basket(fmt="UBIT")`.
- **`user_id`, `item_id` (str):** Mapped to integer IDs in `Dataset`.
- **`basket_id` (str):** Used by `NextBasketEvaluation._group_baskets()` to group items purchased in the same transaction into a single basket per user (deduplicating repeated items within the same basket).
- **`timestamp` (int):** Used to order each user's baskets chronologically (using `max(timestamp)` within a basket if multiple rows exist).
- **Projection to `Dataset`:** `NextBasketEvaluation._interactions()` converts each split's baskets into implicit `(user_id, item_id, 1.0)` tuples so all existing `BaseRecommender` models can train on `train_set` without modification, while storing the ordered inner-ID basket histories on `train_set.baskets`, `val_set.baskets`, and `test_set.baskets`.

### 3.4 `UBITJson` — `(user_id, basket_id, item_id, timestamp, extra_data)`
Parsed by `ubitjson_parser()` in [`recsys/data/reader.py`](../data/reader.py) and loaded from Ta Feng via `tafeng.load_basket(fmt="UBITJson")`.
- **`user_id`, `basket_id`, `item_id`, `timestamp`:** Used identically to `UBIT`.
- **`extra_data` (`dict` or `list`):**
  - Parsed from the 5th column via `json.loads()` with fallback to `ast.literal_eval()` (supporting both standard JSON and Cornac's single-quoted Python dict strings, e.g. `{'quantity': 2, 'price': 30}` in Ta Feng).
  - Validated for schema length (`5` fields) by `NextBasketEvaluation._group_baskets()`.
  - **Not yet consumed by the current 6 models**, which operate on `(user, item, 1.0)` interactions and basket item sequences. Consequently, `tafeng_ubit_experiment.py` and `tafeng_ubitjson_experiment.py` produce identical evaluation scores today, while `UBITJson` preserves the parsed transaction metadata for future context-aware, price-aware, or quantity-weighted models.

---

## 4. Recorded Experiment Results

### 4.1 MovieLens 100K — `UIRT` + `TimestampSplit`
Run via `python -m examples.timestamp_uirt_experiment` (`100,000` rows, `test_size=0.2`, `val_size=0.1`, `rating_threshold=4.0`, `epochs=20`, `seed=123`):

| Model | MAE | MSE | RMSE | AUC | NDCG@10 | Precision@10 | Recall@10 | Train (s) | Test (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `GlobalAvgRecommender` | 1.0032 | 1.3857 | 1.1772 | 0.0000 | 0.0129 | 0.0037 | 0.0189 | 0.0012 | 0.0475 |
| `PopularityRecommender` | 3.3862 | 12.7528 | 3.5711 | 0.7934 | 0.1221 | 0.0988 | 0.0761 | 0.0009 | 0.0744 |
| `UserKNNRecommender` | 2.7287 | 8.9554 | 2.9926 | 0.7283 | 0.1051 | 0.0963 | 0.0643 | 0.0064 | 0.1063 |
| **`MatrixFactorization`** | **0.7979** | **1.0377** | **1.0187** | 0.7469 | 0.1205 | 0.0815 | **0.1179** | 26.2876 | 0.0779 |
| `NMF` | 0.8604 | 1.2125 | 1.1012 | 0.7315 | 0.0000 | 0.0000 | 0.0000 | 0.3618 | 0.0550 |
| **`BPR`** | 2.7022 | 8.7770 | 2.9626 | **0.7936** | **0.1245** | **0.1000** | 0.0748 | 3.5335 | 0.0693 |

**Observations:**
- Explicit rating predictors (`MatrixFactorization`, `NMF`, `GlobalAvg`) achieve low `MAE`/`RMSE` (`0.80–1.00` MAE), whereas ranking-oriented models (`BPR`, `Popularity`, `UserKNN`) output scores not calibrated to the 1–5 rating scale (`MAE` ~2.7–3.4) but rank strongly.
- `BPR` leads on `AUC`, `NDCG@10`, and `Precision@10`; `MatrixFactorization` leads on `MAE`/`MSE`/`RMSE` and `Recall@10`.

### 4.2 Ta Feng Grocery — `UBIT` & `UBITJson` + `NextBasketEvaluation`
Run via `python -m examples.tafeng_ubit_experiment` and `python -m examples.tafeng_ubitjson_experiment` (`817,741` rows, `test_size=0.2`, `val_size=0.1`, `epochs=20`, `seed=123`):

| Model | AUC | NDCG@10 | Precision@10 | Recall@10 | Train (s) | Test (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `GlobalAvgRecommender` | 0.0000 | 0.0001 | 0.0001 | 0.0002 | 0.0080 | 18.36 |
| `PopularityRecommender` | 0.8594 | 0.0553 | 0.0236 | 0.0652 | 0.0068 | 25.63 |
| **`UserKNNRecommender`** | 0.1049 | 0.0692 | **0.0322** | **0.0688** | 0.0451 | 72.82 |
| `MatrixFactorization` | 0.4982 | 0.0001 | 0.0001 | 0.0001 | 171.25 | 59.63 |
| `NMF` | 0.5449 | 0.0000 | 0.0000 | 0.0000 | 3.64 | 44.49 |
| **`BPR`** | **0.8643** | **0.0695** | 0.0251 | 0.0669 | 25.80 | 40.08 |

**Observations:**
- **Pairwise implicit ranking (`BPR`)** dominates overall (`AUC = 0.8643`, `NDCG@10 = 0.0695`) because it samples unobserved items as negatives.
- **Pointwise rating models (`MF`, `NMF`)** perform near-random (`AUC ≈ 0.50–0.54`) because `NextBasketEvaluation` assigns all observed basket items a constant implicit rating of `1.0`, giving MSE/NMF no negative signal.
- **`UserKNNRecommender`** achieves the best Top-10 precision and recall (`Precision@10 = 0.0322`, `Recall@10 = 0.0688`), but low `AUC` (`0.1049`): with ~23,800 sparse products and `k_neighbors=20`, ~90% of the catalog receives a score of `0.0`, and this repo's strict `>` `AUC` counts `0.0 == 0.0` ties as `0` rather than `0.5` (the same reason `GlobalAvgRecommender` scores `AUC = 0.0000`).
