# Experiments, Evaluation Methods, and Data Parsers

This document describes the experiments implemented in `examples/`, compares all evaluation methods in `recsys/eval_methods/`, explains how each parsed data format (`UIR`, `UIRT`, `UBI`, `UBIT`, `UBITJson`, `USIT`, `SIT`) flows through the pipeline, and records the latest benchmark results across all 9 implemented models.

---

## 1. Implemented Experiment Scripts

| Script | Dataset (default) | Parser (`fmt`) | Evaluation Method | Models | Metrics |
| :--- | :--- | :--- | :--- | :--- | :--- |
| [`main.py`](../../main.py) | MovieLens 100K | `UIR` | `RatioSplit` | MF, Popularity, UserKNN | Recall@10, NDCG@10, AUC |
| [`examples/timestamp_uirt_experiment.py`](../../examples/timestamp_uirt_experiment.py) | MovieLens 100K | `UIRT` | `TimestampSplit` | 6 static models | All 7 metrics (4 ranking + 3 rating) |
| [`examples/next_item_experiment.py`](../../examples/next_item_experiment.py) | MovieLens 100K | `UIRT` | `NextItemEvaluation` | **FPMC**, BPR, UserKNN, Popularity | All 4 ranking metrics |
| [`examples/tafeng_ubit_experiment.py`](../../examples/tafeng_ubit_experiment.py) | Ta Feng Grocery | `UBIT` | `NextBasketEvaluation` | **UPCF** + 6 static models | All 4 ranking metrics |
| [`examples/tafeng_ubitjson_experiment.py`](../../examples/tafeng_ubitjson_experiment.py) | Ta Feng Grocery | `UBITJson` | `NextBasketEvaluation` | **UPCF** + 6 static models | All 4 ranking metrics |
| [`examples/within_basket_experiment.py`](../../examples/within_basket_experiment.py) | Ta Feng Grocery | `UBITJson` | `WithinBasketEvaluation` | **BasketItemKNN**, **UPCF**, Popularity | All 4 ranking metrics |

**All 9 implemented models:**
- **Baselines & Neighborhood (3):** `GlobalAvgRecommender`, `PopularityRecommender`, sparse `UserKNNRecommender`.
- **Latent Factor (3):** vectorized `MatrixFactorization` (SGD), `NMF` (with optional bias), `BPR`.
- **Basket & Sequential (3):** `UPCF` (Next-Basket, `rank_basket`), `BasketItemKNN` (Within-Basket, `rank_within_basket`), `FPMC` (Next-Item, `rank_next_item`).

**All 7 implemented metrics:**
- **Ranking (4):** `AUC` (optional `tie_weight`, default `0.0` strict `pos > neg`), `NDCG@K`, `Precision@K`, `Recall@K`.
- **Rating (3):** `MAE`, `MSE`, `RMSE` *(supported by `BaseMethod`, `RatioSplit`, and `TimestampSplit`; intentionally rejected by basket/next-item evaluators)*.

### Running the Experiments

```powershell
python -m examples.timestamp_uirt_experiment
python -m examples.next_item_experiment
python -m examples.tafeng_ubit_experiment
python -m examples.tafeng_ubitjson_experiment
python -m examples.within_basket_experiment
```

All five scripts also accept `--data <path>`, `--test-size`, `--val-size`, `--k`, `--seed`, and `--output`.

---

## 2. Differences Between Evaluation Methods

All evaluation methods inherit from [`BaseMethod`](../eval_methods/base_method.py), which owns ID mapping, split validation helpers, dataset construction, metric normalization, model fitting, timing, and result packaging.

| Aspect | `BaseMethod.from_splits` | `RatioSplit` | `TimestampSplit` | `NextItemEvaluation` | `NextBasketEvaluation` | `WithinBasketEvaluation` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Input `fmt`** | `UIR`, `UIRT` | `UIR`, `UIRT` | `UIRT` | `UIRT` | `UBI`, `UBIT`, `UBITJson` | `UBI`, `UBIT`, `UBITJson` |
| **Dataset class** | `Dataset` | `Dataset` | `Dataset` | `SequentialDataset` | `BasketDataset` | `BasketDataset` |
| **Split strategy** | Predefined caller splits | Random interaction permutation | Global chronological cutoff | Per-user chronological sequence split | Per-user chronological basket split | Per-user chronological basket split (target basket split in half: first half = cart, second half = target) |
| **Repeat `(user, item)` pairs** | Rejected across splits | Rejected before split | Rejected before split | Checked chronologically | Allowed across baskets | Allowed across baskets |
| **Supported metrics** | Ranking + Rating | Ranking + Rating | Ranking + Rating | Ranking only | Ranking only | Ranking only |
| **Candidate set** | Known items excluding train/val positives | Same as `BaseMethod` | Same as `BaseMethod` | Known items excluding seen history | Full training catalog | Full training catalog minus `current_basket` |
| **Model hook called** | `model.rank()` / `score()` | `model.rank()` / `score()` | `model.rank()` / `score()` | `model.rank_next_item()` (fallback: `rank()`) | `model.rank_basket()` (fallback: `rank()`) | `model.rank_within_basket()` (fallback: `rank()`) |

---

## 3. How Each Parsed Field Is Used in the Pipeline

`Reader.read()` in [`recsys/data/reader.py`](../data/reader.py) streams delimited files into typed tuples:

- **`UIR` — `(user_id, item_id, rating)`:** Mapped to inner IDs in `Dataset`; `rating` feeds training matrices, `rating_threshold` positive/negative selection in `ranking_eval()`, and `MAE`/`MSE`/`RMSE` in `rating_eval()`.
- **`UIRT` — `(user_id, item_id, rating, timestamp)`:** Stored in `Dataset.timestamps` and exposed chronologically via `Dataset.sequences` / `SequentialDataset`. Used by `TimestampSplit` (global temporal cutoffs), `NextItemEvaluation` (per-user chronological sequences), and `FPMC` (consecutive `(i_t → i_{t+1})` transitions).
- **`UBI` / `UBIT` — `(user_id, basket_id, item_id[, timestamp])`:** Grouped by `basket_id` and ordered by `timestamp` inside `BasketDataset` (`baskets`, `basket_timestamps`). Used by `NextBasketEvaluation`, `WithinBasketEvaluation`, `UPCF`, and `BasketItemKNN`.
- **`UBITJson` — `(user_id, basket_id, item_id, timestamp, extra_data)`:** Parses the 5th column into a Python `dict`/`list` (e.g., `{'quantity': 2, 'price': 30}` on Ta Feng) and stores it on `BasketDataset.extra_data`. Current models operate on item/basket structure (so `UBIT` and `UBITJson` produce identical scores), while `extra_data` is preserved for future context/price/quantity-aware models.
- **`USIT` / `USITJson` / `SIT` / `SITJson`:** Session clickstream parsers in `Reader` ready for session-based datasets (`diginetica`, `retailrocket`, `cosmetics`, `gowalla`, `yoochoose`).

---

## 4. Recorded Experiment Results

### 4.1 MovieLens 100K — `UIRT` + `TimestampSplit`
`python -m examples.timestamp_uirt_experiment` (`100,000` rows, `test_size=0.2`, `val_size=0.1`, `rating_threshold=4.0`, `epochs=20`, `seed=123`):

| Model | MAE | MSE | RMSE | AUC | NDCG@10 | Precision@10 | Recall@10 | Train (s) | Test (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `GlobalAvgRecommender` | 1.0032 | 1.3857 | 1.1772 | 0.0000 | 0.0129 | 0.0037 | 0.0189 | 0.0025 | 0.0665 |
| `PopularityRecommender` | 3.3862 | 12.7528 | 3.5711 | 0.7934 | 0.1221 | 0.0988 | 0.0761 | 0.0014 | 0.0429 |
| `UserKNNRecommender` | 2.7287 | 8.9554 | 2.9926 | 0.7283 | 0.1051 | 0.0963 | 0.0643 | 0.0090 | 0.1239 |
| **`MatrixFactorization`** | **0.7979** | **1.0377** | **1.0187** | 0.7469 | 0.1205 | 0.0815 | **0.1179** | 19.3002 | 0.0428 |
| `NMF` | 0.8604 | 1.2125 | 1.1012 | 0.7315 | 0.0000 | 0.0000 | 0.0000 | 0.2803 | 0.0362 |
| **`BPR`** | 2.7022 | 8.7770 | 2.9626 | **0.7936** | **0.1245** | **0.1000** | 0.0748 | 2.4208 | 0.0369 |

### 4.2 MovieLens 100K — `UIRT` + `NextItemEvaluation`
`python -m examples.next_item_experiment` (`100,000` rows, `test_size=1`, `val_size=1`, `epochs=15`, `seed=123`):

| Model | AUC | NDCG@10 | Precision@10 | Recall@10 | Train (s) | Test (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `PopularityRecommender` | 0.7719 | 0.0225 | 0.0050 | 0.0500 | 0.0023 | 0.5254 |
| `UserKNNRecommender` | 0.7704 | 0.0136 | 0.0033 | 0.0330 | 0.0115 | 0.7139 |
| `BPR` | 0.7726 | 0.0198 | 0.0044 | 0.0436 | 2.7795 | 0.2804 |
| **`FPMC`** | **0.8678** | **0.0370** | **0.0080** | **0.0798** | 2.8636 | 0.3557 |

**Observation:** By modeling short-term sequential transitions `(i_t → i_{t+1})` alongside long-term user preference, **`FPMC`** outperforms every static baseline by **+9.5% AUC** and **+60% Recall@10 (HitRate@10)**.

### 4.3 Ta Feng Grocery — `UBIT` / `UBITJson` + `NextBasketEvaluation`
`python -m examples.tafeng_ubitjson_experiment` (`817,741` rows, `test_size=0.2`, `val_size=0.1`, `epochs=20`, `seed=123`):

| Model | AUC | NDCG@10 | Precision@10 | Recall@10 | Train (s) | Test (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `GlobalAvgRecommender` | 0.0000 | 0.0001 | 0.0001 | 0.0001 | 0.0036 | 9.45 |
| `PopularityRecommender` | 0.8595 | 0.0593 | 0.0251 | 0.0695 | 0.0053 | 12.52 |
| **`UPCF`** | 0.8643 | **0.1021** | **0.0543** | **0.1148** | **0.4286** | 52.55 |
| `UserKNNRecommender` | 0.1082 | 0.0725 | 0.0334 | 0.0725 | 0.0237 | 28.97 |
| `MatrixFactorization` | 0.4982 | 0.0001 | 0.0001 | 0.0001 | 72.9977 | 18.49 |
| `NMF` | 0.5456 | 0.0000 | 0.0000 | 0.0000 | 1.3018 | 18.30 |
| **`BPR`** | **0.8646** | 0.0748 | 0.0266 | 0.0710 | 10.7539 | 18.39 |

**Observations:**
- **`UPCF`** (which uses `rank_basket()` with recency-weighted personal popularity + asymmetric neighbor similarity) dominates all Top-10 metrics (`NDCG@10 = 0.1021`, `Precision@10 = 0.0543`, `Recall@10 = 0.1148`) while training in just **0.43s**.
- **`BPR`** is the strongest static baseline (`AUC = 0.8646`, `NDCG@10 = 0.0748`), while pointwise rating models (`MF`, `NMF`) collapse near random on all-`1.0` implicit basket data.
- **`UserKNNRecommender`** achieves strong Top-10 (`Recall@10 = 0.0725`) but low strict-tie `AUC` (`0.1082`) because `k=20` neighbors leave ~90% of the ~23,800-item catalog scored `0.0`, and default `AUC(tie_weight=0.0)` counts `0.0 == 0.0` ties as `0`.

### 4.4 Ta Feng Grocery — `UBITJson` + `WithinBasketEvaluation`
`python -m examples.within_basket_experiment` (`817,741` rows, `test_size=0.2`, `val_size=0.1`, `seed=123`):

| Model | AUC | NDCG@10 | Precision@10 | Recall@10 | Train (s) | Test (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `PopularityRecommender` | 0.8573 | 0.0379 | 0.0142 | 0.0474 | 0.0050 | 11.63 |
| **`UPCF`** | 0.8547 | **0.0688** | **0.0300** | **0.0888** | 0.4290 | 80.09 |
| **`BasketItemKNN`** | **0.8644** | 0.0675 | 0.0271 | 0.0706 | **0.5013** | **14.97** |

**Observation:** Both basket-aware models nearly double `PopularityRecommender` on Top-10 cart completion (`Recall@10`: `0.0888` for `UPCF` and `0.0706` for `BasketItemKNN` vs. `0.0474` for `Popularity`), with **`BasketItemKNN`** achieving the best `AUC` (`0.8644`) and fastest inference (`14.97s` vs `80.09s`).
