# Experiment Runtime Acceleration

This document summarizes the CPU and memory optimizations implemented to speed up model training and evaluation across large datasets (specifically Ta Feng with 817,741 rows and ~23,800 items, as well as MovieLens 100K), without changing the underlying algorithms or breaking any existing tests.

---

## 1. Why CPU Optimization Instead of GPU?

All models (`GlobalAvgRecommender`, `PopularityRecommender`, `UserKNNRecommender`, `MatrixFactorization`, `NMF`, `BPR`) and evaluation loops (`ranking_eval`, `rating_eval`, `NextBasketEvaluation.eval`) are implemented in pure Python, NumPy, and SciPy. Moving the current codebase to a GPU runtime (e.g., Google Colab T4) leaves the GPU idle at `0%` utilization.

Profiling the full Ta Feng experiment (`python -m examples.tafeng_ubit_experiment`) revealed three dominant CPU/memory bottlenecks:

1. **`AUC.compute()`** allocated $O(P \cdot N)$ temporary arrays (`np.repeat` / `np.tile`) over all ~23,800 catalog items on every single target basket.
2. **`UserKNNRecommender`** allocated dense `(num_users × num_items)` (~3 GB) and `(num_users × num_users)` (~4 GB) float32 matrices and ran full `np.argsort` per user.
3. **`NextBasketEvaluation.eval()`** recomputed `model.rank()` on every target basket of a user even for static models that ignore basket history, and recomputed `np.setdiff1d` + `np.isin` over all ~23,800 negatives per basket.

---

## 2. Optimizations Implemented

### 2.1 `AUC.compute()` — `O(P · N)` → `O((P + N) log N)`
**File:** [`recsys/metrics/ranking.py`](../metrics/ranking.py)

- **Before:** Built every `(positive, negative)` pair explicitly using `np.repeat(pos_scores, len(neg_scores))` and `np.tile(neg_scores, len(pos_scores))`, then counted `(ui_scores > uj_scores).sum()`. For 20 positives and 23,800 negatives, that allocated ~476,000 floats per basket.
- **After:** Sorts valid negative scores once (`sorted_neg = np.sort(valid_neg)`) and counts strictly smaller negatives for each valid positive via binary search:
  ```python
  greater_count = np.searchsorted(sorted_neg, valid_pos, side="left").sum()
  return float(greater_count / (len(pos_scores) * len(neg_scores)))
  ```
- **Equivalence:**
  - `side="left"` returns the exact number of elements strictly less than each positive score, preserving this repository's strict-inequality convention (ties count as `0`, not `0.5`).
  - `NaN` scores are filtered out of `valid_pos` / `valid_neg` while keeping the denominator `len(pos_scores) * len(neg_scores)`, matching IEEE 754 `NaN > x == False`.
  - Bit-for-bit identical scores on all models (`GlobalAvg`, `Popularity`, `MF`, `NMF`, `BPR`).

### 2.2 Sparse `UserKNNRecommender` — Dense `O(U² + U·I)` → Sparse CSR + `argpartition`
**File:** [`recsys/models/user_knn.py`](../models/user_knn.py)

- **Before:**
  - Built dense `self._R = np.zeros((n_users, n_items), dtype=np.float32)` and dense `self._sim_matrix = np.dot(R_normalized, R_normalized.T)` during `_fit_internal()` (~7 GB RAM and 211.87s training on Ta Feng).
  - Ran full `np.argsort(user_sims)[::-1][:k]` and dense `np.dot` in `_score_all_items()`.
- **After:**
  - Stores `self._R`, row-L2-normalized `self._R_norm`, and `self._R_norm_T` as `scipy.sparse.csr_matrix` (a few MB instead of ~7 GB).
  - Computes each user's cosine similarities on the fly via sparse matrix-vector multiplication (`self._R_norm[inner_uid] @ self._R_norm_T`), zeros out self-similarity, selects top-`k` neighbors in $O(U)$ via `np.argpartition`, and computes the weighted sum via sparse-dense product `top_k_sims @ self._R[top_k_users]`.
- **Equivalence note:**
  - Uses the exact same cosine similarity and weighted-average formula.
  - When multiple neighbors tie at the exact `k`-th similarity value (common on sparse binary data), `np.argpartition` may select a different tied neighbor than `np.argsort`. On Ta Feng this kept `NDCG@10` (`0.0692`), `Precision@10` (`0.0322`), and `Recall@10` (`0.0688`) identical, with a `0.0001` tie-breaking shift in `AUC` (`0.1048` → `0.1049`).

### 2.3 Per-User Ranking Cache & Mask-Based Negatives in `NextBasketEvaluation.eval()`
**File:** [`recsys/eval_methods/next_basket_evaluation.py`](../eval_methods/next_basket_evaluation.py)

- **Before:**
  - Called `model.rank(user_idx=user, item_indices=candidates)` inside `for basket in targets:` on every target basket, even when the model does not implement `rank_basket(...)`.
  - Called `negatives = np.setdiff1d(candidates, positives, assume_unique=True)` per basket and passed `gt_neg=negatives`, forcing `AUC.compute()` to run `np.isin(item_indices, gt_neg)` over all ~23,800 items again.
- **After:**
  - For models with `rank_basket()`, behavior is unchanged (re-ranks per basket with updated `history`).
  - For static models without `rank_basket()`, caches `model.rank(user_idx=user, item_indices=candidates)` once per user and reuses it across that user's target baskets.
  - Passes `gt_neg=None` so `AUC.compute()` uses `~gt_pos_mask` directly without `np.setdiff1d` or a second `np.isin`.

---

## 3. Benchmark Results (Before vs. After)

Measured on the full **Ta Feng** dataset (**817,741 rows**, `NextBasketEvaluation`, `test_size=0.2`, `val_size=0.1`, `epochs=20`, all 6 models, 4 ranking metrics):

### Per-Model Timing Comparison (Ta Feng)

| Model | Train Before (s) | Train After (s) | Test Before (s) | Test After (s) | Val Before (s) | Val After (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `GlobalAvgRecommender` | 0.035 | **0.008** | 88.60 | **18.36** | 38.52 | **10.49** |
| `PopularityRecommender` | 0.009 | **0.007** | 146.53 | **25.63** | 115.07 | **17.37** |
| `UserKNNRecommender` | 211.866 | **0.045** | 250.03 | **72.82** | 115.82 | **36.21** |
| `MatrixFactorization` | 279.147 | **171.249** | 246.79 | **59.63** | 59.30 | **28.16** |
| `NMF` | 2.823 | **3.637** | 211.18 | **44.49** | 52.28 | **28.69** |
| `BPR` | 24.320 | **25.804** | 158.33 | **40.08** | 93.40 | **25.06** |

### Aggregate Speedup (Ta Feng)

| Metric | Before | After | Speedup |
| :--- | ---: | ---: | ---: |
| `UserKNNRecommender` Train | 211.87 s | **0.045 s** | **~4,700×** |
| Total Validation Time (6 models) | 474.5 s | **146.0 s** | **3.3×** |
| Total Test Time (6 models) | 1,101.4 s | **261.0 s** | **4.2×** |
| Total Wall-Clock Time | ~35 min | **~10.5 min** | **~3.3×** |

On **MovieLens 100K** (`python -m examples.timestamp_uirt_experiment`, 100,000 UIRT rows, all 6 models × all 7 metrics):
- `UserKNNRecommender` trains in **0.0064 s**.
- `Test (s)` is **0.05–0.11 s** per model.
- Total wall-clock time is **~30 s** (of which ~26.3 s is `MatrixFactorization` training).

---

## 4. Verification & Remaining Bottlenecks

- **Regression check:** Ran `.venv\Scripts\python.exe -m pytest tests -q` after all optimizations → **499 passed, 57 subtests passed in 9.77s**.
- **Remaining bottlenecks (future work):**
  1. **`MatrixFactorization` SGD loop** (`recsys/models/matrix_factorization.py`) still runs a pure Python per-interaction loop (~171 s for 20 epochs on Ta Feng, ~26 s on MovieLens 100K). Vectorizing mini-batches or using Numba/Cython would speed it up by 20×–100×.
  2. **Full-catalog `np.argsort` inside `BaseRecommender.rank()`** sorts all ~23,800 items per user even when only Top-`K` metrics are needed (or when `AUC` only needs unsorted scores).
