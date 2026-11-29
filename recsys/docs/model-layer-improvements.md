# Model Layer — Known Problems & Proposed Solutions

This document is a handoff checklist for improving [`recsys/models/`](../models/) based on the codebase audit and the MovieLens (`UIRT` + `TimestampSplit`) and Ta Feng (`UBIT`/`UBITJson` + `NextBasketEvaluation`) experiments.

---

## Summary Table

| # | Priority | Area | Target File(s) |
| :--- | :--- | :--- | :--- |
| 1 | **P0** | Centralize `name` & `verbose` validation in `BaseRecommender` | `base.py`, `nmf.py`, `bpr.py`, `matrix_factorization.py`, `user_knn.py`, `popularity.py`, `global_avg.py` |
| 2 | **P0** | Add a true Next-Basket model (`UPCF` / `TIFUKNN` implementing `rank_basket()`) | `base_basket.py` *(new)* or `upcf.py` *(new)*, `__init__.py` |
| 3 | **P1** | Vectorize `MatrixFactorization` SGD loop | `matrix_factorization.py` |
| 4 | **P1** | Investigate & fix `NMF` Top-10 ranking collapse (`NDCG@10 = 0.0000`) | `nmf.py` |
| 5 | **P1** | Optimize `BaseRecommender.recommend()` & `save()` | `base.py` |
| 6 | **P1** | Add a Next-Item model (`FPMC` implementing `rank_next_item()`) | `fpmc.py` *(new)*, `__init__.py` |
| 7 | **P2** | Add a Within-Basket (cart completion) model (`BasketItemKNN` implementing `rank_within_basket()`) | `item_knn.py` *(new)*, `__init__.py` |
| 8 | **P2** | Add optional `partial_fit()` on `BaseRecommender` for live serving feedback updates | `base.py`, `popularity.py`, `global_avg.py`, `user_knn.py`, `matrix_factorization.py`, `bpr.py` |
| 9 | **P2** | Pass `val_set` into `_fit_internal()` for optional early stopping | `base.py`, `matrix_factorization.py`, `nmf.py`, `bpr.py` |
| 10 | **P2** | Support timestamp decay / `UBITJson` metadata in future models | Future time-aware / context-aware models |

---

## Detailed Problems & Solutions

### 1. Duplicated & Inconsistent Constructor Validation (`P0`)
- **Files:** [`recsys/models/base.py`](../models/base.py), [`nmf.py`](../models/nmf.py), [`bpr.py`](../models/bpr.py), [`matrix_factorization.py`](../models/matrix_factorization.py), [`user_knn.py`](../models/user_knn.py), [`popularity.py`](../models/popularity.py), [`global_avg.py`](../models/global_avg.py)
- **Problem:**
  - `NMF` and `BPR` duplicate `_validate_name_and_verbose()` (blocking path-traversal characters like `/`, `\`, `..` in `save()`).
  - `MatrixFactorization`, `UserKNNRecommender`, `PopularityRecommender`, and `GlobalAvgRecommender` do **not** validate `name` (allowing unsafe paths in `save()`) and do not expose `verbose`.
  - `MatrixFactorization` does not validate `use_bias` (bool) or `random_state` (int/None).
- **Solution:**
  - Move `_validate_name_and_verbose(name, verbose)` into `BaseRecommender.__init__()` so every subclass inherits safe validation automatically.
  - Remove the duplicate helper from `NMF` and `BPR`, expose `verbose: bool = False` consistently, and validate `use_bias` and `random_state` in `MatrixFactorization._validate_params()`.
- **Done when:** All models reject invalid `name` values (e.g. `""`, `"../x"`, `"a/b"`) with `InvalidParameterError`, and `tests/models/test_error_handling.py` passes with tests covering every model.

---

### 2. No True Next-Basket Model Implementing `rank_basket()` (`P0`)
- **Files:** `recsys/models/` (new model + `__init__.py`), [`recsys/eval_methods/next_basket_evaluation.py`](../eval_methods/next_basket_evaluation.py)
- **Problem:**
  - `NextBasketEvaluation.eval()` already provides the `rank_basket(user_idx, item_indices, history_baskets)` extension hook, but none of the 6 current models implement it — they all fall back to static `model.rank()`.
- **Solution:**
  - Create `BaseBasketRecommender(BaseRecommender)` defining `rank_basket(self, user_idx, item_indices, history_baskets)`.
  - Implement **UPCF** (User-wise Popularity + Collaborative Filtering) or **TIFUKNN** (Temporal Item Frequency-based User KNN) in pure NumPy/SciPy using `train_set.baskets` and `history_baskets`.
  - Export it in `recsys/models/__init__.py`.
- **Done when:** `NextBasketEvaluation.evaluate()` invokes `rank_basket()` on the new model, outperforms static baselines on Ta Feng (`python -m examples.tafeng_ubit_experiment`), and has unit tests under `tests/models/`.

---

### 3. Slow Pure-Python SGD Loop in `MatrixFactorization` (`P1`)
- **File:** [`recsys/models/matrix_factorization.py`](../models/matrix_factorization.py) (lines 64–81)
- **Problem:**
  - `_fit_internal()` iterates interaction-by-interaction in pure Python (`for idx in order:`), taking **~26s on MovieLens 100K** (20 epochs) and **~171s on Ta Feng** (20 epochs).
- **Solution:**
  - Vectorize mini-batch SGD in NumPy (similar to [`bpr.py`](../models/bpr.py)) using `np.add.at` for batch gradient accumulation, **or** add an optional ALS/Numba path.
- **Done when:** MovieLens 100K (20 epochs) trains in `< 3s`, `MAE`/`RMSE` remain comparable, and `tests/models/test_models.py` passes.

---

### 4. `NMF` Top-10 Ranking Collapse (`NDCG@10 = 0.0000`) (`P1`)
- **File:** [`recsys/models/nmf.py`](../models/nmf.py)
- **Problem:**
  - On MovieLens 100K `TimestampSplit`, `NMF` achieved reasonable rating accuracy (`MAE = 0.8604`, `AUC = 0.7315`) but **`NDCG@10 = 0.0000`, `Precision@10 = 0.0000`, `Recall@10 = 0.0000`** (and `0.0000` on Ta Feng test).
- **Solution:**
  - Inspect top-10 predicted items and factor norms (`self._P`, `self._Q`) on MovieLens 100K.
  - Check regularization scaling and initialization scale (`sqrt(global_mean / k)`) so low-support items don't dominate Top-10, and add a regression test asserting non-zero Top-K ranking.
- **Done when:** `NMF` produces non-degenerate Top-10 rankings on MovieLens `TimestampSplit` while keeping `tests/models/test_nmf.py` green.

---

### 5. `BaseRecommender.recommend()` Full Sort & `save()` Deep Copy (`P1`)
- **File:** [`recsys/models/base.py`](../models/base.py) (lines 178, 200)
- **Problem:**
  - `recommend(..., top_k=10)` runs full `np.argsort` over all `num_items` (~23,800 on Ta Feng) instead of Top-`K` partitioning.
  - `save()` calls `copy.deepcopy(self)` right before `pickle.dump`, doubling peak memory unnecessarily.
- **Solution:**
  - Use `np.argpartition(-scores, k - 1)[:k]` (sorting only the top `k`) in `recommend()`, and pickle `self` directly in `save()`.
- **Done when:** `recommend()` returns identical Top-K items and `tests/models/` + `tests/serving/` pass.

---

### 6. Add a Next-Item Model (`FPMC` Implementing `rank_next_item()`) (`P1`)
- **Files:** `recsys/models/fpmc.py` *(new)*, `recsys/models/__init__.py`
- **Problem:**
  - None of the 6 current models leverage item order `[i₁, …, iₜ]` to predict the immediate next item `iₜ₊₁`.
- **Solution:**
  - Implement **FPMC** (Factorized Personalized Markov Chains) in pure NumPy:
    - Combine user–item matrix factorization (long-term taste) with item–item transition factorization (short-term `iₜ → iₜ₊₁` transition) trained with pairwise BPR updates over consecutive pairs from `train_set.sequences`.
    - Implement `rank_next_item(self, user_idx, item_indices, item_history)` using `item_history[-1]` as the previous item `iₜ` (falling back to the user–item score if `item_history` is empty).
- **Done when:** `FPMC` works with `NextItemEvaluation` (and via `rank()` fallback on `TimestampSplit`), beats static baselines on sequential data, and has unit tests in `tests/models/test_fpmc.py`.

---

### 7. Add a Within-Basket (Cart Completion) Model (`BasketItemKNN`) (`P2`)
- **Files:** `recsys/models/item_knn.py` *(new)*, `recsys/eval_methods/within_basket_evaluation.py` *(coordinated with eval layer)*
- **Problem:**
  - No model can currently recommend missing items conditioned on a user's live partial basket (`current_basket`).
- **Solution:**
  - Implement a sparse basket co-occurrence / `BasketItemKNN` model:
    - In `_fit_internal(train_set)`: build a sparse `(num_baskets × num_items)` binary matrix $M$ from `train_set.baskets` (or user–item matrix when `baskets` is absent) and compute sparse item–item cosine similarity $S = M_{\text{norm}}^T M_{\text{norm}}$.
    - Implement `rank_within_basket(self, user_idx, item_indices, current_basket, history_baskets=None)` scoring candidates by `S[current_basket].sum(axis=0)`.
- **Done when:** Model works both with `WithinBasketEvaluation` and as a fallback `BaseRecommender` via `rank()`, with unit tests.

---

### 8. Optional `partial_fit()` for Live Serving Feedback Updates (`P2`)
- **Files:** [`recsys/models/base.py`](../models/base.py), `popularity.py`, `global_avg.py`, `user_knn.py`, `matrix_factorization.py`, `bpr.py`
- **Problem:**
  - `POST /feedback` in `recsys/serving/app.py` cannot incrementally update model weights without a full retrain.
- **Solution:**
  - Add an optional `partial_fit(self, raw_uid, raw_iid, rating)` method on `BaseRecommender` (raising `NotImplementedError` by default), and implement fast online updates for `PopularityRecommender` ($O(1)$ count update), `GlobalAvgRecommender` ($O(1)$ running mean), `UserKNNRecommender` (single sparse row update), and `MatrixFactorization`/`BPR` (1–5 SGD steps).
- **Done when:** `partial_fit()` updates predictions deterministically without corrupting existing ID mappings, and integrates with `app.py` (see [`serving-layer-improvements.md`](serving-layer-improvements.md)).

---

### 9. `val_set` Ignored in `BaseRecommender.fit()` (`P2`)
- **File:** [`recsys/models/base.py`](../models/base.py) (lines 99–115)
- **Problem:**
  - `BaseMethod.evaluate()` calls `model.fit(self.train_set, self.val_set)`, but `BaseRecommender.fit()` drops `val_set` before calling `_fit_internal(train_set)`. Iterative models (`MF`, `NMF`, `BPR`) cannot monitor validation loss or early-stop.
- **Solution:**
  - Store `self._val_set = val_set` (or pass `val_set` to an optional hook without breaking existing subclasses) and add optional `early_stopping` / `patience` support to `MF`, `NMF`, and `BPR`.
- **Done when:** Existing subclasses remain backward-compatible and iterative models can optionally stop early on validation degradation.

---

### 10. Unused Timestamps (`UIRT`) and Metadata (`UBITJson`) (`P2`)
- **Problem:**
  - `Dataset.timestamps` and `UBITJson` `extra_data` (`quantity`, `price`) are parsed by the data layer, but no model consumes them yet.
- **Solution:**
  - Future models can incorporate exponential time-decay weights using `train_set.timestamps` (e.g., `TimeDecayUserKNN` or `TimeSVD`) or quantity/price weighting from `UBITJson` records.

---

## Suggested Work Order & Verification

1. **Quick wins first:** #1 (centralize validation in `base.py`) + #5 (`recommend()` / `save()` cleanup).
2. **Quality & speed fixes:** #4 (`NMF` Top-10 ranking) + #3 (vectorize `MatrixFactorization` SGD).
3. **New capabilities:** #2 (`UPCF` / `TIFUKNN` with `rank_basket()`) → #6 (`FPMC` with `rank_next_item()`) → #7 (`BasketItemKNN` with `rank_within_basket()`) → #8 (`partial_fit()`) → #9/#10.

Run after each change from the repository root:
```powershell
python -m pytest tests/models tests/eval_methods tests/experiment tests/serving -q
python -m pytest tests -q
python -m examples.timestamp_uirt_experiment
python -m examples.tafeng_ubit_experiment
```
