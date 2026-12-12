# Model Layer — Modifications & Checklist Status

Tracks all modifications made to [`recsys/models/`](../models/) across recent PRs (PR #31, PR #33) and post-merge integration fixes, compared against [`model-layer-improvements.md`](model-layer-improvements.md).

---

## Modifications Applied

### 1. Performance & Architecture (`recsys/models/user_knn.py`, `base.py`, `matrix_factorization.py`)
- **`UserKNNRecommender` (`user_knn.py`):** Replaced dense `(num_users × num_items)` and `(num_users × num_users)` arrays with `scipy.sparse.csr_matrix` (`_R`, `_R_norm`, `_R_norm_T`), on-the-fly sparse cosine similarity, and `np.argpartition` top-`k` selection (~4,700× faster training on Ta Feng, ~7 GB → few MB RAM).
- **`BaseRecommender` (`base.py`):** Centralized `_validate_name_and_verbose()`, switched `recommend()` to `argpartition`, removed redundant `copy.deepcopy` in `save()`, and exposed validation triplets for early stopping.
- **`MatrixFactorization` (`matrix_factorization.py`):** Added mini-batch vectorized SGD (`np.add.at`) and optional `EarlyStopping`.
- **`NMF` (`nmf.py`):** Added optional `use_bias`, `bias_reg`, and `EarlyStopping` (`early_stopping.py`).

### 2. New Sequential & Basket Models (`base_sequential.py`, `upcf.py`, `fpmc.py`, `basket_item_knn.py`)
- Added base classes `BaseNextBasketRecommender`, `BaseNextItemRecommender`, and `BaseWithinBasketRecommender`.
- Implemented **`UPCF`** (`rank_basket`), **`FPMC`** (`rank_next_item`), and **`BasketItemKNN`** (`rank_within_basket`), with unit tests in `tests/models/`.

### 3. Post-Merge Integration Fixes (PR #33 ↔ PR #34)
- **`base_sequential.py`:** Updated `BaseNextBasketRecommender.rank_basket()` to accept unseen held-out test users (`user_idx >= train_set.num_users` or `None`) from user-level `NextBasketEvaluation` and score them via `history_baskets` (while still raising `UnknownEntityError` on `< 0`, `bool`, or non-int).
- **`upcf.py`:** Guarded self-similarity zeroing (`if user_idx is not None and 0 <= user_idx < n_users: sim[user_idx] = 0.0`).
- **`tests/models/test_upcf.py` & `test_basket_item_knn.py`:** Switched small deterministic fixture tests to `BasketDataset.build(rows, fmt="UBIT")` and updated the repeat-purchase test for user-level splitting.

### 4. Incremental Online Updates (`partial_fit`)
- **`base.py`**: Added optional `partial_fit(raw_uid, raw_iid, rating=1.0)` (raises `NotImplementedError` by default) and `_validate_partial_fit_rating()`.
- **`global_avg.py`, `popularity.py`, `user_knn.py`, `matrix_factorization.py`, `bpr.py`**: Implemented fast single-interaction `partial_fit()` with unit tests in `tests/models/test_partial_fit.py`.

---

## Improvement Checklist Status (`model-layer-improvements.md`)

| # | Task | Status |
| :--- | :--- | :--- |
| 1 | Centralize `name` & `verbose` validation in `BaseRecommender` | **Done** |
| 2 | Add true Next-Basket model (`UPCF` with `rank_basket()`) | **Done** |
| 3 | Vectorize `MatrixFactorization` SGD loop | **Done** |
| 4 | Fix `NMF` Top-10 ranking collapse (`use_bias` / `bias_reg`) | **Done** |
| 5 | Optimize `BaseRecommender.recommend()` & `save()` | **Done** |
| 6 | Add Next-Item model (`FPMC` with `rank_next_item()`) | **Done** |
| 7 | Add Within-Basket model (`BasketItemKNN` with `rank_within_basket()`) | **Done** |
| 8 | Add optional `partial_fit()` on `BaseRecommender` for live serving updates | **Done** |
| 9 | Pass `val_set` / early stopping in iterative models | **Done** |
| 10 | Timestamp decay / `UBITJson` metadata models | **Not yet** *(future)* |
