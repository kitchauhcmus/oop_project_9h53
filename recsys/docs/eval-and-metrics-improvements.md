# Evaluation & Metrics Layers — Known Problems & Proposed Solutions

This document is a handoff checklist for improving [`recsys/eval_methods/`](../eval_methods/), [`recsys/metrics/`](../metrics/), and [`recsys/experiment/`](../experiment/) based on the codebase audit and recent experiments.

---

## Summary Table

| # | Priority | Area | Target File(s) |
| :--- | :--- | :--- | :--- |
| 1 | **P0** | Update outdated `eval_methods/README.md` (and `metrics/README.md`) | `recsys/eval_methods/README.md`, `recsys/metrics/README.md` |
| 2 | **P0** | Add unit tests for `Experiment` with `RatingMetric` (`MAE`, `MSE`, `RMSE`) | `tests/experiment/test_experiment.py` |
| 3 | **P1** | Fix `NextBasketEvaluation.eval()` signature (LSP) & future-proof `rank_basket` check | `recsys/eval_methods/next_basket_evaluation.py` |
| 4 | **P1** | Unify `__init__` → `_split()` lifecycle & decompose `BaseMethod.build_datasets()` | `base_method.py`, `timestamp_split.py`, `next_basket_evaluation.py` |
| 5 | **P1** | Clarify or parameterize `AUC` tie handling (`pos > neg` vs. `0.5` for ties) | `recsys/metrics/ranking.py` |
| 6 | **P2** | Optimize `NDCG` discount table & `ranking_eval` candidate masking | `recsys/metrics/ranking.py`, `recsys/eval_methods/base_method.py` |
| 7 | **P2** | Add `WithinBasketEvaluation` (and optionally `NextItemEvaluation`) | `recsys/eval_methods/` |
| 8 | **P2** | Unify comment/docstring language (Vietnamese vs. English) across `eval_methods/` | `base_method.py`, `ratio_split.py`, `timestamp_split.py`, `next_basket_evaluation.py` |

---

## Detailed Problems & Solutions

### 1. Outdated Documentation in `eval_methods/README.md` (`P0`)
- **Files:** [`recsys/eval_methods/README.md`](../eval_methods/README.md), [`recsys/metrics/README.md`](../metrics/README.md)
- **Problem:**
  - `recsys/eval_methods/README.md` still describes the folder as having only `base_method.py` and `ratio_split.py`, and states that only `RankingMetric` is supported.
  - It is missing `TimestampSplit`, `NextBasketEvaluation`, `rating_eval()`, `RatingMetric` (`MAE`, `MSE`, `RMSE`), and the shared `BaseMethod` static helpers (`validate_size`, `_check_unique_pairs`, `_group_split_bounds`, `_extract_timestamp`).
- **Solution:**
  - Update both READMEs to match the current module structure, API signatures, and validation rules (can reference [`experiments-and-eval-methods.md`](experiments-and-eval-methods.md)).
- **Done when:** READMEs accurately reflect all exported classes and functions in `recsys/eval_methods/__init__.py` and `recsys/metrics/__init__.py`.

---

### 2. Missing `Experiment` Tests for `RatingMetric` (`P0`)
- **Files:** [`recsys/experiment/experiment.py`](../experiment/experiment.py), [`tests/experiment/test_experiment.py`](../../tests/experiment/test_experiment.py)
- **Problem:**
  - `Experiment._validate_metrics()` was recently updated to accept `(RankingMetric, RatingMetric)` (matching `BaseMethod.organize_metrics()`), but `tests/experiment/` does not yet test running `Experiment` with `MAE`/`MSE`/`RMSE` or rejecting invalid metric objects.
- **Solution:**
  - Add unit tests in `tests/experiment/test_experiment.py` covering:
    1. `Experiment` with mixed ranking + rating metrics (`[Recall(k=2), MAE(), RMSE()]`) on `RatioSplit` and `TimestampSplit`.
    2. Rejection of non-metric objects (`ValueError`).
    3. `Experiment` with `NextBasketEvaluation` rejecting `RatingMetric` cleanly during `run()`.
- **Done when:** `python -m pytest tests/experiment -q` covers both ranking and rating metric paths.

---

### 3. `NextBasketEvaluation.eval()` Signature & `rank_basket` Detection (`P1`)
- **File:** [`recsys/eval_methods/next_basket_evaluation.py`](../eval_methods/next_basket_evaluation.py) (lines 99–118)
- **Problem:**
  - `BaseMethod.eval()` accepts `rating_metrics=()`, while `NextBasketEvaluation.eval()` omits `rating_metrics=()` (breaks Liskov Substitution if called directly with `rating_metrics=()`).
  - `use_basket_rank = callable(rank_basket)` assumes `BaseRecommender` does not define a default `rank_basket()`. If `BaseRecommender` later adds a default fallback method, `use_basket_rank` would always be `True` and lose the per-user ranking cache speedup.
- **Solution:**
  - Add `rating_metrics=()` to `NextBasketEvaluation.eval()` and raise `ValueError('NextBasketEvaluation requires ranking metrics')` if `rating_metrics` is non-empty.
  - Check `use_basket_rank = callable(rank_basket) and getattr(type(model), 'rank_basket', None) is not getattr(BaseRecommender, 'rank_basket', None)` so the optimization remains safe even if `BaseRecommender` adds a default method.
- **Done when:** Direct calls to `NextBasketEvaluation.eval(..., rating_metrics=())` succeed, non-empty `rating_metrics` raises `ValueError`, and `tests/eval_methods/test_next_basket_evaluation.py` passes.

---

### 4. Consistent `__init__` → `_split()` Lifecycle & Cleaner `build_datasets()` (`P1`)
- **Files:** [`recsys/eval_methods/base_method.py`](../eval_methods/base_method.py), [`timestamp_split.py`](../eval_methods/timestamp_split.py), [`next_basket_evaluation.py`](../eval_methods/next_basket_evaluation.py)
- **Problem:**
  - `RatioSplit` validates inputs in `__init__` and delegates splitting to `_split()`, while `TimestampSplit` (43 lines) and `NextBasketEvaluation` (27 lines) perform all splitting and `build_datasets()` directly inside `__init__`.
  - `BaseMethod.build_datasets()` (50 lines) mixes empty checks, cross-split overlap validation, evaluation map construction, and atomic assignment in one block.
- **Solution:**
  - Extract `_split(self)` in `TimestampSplit` (plus `_resolve_cutoffs(...)`) and `NextBasketEvaluation` so all three subclasses follow the same `__init__` → `super().__init__` → `_split()` lifecycle.
  - Extract `_check_split_overlap()` and `_build_eval_maps()` from `BaseMethod.build_datasets()`.
- **Done when:** Code is shorter per method, easier to read, and all `tests/eval_methods/` tests pass unchanged.

---

### 5. `AUC` Strict-Inequality Tie Handling (`P1`)
- **File:** [`recsys/metrics/ranking.py`](../metrics/ranking.py) (lines 81–109)
- **Problem:**
  - `AUC.compute()` counts strict `pos > neg` only (ties = `0.0`, matching Cornac).
  - On sparse datasets like Ta Feng (~23,800 items), models with many tied `0.0` scores (like `UserKNN` with `k=20`, or `GlobalAvgRecommender`) get artificially collapsed `AUC` (`0.1049` for `UserKNN` despite #1 `Precision@10`/`Recall@10`, and `0.0000` for `GlobalAvg` instead of `0.5000`).
- **Solution:**
  - Keep `tie_weight=0.0` as the default (preserving 100% compatibility with existing tests and Cornac benchmark), and optionally add `AUC(tie_weight=0.0)` where `tie_weight=0.5` enables standard ROC-AUC (`(greater + 0.5 * equal) / total`, computable in $O((P+N)\log N)$ via `searchsorted(..., 'right') - searchsorted(..., 'left')`).
  - Clearly document the default strict-tie convention in `metrics/README.md`.
- **Done when:** Default `AUC()` is unchanged (`tests/metrics/test_ranking.py` passes), and `AUC(tie_weight=0.5)` returns `0.5` for constant scores.

---

### 6. Micro-Optimizations in `NDCG` and `ranking_eval` (`P2`)
- **Files:** [`recsys/metrics/ranking.py`](../metrics/ranking.py), [`recsys/eval_methods/base_method.py`](../eval_methods/base_method.py)
- **Problem:**
  - `NDCG.dcg_score()` recomputes `np.log2(np.arange(len(ranked_scores)) + 2)` on every user/basket call, and `ranking_eval()` allocates `np.zeros` + `np.ones` + `np.flatnonzero` per user.
- **Solution:**
  - Precompute the discount array `1.0 / np.log2(np.arange(k) + 2)` when `k > 0` in `NDCG.__init__()`.
  - Use boolean masks directly in `ranking_eval()` to reduce allocations on large catalogs.

---

### 7. Future Evaluators: `WithinBasketEvaluation` & `NextItemEvaluation` (`P2`)
- **File:** `recsys/eval_methods/`
- **Problem:**
  - Currently supports random split (`RatioSplit`), global temporal split (`TimestampSplit`), and next-basket (`NextBasketEvaluation`), but not cart completion (`WithinBasketEvaluation`) or sequential single-item (`NextItemEvaluation`).
- **Solution:**
  - **Within-Basket:** Subclass `NextBasketEvaluation`, split each target basket `B` (`len(B) >= 2`) into `(current_basket, hidden_targets)`, remove `current_basket` from `candidates`, and call `model.rank_within_basket(...)` (falling back to `model.rank()`).
  - **Next-Item:** Group `UIRT` (or `USIT`) interactions per user chronologically and evaluate predicting `i_{t+1}` from `[i_1, …, i_t]`.

---

### 8. Language Consistency Across `eval_methods/` (`P2`)
- **Files:** `base_method.py`, `ratio_split.py`, `timestamp_split.py`, `next_basket_evaluation.py`
- **Problem:**
  - `base_method.py` and `ratio_split.py` mix Vietnamese and English docstrings/comments, while `timestamp_split.py` and `next_basket_evaluation.py` are 100% English.
- **Solution:**
  - Standardize docstrings and inline comments in `recsys/eval_methods/` to one language (English recommended to match `timestamp_split.py`, `next_basket_evaluation.py`, `reader.py`, and `dataset.py`).

---

## Verification Commands
```powershell
python -m pytest tests/eval_methods tests/metrics tests/experiment -q
python -m pytest tests -q
```
