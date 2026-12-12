# Evaluation & Metrics Layers — Modifications & Checklist Status

Tracks all modifications made to [`recsys/eval_methods/`](../eval_methods/), [`recsys/metrics/`](../metrics/), and [`recsys/experiment/`](../experiment/) through **PR #36** (`14864d5`), compared against [`eval-and-metrics-improvements.md`](eval-and-metrics-improvements.md).

---

## Modifications Applied

### 1. Metrics & Experiment (`recsys/metrics/ranking.py`, `rating.py`, `recsys/experiment/experiment.py`, `result.py`)
- **`AUC(tie_weight=0.0)` (`ranking.py`):** Optimized to $O((P + N) \log N)$ via `np.sort` + `np.searchsorted`, and added optional `tie_weight` in `[0, 1]` (default `0.0` for strict `pos > neg`, `0.5` for standard ROC-AUC).
- **`NDCG` (`ranking.py`):** Added cached `_position_discounts()` to avoid recomputing `log2` discount weights on every user/basket.
- **`Experiment` (`experiment.py`, `tests/experiment/test_experiment.py`):** Accepts `(RankingMetric, RatingMetric)` and now includes unit tests covering `MAE`, `MSE`, `RMSE`, mixed metrics, and invalid metric rejection.

### 2. Evaluation Methods (`recsys/eval_methods/`)
- Centralized shared split helpers (`_size_to_count`, `validate_size`, `_check_unique_pairs`, `_group_split_bounds`, `_extract_timestamp`) on `BaseMethod` and decomposed `BaseMethod.build_datasets()`.
- Unified the `__init__` → `_split()` lifecycle across `RatioSplit`, `TimestampSplit`, `NextBasketEvaluation`, `WithinBasketEvaluation`, and `NextItemEvaluation`.
- Refactored **`NextBasketEvaluation`** to user-level train/test splitting using **`BasketDataset.build()`** (adopting PR #32's `BasketDataset`), with shared context ranking in `_context_ranking.py`, `rating_metrics=()`, and empty-basket / empty-result guards.
- Added **`WithinBasketEvaluation`** (`within_basket_evaluation.py` + `test_within_basket_evaluation.py`).
- Added **`NextItemEvaluation`** (`next_item_evaluation.py` + `test_next_item_evaluation.py`).
- Updated [`recsys/eval_methods/README.md`](../eval_methods/README.md) and [`recsys/metrics/README.md`](../metrics/README.md), and unified comments/docstrings to English.

---

## Improvement Checklist Status (`eval-and-metrics-improvements.md`)

| # | Task | Status |
| :--- | :--- | :--- |
| 1 | Update outdated `eval_methods/README.md` & `metrics/README.md` | **Done** (PR #36) |
| 2 | Add `Experiment` unit tests for `RatingMetric` (`MAE`, `MSE`, `RMSE`) | **Done** (PR #36) |
| 3 | Fix `NextBasketEvaluation.eval()` signature (`rating_metrics=()`) & edge-case guards | **Done** (PR #34 & PR #36) |
| 4 | Unify `__init__` → `_split()` lifecycle & decompose `BaseMethod.build_datasets()` | **Done** (PR #36) |
| 5 | Optional `AUC(tie_weight=...)` parameter | **Done** (PR #36) |
| 6 | Precompute `NDCG` discount table & optimize `ranking_eval` masking | **Done** (PR #36) |
| 7 | Add `WithinBasketEvaluation` & `NextItemEvaluation` | **Done** (PR #36) |
| 8 | Unify comment/docstring language across `eval_methods/` | **Done** (PR #36) |
