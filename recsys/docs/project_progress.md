# Project Progress Tracker

**Updated:** 2026-12-04 (`main` at `14864d5`, PR #36 merged + local Serving & `partial_fit` completed)  
**Test Suite:** `680 passed, 63 subtests passed` (`python -m pytest tests -q`)

---

## Layer Completion Overview

| Layer | Improvement Plan | Modification Log | Progress | Remaining |
| :--- | :--- | :--- | :--- | :--- |
| **Data** | [`data-layer-improvements.md`](data-layer-improvements.md) | [`data_layer_modify.md`](data_layer_modify.md) | **8 / 8 (100%)** | None |
| **Evaluation & Metrics** | [`eval-and-metrics-improvements.md`](eval-and-metrics-improvements.md) | [`eval_and_metrics_modify.md`](eval_and_metrics_modify.md) | **8 / 8 (100%)** | None |
| **Models** | [`model-layer-improvements.md`](model-layer-improvements.md) | [`model_layer_modify.md`](model_layer_modify.md) | **9 / 10 (90%)** | Future timestamp/JSON metadata models (#10) |
| **Serving** | [`serving-layer-improvements.md`](serving-layer-improvements.md) | [`serving_layer_modify.md`](serving_layer_modify.md) | **6 / 6 (100%)** | None |

---

## Merged PR Milestones

| PR | Commit | Scope |
| :--- | :--- | :--- |
| PR #28 | `aa6f7ad` | `UBIT` / `UBITJson` parsers and `tafeng.load_basket()` |
| PR #30 | `0c95926` | `TimestampSplit`, `NextBasketEvaluation`, `RatingMetric` (`MAE`, `MSE`, `RMSE`) |
| PR #31 | `d712fea` | UIRT / Ta Feng experiment scripts, `UserKNN` sparse speedup, `AUC` `searchsorted` speedup, `download.py` `User-Agent` fix |
| PR #32 | `365a26e` | Data layer overhaul: `UBI`/`USIT`/`SIT` parsers, basket/freq filtering, streaming `Reader`, $O(1)$ ID lookup, `BasketDataset`, `Dataset.sequences` & `SequentialDataset` |
| PR #33 | `505a66e` | Model layer overhaul: `UPCF`, `FPMC`, `BasketItemKNN`, `base_sequential.py`, `EarlyStopping`, vectorized `MatrixFactorization`, `NMF` bias, centralized validation |
| PR #34 | `101bc5a` | User-level `NextBasketEvaluation` refactor |
| PR #36 | `14864d5` | `WithinBasketEvaluation`, `NextItemEvaluation`, `BasketDataset` adoption, `AUC(tie_weight)`, cached `NDCG` discounts, `Experiment` rating tests, updated READMEs |

---

## Pending Local Changes (Uncommitted on `main`)

The following local integration fixes (documented in [`pr32-34-integration-fixes.md`](pr32-34-integration-fixes.md)) are currently modified in the working tree and should be committed and pushed:
- `recsys/models/base_sequential.py` — allow unseen held-out test users in `BaseNextBasketRecommender.rank_basket()`.
- `recsys/models/upcf.py` — guard self-similarity zeroing for unseen test users.
- `tests/models/test_upcf.py` & `tests/models/test_basket_item_knn.py` — deterministic `BasketDataset` fixtures & user-level repeat-purchase test.
- `recsys/docs/*_modify.md`, `recsys/docs/pr32-34-integration-fixes.md`, `recsys/docs/project_progress.md` — tracking docs.

---

## Next Recommended Steps

1. **Commit & push** the local `UPCF` / `BaseNextBasketRecommender` integration fix + tracking docs (all **671 tests** are green!).
2. **Serving Layer** ([`serving-layer-improvements.md`](serving-layer-improvements.md)) + optional **`partial_fit()`** on models:
   - Wire `live_seen` + background `POST /retrain` (atomic swap).
   - Add `POST /recommend/within-basket`, `POST /recommend/next-item`, and `rank_basket()` support in `/recommend`.
   - Expand `/evaluate` allowlist (`Precision`, `MAE`, `MSE`, `RMSE`).
3. **Update `examples/`** to include the 3 new paradigm models (`UPCF`, `FPMC`, `BasketItemKNN`) with `NextBasketEvaluation`, `NextItemEvaluation`, and `WithinBasketEvaluation`.
