# Data Layer — Modifications & Checklist Status

Tracks all modifications made to [`recsys/data/`](../data/), [`recsys/datasets/`](../datasets/), and [`recsys/utils/download.py`](../utils/download.py) across PR #28, PR #31, and PR #32, compared against [`data-layer-improvements.md`](data-layer-improvements.md).

---

## Modifications Applied

### 1. Parsers & Streaming `Reader` (`recsys/data/reader.py`, `__init__.py`)
- Added basket parsers (`ubi_parser`, `ubit_parser`, `ubitjson_parser`) and session parsers (`usit_parser`, `usitjson_parser`, `sit_parser`, `sitjson_parser`).
- Added Cornac-style filtering options to `Reader.__init__`: `min_user_freq`, `min_item_freq`, `min_basket_size`, `max_basket_size`, `min_basket_sequence` (`_filter_uir`, `_filter_basket`).
- Replaced full-file `readlines()` + `StringIO` buffering with streaming `_iter_non_empty_rows()` using `itertools.islice`.

### 2. Datasets (`recsys/data/dataset.py`, `recsys/datasets/tafeng.py`)
- Cached `_user_ids` and `_item_ids` tuples in `Dataset` (with `__setstate__` pickle compatibility) so `to_raw_uid()` / `to_raw_iid()` run in $O(1)$.
- Added `Dataset.sequences` property (chronological per-user item sequences derived from `timestamps`).
- Added typed subclasses **`BasketDataset(Dataset)`** (`from_baskets`, `from_ubi`, `from_ubit`, `from_ubitjson`) and **`SequentialDataset(Dataset)`**.
- Added **`tafeng.load_basket()`** (`UBIT` / `UBITJson`) with Cornac mirror URL and local `path=` support.

### 3. Download Helper (`recsys/utils/download.py`, `tests/utils/test_download.py`)
- Added a standard `User-Agent: Mozilla/5.0` header in `_download()` so Cloudflare-hosted Cornac mirrors (including Ta Feng's `basket.zip`) succeed with `200 OK` instead of `403 Forbidden`.

---

## Improvement Checklist Status (`data-layer-improvements.md`)

| # | Task | Status |
| :--- | :--- | :--- |
| 1 | Add `UBI` parser to `Reader` | **Done** |
| 2 | Add Cornac-style basket & frequency filtering to `Reader` | **Done** |
| 3 | Stream file lines in `Reader.read()` | **Done** |
| 4 | Fix $O(N)$ list rebuild in `Dataset.to_raw_uid()` / `to_raw_iid()` | **Done** |
| 5 | Introduce typed `BasketDataset(Dataset)` | **Done** (adopted by `NextBasketEvaluation` in PR #36) |
| 6 | Provide `Dataset.sequences` / `SequentialDataset(Dataset)` | **Done** |
| 7 | Document/handle `UBITJson` with `sep=","` | **Done** |
| 8 | Add `USIT` / `SIT` session parsers | **Done** |
