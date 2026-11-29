# Data Layer — Known Problems & Proposed Solutions

This document is a handoff checklist for improving [`recsys/data/`](../data/) and [`recsys/datasets/`](../datasets/) based on the codebase audit and the MovieLens (`UIRT`) and Ta Feng (`UBIT` / `UBITJson`) experiments.

---

## Summary Table

| # | Priority | Area | Target File(s) |
| :--- | :--- | :--- | :--- |
| 1 | **P0** | Add `UBI` parser to `Reader` (parity with `NextBasketEvaluation`) | `recsys/data/reader.py`, `recsys/data/__init__.py` |
| 2 | **P1** | Add Cornac-style basket & frequency filtering to `Reader` | `recsys/data/reader.py` |
| 3 | **P1** | Stream file lines in `Reader.read()` instead of 3× in-memory copies | `recsys/data/reader.py` |
| 4 | **P1** | Fix `O(N)` list rebuild in `Dataset.to_raw_uid()` / `to_raw_iid()` | `recsys/data/dataset.py` |
| 5 | **P1** | Introduce a typed `BasketDataset(Dataset)` instead of monkey-patching `.baskets` | `recsys/data/dataset.py`, `recsys/eval_methods/next_basket_evaluation.py` |
| 6 | **P1** | Provide `Dataset.sequences` / `SequentialDataset(Dataset)` from `uir_tuple` + `timestamps` | `recsys/data/dataset.py` |
| 7 | **P2** | Handle/document `UBITJson` with `sep=","` (CSV comma inside JSON) | `recsys/data/reader.py`, `recsys/data/README.md` |
| 8 | **P2** | Add `USIT` / `SIT` session parsers if Next-Item / session datasets are added | `recsys/data/reader.py` |

---

## Detailed Problems & Solutions

### 1. Missing `UBI` Parser in `Reader` (`P0`)
- **Files:** [`recsys/data/reader.py`](../data/reader.py), [`recsys/data/__init__.py`](../data/__init__.py)
- **Problem:**
  - `NextBasketEvaluation` accepts `fmt` in `{"UBI", "UBIT", "UBITJson"}`, but `Reader.read()` only accepts `{"UIR", "UIRT", "UBIT", "UBITJson"}` — trying to read a 3-column `UBI` basket file through `Reader` raises `ValueError`.
- **Solution:**
  - Add `ubi_parser(tokens)` returning `(user, basket, item)`, register `"UBI": ("U", "B", "I")` in `Reader._FORMAT_KEYS`, and export `ubi_parser` in `recsys/data/__init__.py`.
- **Done when:** `Reader().read(path, fmt="UBI")` works for headered and headerless files, with unit tests in `tests/data/test_reader.py`.

---

### 2. Missing Basket & Frequency Filtering in `Reader` (`P1`)
- **File:** [`recsys/data/reader.py`](../data/reader.py)
- **Problem:**
  - Unlike Cornac's `Reader(min_basket_size=3, max_basket_size=50, min_basket_sequence=2, min_user_freq=..., min_item_freq=...)`, `recsys.data.Reader` has no filtering parameters.
  - On Ta Feng, all 817,741 raw rows are loaded unfiltered (including single-basket users who cannot be evaluated in `NextBasketEvaluation`, and tiny/outlier baskets).
- **Solution:**
  - Add optional constructor parameters to `Reader.__init__(min_user_freq=1, min_item_freq=1, min_basket_size=1, max_basket_size=None, min_basket_sequence=1)` with default values that preserve 100% backward compatibility.
  - Apply `_filter_basket()` after parsing `UBI`/`UBIT`/`UBITJson` rows.
- **Done when:** Default `Reader()` behaves identically to today, and filtered Ta Feng loading matches Cornac's filtering semantics, verified by unit tests.

---

### 3. High Memory Overhead in `Reader.read()` (`P1`)
- **File:** [`recsys/data/reader.py`](../data/reader.py) (lines 98–103)
- **Problem:**
  - `Reader.read()` calls `lines = file.readlines()[skip_lines:]`, then joins them into one giant string inside `StringIO("".join(lines))`, then materializes `rows = list(csv.reader(...))` — holding ~3 full copies of the file in RAM simultaneously. This becomes a bottleneck on MovieLens 10M/20M or large retail datasets.
- **Solution:**
  - Stream lines directly from the open file handle using `itertools.islice(file, skip_lines, None)` fed into `csv.reader(stream, delimiter=sep)` (or generator for multi-char `sep`), detecting header from the first non-empty row without materializing `lines` or `rows` as full lists.
- **Done when:** Peak memory drops by ~2–3× on large files, line numbers in `DataFormatError` remain exact, and all `tests/data/test_reader.py` tests pass.

---

### 4. `O(N)` List Allocation on Every `to_raw_uid()` / `to_raw_iid()` Call (`P1`)
- **File:** [`recsys/data/dataset.py`](../data/dataset.py) (lines 39–45, 154–158)
- **Problem:**
  - `user_ids` and `item_ids` properties execute `list(self.uid_map.keys())` / `list(self.iid_map.keys())` on **every** access.
  - `to_raw_uid(inner_uid)` calls `self.user_ids[inner_uid]` — meaning every single ID lookup rebuilds a 24,000-element list on Ta Feng ($O(I)$ per call, $O(K \cdot I)$ inside `recommend()`!).
- **Solution:**
  - Cache `self._user_ids = tuple(uid_map.keys())` and `self._item_ids = tuple(iid_map.keys())` once in `Dataset.__init__()`, and index directly into those cached tuples in `to_raw_uid()` / `to_raw_iid()`.
- **Done when:** `to_raw_uid()` / `to_raw_iid()` are $O(1)$ and `tests/data/test_dataset.py` passes (including pickle `save()`/`load()` compatibility).

---

### 5. Formalize `BasketDataset(Dataset)` Instead of Monkey-Patching `.baskets` (`P1`)
- **Files:** [`recsys/data/dataset.py`](../data/dataset.py), [`recsys/eval_methods/next_basket_evaluation.py`](../eval_methods/next_basket_evaluation.py)
- **Problem:**
  - `Dataset.build()` only supports `UIR` and `UIRT`.
  - `NextBasketEvaluation` works around this by dynamically attaching `self.train_set.baskets = ...` onto plain `Dataset` instances, and discards `UBITJson` `extra_data` completely.
- **Solution:**
  - Add a `BasketDataset(Dataset)` subclass with explicit `baskets` (and optional `extra_data`) attributes and a `from_baskets()` / `build()` constructor so basket data is first-class, documented, and cleanly serializable with `save()`/`load()`.
- **Done when:** `NextBasketEvaluation` builds `BasketDataset` instances and `tests/data/` + `tests/eval_methods/` pass.

---

### 6. Provide `sequences` / `SequentialDataset(Dataset)` for Next-Item Models (`P1`)
- **File:** [`recsys/data/dataset.py`](../data/dataset.py)
- **Problem:**
  - `Dataset.timestamps` stores raw interaction timestamps for `UIRT`, but there is no `sequences` structure (`dict[int, tuple[int, ...]]` mapping `inner_uid` → chronologically ordered `inner_iid`s) for sequential models like `FPMC` or `NextItemEvaluation`.
- **Solution:**
  - Add a cached `sequences` property/helper on `Dataset` (or a `SequentialDataset(Dataset)` subclass) that groups `uir_tuple` by user and sorts items ascending by `timestamps`.
  - That way `FPMC.fit(train_set)` works on any `UIRT` dataset (`NextItemEvaluation`, `TimestampSplit`, or `Dataset.from_uirt()`).
- **Done when:** `train_set.sequences` returns per-user chronologically ordered inner item IDs, raises a clear error if `timestamps is None`, and is covered by `tests/data/test_dataset.py`.

---

### 7. `UBITJson` Edge Case with `sep=","` (`P2`)
- **Files:** [`recsys/data/reader.py`](../data/reader.py), [`recsys/data/README.md`](../data/README.md)
- **Problem:**
  - With `sep="\t"` (Ta Feng default), unquoted JSON works fine. However, with `sep=","` and unquoted JSON like `u1,b1,i1,100,{"qty": 1, "price": 10}`, `csv.reader` splits on the comma inside `{...}` and fails.
- **Solution:**
  - Document that CSV `UBITJson` files must quote JSON fields (`"{"qty": 1, "price": 10}"`), or for headerless `UBITJson` with `maxsplit=4`, split only the first 4 delimiters so the trailing JSON payload stays intact.

---

### 8. Optional Session Parsers (`USIT` / `SIT`) for Future Next-Item Tasks (`P2`)
- **File:** [`recsys/data/reader.py`](../data/reader.py)
- **Problem:**
  - Only rating (`UIR`, `UIRT`) and basket (`UBIT`, `UBITJson`) formats are supported; session datasets from Cornac (`diginetica`, `retailrocket`, `cosmetics`, `gowalla`, `yoochoose`) use `USIT`, `USITJson`, `SIT`, `SITJson`.
- **Solution:**
  - Add `usit_parser` / `sit_parser` following the same pattern as `ubit_parser` if session/next-item recommendation is added later.

---

## Verification Commands
```powershell
python -m pytest tests/data tests/datasets tests/utils -q
python -m pytest tests -q
```
