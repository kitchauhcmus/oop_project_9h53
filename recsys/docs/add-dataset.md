# Add a Dataset: Netflix Prize

[Back to the index](README.md)

This example uses [Netflix Prize on Kaggle](https://www.kaggle.com/netflix-inc/netflix-prize-data/). The implementation is in [netflix.py](../datasets/netflix.py). Its main API, `netflix.load_feedback()`, follows the module-based usage of `movielens.load_feedback()`. It reuses the **existing `recsys.data.Reader`** and requires neither Cornac nor the Kaggle SDK.

## 1. Identify the Source Format

Kaggle provides `combined_data_1.txt` through `combined_data_4.txt`. Each block starts with `MovieID:`, followed by rows of `CustomerID,Rating,Date`. Dates use `YYYY-MM-DD`; ratings are integers from 1 to 5. Unlike the training files, `probe.txt` and `qualifying.txt` do not include all required rating fields, so they cannot be loaded directly as feedback.

Synthetic example:

```text
1:
101,5,2005-01-01
102,4,2005-01-02
2:
101,3,2005-01-03
```

`Reader` parses delimited UIR/UIRT rows rather than `MovieID:` blocks. Convert the Kaggle files to CSV first:

| Source | CSV field for Reader |
| --- | --- |
| `CustomerID` | `user_id`, preserving the ID as a string |
| The block's `MovieID` | `item_id`, preserving the ID as a string |
| `Rating` | `rating` |
| `Date` | Integer `timestamp`; the example below converts dates to Unix seconds at 00:00 UTC |

UIR requires only the first three fields. UIRT requires an integer timestamp and does not accept a date string directly.

## 2. Implement load_feedback() and Reuse Reader

Signature: `load_feedback(fmt="UIR", variant="small", reader=None, *, path=None, cache_dir=None, timeout=60)`.

1. Validate that `fmt` is UIR/UIRT and `variant` is small/original, ignoring case.
2. Use the supplied CSV when `path` is provided. Otherwise, use `cached_file()` to fetch the prepared CSV from the Cornac mirror.
3. Call `active_reader.read(path, fmt=fmt, sep=",")`. Reader validates IDs, finite ratings, and timestamps, raising `DataFormatError` with the offending line when parsing fails.
4. Return a list of tuples without building a Dataset, splitting interactions, or removing duplicate pairs.

[Cornac](https://github.com/PreferredAI/cornac/blob/master/cornac/datasets/netflix.py) also reads CSV through `Reader` and supports small/original variants. This repository defaults to **small** for the appendix example; Cornac defaults to original. Do not assume that small is a random sample or equivalent to the beginning of a Kaggle file.

```python
from recsys.datasets import netflix

rows = netflix.load_feedback(fmt="UIR", path="data/netflix.sample.csv")
# Optional download: run only when you intend to fetch the entire selected variant.
# rows = netflix.load_feedback(variant="small", cache_dir="data", timeout=60)
```

Cached CSV files: `data/netflix_small/data_small.csv` or `data/netflix_original/data.csv`. ZIP archives: `data/archives/netflix_small.zip` or `netflix_original.zip`. The variants use separate caches; `cache_dir` replaces the default `data` root.

**Limitation:** the Cornac mirror returned HTTP 403 during verification on November 10, 2026, so the download path has not been verified with real data. The loader propagates network errors unchanged. You can download the files from Kaggle using your account, extract them, and convert them as shown below. Reader and the returned result both keep data in memory, so use a small CSV for this example.

## 3. Create a Subclass and Export It through __init__.py

The same file includes a thin subclass to illustrate inheritance:

```python
from ..data import Dataset


class NetflixPrizeDataset(Dataset):
    @classmethod
    def from_feedback(cls, fmt="UIR", *, seed=None, **load_options):
        rows = load_feedback(fmt=fmt, **load_options)
        return cls.build(rows, fmt=fmt, seed=seed)
```

`Dataset` is a concrete class. `cls.build()` reuses ID mapping, interaction arrays, and sparse matrices while returning an instance of the subclass. There is no need to rewrite `__init__` or introduce another Reader. Keep `Dataset.load()` for loading pickle files.

In `recsys/datasets/__init__.py`:

```python
from . import movielens, netflix
from .netflix import NetflixPrizeDataset
```

Both modules expose `load_feedback`, so qualify calls with the module name to identify the source. The dataset package currently has no `__all__`; if you add one, preserve existing exports and their corresponding imports.

## 4. Try a Small File and Run Experiment

Run from the repository root. This uses **synthetic data**, not an evaluation on real Netflix interactions:

```python
from pathlib import Path

from recsys.datasets import NetflixPrizeDataset, netflix
from recsys.eval_methods import BaseMethod
from recsys.experiment import Experiment
from recsys.metrics import Precision
from recsys.models import GlobalAvgRecommender

path = Path("data/examples/netflix.sample.csv")
path.parent.mkdir(parents=True, exist_ok=True)
path.write_text(
    "user_id,item_id,rating,timestamp\n"
    "101,1,5,1104537600\n102,2,4,1104624000\n", encoding="utf-8",
)
rows = netflix.load_feedback(fmt="UIR", path=path)
dataset = NetflixPrizeDataset.from_feedback(fmt="UIRT", path=path, seed=123)
assert type(dataset) is NetflixPrizeDataset
assert dataset.timestamps.tolist() == [1104537600, 1104624000]
assert GlobalAvgRecommender().fit(dataset).predict("101", "2") == 4.5

method = BaseMethod.from_splits(
    train_data=rows, test_data=[("101", "2", 5.0), ("102", "1", 5.0)],
    rating_threshold=4.0, exclude_unknowns=True,
)
result = Experiment(
    eval_method=method, models=[GlobalAvgRecommender()],
    metrics=[Precision(k=1), Precision(k=2)], show_validation=False,
    save_dir="data/examples/netflix-experiment",
).run()[0]
assert result.metric_avg_results["Precision@1"] == 1.0
assert result.metric_avg_results["Precision@2"] == 0.5
```

Models accept the subclass through `fit()`. `BaseMethod`/`RatioSplit` accept rows and construct their own `Dataset` objects; exporting the subclass does not change this behavior. The two-row sample is too small for a random split with unknown-ID filtering, so the example uses predefined splits with no overlapping pairs.

### Convert Part of an Extracted Kaggle File

The following code reads line by line and converts dates to Unix seconds in UTC. It limits the number of ratings **converted**, not the Kaggle download size. The beginning of a file is not a random sample.

```python
import csv
from datetime import datetime, timezone
from itertools import islice
from pathlib import Path

from recsys.datasets import netflix
from recsys.exceptions import DataFormatError


def kaggle_rows(source):
    movie_id = None
    with Path(source).open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, 1):
            line = line.strip()
            if not line:
                continue
            try:
                if line.endswith(":"):
                    movie_id = line[:-1]
                    if not movie_id.isdecimal() or int(movie_id) <= 0:
                        raise ValueError("invalid MovieID")
                    continue
                if movie_id is None:
                    raise ValueError("rating appears before MovieID")
                user_id, rating, date = line.split(",")
                if not user_id.isdecimal() or int(user_id) <= 0:
                    raise ValueError("invalid CustomerID")
                if rating not in {"1", "2", "3", "4", "5"}:
                    raise ValueError("rating must be an integer from 1 to 5")
                instant = datetime.strptime(date, "%Y-%m-%d").replace(tzinfo=timezone.utc)
                yield user_id, movie_id, rating, int(instant.timestamp())
            except ValueError as error:
                raise DataFormatError(f"Invalid Kaggle row at {source}:{line_number}: {error}") from error


source = Path("data/netflix/raw/combined_data_1.txt")  # Download and extract from Kaggle.
target = Path("data/netflix/kaggle.sample.csv")
target.parent.mkdir(parents=True, exist_ok=True)
with target.open("w", encoding="utf-8", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["user_id", "item_id", "rating", "timestamp"])
    writer.writerows(islice(kaggle_rows(source), 10_000))

rows = netflix.load_feedback(fmt="UIRT", path=target)
```

Use the CSV only after conversion completes successfully. If conversion fails, fix the source and rerun it before reading the destination file. You can process all four files to prepare a larger dataset, subject to available resources. This is a data-preparation example in the documentation; it does not add a raw-file parsing API to Reader.

## 5. Handle Duplicate Pairs before Splitting

The loader preserves source rows. `NetflixPrizeDataset.from_feedback()` uses `Dataset.build()`, which keeps the first interaction for each `(user, item)` pair and issues a warning. `RatioSplit` rejects duplicate pairs to prevent overlap between training and test data. Decide whether to keep the first rating, keep the latest rating, or aggregate ratings before splitting.

If you choose Dataset's keep-first policy, reconstruct deduplicated rows using raw IDs:

```python
rows = [
    (dataset.to_raw_uid(int(u)), dataset.to_raw_iid(int(i)), float(r))
    for u, i, r in zip(*dataset.uir_tuple)
]
```

This drops timestamps for a random interaction split; it does not perform a temporal split or 5-core filtering.

## 6. Test Valid Data, Missing Data, and Exceptions

Implemented tests: [test_netflix.py](../../tests/datasets/test_netflix.py). They use synthetic CSV files and mocked network calls without downloading real Netflix data.

| Scenario | Expected behavior |
| --- | --- |
| CSV with/without a header, UIR/UIRT | Correct tuples, IDs, ratings, timestamps, subclass, and sparse matrix |
| Supplied Reader | Calls `read(path, fmt=..., sep=",")`; no download when path is supplied |
| Missing file | `FileNotFoundError` |
| Empty file/header-only file | Loader returns `[]`; building a Dataset raises `ValueError` |
| Missing IDs/ratings; N/A IDs, NaN/Inf, nonnumeric ratings | Reader raises `DataFormatError` with the file and line |
| Missing/invalid timestamp with UIRT | `DataFormatError`; UIR does not require a timestamp |
| Unconverted Kaggle block file | `DataFormatError` |
| Duplicate pairs | Loader preserves rows; Dataset warns and keeps the first; RatioSplit rejects them |
| Invalid fmt/variant | `ValueError` before reading/downloading |
| Two-variant cache | Correct URL/member, separate caches, and no repeat download |
| Timeout/HTTP 403 | Network error propagates unchanged |
| Integration | Fit GlobalAvg, save/load the subclass, run Experiment with Precision |

Reader requires finite numeric ratings but does not enforce the 1–5 scale. The Kaggle conversion example validates the source rating scale; any additional loader-specific rule should have corresponding tests.

```python
import pytest
from recsys.datasets import netflix
from recsys.exceptions import DataFormatError


def test_missing_rating(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("101,1\n", encoding="utf-8")
    with pytest.raises(DataFormatError, match=r"bad\.csv:1"):
        netflix.load_feedback(path=path)
```

```powershell
python -m pytest tests/datasets/test_netflix.py -q
python -m pytest tests/data tests/datasets tests/eval_methods -q
```
