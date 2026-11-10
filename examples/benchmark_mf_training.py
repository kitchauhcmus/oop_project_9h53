"""Time the current Python/NumPy MF implementation on one fixed local split.

Run: python -m examples.benchmark_mf_training --epochs 100
This is a local timing example; the Cornac comparison is benchmark/run_benchmark.py.
"""

import argparse
import hashlib
import json
import os
import platform
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

from recsys.data import Reader
from recsys.eval_methods import BaseMethod, RatioSplit
from recsys.experiment import ExperimentResult
from recsys.metrics import AUC, NDCG, Recall
from recsys.models import MatrixFactorization


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/movielens/100K/u.data"))
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, default=Path("data/benchmarks/mf-training.json"))
    args = parser.parse_args()
    if args.epochs <= 0 or args.repeats <= 0:
        parser.error("--epochs and --repeats must be positive integers")
    if not args.data.is_file():
        parser.error(f"Data file not found: {args.data}")

    rows = Reader().read(args.data, fmt="UIRT")
    split = RatioSplit(rows, test_size=0.2, fmt="UIRT", rating_threshold=4.0, seed=123)
    records = []
    for repeat in range(1, args.repeats + 1):
        model = MatrixFactorization(k_factors=10, n_epochs=args.epochs, random_state=42)
        started = time.perf_counter()
        model.fit(split.train_set)
        train_seconds = time.perf_counter() - started
        result = BaseMethod.eval(
            model, split.train_set, split.test_set, None, 4.0, True,
            [AUC(), NDCG(10), Recall(10)],
        )
        record = {
            "repeat": repeat, "train_seconds": train_seconds,
            "metrics": ExperimentResult([result]).to_records()[0]["metrics"],
        }
        print(json.dumps(record, allow_nan=False), flush=True)
        records.append(record)

    payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "implementation": "current Python/NumPy SGD",
        "environment": {
            "python": platform.python_version(), "platform": platform.platform(),
            "packages": {name: version(name) for name in ("numpy", "scipy")},
        },
        "dataset_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(),
        "epochs": args.epochs, "factors": 10, "split_seed": 123, "model_seed": 42,
        "repeats": args.repeats, "warmup": False,
        "mean_train_seconds": sum(row["train_seconds"] for row in records) / len(records),
        "results": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
