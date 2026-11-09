"""Run the final six-model MovieLens benchmark and preserve its source snapshot."""
import os
THREAD_KEYS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
               "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS")
for key in THREAD_KEYS:
    os.environ[key] = "1"

import argparse
import contextlib
import ctypes
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import io
import json
import math
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import cornac
from recsys.eval_methods import BaseMethod
from recsys.experiment import Experiment
from recsys.metrics import AUC, NDCG, Recall
from recsys.models import MatrixFactorization, PopularityRecommender, UserKNNRecommender

def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def blas_threads():
    records = []
    site = Path(np.__file__).resolve().parent.parent
    for folder in (site / "numpy.libs", site / "scipy.libs"):
        for path in sorted(folder.glob("*openblas*.dll")):
            library = ctypes.CDLL(str(path))
            for symbol in ("scipy_openblas_get_num_threads64_", "scipy_openblas_get_num_threads",
                           "scipy_openblas_get_num_threads_", "openblas_get_num_threads",
                           "openblas_get_num_threads64_"):
                try:
                    getter = getattr(library, symbol)
                    setter = getattr(library, symbol.replace("get_num_threads", "set_num_threads"))
                except AttributeError:
                    continue
                getter.restype, setter.argtypes = ctypes.c_int, [ctypes.c_int]
                setter(1)
                count = int(getter())
                if count != 1:
                    raise RuntimeError("Could not enforce one BLAS thread")
                records.append({"library": path.name, "effective_num_threads": count})
                break
            else:
                raise RuntimeError(f"Cannot verify BLAS threads for {path}")
    return records

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/movielens/100K/u.data")
    args = parser.parse_args()
    config = {"data": args.data.resolve().relative_to(ROOT).as_posix(), "smoke": False,
              "models": ["popularity", "userknn", "mf"], "seed": 123, "test_size": .2,
              "rating_threshold": 4., "top_k": 10, "neighbors": 20, "factors": 10,
              "epochs": 100, "learning_rate": .01, "reg": .02, "order": "repo-first",
              "repetitions": 1, "warmup": False}
    run = ROOT / "benchmark/results" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    run.mkdir(parents=True)
    print("FINAL RUN:", run, flush=True)
    started = datetime.now(timezone.utc)
    data_sha = sha(args.data)
    source_paths = sorted((ROOT / "recsys").rglob("*.py")) + [
        ROOT / "benchmark/run_benchmark.py", ROOT / "benchmark/requirements.txt"]
    source_manifest = {}
    for path in source_paths:
        name = path.relative_to(ROOT).as_posix()
        target = run / "source" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        source_manifest[name] = sha(path)
    cornac_root = Path(cornac.__file__).resolve().parent
    for name in ("models/mf/recom_mf.py", "models/mf/backend_cpu.pyx",
                 "models/knn/recom_knn.py", "models/knn/similarity.pyx",
                 "eval_methods/base_method.py", "metrics/ranking.py"):
        path = cornac_root / name
        if path.exists():
            target = run / "source/cornac" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
    metadata = {"schema_version": 1, "status": "running", "started_at": started.isoformat(),
        "config": config, "source": str(args.data.resolve()), "dataset_sha256": data_sha,
        "source_manifest": source_manifest,
        "environment": {"python": sys.version, "executable": sys.executable,
            "platform": platform.platform(), "processor": platform.processor(), "cpu_count": os.cpu_count(),
            "packages": {key: version(key) for key in ("numpy", "scipy", "cornac", "tqdm")},
            "threads": {key: os.environ[key] for key in THREAD_KEYS},
            "openblas_runtime": blas_threads()},
        "git": {"commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                "dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True))}}
    write_json(run / "metadata.json", metadata)
    with (run / "numpy-config.txt").open("w", encoding="utf-8") as log, contextlib.redirect_stdout(log):
        np.show_config()
    try:
        rows = [(fields[0], fields[1], float(fields[2]))
                for line in args.data.read_text(encoding="utf-8").splitlines()
                if (fields := line.split())]
        if len({(u, i) for u, i, _ in rows}) != len(rows):
            raise ValueError("Duplicate user/item pairs")
        order = np.random.RandomState(config["seed"]).permutation(len(rows))
        n_test = math.ceil(len(rows) * config["test_size"])
        train = [rows[int(i)] for i in order[n_test:]]
        raw_test = [rows[int(i)] for i in order[:n_test]]
        users, items = {r[0] for r in train}, {r[1] for r in train}
        test = [r for r in raw_test if r[0] in users and r[1] in items]
        eligible = len({u for u, _, rating in test if rating >= 4})
        write_json(run / "splits.json", {"train": train, "test": test})
        metadata["data"] = {"input_rows": len(rows), "train_rows": len(train), "test_rows": len(test),
            "dropped_unknown_test_rows": len(raw_test) - len(test), "eligible_test_users": eligible,
            "train_users": len(users), "train_items": len(items), "splits_sha256": sha(run / "splits.json"),
            "rating_counts": {str(i): sum(r[2] == i for r in rows) for i in range(1, 6)}}
        common = dict(train_data=train, test_data=test, fmt="UIR", rating_threshold=4.,
                      exclude_unknowns=True, seed=123)
        local = BaseMethod.from_splits(**common)
        reference = cornac.eval_methods.BaseMethod.from_splits(**common, verbose=False)
        for name in ("train_set", "test_set"):
            left, right = getattr(local, name), getattr(reference, name)
            assert left.uid_map == right.uid_map and left.iid_map == right.iid_map
            for a, b in zip(left.uir_tuple, right.uir_tuple):
                np.testing.assert_array_equal(a, b)
        metadata["checks"] = {"identical_framework_datasets": True}
        metadata["model_config"] = {
            "repo": {"MostPop": {"normalization": "max item frequency"},
                "UserKNN": {"k_neighbors": 20, "similarity": "cosine"},
                "MF": {"k_factors": 10, "n_epochs": 100, "learning_rate": .01, "reg": .02,
                       "use_bias": True, "random_state": 123}},
            "cornac": {"MostPop": {},
                "UserKNN": {"k": 20, "similarity": "cosine", "mean_centered": False,
                            "weighting": None, "amplify": 1., "num_threads": 1, "seed": 123},
                "MF": {"k": 10, "max_iter": 100, "learning_rate": .01, "lambda_reg": .02,
                       "use_bias": True, "early_stop": False, "backend": "cpu",
                       "optimizer": "sgd", "num_threads": 1, "seed": 123}}}
        write_json(run / "metadata.json", metadata)
        native_models = [PopularityRecommender(name="MostPop"),
            UserKNNRecommender(k_neighbors=20, name="UserKNN"),
            MatrixFactorization(k_factors=10, n_epochs=100, learning_rate=.01, reg=.02,
                                use_bias=True, random_state=123, name="MF")]
        cornac_models = [cornac.models.MostPop(name="MostPop"),
            cornac.models.UserKNN(name="UserKNN", k=20, similarity="cosine", mean_centered=False,
                                 weighting=None, amplify=1., num_threads=1, seed=123, verbose=False),
            cornac.models.MF(name="MF", k=10, max_iter=100, learning_rate=.01, lambda_reg=.02,
                            use_bias=True, early_stop=False, backend="cpu", optimizer="sgd",
                            num_threads=1, seed=123, verbose=False)]
        experiments = [
            ("repo", Experiment(local, native_models, [AUC(), NDCG(10), Recall(10)],
                                show_validation=False, save_dir=run / "repo")),
            ("cornac", cornac.Experiment(eval_method=reference, models=cornac_models,
                metrics=[cornac.metrics.AUC(), cornac.metrics.NDCG(10), cornac.metrics.Recall(10)],
                show_validation=False, user_based=True, verbose=False, save_dir=str(run / "cornac")))]
        results = {}
        for system, experiment in experiments:
            (run / system).mkdir(exist_ok=True)
            print(f"Start {system}: MostPop, UserKNN, MF (100 epochs)", flush=True)
            begin = time.perf_counter()
            with (run / system / "stdout.log").open("w", encoding="utf-8") as stream:
                with contextlib.redirect_stdout(stream):
                    experiment.run()
            metadata.setdefault("experiment_wall_seconds", {})[system] = time.perf_counter() - begin
            records, per_user = [], {}
            for result in experiment.result:
                metrics = {k: float(v) for k, v in result.metric_avg_results.items()}
                assert all(math.isfinite(v) for v in metrics.values())
                counts = {k: len(v) for k, v in result.metric_user_results.items()}
                assert all(count == eligible for count in counts.values())
                records.append({"model": result.model_name, "metrics": metrics, "evaluated_users": counts})
                per_user[result.model_name] = {
                    k: {str(int(u)): float(v) for u, v in values.items()}
                    for k, values in result.metric_user_results.items()}
            results[system] = records
            (run / system / "table.txt").write_text(str(experiment.result), encoding="utf-8")
            write_json(run / system / "per-user.json", per_user)
            write_json(run / "results.json", results)
            print(json.dumps({system: records}, ensure_ascii=False), flush=True)
        for key in ("AUC", "NDCG@10", "Recall@10"):
            np.testing.assert_allclose(results["repo"][0]["metrics"][key],
                                       results["cornac"][0]["metrics"][key], rtol=0, atol=1e-12)
        assert all(sha(ROOT / name) == digest for name, digest in source_manifest.items())
        assert sha(args.data) == data_sha
        metadata["checks"].update({"popularity_metrics_equal": True, "source_unchanged": True,
                                   "dataset_file_unchanged": True})
        metadata.update(status="complete", finished_at=datetime.now(timezone.utc).isoformat())
        write_json(run / "metadata.json", metadata)
        write_json(run / "source-manifest.json", source_manifest)
        print("COMPLETE:", run.name, flush=True)
    except BaseException as error:
        metadata.update(status="failed", error=repr(error))
        write_json(run / "metadata.json", metadata)
        raise

if __name__ == "__main__":
    main()
