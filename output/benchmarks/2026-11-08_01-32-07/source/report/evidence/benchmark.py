"""Compare current project models with Cornac and preserve reproducible evidence."""
import os

# Apply limits before importing NumPy, SciPy, Cornac, or the project.
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import argparse
import contextlib
import ctypes
import hashlib
import io
import json
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from importlib.metadata import distributions, version
from pathlib import Path

import cornac
import numpy as np

from recsys.data import Reader
from recsys.eval_methods import RatioSplit
from recsys.eval_methods.base_method import ranking_eval
from recsys.metrics import AUC, NDCG, Recall
from recsys.models import MatrixFactorization, PopularityRecommender, UserKNNRecommender

ROOT = Path(__file__).resolve().parents[2]
LOCAL_TZ = timezone(timedelta(hours=7))
METRICS = ("AUC", "NDCG@10", "Recall@10")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(rows):
    return hashlib.sha256(json.dumps(rows, ensure_ascii=False).encode("utf-8")).hexdigest()


def write_json(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                          encoding="utf-8")


def hardware():
    info = {"processor": platform.processor(), "machine": platform.machine(),
            "logical_cpu_count": os.cpu_count()}
    if os.name == "nt":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                           r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            info["cpu_name"] = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()

        class MemoryStatus(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                (name, ctypes.c_ulonglong) for name in
                ("total_phys", "avail_phys", "total_page", "avail_page",
                 "total_virtual", "avail_virtual", "avail_extended")]
        status = MemoryStatus()
        status.length = ctypes.sizeof(status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            info["total_ram_bytes"] = status.total_phys
            info["available_ram_bytes_at_start"] = status.avail_phys
    return info


def openblas_threads():
    """Query loaded NumPy/SciPy OpenBLAS DLLs without an extra dependency."""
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
                except AttributeError:
                    continue
                getter.restype = ctypes.c_int
                setter = getattr(library, symbol.replace("get_num_threads", "set_num_threads"))
                setter.argtypes = [ctypes.c_int]
                setter(1)
                threads = int(getter())
                if threads != 1:
                    raise RuntimeError(f"OpenBLAS did not accept one thread: {path}")
                records.append({"library": path.name, "query_symbol": symbol,
                                "effective_num_threads": threads})
                break
            else:
                records.append({"library": path.name, "effective_num_threads": None,
                                "note": "Environment configured; no supported runtime query symbol."})
    return records


def snapshot_sources(directory):
    files = {path.relative_to(ROOT).as_posix(): path for path in (ROOT / "recsys").rglob("*.py")}
    for name in ("report/evidence/benchmark.py", "report/evidence/run_benchmark.ps1", "requirements.txt"):
        files[name] = ROOT / name
    cornac_root = Path(cornac.__file__).resolve().parent
    for name in ("models/knn/recom_knn.py", "models/knn/similarity.pyx", "models/knn/similarity.h",
                 "models/mf/recom_mf.py", "models/mf/backend_cpu.pyx",
                 "models/recommender.py", "eval_methods/base_method.py", "metrics/ranking.py"):
        path = cornac_root / name
        if path.exists():
            files["cornac/" + name] = path
    manifest = {}
    for name, path in files.items():
        target = directory / "source" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        manifest[name] = {"sha256": sha256(path), "snapshot": target.relative_to(directory).as_posix()}
    return files, manifest


class CachedScores:
    def __init__(self, name, scores):
        self.name = name
        self.scores = scores

    def rank(self, user_idx, item_indices=None, **kwargs):
        indices = (np.arange(self.scores.shape[1]) if item_indices is None
                   else np.asarray(item_indices))
        scores = self.scores[user_idx, indices]
        return indices[np.argsort(scores)[::-1]], scores


def check_evaluators(model, local, reference, original_metrics):
    # These diagnostics run after the timed evaluate() call.
    scores = np.stack([np.asarray(model.score(u)) for u in range(local.train_set.num_users)])
    assert np.isfinite(scores).all()
    cached = CachedScores(model.name, scores)
    left_avg, left_users = ranking_eval(
        cached, [AUC(), NDCG(10), Recall(10)], local.train_set, local.test_set, None,
        rating_threshold=4.0, exclude_unknowns=True)
    right_avg, right_users = cornac.eval_methods.base_method.ranking_eval(
        cached, [cornac.metrics.AUC(), cornac.metrics.NDCG(10), cornac.metrics.Recall(10)],
        reference.train_set, reference.test_set, None,
        rating_threshold=4.0, exclude_unknowns=True, verbose=False)
    differences = {}
    for i, name in enumerate(METRICS):
        assert left_users[i].keys() == right_users[i].keys()
        np.testing.assert_allclose(left_avg[i], right_avg[i], rtol=0, atol=1e-12)
        np.testing.assert_allclose(left_avg[i], original_metrics[name], rtol=0, atol=1e-12)
        users = sorted(left_users[i])
        delta = np.abs(np.array([left_users[i][u] for u in users]) -
                       np.array([right_users[i][u] for u in users]))
        assert np.max(delta, initial=0) <= 1e-12
        differences[name] = {"aggregate_absolute_difference": abs(float(left_avg[i] - right_avg[i])),
                             "max_per_user_absolute_difference": float(np.max(delta, initial=0))}
    return {"same_scores_both_evaluators_equal": True, "tolerance": 1e-12,
            "score_matrix_sha256": hashlib.sha256(scores.tobytes()).hexdigest(),
            "score_dtype": str(scores.dtype), "metric_differences": differences}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--artifact-dir", type=Path)
    args = parser.parse_args()
    started_at = datetime.now(LOCAL_TZ)
    directory = args.artifact_dir or args.output.parent
    directory.mkdir(parents=True, exist_ok=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    files, sources_before = snapshot_sources(directory)
    data_hash_before = sha256(args.data)
    config_text = io.StringIO()
    with contextlib.redirect_stdout(config_text):
        np.show_config()
    environment = {
        "python": platform.python_version(), "executable": sys.executable,
        "platform": platform.platform(), "hardware": hardware(),
        "thread_environment": {name: os.environ[name] for name in
                               ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")},
        "openblas_runtime": openblas_threads(),
        **{name: version(name) for name in ("numpy", "scipy", "cornac")},
        "packages": sorted({f"{d.metadata['Name']}=={d.version}" for d in distributions()}),
    }
    (directory / "numpy-config.txt").write_text(config_text.getvalue(), encoding="utf-8")
    write_json(directory / "environment.json", environment)
    print("Started:", started_at.isoformat(), flush=True)
    print("Environment:", json.dumps({k: v for k, v in environment.items() if k != "packages"},
                                     ensure_ascii=False), flush=True)
    print("Artifacts:", directory, flush=True)

    rows = Reader().read(args.data, fmt="UIRT", sep="\t")
    indexes = np.random.RandomState(123).permutation(len(rows))
    count = int(np.ceil(0.2 * len(rows)))
    train = [rows[int(i)] for i in indexes[:-count]]
    test = [rows[int(i)] for i in indexes[-count:]]
    local = RatioSplit(rows, test_size=0.2, fmt="UIRT", rating_threshold=4.0,
                       seed=123, exclude_unknowns=True)
    reference = cornac.eval_methods.BaseMethod.from_splits(
        train, test, fmt="UIRT", rating_threshold=4.0, seed=123, exclude_unknowns=True)
    retained_hashes = {}
    for name in ("train_set", "test_set"):
        left, right = getattr(local, name), getattr(reference, name)
        assert left.uid_map == right.uid_map and left.iid_map == right.iid_map
        for a, b in zip(left.uir_tuple, right.uir_tuple):
            np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(left.timestamps, right.timestamps)
        retained_hashes[name] = hashlib.sha256(b"".join(
            np.ascontiguousarray(a).tobytes() for a in (*left.uir_tuple, left.timestamps))).hexdigest()
    print("Identical splits, ID mappings, interactions and timestamps verified.", flush=True)

    configurations = [
        ("RecSys", PopularityRecommender()),
        ("RecSys", UserKNNRecommender(k_neighbors=10)),
        ("RecSys", MatrixFactorization(k_factors=10, learning_rate=0.01, reg=0.02,
                                      n_epochs=100, use_bias=True, random_state=42)),
        ("Cornac", cornac.models.MostPop()),
        ("Cornac", cornac.models.UserKNN(k=10, similarity="cosine", mean_centered=False,
                                        weighting=None, num_threads=1, seed=42, verbose=False)),
        ("Cornac", cornac.models.MF(k=10, backend="cpu", optimizer="sgd", max_iter=100,
                                   learning_rate=0.01, lambda_reg=0.02, use_bias=True,
                                   early_stop=False, seed=42, num_threads=1, verbose=False)),
    ]
    records = []
    for system, model in configurations:
        print(f"Start {system}: {model.name}", flush=True)
        started = time.perf_counter()
        if system == "RecSys":
            result, _ = local.evaluate(model, [AUC(), NDCG(10), Recall(10)], show_validation=False)
        else:
            result, _ = reference.evaluate(
                model, [cornac.metrics.AUC(), cornac.metrics.NDCG(10), cornac.metrics.Recall(10)],
                show_validation=False, user_based=True)
        measured_wall = time.perf_counter() - started
        record = {"system": system, "model": model.name,
                  "metrics": {key: float(value) for key, value in result.metric_avg_results.items()},
                  "eligible_users": {key: len(value) for key, value in result.metric_user_results.items()},
                  "total_wall_seconds": measured_wall,
                  "configured_num_threads": getattr(model, "num_threads", None)}
        print("Measured:", json.dumps(record, ensure_ascii=False), flush=True)
        record["evaluator_check"] = check_evaluators(model, local, reference, record["metrics"])
        per_user = {name: {str(int(u)): float(value) for u, value in values.items()}
                    for name, values in result.metric_user_results.items()}
        write_json(directory / f"{system.lower()}-{model.name}-per-user.json", per_user)
        records.append(record)
        write_json(directory / "partial-results.json", records)
        print("Same-score evaluator check passed:", model.name, flush=True)

    for metric in METRICS:
        np.testing.assert_allclose(records[0]["metrics"][metric], records[3]["metrics"][metric],
                                   rtol=0, atol=1e-12)
    unchanged = all(sha256(path) == sources_before[name]["sha256"] for name, path in files.items())
    assert unchanged, "Source changed during the benchmark; rerun before publishing results."
    assert sha256(args.data) == data_hash_before, "Dataset file changed during the benchmark."
    git_head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
                              capture_output=True, check=True).stdout.strip()
    git_status = subprocess.run(["git", "status", "--short"], cwd=ROOT, text=True,
                                capture_output=True, check=True).stdout
    payload = {
        "run_date": started_at.date().isoformat(), "run_timestamp": started_at.isoformat(),
        "finished_at": datetime.now(LOCAL_TZ).isoformat(), "timezone": "Asia/Saigon (UTC+07:00)",
        "artifact_directory": directory.resolve().relative_to(ROOT).as_posix(),
        "command": "powershell -NoProfile -ExecutionPolicy Bypass -File report/evidence/run_benchmark.ps1",
        "dataset": "MovieLens 100K / u.data", "dataset_sha256": data_hash_before,
        "dataset_statistics": {"ratings": len(rows), "users": len({r[0] for r in rows}),
                               "items": len({r[1] for r in rows}),
                               "rating_counts": {str(r): sum(float(row[2]) == r for row in rows)
                                                 for r in range(1, 6)}},
        "raw_split_sizes": {"train": len(train), "test": len(test), "validation": 0},
        "retained_split_sizes": {"train": local.train_set.num_ratings,
                                "test": local.test_set.num_ratings, "validation": 0},
        "known_train_users": local.train_set.num_users, "known_train_items": local.train_set.num_items,
        "split_sha256": {"train": digest(train), "test": digest(test)},
        "retained_array_sha256": retained_hashes,
        "protocol": {"split_seed": 123, "model_seed": 42, "test_fraction": 0.2,
                     "positive_threshold": 4.0, "cutoff": 10, "exclude_unknowns": True,
                     "negative_sampling": False, "auc_tie_credit": 0.0,
                     "dataset_equality_verified": True, "repetitions": 1,
                     "execution_order": [f"{s}/{m.name}" for s, m in configurations],
                     "warmup": False, "hardware_backend": "CPU; no GPU backend",
                     "ranking_sort": "full descending argsort; AUC over all eligible candidates",
                     "timing_scope": "framework evaluate() fit/test fields; total_wall via perf_counter; "
                                     "imports, data preparation and post-fit evaluator checks excluded",
                     "mf": {"factors": 10, "epochs": 100, "learning_rate": 0.01,
                            "regularization": 0.02, "bias": True, "early_stopping": False,
                            "project_rng": "numpy.default_rng", "project_init_std": 0.1,
                            "project_epoch_order": "shuffle each epoch",
                            "project_update": "pu=P[u].copy(); both factor gradients use old P and Q",
                            "cornac_rng": "numpy.RandomState", "cornac_init_std": 0.01,
                            "cornac_epoch_order": "fixed supplied interaction order", "cornac_backend": "cpu"},
                     "knn": {"neighbors": 10, "similarity": "cosine",
                             "cornac_mean_centered": False, "cornac_weighting": None,
                             "note": "Full-vector vs co-rated cosine; global vs per-item neighbours; "
                                     "raw vs centered prediction; different denominators."}},
        "environment": environment, "source_manifest": sources_before,
        "source_unchanged_during_run": unchanged, "git_head": git_head, "git_status": git_status,
        "results": records,
        "checks": {"dataset_equality": True, "popularity_metrics_equal": True,
                   "all_models_same_score_evaluators_equal": True, "absolute_tolerance": 1e-12},
        "limitations": ["One dataset, one split seed, one run per model; no confidence intervals.",
                        "No validation split or hyperparameter tuning.",
                        "KNN and MF share high-level parameters but differ in implementation semantics.",
                        "Timings depend on hardware/load and fixed execution order; one run is not a stable speed estimate.",
                        "Thread environment and available OpenBLAS runtime queries are recorded; no GPU used."],
    }
    write_json(args.output, payload)
    write_json(directory / "source-manifest.json", sources_before)
    print("Saved", args.output, flush=True)
    print("All six models, identical-dataset checks and same-score evaluator checks passed.", flush=True)


if __name__ == "__main__":
    main()
