"""Measure original-compatible NumPy and accelerated MF on one identical split.

Run: python -m examples.benchmark_mf_training --epochs 100
"""
import argparse
import hashlib
import json
import os
import platform
import time
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[variable] = '1'

import numpy as np
from recsys.data import Reader
from recsys.eval_methods import BaseMethod, RatioSplit
from recsys.metrics import AUC, NDCG, Recall
from recsys.models import MatrixFactorization


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data/movielens/100K/u.data'))
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--output', type=Path, default=Path('output/reproduction/mf-acceleration.json'))
    args = parser.parse_args()
    rows = Reader().read(args.data, fmt='UIRT')
    split = RatioSplit(rows, test_size=.2, fmt='UIRT', rating_threshold=4., seed=123)
    records, models = [], []
    for label, backend in [('numpy_reference', 'numpy'), ('numba_first_fit', 'numba'),
                            ('numba_warm_fit', 'numba')]:
        model = MatrixFactorization(k_factors=10, n_epochs=args.epochs, backend=backend)
        print(f'Start {label}: {args.epochs} epochs', flush=True)
        started = time.perf_counter()
        model.fit(split.train_set)
        train_seconds = time.perf_counter() - started
        result = BaseMethod.eval(model, split.train_set, split.test_set, None, 4., True,
                                 [AUC(), NDCG(10), Recall(10)])
        record = {'label': label, 'backend': model.training_backend,
                  'train_seconds': train_seconds, 'metrics': dict(result.metric_avg_results)}
        if models:
            reference = models[0]
            record['max_parameter_abs_difference'] = {
                name: float(np.max(np.abs(getattr(model, name) - getattr(reference, name))))
                for name in ('_P', '_Q', '_u_bias', '_i_bias')}
            record['metric_differences_from_numpy'] = {
                name: float(value - records[0]['metrics'][name])
                for name, value in record['metrics'].items()}
        print(json.dumps(record), flush=True)
        records.append(record)
        models.append(model)
    payload = {'timestamp': datetime.now().astimezone().isoformat(),
        'environment': {'python': platform.python_version(), 'platform': platform.platform(),
                        **{name: version(name) for name in ('numpy', 'scipy', 'numba')}},
        'dataset_sha256': hashlib.sha256(args.data.read_bytes()).hexdigest(),
        'epochs': args.epochs, 'factors': 10, 'split_seed': 123, 'model_seed': 42,
        'first_fit_includes_numba_import_and_compilation_or_disk_cache_loading': True,
        'updates': 'original sequential P-then-Q', 'results': records,
        'warm_speedup': records[0]['train_seconds'] / records[2]['train_seconds']}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, allow_nan=False) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
