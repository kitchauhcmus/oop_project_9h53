"""Rerun only the current project MF and Cornac MF on the report split."""
import hashlib
import json
import os
import platform
import time
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'

import cornac
import numpy as np
from recsys.data import Reader
from recsys.eval_methods import RatioSplit
from recsys.metrics import AUC, NDCG, Recall
from recsys.models import MatrixFactorization


def digest(rows):
    return hashlib.sha256(json.dumps(rows, ensure_ascii=False).encode('utf-8')).hexdigest()


def main():
    data_path = Path('data/movielens/100K/u.data')
    source_path = Path('recsys/models/matrix_factorization.py')
    source = source_path.read_bytes()
    rows = Reader().read(data_path, fmt='UIRT')
    local = RatioSplit(rows, test_size=.2, fmt='UIRT', rating_threshold=4., seed=123)
    permutation = np.random.RandomState(123).permutation(len(rows))
    cutoff = len(rows) - int(np.ceil(.2 * len(rows)))
    train = [rows[int(i)] for i in permutation[:cutoff]]
    test = [rows[int(i)] for i in permutation[cutoff:]]
    reference = cornac.eval_methods.BaseMethod.from_splits(
        train, test, fmt='UIRT', rating_threshold=4., seed=123, exclude_unknowns=True)
    for name in ('train_set', 'test_set'):
        left, right = getattr(local, name), getattr(reference, name)
        assert left.uid_map == right.uid_map and left.iid_map == right.iid_map
        for a, b in zip(left.uir_tuple, right.uir_tuple):
            np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(left.timestamps, right.timestamps)
    original = json.loads(Path('output/reproduction/benchmark.json').read_text())
    assert original['dataset_sha256'] == hashlib.sha256(data_path.read_bytes()).hexdigest()
    assert original['split_sha256'] == {'train': digest(train), 'test': digest(test)}
    print('Dataset, splits, mappings, interactions and timestamps verified.', flush=True)
    records = []
    for system, model in [
        ('RecSys', MatrixFactorization(k_factors=10, n_epochs=100, learning_rate=.01,
                                      reg=.02, use_bias=True, random_state=42)),
        ('Cornac', cornac.models.MF(k=10, max_iter=100, learning_rate=.01,
                                   lambda_reg=.02, use_bias=True, seed=42,
                                   num_threads=1, verbose=False))]:
        print(f'Start {system} MF: 100 epochs, 10 factors.', flush=True)
        started = time.perf_counter()
        if system == 'RecSys':
            result, _ = local.evaluate(model, [AUC(), NDCG(10), Recall(10)], show_validation=False)
        else:
            result, _ = reference.evaluate(model, [cornac.metrics.AUC(), cornac.metrics.NDCG(10),
                                                   cornac.metrics.Recall(10)],
                                           user_based=True, show_validation=False)
        record = {'system': system, 'model': model.name,
            'metrics': {name: float(value) for name, value in result.metric_avg_results.items()},
            'eligible_users': {name: len(values) for name, values in result.metric_user_results.items()},
            'total_wall_seconds': time.perf_counter() - started}
        previous = next(row for row in original['results']
                        if row['system'] == system and row['model'] == model.name)
        record['metric_changes_from_previous_run'] = {
            name: record['metrics'][name] - previous['metrics'][name]
            for name in ('AUC', 'NDCG@10', 'Recall@10')}
        records.append(record)
        print(json.dumps(record), flush=True)
    stamp = datetime.now().astimezone()
    assert source_path.read_bytes() == source, 'MF source changed during this run.'
    payload = {'run_timestamp': stamp.isoformat(),
        'source_file': str(source_path), 'source_sha256': hashlib.sha256(source).hexdigest(),
        'source_unchanged_during_run': True,
        'dataset_sha256': original['dataset_sha256'], 'split_sha256': original['split_sha256'],
        'dataset_equality_verified': True,
        'protocol': {'test_fraction': .2, 'split_seed': 123, 'model_seed': 42,
                     'rating_threshold': 4., 'cutoff': 10, 'factors': 10, 'epochs': 100,
                     'learning_rate': .01, 'regularization': .02, 'use_bias': True,
                     'exclude_unknowns': True, 'validation': False},
        'environment': {'python': platform.python_version(), 'platform': platform.platform(),
            **{name: version(name) for name in ('numpy', 'scipy', 'cornac')},
            'thread_environment': {name: os.environ[name] for name in
                                  ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')}},
        'results': records}
    path = Path('output/reproduction') / f'mf-rerun-{stamp:%Y-%m-%d_%H-%M-%S}.json'
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    path.with_suffix('.txt').write_text('\n'.join(
        f"{row['system']}: " + json.dumps(row['metrics']) for row in records) + '\n', encoding='utf-8')
    path.with_suffix('.source.py').write_bytes(source)
    print(f'Saved {path}', flush=True)


if __name__ == '__main__':
    main()
