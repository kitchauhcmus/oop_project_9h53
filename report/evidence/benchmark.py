"""External benchmark for the supplied source; no project logic is modified."""
import argparse
import hashlib
import json
import platform
import sys
import time
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np
import cornac

from recsys.data import Reader
from recsys.eval_methods import RatioSplit
from recsys.metrics import AUC, NDCG, Recall
from recsys.models import MatrixFactorization, PopularityRecommender, UserKNNRecommender


def digest(rows):
    return hashlib.sha256(json.dumps(rows, ensure_ascii=False).encode('utf-8')).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    rows = Reader().read(args.data, fmt='UIRT', sep='\t')
    indexes = np.random.RandomState(123).permutation(len(rows))
    count = int(np.ceil(0.2 * len(rows)))
    train = [rows[int(i)] for i in indexes[:-count]]
    test = [rows[int(i)] for i in indexes[-count:]]
    local = RatioSplit(rows, test_size=0.2, fmt='UIRT', rating_threshold=4.0,
                       seed=123, exclude_unknowns=True)
    reference = cornac.eval_methods.BaseMethod.from_splits(
        train, test, fmt='UIRT', rating_threshold=4.0, seed=123, exclude_unknowns=True,
    )
    for name in ('train_set', 'test_set'):
        left, right = getattr(local, name), getattr(reference, name)
        assert left.uid_map == right.uid_map and left.iid_map == right.iid_map
        for a, b in zip(left.uir_tuple, right.uir_tuple):
            np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(left.timestamps, right.timestamps)
    print('Identical split, maps, interactions and timestamps verified.', flush=True)

    configurations = [
        ('RecSys', PopularityRecommender()),
        ('RecSys', UserKNNRecommender(k_neighbors=10)),
        ('RecSys', MatrixFactorization(k_factors=10, n_epochs=100, random_state=42)),
        ('Cornac', cornac.models.MostPop()),
        ('Cornac', cornac.models.UserKNN(k=10, similarity='cosine', mean_centered=False,
                                      weighting=None, num_threads=1, seed=42, verbose=False)),
        ('Cornac', cornac.models.MF(k=10, max_iter=100, learning_rate=0.01,
                                 lambda_reg=0.02, use_bias=True, seed=42,
                                 num_threads=1, verbose=False)),
    ]
    records = []
    for system, model in configurations:
        print(f'Start {system}: {model.name}', flush=True)
        started = time.perf_counter()
        if system == 'RecSys':
            result, _ = local.evaluate(model, [AUC(), NDCG(10), Recall(10)], show_validation=False)
        else:
            result, _ = reference.evaluate(model, [cornac.metrics.AUC(), cornac.metrics.NDCG(10),
                                                   cornac.metrics.Recall(10)],
                                             show_validation=False, user_based=True)
        record = {'system': system, 'model': model.name,
                  'metrics': {key: float(value) for key, value in result.metric_avg_results.items()},
                  'eligible_users': {key: len(value) for key, value in result.metric_user_results.items()},
                  'total_wall_seconds': time.perf_counter() - started}
        records.append(record)
        print(json.dumps(record, ensure_ascii=False), flush=True)
    local_pop, reference_pop = records[0]['metrics'], records[3]['metrics']
    for metric in ('AUC', 'NDCG@10', 'Recall@10'):
        np.testing.assert_allclose(local_pop[metric], reference_pop[metric], rtol=0, atol=1e-12)
    payload = {
        'run_date': '2026-11-04', 'dataset': 'MovieLens 100K / u.data',
        'dataset_sha256': hashlib.sha256(args.data.read_bytes()).hexdigest(),
        'dataset_statistics': {'ratings': len(rows), 'users': len({r[0] for r in rows}),
                               'items': len({r[1] for r in rows}),
                               'rating_counts': {str(r): sum(float(row[2]) == r for row in rows)
                                                 for r in range(1, 6)}},
        'raw_split_sizes': {'train': len(train), 'test': len(test), 'validation': 0},
        'retained_split_sizes': {'train': local.train_set.num_ratings,
                                'test': local.test_set.num_ratings, 'validation': 0},
        'known_train_users': local.train_set.num_users,
        'known_train_items': local.train_set.num_items,
        'split_sha256': {'train': digest(train), 'test': digest(test)},
        'protocol': {'split_seed': 123, 'model_seed': 42, 'test_fraction': 0.2,
                     'positive_threshold': 4.0, 'cutoff': 10, 'exclude_unknowns': True,
                     'negative_sampling': False, 'auc_tie_credit': 0.0,
                     'dataset_equality_verified': True,
                     'mf': {'factors': 10, 'epochs': 100, 'learning_rate': 0.01,
                            'regularization': 0.02, 'bias': True},
                     'knn': {'neighbors': 10, 'similarity': 'cosine',
                             'note': 'Prediction formulas differ; the Cornac explicit-rating implementation centers rating values.'}},
        'environment': {'python': platform.python_version(), 'platform': platform.platform(),
                        **{name: version(name) for name in ('numpy', 'scipy', 'cornac')}},
        'results': records,
        'limitations': ['One dataset and one split seed; no hyperparameter tuning.',
                        'Timing depends on hardware; project timing fields use time.time().',
                        'KNN prediction semantics differ between implementations.'],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf-8')
    print('Saved', args.output, flush=True)


if __name__ == '__main__':
    main()
