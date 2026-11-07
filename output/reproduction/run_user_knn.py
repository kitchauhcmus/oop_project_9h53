"""Compare current UserKNN models and a small selection-only prototype."""
import hashlib
import json
import os
import time
from datetime import datetime
from pathlib import Path

for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'

import cornac
import numpy as np
from recsys.data import Dataset
from recsys.metrics import AUC, NDCG, Recall
from recsys.models import UserKNNRecommender
from report.evidence.diagnose import prepare


class PartialSelectionUserKNN(UserKNNRecommender):
    """Experimental selection change; production source is not modified."""
    def _score_all_items(self, inner_uid):
        sims = self._sim_matrix[inner_uid].copy()
        sims[inner_uid] = -np.inf
        k = min(self.k_neighbors, len(sims) - 1)
        if k == 0:
            return np.zeros(self._R.shape[1], dtype=np.float32)
        neighbors = np.argpartition(sims, len(sims) - k)[-k:]
        # Order the selected weights to reduce summation-order differences.
        neighbors = neighbors[np.argsort(sims[neighbors])[::-1]]
        weights = sims[neighbors]
        denominator = float(np.abs(weights).sum()) + 1e-8
        return (weights @ self._R[neighbors] / denominator).astype(np.float32)


def main():
    source_path = Path('recsys/models/user_knn.py')
    source = source_path.read_bytes()
    local, reference = prepare(Path('data/movielens/100K/u.data'))
    print('Identical datasets verified; k=10, threshold=4, Top-10, split seed=123.', flush=True)
    records, fitted = [], []
    for system, model in [
        ('RecSys', UserKNNRecommender(k_neighbors=10)),
        ('Cornac', cornac.models.UserKNN(k=10, similarity='cosine', mean_centered=False,
                                       weighting=None, num_threads=1, seed=42, verbose=False)),
        ('Selection prototype', PartialSelectionUserKNN(k_neighbors=10))]:
        if system == 'Cornac':
            result, _ = reference.evaluate(model,
                [cornac.metrics.AUC(), cornac.metrics.NDCG(10), cornac.metrics.Recall(10)],
                user_based=True, show_validation=False)
        else:
            result, _ = local.evaluate(model, [AUC(), NDCG(10), Recall(10)], show_validation=False)
        record = {'system': system, 'metrics': {key: float(value)
                   for key, value in result.metric_avg_results.items()},
                   'eligible_users': {key: len(value) for key, value in result.metric_user_results.items()}}
        print(json.dumps(record), flush=True)
        records.append(record)
        fitted.append(model)
    original, prototype = fitted[0], fitted[2]
    score_difference = max(float(np.max(np.abs(original.score(u) - prototype.score(u))))
                           for u in range(local.train_set.num_users))
    scoring = {}
    for label, model in [('original', original), ('prototype', prototype)]:
        timings = []
        for _ in range(5):
            started = time.perf_counter()
            for u in range(local.train_set.num_users):
                model.score(u)
            timings.append(time.perf_counter() - started)
        scoring[label] = {'all_users_seconds': timings, 'median_seconds': float(np.median(timings))}
    # The diagonal-zero policy does not strictly exclude self when similarities
    # are nonpositive. This is an edge case, separate from positive MovieLens.
    tiny = Dataset.build([('a', 'x', 5.), ('b', 'x', -5.)])
    tiny_original = UserKNNRecommender(k_neighbors=1).fit(tiny)
    tiny_prototype = PartialSelectionUserKNN(k_neighbors=1).fit(tiny)
    edge_case = {'original_selected_neighbor': int(np.argsort(tiny_original._sim_matrix[0])[::-1][0]),
                 'query_user': 0, 'original_scores': tiny_original.score(0).tolist(),
                 'self_excluded_scores': tiny_prototype.score(0).tolist()}
    assert edge_case['original_selected_neighbor'] == edge_case['query_user']
    assert source_path.read_bytes() == source
    stamp = datetime.now().astimezone()
    payload = {'timestamp': stamp.isoformat(), 'source_sha256': hashlib.sha256(source).hexdigest(),
        'production_source_unchanged': True, 'dataset_equality_verified': True,
        'protocol': {'k': 10, 'rating_threshold': 4, 'cutoff': 10, 'split_seed': 123,
                     'test_fraction': .2, 'exclude_unknowns': True},
        'results': records, 'max_score_difference_original_vs_prototype': score_difference,
        'scoring_benchmark': scoring, 'negative_similarity_edge_case': edge_case}
    path = Path('output/reproduction') / f'userknn-rerun-{stamp:%Y-%m-%d_%H-%M-%S}.json'
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps({'scoring_benchmark': scoring, 'max_score_difference': score_difference,
                      'negative_similarity_edge_case': edge_case}), flush=True)
    print(f'Saved {path}', flush=True)


if __name__ == '__main__':
    main()
