"""Controlled diagnostics; does not modify project or installed Cornac models.

Run from the repository root:
python -m report.evidence.archive.diagnostics.diagnose --help
"""
import argparse
import copy
import cProfile
import io
import json
import os
import platform
import pstats
import time
from datetime import datetime
from pathlib import Path

for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[variable] = '1'

import cornac
import numpy as np
from scipy.sparse import csr_matrix
from cornac.eval_methods.base_method import ranking_eval as cornac_ranking_eval
from recsys.data import Reader
from recsys.eval_methods import BaseMethod, RatioSplit
from recsys.metrics import AUC, NDCG, Recall
from recsys.models import MatrixFactorization, UserKNNRecommender


class CachedScores:
    """Identical candidate-aligned scores and full-sort ties in both evaluators."""
    def __init__(self, name, scores):
        self.name, self.scores = name, scores

    def rank(self, user_idx, item_indices=None, k=-1, **kwargs):
        items = np.arange(self.scores.shape[1]) if item_indices is None else np.asarray(item_indices)
        scores = self.scores[user_idx, items]
        return items[np.argsort(scores)[::-1]], scores


class ProjectScoringAblation:
    """Change one scoring choice while retaining project similarities/neighbours."""
    def __init__(self, project, per_item_denominator=False, centered=False):
        self.project = project
        self.per_item_denominator = per_item_denominator
        observed = project._R != 0
        self.observed = observed.astype(np.float32)
        self.means = project._R.sum(axis=1) / observed.sum(axis=1)
        self.ratings = (np.where(observed, project._R - self.means[:, None], 0)
                        if centered else project._R)
        self.centered = centered

    def score(self, u):
        sims = self.project._sim_matrix[u]
        neighbors = np.argsort(sims)[::-1][:self.project.k_neighbors]
        weights = sims[neighbors]
        denominator = (np.abs(weights) @ self.observed[neighbors]
                       if self.per_item_denominator else np.abs(weights).sum())
        scores = weights @ self.ratings[neighbors] / (denominator + 1e-8)
        return scores + self.means[u] if self.centered else scores


def prepare(path):
    rows = Reader().read(path, fmt='UIRT')
    local = RatioSplit(rows, test_size=0.2, fmt='UIRT', rating_threshold=4, seed=123)
    order = np.random.RandomState(123).permutation(len(rows))
    train_size = len(rows) - int(np.ceil(.2 * len(rows)))
    reference = cornac.eval_methods.BaseMethod.from_splits(
        [rows[int(i)] for i in order[:train_size]], [rows[int(i)] for i in order[train_size:]],
        fmt='UIRT', rating_threshold=4, seed=123, exclude_unknowns=True)
    for name in ('train_set', 'test_set'):
        left, right = getattr(local, name), getattr(reference, name)
        assert left.uid_map == right.uid_map and left.iid_map == right.iid_map
        for a, b in zip(left.uir_tuple, right.uir_tuple):
            np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(left.timestamps, right.timestamps)
    return local, reference


def knn_diagnostics(local, reference):
    project = UserKNNRecommender(k_neighbors=10).fit(local.train_set)
    original = cornac.models.UserKNN(k=10, similarity='cosine', mean_centered=False,
                                     num_threads=1, seed=42, verbose=False).fit(reference.train_set)
    support = np.bincount(local.train_set.uir_tuple[1], minlength=local.train_set.num_items)
    variants = [('project', project), ('cornac_original', original),
        ('project_per_item_denominator', ProjectScoringAblation(project, per_item_denominator=True)),
        ('project_centered_scoring', ProjectScoringAblation(project, centered=True))]
    # 2x2 ablation: scoring centering and similarity norm; keep Cornac's
    # per-item neighbour selection/normalization in all Cornac variants.
    for full_cosine, raw_scoring in ((True, False), (False, True), (True, True)):
        model = copy.deepcopy(original)
        if full_cosine:
            similarity = project._sim_matrix.astype(np.float64).copy()
            # Cornac includes self-similarity; retain that policy in this ablation.
            np.fill_diagonal(similarity, 1)
            model.sim_mat = csr_matrix(similarity)
        if raw_scoring:
            model.iu_mat = reference.train_set.csr_matrix.T.tocsr().astype(np.float64)
            model.mean_arr = np.zeros(local.train_set.num_users)
        label = f'cornac_full_cosine={full_cosine}_raw_scoring={raw_scoring}'
        variants.append((label, model))

    records = []
    for name, model in variants:
        started = time.perf_counter()
        scores = np.asarray([model.score(u) for u in range(local.train_set.num_users)])
        scoring_time = time.perf_counter() - started
        adapter = CachedScores(name, scores)
        result = BaseMethod.eval(adapter, local.train_set, local.test_set, None, 4, True,
                                 [AUC(), NDCG(10), Recall(10)])
        means, users = cornac_ranking_eval(adapter,
            [cornac.metrics.AUC(), cornac.metrics.NDCG(10), cornac.metrics.Recall(10)],
            reference.train_set, reference.test_set, rating_threshold=4, exclude_unknowns=True)
        np.testing.assert_allclose(list(result.metric_avg_results.values()), means, rtol=0, atol=1e-12)
        for local_users, reference_users in zip(result.metric_user_results.values(), users):
            assert local_users.keys() == reference_users.keys()
            np.testing.assert_allclose(list(local_users.values()),
                [reference_users[u] for u in local_users], rtol=0, atol=1e-12)
        top_support, hits, unique_items, examples = [], 0, set(), []
        matrix, train = local.test_set.csr_matrix, local.train_set.csr_matrix
        for u in result.metric_user_results['Recall@10']:
            target = matrix.getrow(u)
            positives = target.indices[target.data >= 4]
            seen = train.getrow(u)
            candidates = np.setdiff1d(np.arange(scores.shape[1]), seen.indices[seen.data >= 4])
            top = adapter.rank(u, candidates)[0][:10]
            top_support.extend(support[top].tolist())
            hits += int(np.isin(top, positives).sum())
            unique_items.update(top.tolist())
            if len(examples) < 3:
                examples.append({'raw_user': str(local.train_set.user_ids[u]),
                    'top10': [{'raw_item': str(local.train_set.item_ids[i]),
                               'score': float(scores[u, i]), 'train_support': int(support[i]),
                               'test_positive': bool(i in positives)} for i in top]})
        record = {'variant': name, 'metrics': dict(result.metric_avg_results),
            'both_evaluators_and_per_user_metrics_equal': True,
            'scoring_all_users_seconds': scoring_time,
            'top10_total_hits': hits, 'top10_unique_items': len(unique_items),
            'top10_support_median': float(np.median(top_support)),
            'top10_support_at_most_5_fraction': float(np.mean(np.asarray(top_support) <= 5)),
            'score_min': float(scores.min()), 'score_max': float(scores.max()), 'examples': examples}
        if name == 'cornac_original':
            # Check vector score path against the scalar path on fixed pairs.
            record['scalar_vector_max_abs_difference'] = max(
                abs(float(model.score(u, i)) - scores[u, i])
                for u in range(0, local.train_set.num_users, 47)
                for i in range(0, local.train_set.num_items, 83))
        print(json.dumps({k: v for k, v in record.items() if k != 'examples'}), flush=True)
        records.append(record)
    similarity = original.sim_mat.toarray()
    mask = ~np.eye(similarity.shape[0], dtype=bool)
    one_pairs = (similarity > 1 - 1e-12) & mask
    observed = (project._R != 0).astype(np.int32)
    overlaps = observed @ observed.T
    return {'variants': records,
        'off_diagonal_similarity_near_one_pairs': int(one_pairs.sum()),
        'near_one_pairs_with_one_common_rating': int((one_pairs & (overlaps == 1)).sum()),
        'similarity_max_abs_difference_from_project': float(np.max(np.abs(
            similarity[mask] - project._sim_matrix[mask])))}


def mf_diagnostics(local, directory):
    model = MatrixFactorization(k_factors=10, n_epochs=1, random_state=42)
    profiler = cProfile.Profile()
    started = time.perf_counter()
    profiler.runcall(model.fit, local.train_set)
    elapsed = time.perf_counter() - started
    profiler.dump_stats(str(directory / 'mf-one-epoch.prof'))
    stream = io.StringIO()
    pstats.Stats(profiler, stream=stream).strip_dirs().sort_stats('cumulative').print_stats(25)
    (directory / 'mf-profile.txt').write_text(stream.getvalue(), encoding='utf-8')
    # One interaction, with the exact initialization used by the implementation.
    from recsys.data import Dataset
    tiny = Dataset.build([('u', 'i', 5.)])
    tiny_model = MatrixFactorization(k_factors=2, n_epochs=1, random_state=42, use_bias=False).fit(tiny)
    rng = np.random.default_rng(42)
    old_p = rng.normal(0, .1, (1, 2)).astype(np.float32)[0]
    old_q = rng.normal(0, .1, (1, 2)).astype(np.float32)[0]
    error = np.float64(5.) - np.dot(old_p, old_q)
    updated_p = old_p + .01 * (error * old_q - .02 * old_p)
    # Store through float32, as the real P array does.
    updated_p = updated_p.astype(np.float32)
    sequential_q = old_q + .01 * (error * updated_p - .02 * old_q)
    simultaneous_q = old_q + .01 * (error * old_p - .02 * old_q)
    np.testing.assert_allclose(tiny_model._Q[0], sequential_q, rtol=1e-6, atol=1e-8)
    record = {'profiled_one_epoch_seconds': elapsed,
        'interactions_per_epoch': local.train_set.num_ratings,
        'updates_in_reported_100_epochs': 100 * local.train_set.num_ratings,
        'profile_file': 'mf-profile.txt',
        'one_interaction_actual_q': tiny_model._Q[0].tolist(),
        'one_interaction_sequential_q': sequential_q.tolist(),
        'one_interaction_simultaneous_q': simultaneous_q.tolist(),
        'actual_matches_sequential_update': True,
        'q_difference_from_simultaneous_max_abs': float(np.max(np.abs(tiny_model._Q[0] - simultaneous_q)))}
    print(json.dumps(record), flush=True)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data/movielens/100K/u.data'))
    parser.add_argument('--output-dir', type=Path, default=Path('output/reproduction'))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    local, reference = prepare(args.data)
    output = {'timestamp': datetime.now().astimezone().isoformat(), 'python': platform.python_version(),
              'knn': knn_diagnostics(local, reference),
              'mf': mf_diagnostics(local, args.output_dir)}
    (args.output_dir / 'diagnostics.json').write_text(json.dumps(output, indent=2, allow_nan=False) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
