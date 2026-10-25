"""Kiểm tra chia dữ liệu và chạy Evaluation trên MovieLens bằng các module trong repo."""
import contextlib
import io
import json
import os
from pathlib import Path
import unittest
import numpy as np
from recsys.data import Reader
from recsys.models import PopularityRecommender, MatrixFactorization, UserKNNRecommender
from recsys.eval_methods import RatioSplit
from recsys.experiment import Experiment
from recsys.metrics import AUC, NDCG, Recall
from recsys.utils import get_cache_dir

DATA = get_cache_dir

class TestMovieLens(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.path = Path(os.environ.get('MOVIELENS_DATA', str(DATA / 'movielens-test/100K/u.data')))
        if not cls.path.is_file():
            raise FileNotFoundError(f'Missing MovieLens UIRT file: {cls.path}. Set MOVIELENS_DATA to your u.data path.')
        cls.data = Reader().read(str(cls.path), fmt='UIRT', sep='\t')
        cls.output = DATA / 'dataset-tests'
        cls.output.mkdir(parents=True, exist_ok=True)

    def split(self):
        return RatioSplit(data=self.data, fmt='UIRT', test_size=0.2, val_size=0.1, rating_threshold=4.0, exclude_unknowns=True, seed=123)

    def test_split_integrity(self):
        # Cùng seed phải tái lập được split; các tập không được trùng cặp user-item.
        method, repeated = self.split(), self.split()
        source = {(row[0], row[1]): (float(row[2]), int(row[3])) for row in self.data}
        parts = []
        for attribute in ('train_set', 'val_set', 'test_set'):
            actual, expected = getattr(method, attribute), getattr(repeated, attribute)
            self.assertGreater(actual.num_ratings, 0)
            self.assertEqual(actual.uid_map, expected.uid_map)
            self.assertEqual(actual.iid_map, expected.iid_map)
            for left, right in zip(actual.uir_tuple, expected.uir_tuple):
                np.testing.assert_array_equal(left, right)
            np.testing.assert_array_equal(actual.timestamps, expected.timestamps)
            users = {idx: uid for uid, idx in actual.uid_map.items()}
            items = {idx: iid for iid, idx in actual.iid_map.items()}
            pairs = set()
            for uid, iid, rating, timestamp in zip(*actual.uir_tuple, actual.timestamps):
                pair = (users[uid], items[iid])
                self.assertEqual((rating, timestamp), source[pair])
                pairs.add(pair)
            self.assertEqual(len(pairs), actual.num_ratings)
            parts.append(pairs)
        for i in range(len(parts)):
            for j in range(i + 1, len(parts)):
                self.assertFalse(parts[i] & parts[j], 'A user-item pair leaked between splits')
        # Chỉ được mất các dòng có user/item chưa xuất hiện trong train.
        known_users = {uid for uid, _ in parts[0]}
        known_items = {iid for _, iid in parts[0]}
        retained = {pair for pair in source if pair[0] in known_users and pair[1] in known_items}
        self.assertEqual(set.union(*parts), retained)

    def test_experiment_results(self):
        models = [PopularityRecommender(),
                  MatrixFactorization(k_factors=10, n_epochs=1, random_state=123),
                  UserKNNRecommender(k_neighbors=20)]
        method = self.split()
        local = Experiment(method, models, [AUC(), NDCG(10), Recall(10)],
                           save_dir=str(self.output))
        with contextlib.redirect_stdout(io.StringIO()):
            local.run()

        for phase in ('result', 'val_result'):
            actual_results = getattr(local, phase)
            self.assertEqual(len(actual_results), 3)
            for model, actual in zip(models, actual_results):
                self.assertEqual(actual.model_name, model.name)
                for name in ('AUC', 'NDCG@10', 'Recall@10'):
                    value = float(actual.metric_avg_results[name])
                    self.assertTrue(np.isfinite(value))
                    self.assertGreaterEqual(value, 0.0)
                    self.assertLessEqual(value, 1.0)
        exported = json.loads(local.output_file.read_text(encoding='utf-8'))
        self.assertEqual(len(exported['test']), 3)
        self.assertEqual(len(exported['validation']), 3)
        self.assertEqual(exported['test'], local.result.to_records())
        self.assertEqual(exported['validation'], local.val_result.to_records())
        table = local.output_file.with_suffix('.txt').read_text(encoding='utf-8')
        for model in models:
            self.assertIn(model.name, table)
        for name in ('AUC', 'NDCG@10', 'Recall@10'):
            self.assertIn(name, table)



if __name__ == '__main__':
    unittest.main()
