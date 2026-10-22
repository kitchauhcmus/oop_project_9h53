"""Kiểm tra split và đối chiếu điểm trên MovieLens với Cornac cài sẵn."""
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import unittest
import cornac
import numpy as np
from recsys.data import Reader
from cornac.data import Reader as OriginalReader
from recsys.models import PopularityRecommender, MatrixFactorization, UserKNNRecommender
from cornac.eval_methods import RatioSplit as OriginalRatioSplit
from cornac.eval_methods.base_method import ranking_eval as original_ranking_eval
from recsys.eval_methods import RatioSplit
from recsys.experiment import Experiment
from recsys.metrics import AUC, NDCG, Recall
ROOT = Path(__file__).resolve().parents[2]

class TestMovieLens(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.path = Path(os.environ.get('MOVIELENS_DATA', str(ROOT / 'output/ml-100k/u.data')))
        if not cls.path.is_file():
            raise FileNotFoundError(f'Missing MovieLens UIRT file: {cls.path}. Set MOVIELENS_DATA to your u.data path.')
        cls.data = Reader().read(str(cls.path), fmt='UIRT', sep='\t')
        cls.output = ROOT / 'output/dataset-tests'
        cls.output.mkdir(parents=True, exist_ok=True)

    def split(self, implementation=RatioSplit):
        return implementation(data=self.data, fmt='UIRT', test_size=0.2, val_size=0.1, rating_threshold=4.0, exclude_unknowns=True, seed=123)

    def test_split_parity(self):
        # Kiểm tra chia MovieLens khớp Cornac và không trùng cặp người dùng-item giữa các tập.
        self.assertEqual(self.data, OriginalReader().read(str(self.path), fmt='UIRT', sep='\t'))
        local, original = (self.split(), self.split(OriginalRatioSplit))
        parts = []
        for attribute in ('train_set', 'val_set', 'test_set'):
            actual, expected = (getattr(local, attribute), getattr(original, attribute))
            self.assertGreater(actual.num_ratings, 0)
            self.assertEqual(actual.uid_map, expected.uid_map)
            self.assertEqual(actual.iid_map, expected.iid_map)
            for left, right in zip(actual.uir_tuple, expected.uir_tuple):
                np.testing.assert_array_equal(left, right)
            np.testing.assert_array_equal(actual.timestamps, expected.timestamps)
            parts.append(set(zip(actual.uir_tuple[0], actual.uir_tuple[1])))
        for i in range(len(parts)):
            for j in range(i + 1, len(parts)):
                self.assertFalse(parts[i] & parts[j], 'A user-item pair leaked between splits')

    def test_score_parity(self):
        # Cùng dự đoán của model nhóm: hai bộ Evaluation phải tính điểm giống nhau.
        # Không so điểm MF nhóm với MF Cornac vì thuật toán huấn luyện khác nhau.
        models = [PopularityRecommender(),
                  MatrixFactorization(k_factors=10, n_epochs=1, random_state=123),
                  UserKNNRecommender(k_neighbors=20)]
        method = self.split()
        local = Experiment(method, models, [AUC(), NDCG(10), Recall(10)],
                           save_dir=str(self.output / 'local'))
        with contextlib.redirect_stdout(io.StringIO()):
            local.run()

        class ReferenceAdapter:
            # Chỉ dùng trong test: Cornac truyền k, model nhóm trả toàn bộ thứ hạng.
            def __init__(self, model):
                self.model = model

            def rank(self, user_idx, item_indices, k=-1):
                return self.model.rank(user_idx=user_idx, item_indices=item_indices)

        report = {'dataset': str(self.path.resolve()), 'rows': len(self.data),
                  'sha256': hashlib.sha256(self.path.read_bytes()).hexdigest(),
                  'cornac_version': cornac.__version__, 'seed': 123,
                  'mf_epochs': 1, 'k': 10, 'rating_threshold': 4, 'results': {}}
        reference_metrics = [cornac.metrics.AUC(), cornac.metrics.NDCG(10),
                             cornac.metrics.Recall(10)]
        for phase, dataset, validation in (
            ('result', method.test_set, method.val_set),
            ('val_result', method.val_set, None),
        ):
            actual_results = getattr(local, phase)
            self.assertEqual(len(actual_results), 3)
            report['results'][phase] = {}
            for model, actual in zip(models, actual_results):
                expected, _ = original_ranking_eval(
                    model=ReferenceAdapter(model), metrics=reference_metrics,
                    train_set=method.train_set, test_set=dataset, val_set=validation,
                    rating_threshold=4, exclude_unknowns=True,
                )
                scores = {}
                for metric, baseline in zip(reference_metrics, expected):
                    value = float(actual.metric_avg_results[metric.name])
                    self.assertTrue(np.isfinite(value))
                    self.assertGreaterEqual(value, 0.0)
                    self.assertLessEqual(value, 1.0)
                    self.assertAlmostEqual(value, baseline, places=10,
                                           msg=f'{phase}/{model.name}/{metric.name}')
                    scores[metric.name] = {'local': value, 'reference': float(baseline)}
                report['results'][phase][model.name] = scores
        exported = json.loads(local.output_file.read_text(encoding='utf-8'))
        self.assertEqual(len(exported['test']), 3)
        self.assertEqual(len(exported['validation']), 3)
        (self.output / 'comparison.json').write_text(
            json.dumps(report, indent=2, allow_nan=False), encoding='utf-8',
        )


if __name__ == '__main__':
    unittest.main()
