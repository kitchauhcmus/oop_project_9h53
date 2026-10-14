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
from cornac.data import Reader
from cornac.models import MF, MostPop
from cornac.eval_methods import RatioSplit as OriginalRatioSplit
from cornac.experiment import Experiment as OriginalExperiment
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

    def test_split_matches_cornac_and_has_no_overlap(self):
        # Kiểm tra chia MovieLens khớp Cornac và không trùng cặp người dùng-item giữa các tập.
        local, original = (self.split(), self.split(OriginalRatioSplit))
        parts = []
        for attribute in ('train_set', 'val_set', 'test_set'):
            actual, expected = (getattr(local, attribute), getattr(original, attribute))
            self.assertGreater(actual.num_ratings, 0)
            self.assertEqual(actual.uid_map, expected.uid_map)
            self.assertEqual(actual.iid_map, expected.iid_map)
            for left, right in zip(actual.uir_tuple, expected.uir_tuple):
                np.testing.assert_array_equal(left, right)
            parts.append(set(zip(actual.uir_tuple[0], actual.uir_tuple[1])))
        for i in range(len(parts)):
            for j in range(i + 1, len(parts)):
                self.assertFalse(parts[i] & parts[j], 'A user-item pair leaked between splits')

    def test_experiment_scores_match_cornac(self):
        # Đối chiếu ba metric của MostPop và MF với Cornac trên cả test và validation.

        def models():
            return [MostPop(), MF(k=10, max_iter=5, learning_rate=0.01, lambda_reg=0.02, use_bias=True, seed=123, num_threads=1)]
        local_dir, original_dir = (self.output / 'local', self.output / 'cornac')
        local_dir.mkdir(exist_ok=True)
        original_dir.mkdir(exist_ok=True)
        local = Experiment(self.split(), models(), [AUC(), NDCG(10), Recall(10)], save_dir=str(local_dir))
        original = OriginalExperiment(self.split(OriginalRatioSplit), models(), [cornac.metrics.AUC(), cornac.metrics.NDCG(10), cornac.metrics.Recall(10)], save_dir=str(original_dir))
        with contextlib.redirect_stdout(io.StringIO()):
            local.run()
            original.run()
        report = {'dataset': str(self.path.resolve()), 'rows': len(self.data), 'sha256': hashlib.sha256(self.path.read_bytes()).hexdigest(), 'cornac_version': cornac.__version__, 'seed': 123, 'mf_iterations': 5, 'k': 10, 'rating_threshold': 4, 'test_size': 0.2, 'val_size': 0.1, 'results': {}}
        for phase in ('result', 'val_result'):
            actual_results, expected_results = (getattr(local, phase), getattr(original, phase))
            self.assertEqual(len(actual_results), 2)
            self.assertEqual(len(actual_results), len(expected_results))
            report['results'][phase] = {}
            for actual, expected in zip(actual_results, expected_results):
                self.assertEqual(actual.model_name, expected.model_name)
                scores = {}
                for metric in ('AUC', 'NDCG@10', 'Recall@10'):
                    value = float(actual.metric_avg_results[metric])
                    baseline = float(expected.metric_avg_results[metric])
                    self.assertTrue(np.isfinite(value), f'{actual.model_name}: {metric} is undefined')
                    self.assertGreaterEqual(value, 0.0)
                    self.assertLessEqual(value, 1.0)
                    self.assertAlmostEqual(value, baseline, places=10, msg=f'{phase}/{actual.model_name}/{metric}')
                    scores[metric] = {'local': value, 'cornac': baseline}
                report['results'][phase][actual.model_name] = scores
        (self.output / 'comparison.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
if __name__ == '__main__':
    unittest.main()
