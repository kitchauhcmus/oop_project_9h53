"""Kiểm tra Evaluation với API thật của cả ba model trong repo."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from recsys.eval_methods import BaseMethod
from recsys.experiment import Experiment
from recsys.metrics import AUC, NDCG, Recall
from recsys.models import (
    MatrixFactorization,
    PopularityRecommender,
    UserKNNRecommender,
)


class TestModelIntegration(unittest.TestCase):
    def setUp(self):
        self.train = [('u', 'a', 5), ('v', 'b', 5), ('v', 'c', 4),
                      ('w', 'b', 5), ('w', 'd', 3), ('x', 'e', 5)]
        self.test = [('u', 'b', 5)]
        self.val = [('u', 'c', 5)]

    def test_models_and_export(self):
        # Không model nào cần transform hoặc rank(k=...) để chạy cả test và val.
        method = BaseMethod.from_splits(
            self.train, self.test, self.val, rating_threshold=4,
            exclude_unknowns=True,
        )
        models = [PopularityRecommender(),
                  MatrixFactorization(k_factors=2, n_epochs=1, random_state=123),
                  UserKNNRecommender(k_neighbors=2)]
        output_root = Path(__file__).resolve().parents[2] / 'output'
        output_root.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=output_root) as output:
            experiment = Experiment(method, models, [AUC(), NDCG(2), Recall(2)],
                                    save_dir=output)
            with contextlib.redirect_stdout(io.StringIO()) as stdout:
                experiment.run()
            report = json.loads(experiment.output_file.read_text(encoding='utf-8'))
            self.assertEqual(len(report['test']), 3)
            self.assertEqual(len(report['validation']), 3)
            for model, result in zip(models, experiment.result):
                self.assertEqual(result.model_name, model.name)
                self.assertIn(model.name, stdout.getvalue())
                for name in ('AUC', 'NDCG@2', 'Recall@2'):
                    score = result.metric_avg_results[name]
                    self.assertTrue(np.isfinite(score))
                    self.assertGreaterEqual(score, 0)
                    self.assertLessEqual(score, 1)
            # Popularity: b có 2 lượt, d/e có 1; a (train) và c (val) bị loại.
            scores = experiment.result[0].metric_avg_results
            self.assertEqual(scores['AUC'], 1.0)
            self.assertEqual(scores['NDCG@2'], 1.0)
            self.assertEqual(scores['Recall@2'], 1.0)

    def test_unknown_entities(self):
        for interaction in [('new-user', 'b', 5), ('u', 'new-item', 5)]:
            with self.subTest(interaction=interaction):
                method = BaseMethod.from_splits(
                    self.train, self.test + [interaction], exclude_unknowns=False,
                )
                with self.assertRaisesRegex(ValueError, 'exclude_unknowns=True'):
                    method.evaluate(PopularityRecommender(), [Recall(2)])
                method = BaseMethod.from_splits(
                    self.train, self.test, val_data=[interaction], exclude_unknowns=False,
                )
                with self.assertRaisesRegex(ValueError, 'exclude_unknowns=True'):
                    method.evaluate(PopularityRecommender(), [Recall(2)])

    def test_exclude_unknown_entities(self):
        method = BaseMethod.from_splits(
            self.train, self.test + [('new-user', 'b', 5), ('u', 'new-item', 5)],
            exclude_unknowns=True,
        )
        result, _ = method.evaluate(PopularityRecommender(), [Recall(2)])
        self.assertEqual(result.metric_avg_results['Recall@2'], 1.0)
        self.assertEqual(len(result.metric_user_results['Recall@2']), 1)

    def test_invalid_metrics_before_training(self):
        method = BaseMethod.from_splits(self.train, self.test)
        model = PopularityRecommender()
        with patch.object(model, 'fit') as fit:
            with self.assertRaises(ValueError):
                method.evaluate(model, [object()])
            fit.assert_not_called()


if __name__ == '__main__':
    unittest.main()
