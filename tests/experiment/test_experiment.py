from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np
import pytest

from recsys.data import Reader
from recsys.eval_methods import BaseMethod, NextBasketEvaluation, RatioSplit, TimestampSplit
from recsys.models import GlobalAvgRecommender, MatrixFactorization
from recsys.metrics import MAE, MSE, NDCG, RMSE, Recall
from recsys.experiment.experiment import Experiment

class TestExperiment(unittest.TestCase):

    def setUp(self):
        self.data = Reader().read(str(Path(__file__).resolve().parents[1] / 'fixtures' / 'data.txt'))

    def test_with_ratio_split(self):
        # Kiểm tra Experiment chạy với RatioSplit và thử cấu hình thiếu model hoặc metric.
        Experiment(eval_method=RatioSplit(self.data + [(self.data[0][0], self.data[1][1], 5.0)], exclude_unknowns=True, seed=123), models=[MatrixFactorization(k_factors=1, n_epochs=1)], metrics=[NDCG(2), Recall(2)]).run()
        with self.assertRaises(ValueError):
            Experiment(None, None, None)

        with self.assertRaises(ValueError):
            Experiment(None, [MatrixFactorization(k_factors=1, n_epochs=1)], None)


@pytest.mark.parametrize('method_class', [RatioSplit, TimestampSplit])
def test_mixed_metrics_on_test_and_validation(method_class, tmp_path):
    rows = [(f'u{user}', f'i{(user + step) % 4}', 5.0, step)
            for user in range(4) for step in range(4)]
    method = method_class(rows, fmt='UIRT', test_size=4, val_size=4, seed=123)
    experiment = Experiment(
        method, [GlobalAvgRecommender()], [Recall(2), MAE(), MSE(), RMSE()], save_dir=tmp_path,
    )

    result, = experiment.run()

    for split_result in (result, experiment.val_result[0]):
        scores = split_result.metric_avg_results
        assert scores['MAE'] == scores['MSE'] == scores['RMSE'] == 0.0
        assert np.isfinite(scores['Recall@2'])
    assert experiment.output_file.exists()
    assert experiment.output_file.with_suffix('.txt').exists()


def test_rating_only_model_and_numpy_threshold_export(tmp_path):
    method = BaseMethod.from_splits(
        [('u', 'a', 3), ('v', 'b', 3)], [('u', 'b', 5)],
        rating_threshold=np.float32(4), exclude_unknowns=np.bool_(True),
    )
    model = SimpleNamespace(name='RatingModel', fit=Mock(), score=Mock(return_value=3.0))
    experiment = Experiment(method, [model], [MAE()], save_dir=tmp_path)
    result, = experiment.run()
    assert result.metric_avg_results['MAE'] == 2.0
    assert experiment.output_file.exists()


def test_invalid_metrics_and_basket_rating_rejected_before_fitting():
    rows = [('u', 'first', 'a'), ('u', 'last', 'a')]
    method = NextBasketEvaluation(rows, test_size=1)
    model = SimpleNamespace(name='Model', fit=Mock(), score=Mock(), rank=Mock())
    with pytest.raises(ValueError, match='RankingMetric or RatingMetric'):
        Experiment(method, [model], [object()])
    experiment = Experiment(method, [model], [MAE()])
    with pytest.raises(ValueError, match='requires ranking metrics'):
        experiment.run()
    model.fit.assert_not_called()


if __name__ == '__main__':
    unittest.main()
