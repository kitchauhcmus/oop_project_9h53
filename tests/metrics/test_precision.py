import numpy as np
import pytest

from recsys.eval_methods import BaseMethod
from recsys.metrics import Precision, RankingMetric


@pytest.mark.parametrize("k,positives,ranking,expected", [
    (1, [2, 4], [1, 2, 4], 0), (2, [2, 4], [1, 2, 4], 0.5),
    (3, [2, 4], [1, 2, 4], 2 / 3), (10, [2], [1, 2], 0.1),
    (-1, [4], [1, 2, 4], 1 / 3), (2, [2], [], 0), (2, [], [1, 2], 0),
    (2, [], [], 0), (2, [2, 2], [1, 2], 0.5),
])
def test_hand_calculated_precision(k, positives, ranking, expected):
    metric = Precision(k)
    assert isinstance(metric, RankingMetric)
    assert metric.compute(positives, ranking) == pytest.approx(expected)


def test_empty_unlimited_ranking_is_undefined():
    assert np.isnan(Precision(-1).compute([1], []))
    assert np.isnan(Precision(-1).compute([], []))


@pytest.mark.parametrize("positives,ranking", [
    (None, [1]), ([1], None), ([[1]], [1]), ([1], [[1]]),
])
def test_invalid_input_arrays(positives, ranking):
    with pytest.raises(ValueError):
        Precision().compute(positives, ranking)


def test_missing_required_arguments():
    with pytest.raises(TypeError):
        Precision().compute()
    with pytest.raises(TypeError):
        Precision().compute(gt_pos=[1])


@pytest.mark.parametrize("k", [0, -2, 1.5, True, "10", None, [], [1, 0]])
def test_invalid_k(k):
    with pytest.raises(ValueError):
        Precision(k)


def test_list_k_expansion_and_extra_evaluator_arguments():
    metric = Precision([2, 1, 2])
    with pytest.raises(ValueError, match="scalar"):
        metric.compute([2], [1, 2])
    metrics = BaseMethod.organize_metrics([metric])
    assert [m.name for m in metrics] == ["Precision@1", "Precision@2"]
    assert metrics[0].compute(np.array([2]), np.array([1, 2])) == 0
    assert metrics[1].compute([2], [1, 2], gt_neg=[1], pd_scores=[0.9, 0.2], item_indices=[1, 2]) == 0.5
