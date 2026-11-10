from types import SimpleNamespace

import numpy as np
import pytest

from recsys.data import Dataset
from recsys.exceptions import DataError, InvalidParameterError, ModelNotFittedError, UnknownEntityError
from recsys.models import BaseRecommender, GlobalAvgRecommender


@pytest.fixture
def train_set():
    return Dataset.from_uir([
        ("u1", "i1", 5), ("u1", "i2", 1), ("u2", "i1", 3), ("u2", "i3", 4),
    ])


def test_global_mean_predictions_and_candidate_alignment(train_set):
    model = GlobalAvgRecommender()
    assert isinstance(model, BaseRecommender)
    assert model.fit(train_set) is model
    for uid in range(train_set.num_users):
        np.testing.assert_allclose(model.score(uid), [3.25, 3.25, 3.25])
    assert model.predict("u1", "i3") == pytest.approx(3.25)
    rank, scores = model.rank(0, item_indices=[2, 0])
    assert set(rank) == {0, 2}
    np.testing.assert_allclose(scores, [3.25, 3.25])
    scores = model.score(0)
    scores[:] = 0
    np.testing.assert_allclose(model.score(0), [3.25] * 3)
    assert model.recommend("u1", top_k=10) == [("i3", 3.25)]


@pytest.mark.parametrize("operation", [
    lambda m: m.score(0), lambda m: m.rank(0), lambda m: m.predict("u", "i"),
    lambda m: m.recommend("u"),
])
def test_prediction_requires_fit(operation):
    with pytest.raises(ModelNotFittedError):
        operation(GlobalAvgRecommender())


@pytest.mark.parametrize("data", [None, object()])
def test_invalid_training_set(data):
    with pytest.raises(DataError):
        GlobalAvgRecommender().fit(data)


@pytest.mark.parametrize("ratings", [[], [np.nan], [np.inf], [[5]]])
def test_empty_nonfinite_or_wrong_shape_training_data(ratings):
    count = len(ratings)
    data = SimpleNamespace(uir_tuple=(np.zeros(count, dtype=int), np.zeros(count, dtype=int), ratings))
    with pytest.raises(DataError):
        GlobalAvgRecommender().fit(data)


def test_unknown_entities(train_set):
    model = GlobalAvgRecommender().fit(train_set)
    for operation in [lambda: model.recommend("missing"), lambda: model.predict("u1", "missing"),
                      lambda: model.score(-1), lambda: model.score(0, train_set.num_items)]:
        with pytest.raises(UnknownEntityError):
            operation()


@pytest.mark.parametrize("k", [0, -1, 1.5, True, "2", None])
def test_invalid_recommendation_count(train_set, k):
    with pytest.raises(InvalidParameterError):
        GlobalAvgRecommender().fit(train_set).recommend("u1", top_k=k)


def test_refit_and_pickle_roundtrip(train_set, tmp_path):
    model = GlobalAvgRecommender().fit(train_set)
    replacement = Dataset.from_uir([("x", "a", 1), ("y", "b", 3)])
    model.fit(replacement)
    np.testing.assert_allclose(model.score(0), [2.0, 2.0])
    with pytest.raises(UnknownEntityError):
        model.recommend("u1")
    restored = GlobalAvgRecommender.load(model.save(tmp_path / "models"))
    assert isinstance(restored, GlobalAvgRecommender)
    assert restored.train_set.uid_map == replacement.uid_map
    np.testing.assert_allclose(restored.score(0), [2.0, 2.0])
