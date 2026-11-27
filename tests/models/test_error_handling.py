from types import SimpleNamespace

import numpy as np
import pytest

from recsys.data import Dataset
from recsys.exceptions import DataError, InvalidParameterError, ModelNotFittedError, UnknownEntityError
from recsys.models import BPR, MatrixFactorization, NMF, PopularityRecommender, UserKNNRecommender


def model_factories():
    return [
        lambda: PopularityRecommender(),
        lambda: UserKNNRecommender(k_neighbors=1),
        lambda: MatrixFactorization(k_factors=1, n_epochs=1),
        lambda: NMF(k_factors=1, n_epochs=1),
        lambda: BPR(k_factors=1, n_epochs=1),
    ]


@pytest.fixture
def train_set():
    return Dataset.from_uir([("u", "a", 5), ("v", "b", 4), ("v", "c", 3)])


@pytest.mark.parametrize("factory", model_factories())
def test_unknown_users_and_items_are_rejected_by_every_model(factory, train_set):
    model = factory().fit(train_set)
    with pytest.raises(UnknownEntityError):
        model.recommend("unknown-user", top_k=1)
    with pytest.raises(UnknownEntityError):
        model.predict("unknown-user", "a")
    with pytest.raises(UnknownEntityError):
        model.predict("u", "unknown-item")
    with pytest.raises(UnknownEntityError):
        model.score(-1)
    with pytest.raises(UnknownEntityError):
        model.score(0, item_idx=train_set.num_items)


@pytest.mark.parametrize("factory", model_factories())
@pytest.mark.parametrize("top_k", [0, -1, 1.5, True, "2", None])
def test_invalid_recommendation_count_is_rejected(factory, train_set, top_k):
    model = factory().fit(train_set)
    with pytest.raises(InvalidParameterError):
        model.recommend("u", top_k=top_k)


@pytest.mark.parametrize("remove_seen", [1, 0, "true", None, []])
def test_remove_seen_must_be_boolean(train_set, remove_seen):
    model = PopularityRecommender().fit(train_set)
    with pytest.raises(InvalidParameterError):
        model.recommend("u", top_k=1, remove_seen=remove_seen)


@pytest.mark.parametrize("top_k", [0, -1, 1.5, True, "2", None])
def test_popular_recommendation_count_is_validated(train_set, top_k):
    model = PopularityRecommender().fit(train_set)
    with pytest.raises(InvalidParameterError):
        model.recommend_popular(top_k)


@pytest.mark.parametrize("factory", model_factories())
def test_all_prediction_operations_require_training(factory):
    model = factory()
    operations = [
        lambda: model.train_set,
        lambda: model.score(0),
        lambda: model.rank(0),
        lambda: model.predict("u", "a"),
        lambda: model.recommend("u", top_k=1),
    ]
    for operation in operations:
        with pytest.raises(ModelNotFittedError):
            operation()


@pytest.mark.parametrize("factory", model_factories())
def test_failed_refit_blocks_predictions_until_recovery(factory, train_set, monkeypatch):
    model = factory().fit(train_set)
    replacement = Dataset.from_uir([("x", "p", 1), ("y", "q", 3)])
    original_fit = model._fit_internal

    def fail_after_updating_parameters(data):
        original_fit(data)
        raise DataError("training failed after updating parameters")

    monkeypatch.setattr(model, "_fit_internal", fail_after_updating_parameters)
    with pytest.raises(DataError, match="training failed"):
        model.fit(replacement)
    assert model.is_fitted is False
    for operation in [lambda: model.train_set, lambda: model.score(0),
                      lambda: model.predict("x", "p"), lambda: model.recommend("x")]:
        with pytest.raises(ModelNotFittedError):
            operation()

    monkeypatch.setattr(model, "_fit_internal", original_fit)
    model.fit(replacement)
    assert model.is_fitted is True
    assert np.isfinite(model.predict("x", "p"))


def test_popular_recommendation_requires_training():
    with pytest.raises(ModelNotFittedError):
        PopularityRecommender().recommend_popular(1)


@pytest.mark.parametrize("invalid_train_set", [None, object()])
def test_invalid_training_data_is_rejected(invalid_train_set):
    with pytest.raises(DataError):
        PopularityRecommender().fit(invalid_train_set)


def test_empty_training_data_is_rejected():
    empty = SimpleNamespace(
        uir_tuple=(np.array([], dtype=int), np.array([], dtype=int), np.array([], dtype=float))
    )
    with pytest.raises(DataError):
        PopularityRecommender().fit(empty)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"k_factors": 0}, {"k_factors": 1.5}, {"k_factors": True},
        {"learning_rate": 0}, {"learning_rate": "fast"},
        {"reg": -1}, {"reg": "none"},
        {"n_epochs": 0}, {"n_epochs": 1.5}, {"n_epochs": True},
    ],
)
def test_invalid_matrix_factorization_configuration(kwargs):
    with pytest.raises(InvalidParameterError):
        MatrixFactorization(**kwargs)


@pytest.mark.parametrize("k_neighbors", [0, -1, 1.5, True, "2", None])
def test_invalid_knn_configuration(k_neighbors):
    with pytest.raises(InvalidParameterError):
        UserKNNRecommender(k_neighbors=k_neighbors)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"k_factors": 0},
        {"k_factors": True},
        {"n_epochs": 0},
        {"reg": -0.1},
        {"random_state": "invalid"},
    ],
)
def test_invalid_nmf_configuration(kwargs):
    with pytest.raises(InvalidParameterError):
        NMF(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"k_factors": 0},
        {"learning_rate": 0},
        {"reg": -0.1},
        {"n_epochs": 0},
        {"use_bias": "yes"},
        {"rating_threshold": np.nan},
        {"batch_size": 0},
        {"random_state": True},
    ],
)
def test_invalid_bpr_configuration(kwargs):
    with pytest.raises(InvalidParameterError):
        BPR(**kwargs)

