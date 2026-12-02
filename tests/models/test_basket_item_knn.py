import numpy as np
import pytest

from recsys.data import Dataset
from recsys.eval_methods import NextBasketEvaluation
from recsys.exceptions import InvalidParameterError
from recsys.models import BaseRecommender
from recsys.models.base_sequential import BaseWithinBasketRecommender
from recsys.models.basket_item_knn import BasketItemKNN


def test_basket_item_knn_within_basket_ranking_and_exclusion():
    rows = [
        ("u1", "b1", "a", 10),
        ("u1", "b1", "b", 10),
        ("u2", "b1", "a", 10),
        ("u2", "b1", "b", 10),
        ("u3", "b1", "c", 10),
        ("u3", "b1", "d", 10),
        ("u1", "b2", "a", 20),
        ("u2", "b2", "b", 20),
        ("u3", "b2", "c", 20),
    ]
    method = NextBasketEvaluation(rows, fmt="UBIT", test_size=1)
    model = BasketItemKNN().fit(method.train_set)
    assert isinstance(model, BaseWithinBasketRecommender)
    assert isinstance(model, BaseRecommender)

    a = method.train_set.to_inner_iid("a")
    b = method.train_set.to_inner_iid("b")
    ranked, scores = model.rank_within_basket(None, None, [a])
    assert int(ranked[0]) == b
    assert int(ranked[-1]) == a
    assert scores[a] == -np.inf

    recs = model.recommend_within_basket(["a", "unknown_item"], top_k=3)
    assert recs[0][0] == "b"
    assert all(iid != "a" for iid, _ in recs)


def test_basket_item_knn_empty_basket_falls_back_to_popularity():
    rows = [
        ("u1", "b1", "popular", 10),
        ("u1", "b1", "x", 10),
        ("u2", "b1", "popular", 10),
        ("u2", "b1", "y", 10),
        ("u1", "b2", "popular", 20),
        ("u2", "b2", "y", 20),
    ]
    method = NextBasketEvaluation(rows, fmt="UBIT", test_size=1)
    model = BasketItemKNN().fit(method.train_set)
    recs = model.recommend_within_basket([], top_k=2)
    assert recs[0][0] == "popular"


def test_basket_item_knn_uir_fallback_and_pruning(tmp_path):
    ds = Dataset.from_uir([
        ("u1", "a", 1.0),
        ("u1", "b", 1.0),
        ("u1", "c", 1.0),
        ("u2", "a", 1.0),
        ("u2", "b", 1.0),
        ("u3", "c", 1.0),
        ("u3", "d", 1.0),
    ])
    model = BasketItemKNN(k_neighbors=1).fit(ds)
    a = ds.to_inner_iid("a")
    assert model._S.getrow(a).nnz <= 1

    recs = model.recommend_within_basket(["a"], top_k=2)
    assert recs[0][0] == "b"

    saved_path = model.save(tmp_path / "weights")
    loaded = BaseRecommender.load(saved_path)
    assert isinstance(loaded, BasketItemKNN)
    np.testing.assert_allclose(loaded.score(0), model.score(0))


@pytest.mark.parametrize("k_neighbors", [0, -1, 1.5, True, "2"])
def test_basket_item_knn_invalid_params(k_neighbors):
    with pytest.raises(InvalidParameterError):
        BasketItemKNN(k_neighbors=k_neighbors)
