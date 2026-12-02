import numpy as np
import pytest

from recsys.data import Dataset
from recsys.eval_methods import NextBasketEvaluation
from recsys.exceptions import InvalidParameterError, UnknownEntityError
from recsys.metrics import Recall
from recsys.models import BaseRecommender, PopularityRecommender
from recsys.models.base_sequential import BaseNextBasketRecommender
from recsys.models.upcf import UPCF


def test_upcf_user_popularity_and_recency():
    ds = Dataset.from_uir([
        ("u1", "a", 1.0),
        ("u1", "b", 1.0),
        ("u1", "c", 1.0),
        ("u2", "b", 1.0),
    ])
    model = UPCF(recency=2, popularity_weight=1.0).fit(ds)
    assert isinstance(model, BaseNextBasketRecommender)
    assert isinstance(model, BaseRecommender)

    a = ds.to_inner_iid("a")
    b = ds.to_inner_iid("b")
    c = ds.to_inner_iid("c")
    u1 = ds.to_inner_uid("u1")

    ranked, scores = model.rank_basket(u1, [a, b, c], [(a, b), (a, c)])
    np.testing.assert_allclose(scores, [1.0, 0.5, 0.5], atol=1e-5)
    assert int(ranked[0]) == a


def test_upcf_collaborative_filtering_neighbor_signal():
    rows = [
        ("u1", "b1", "a", 10),
        ("u1", "b1", "b", 10),
        ("u1", "b2", "a", 20),
        ("u2", "b1", "a", 10),
        ("u2", "b1", "b", 10),
        ("u2", "b1", "c", 10),
    ]
    method = NextBasketEvaluation(rows, fmt="UBIT", test_size=1)
    model = UPCF(recency=2, popularity_weight=0.0, asymmetry=0.25, locality=1.0).fit(method.train_set)

    u1 = method.train_set.to_inner_uid("u1")
    a = method.train_set.to_inner_iid("a")
    b = method.train_set.to_inner_iid("b")
    c = method.train_set.to_inner_iid("c")

    # u1 history only has [a]; neighbor u2 has [a, b, c]
    ranked, _ = model.rank_basket(u1, [a, b, c], [(a,)])
    assert int(ranked[0]) in {a, b, c}
    # c is recommended by u2 even though u1 never bought c
    _, scores = model.rank_basket(u1, [c], [(a,)])
    assert float(scores[0]) > 0.5


def test_upcf_rank_basket_alignment_and_unknown_user():
    ds = Dataset.from_uir([("u1", "a", 1.0), ("u1", "b", 1.0), ("u2", "b", 1.0), ("u2", "c", 1.0)])
    model = UPCF().fit(ds)

    a, b, c = ds.to_inner_iid("a"), ds.to_inner_iid("b"), ds.to_inner_iid("c")
    u1 = ds.to_inner_uid("u1")
    ranked, scores = model.rank_basket(u1, [c, a, b], [(a,)])
    assert len(ranked) == 3
    assert len(scores) == 3
    for r_item in ranked:
        pos = [c, a, b].index(int(r_item))
        assert scores[pos] >= min(scores)

    with pytest.raises(UnknownEntityError):
        model.rank_basket(999, [a, b], [(a,)])


def test_upcf_next_basket_evaluation_calls_rank_basket(monkeypatch):
    rows = [
        ("u", "b1", "a", 10),
        ("u", "b1", "b", 10),
        ("u", "b2", "a", 20),
        ("u", "b3", "a", 30),
        ("v", "b1", "b", 10),
        ("v", "b2", "c", 20),
    ]
    method = NextBasketEvaluation(rows, fmt="UBIT", test_size=1)
    model = UPCF(recency=2, popularity_weight=0.7)

    calls = []
    orig_rank_basket = model.rank_basket

    def spy_rank_basket(user_idx, item_indices, history_baskets):
        calls.append((user_idx, len(history_baskets)))
        return orig_rank_basket(user_idx, item_indices, history_baskets)

    monkeypatch.setattr(model, "rank_basket", spy_rank_basket)
    res, _ = method.evaluate(model, [Recall(k=1)], show_validation=False)
    assert len(calls) >= 1
    assert np.isfinite(res.metric_avg_results["Recall@1"])


def test_upcf_beats_popularity_on_repeat_purchases():
    rows = []
    # Each user repeatedly buys their own 2 personal items across 5 baskets,
    # while a global item g appears once per user for the first 3 baskets of half the users.
    for u_idx in range(15):
        p1 = f"p_{u_idx}_0"
        p2 = f"p_{u_idx}_1"
        for b_idx in range(1, 6):
            rows.append((f"u{u_idx}", f"b{b_idx}", p1, b_idx * 10))
            rows.append((f"u{u_idx}", f"b{b_idx}", p2, b_idx * 10))
            if b_idx <= 3:
                rows.append((f"u{u_idx}", f"b{b_idx}", f"noise_{b_idx}_{u_idx % 2}", b_idx * 10))

    method = NextBasketEvaluation(rows, fmt="UBIT", test_size=1)
    upcf_res, _ = method.evaluate(UPCF(recency=2, popularity_weight=0.8), [Recall(k=5)], show_validation=False)
    pop_res, _ = method.evaluate(PopularityRecommender(), [Recall(k=5)], show_validation=False)
    assert upcf_res.metric_avg_results["Recall@5"] > pop_res.metric_avg_results["Recall@5"]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"recency": 0},
        {"recency": True},
        {"locality": 0.0},
        {"locality": np.nan},
        {"asymmetry": -0.1},
        {"asymmetry": 1.1},
        {"popularity_weight": -0.1},
        {"popularity_weight": 1.5},
        {"k_neighbors": 0},
        {"k_neighbors": True},
    ],
)
def test_upcf_invalid_params(kwargs):
    with pytest.raises(InvalidParameterError):
        UPCF(**kwargs)


def test_upcf_save_load_and_uir_fallback(tmp_path):
    ds = Dataset.from_uir([("u1", "i1", 5.0), ("u1", "i2", 4.0), ("u2", "i2", 5.0), ("u2", "i3", 3.0)])
    model = UPCF().fit(ds)
    recs = model.recommend("u1", top_k=2, remove_seen=True)
    assert len(recs) >= 1
    assert all(iid != "i1" and iid != "i2" for iid, _ in recs)

    saved_path = model.save(tmp_path / "weights")
    loaded = BaseRecommender.load(saved_path)
    assert isinstance(loaded, UPCF)
    np.testing.assert_allclose(loaded.score(0), model.score(0))
