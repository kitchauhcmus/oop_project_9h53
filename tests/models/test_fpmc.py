import numpy as np
import pytest

from recsys.data import Dataset
from recsys.eval_methods import TimestampSplit
from recsys.exceptions import DataError, InvalidParameterError, ModelNotFittedError
from recsys.experiment import Experiment
from recsys.metrics import Recall
from recsys.models import BaseRecommender, PopularityRecommender
from recsys.models.base_sequential import BaseNextItemRecommender
from recsys.models.fpmc import FPMC


def _mixed_transition_rows():
    rows = []
    t = 1
    for u in range(20):
        # Mix [a -> b] and [c -> d] per user across timestamps
        rows.append((f"u{u}", "a", 1.0, t))
        rows.append((f"u{u}", "b", 1.0, t + 1))
        rows.append((f"u{u}", "c", 1.0, t + 2))
        rows.append((f"u{u}", "d", 1.0, t + 3))
        t += 4
    return rows


def test_fpmc_learns_deterministic_transitions():
    rows = _mixed_transition_rows()
    ds = Dataset.from_uirt(rows, seed=42)
    model = FPMC(
        k_factors=16,
        learning_rate=0.05,
        reg=0.005,
        n_epochs=60,
        batch_size=32,
        random_state=0,
    ).fit(ds)
    assert isinstance(model, BaseNextItemRecommender)
    assert isinstance(model, BaseRecommender)

    u = ds.to_inner_uid("u0")
    a = ds.to_inner_iid("a")
    b = ds.to_inner_iid("b")
    c = ds.to_inner_iid("c")
    d = ds.to_inner_iid("d")

    ranked_after_a, _ = model.rank_next_item(u, None, [a])
    assert int(ranked_after_a[0]) == b

    ranked_after_c, _ = model.rank_next_item(u, None, [c])
    assert int(ranked_after_c[0]) == d


def test_fpmc_respects_timestamp_ordering_when_rows_shuffled():
    rows = _mixed_transition_rows()
    rng = np.random.default_rng(7)
    perm = rng.permutation(len(rows))
    shuffled_rows = [rows[int(idx)] for idx in perm]

    ds_ordered = Dataset.from_uirt(rows, seed=1)
    ds_shuffled = Dataset.from_uirt(shuffled_rows, seed=1)

    m1 = FPMC(k_factors=16, learning_rate=0.05, reg=0.005, n_epochs=60, batch_size=32, random_state=2).fit(ds_ordered)
    m2 = FPMC(k_factors=16, learning_rate=0.05, reg=0.005, n_epochs=60, batch_size=32, random_state=2).fit(ds_shuffled)

    a1 = ds_ordered.to_inner_iid("a")
    b1 = ds_ordered.to_inner_iid("b")
    a2 = ds_shuffled.to_inner_iid("a")
    b2 = ds_shuffled.to_inner_iid("b")

    r1, _ = m1.rank_next_item(None, None, [a1])
    r2, _ = m2.rank_next_item(None, None, [a2])
    assert int(r1[0]) == b1
    assert int(r2[0]) == b2


def test_fpmc_anonymous_user_and_convenience_recommend():
    ds = Dataset.from_uirt(_mixed_transition_rows(), seed=42)
    model = FPMC(k_factors=16, learning_rate=0.05, reg=0.005, n_epochs=60, batch_size=32, random_state=1).fit(ds)

    a = ds.to_inner_iid("a")
    b = ds.to_inner_iid("b")
    ranked, scores = model.rank_next_item(None, [a, b], [a])
    assert int(ranked[0]) == b
    assert len(scores) == 2

    recs = model.recommend_next_item(["a", "unknown_item"], top_k=2)
    assert recs[0][0] == "b"
    assert all(iid != "a" for iid, _ in recs)


def test_fpmc_cycle_beats_popularity_on_timestamp_split(tmp_path):
    items = [f"item_{i}" for i in range(10)]
    rows = []
    # Train: 50 users on 3 consecutive items in a 10-item cycle (timestamps 1..3),
    # plus extra popularity on item_9 so Popularity favors item_9 globally.
    for u in range(50):
        start = u % 10
        for step in range(3):
            rows.append((f"u{u}", items[(start + step) % 10], 1.0, step + 1))
        # Extra early interaction on item_9 for users whose target is not item_9
        target = items[(start + 3) % 10]
        if target != "item_9" and (start % 10 not in {7, 8, 9}):
            rows.append((f"u{u}", "item_9", 1.0, 0))
        # Test target at t=100
        rows.append((f"u{u}", target, 1.0, 100))

    method = TimestampSplit(data=rows, test_timestamp=100, fmt="UIRT", rating_threshold=1.0, seed=42)
    fpmc = FPMC(k_factors=16, learning_rate=0.08, reg=0.005, n_epochs=60, batch_size=32, random_state=42)
    pop = PopularityRecommender()
    exp = Experiment(method, [fpmc, pop], [Recall(k=1)], show_validation=False, save_dir=tmp_path)
    results = exp.run()
    assert results[0].metric_avg_results["Recall@1"] > results[1].metric_avg_results["Recall@1"]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"k_factors": 0},
        {"k_factors": True},
        {"learning_rate": 0.0},
        {"reg": -0.1},
        {"n_epochs": 0},
        {"batch_size": 0},
        {"random_state": "bad"},
        {"random_state": False},
    ],
)
def test_fpmc_invalid_params(kwargs):
    with pytest.raises(InvalidParameterError):
        FPMC(**kwargs)


def test_fpmc_save_load_and_refit_failure(tmp_path, monkeypatch):
    ds = Dataset.from_uirt(_mixed_transition_rows(), seed=42)
    model = FPMC(k_factors=8, n_epochs=15, random_state=42).fit(ds)

    saved_path = model.save(tmp_path / "weights")
    loaded = BaseRecommender.load(saved_path)
    assert isinstance(loaded, FPMC)
    np.testing.assert_allclose(loaded.score(0), model.score(0))

    def fail_fit(data):
        raise DataError("boom")

    monkeypatch.setattr(model, "_fit_internal", fail_fit)
    with pytest.raises(DataError):
        model.fit(ds)
    assert model.is_fitted is False
    with pytest.raises(ModelNotFittedError):
        model.rank_next_item(0, None, [0])
