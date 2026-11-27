from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from recsys.data import Dataset
from recsys.eval_methods import BaseMethod
from recsys.exceptions import (
    DataError,
    InvalidParameterError,
    ModelNotFittedError,
    UnknownEntityError,
)
from recsys.experiment import Experiment
from recsys.metrics import AUC, NDCG, Recall
from recsys.models import BaseRecommender, NMF
from recsys.serving import app as serving_app


@pytest.fixture
def sample_train_set():
    return Dataset.from_uir(
        [
            ("u1", "i1", 5.0),
            ("u1", "i2", 3.0),
            ("u2", "i1", 4.0),
            ("u2", "i3", 2.0),
            ("u3", "i2", 4.5),
            ("u3", "i4", 5.0),
        ],
        seed=42,
    )


def test_nmf_non_negativity_and_low_rank_reconstruction():
    u_true = np.array([2.0, 1.0, 3.0])
    v_true = np.array([1.5, 0.5, 2.0, 1.0])
    rows = [
        (f"u{u}", f"i{i}", float(u_true[u] * v_true[i]))
        for u in range(len(u_true))
        for i in range(len(v_true))
    ]
    dataset = Dataset.from_uir(rows, seed=7)

    model = NMF(k_factors=2, n_epochs=150, reg=0.0, random_state=42)
    assert isinstance(model, BaseRecommender)
    assert model.fit(dataset) is model
    assert model.is_fitted is True
    assert np.all(model._P >= 0.0)
    assert np.all(model._Q >= 0.0)

    for u in range(dataset.num_users):
        scores = model.score(u)
        assert scores.shape == (dataset.num_items,)
        assert np.all(scores >= 0.0)
        np.testing.assert_allclose(scores, u_true[u] * v_true, rtol=1e-2, atol=1e-2)

    ranked_items, candidate_scores = model.rank(0, item_indices=[1, 2, 0])
    assert list(ranked_items) == [2, 0, 1]
    np.testing.assert_allclose(
        candidate_scores,
        [u_true[0] * v_true[1], u_true[0] * v_true[2], u_true[0] * v_true[0]],
        rtol=1e-2,
        atol=1e-2,
    )


def test_nmf_all_zero_ratings_produce_finite_zeros():
    dataset = Dataset.from_uir([("u1", "i1", 0.0), ("u2", "i2", 0.0)])
    model = NMF(k_factors=3, n_epochs=10, reg=0.02, random_state=1).fit(dataset)
    for uid in range(dataset.num_users):
        scores = model.score(uid)
        assert np.isfinite(scores).all()
        np.testing.assert_allclose(scores, [0.0, 0.0])


@pytest.mark.parametrize(
    "bad_dataset",
    [
        None,
        object(),
        SimpleNamespace(
            uir_tuple=(np.array([], dtype=int), np.array([], dtype=int), np.array([], dtype=float)),
            num_users=1,
            num_items=1,
        ),
        Dataset.from_uir([("u1", "i1", -1.0), ("u2", "i2", 4.0)]),
        Dataset.from_uir([("u1", "i1", -0.001)]),
        SimpleNamespace(
            uir_tuple=(np.array([0]), np.array([0]), np.array([np.nan])),
            num_users=1,
            num_items=1,
        ),
        SimpleNamespace(
            uir_tuple=(np.array([0]), np.array([0]), np.array([np.inf])),
            num_users=1,
            num_items=1,
        ),
        SimpleNamespace(
            uir_tuple=(np.array([0]), np.array([0]), np.array([[4.0]])),
            num_users=1,
            num_items=1,
        ),
    ],
)
def test_nmf_rejects_negative_or_invalid_training_data(bad_dataset):
    with pytest.raises(DataError):
        NMF(k_factors=2, n_epochs=5).fit(bad_dataset)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"k_factors": 0},
        {"k_factors": -3},
        {"k_factors": 1.5},
        {"k_factors": True},
        {"n_epochs": 0},
        {"n_epochs": -1},
        {"n_epochs": 2.5},
        {"n_epochs": False},
        {"reg": -0.01},
        {"reg": np.nan},
        {"reg": np.inf},
        {"reg": True},
        {"reg": "0.01"},
        {"random_state": "seed"},
        {"random_state": 1.5},
        {"random_state": True},
        {"verbose": "yes"},
    ],
)
def test_nmf_invalid_hyperparameters(kwargs):
    with pytest.raises(InvalidParameterError):
        NMF(**kwargs)


def test_nmf_lifecycle_refit_failure_and_persistence(sample_train_set, tmp_path):
    model = NMF(k_factors=4, n_epochs=15, random_state=99)
    with pytest.raises(ModelNotFittedError):
        model.recommend("u1")

    model.fit(sample_train_set)
    model_same_seed = NMF(k_factors=4, n_epochs=15, random_state=99).fit(sample_train_set)
    np.testing.assert_allclose(model.score(0), model_same_seed.score(0))

    recs = model.recommend("u1", top_k=2, remove_seen=True)
    rec_items = {iid for iid, _ in recs}
    assert rec_items.issubset({"i3", "i4"})
    assert len(recs) == 2

    with pytest.raises(UnknownEntityError):
        model.predict("u1", "missing_item")

    # Refit thất bại với rating âm phải khóa model cho tới khi fit hợp lệ trở lại
    negative_set = Dataset.from_uir([("x", "a", -2.0), ("y", "b", 3.0)])
    with pytest.raises(DataError):
        model.fit(negative_set)
    assert model.is_fitted is False
    with pytest.raises(ModelNotFittedError):
        model.score(0)

    valid_replacement = Dataset.from_uir([("x", "a", 2.0), ("y", "b", 4.0)])
    model.fit(valid_replacement)
    assert model.is_fitted is True
    saved_file = model.save(tmp_path / "weights")
    restored = BaseRecommender.load(tmp_path / "weights" / "NMF")
    assert isinstance(restored, NMF)
    assert saved_file.endswith(".pkl")
    np.testing.assert_allclose(restored.score(0), model.score(0))


def test_nmf_experiment_and_serving_integration(tmp_path, monkeypatch):
    train = [
        ("u1", "a", 5.0),
        ("u1", "b", 4.0),
        ("u2", "b", 5.0),
        ("u2", "c", 4.5),
        ("u3", "c", 5.0),
        ("u3", "d", 4.5),
    ]
    test = [("u1", "c", 5.0), ("u2", "a", 4.0)]
    method = BaseMethod.from_splits(train, test, rating_threshold=4.0, exclude_unknowns=True, seed=42)

    nmf = NMF(k_factors=3, n_epochs=20, random_state=42)
    exp = Experiment(method, [nmf], [AUC(), NDCG(k=2), Recall(k=2)], show_validation=False, save_dir=tmp_path)
    results = exp.run()
    assert len(results) == 1
    assert results[0].model_name == "NMF"
    for metric_name in ("AUC", "NDCG@2", "Recall@2"):
        assert 0.0 <= results[0].metric_avg_results[metric_name] <= 1.0

    weight_dir = tmp_path / "model_weights"
    nmf.save(weight_dir)
    monkeypatch.setenv("MODEL_PATH", str(weight_dir / "NMF"))
    monkeypatch.setenv("FEEDBACK_PATH", str(tmp_path / "feedback.csv"))

    with TestClient(serving_app.app) as client:
        rec_resp = client.get("/recommend", params={"uid": "u1", "k": 2, "remove_seen": True})
        assert rec_resp.status_code == 200
        payload = rec_resp.json()
        rec_items = {item for item, _ in payload["recommendations"]}
        assert rec_items == {"c", "d"}

        eval_resp = client.post(
            "/evaluate",
            json={"metrics": ["AUC()", "NDCG(k=2)", "Recall(k=2)"], "data": [["u1", "c", 5.0]], "rating_threshold": 4.0},
        )
        assert eval_resp.status_code == 200
        assert set(eval_resp.json()["result"]) == {"AUC", "NDCG@2", "Recall@2"}


@pytest.mark.parametrize(
    "bad_name",
    ["", "   ", None, 123, ".", "..", "../escape", "sub/model", "sub\\model"],
)
def test_nmf_rejects_invalid_or_unsafe_model_name(bad_name):
    with pytest.raises(InvalidParameterError):
        NMF(name=bad_name)


def test_nmf_triplet_arrays_adapter_and_invalid_dtypes():
    valid_list_adapter = SimpleNamespace(
        triplet_arrays=([0, 1], [1, 0], [5.0, 3.5]),
        num_users=2,
        num_items=2,
    )
    fitted = NMF(k_factors=2, n_epochs=10, random_state=42).fit(valid_list_adapter)
    assert np.isfinite(fitted.score(0)).all()

    malformed_cases = [
        SimpleNamespace(triplet_arrays=([True], [0], [5.0]), num_users=2, num_items=2),
        SimpleNamespace(triplet_arrays=([0.5], [0], [5.0]), num_users=2, num_items=2),
        SimpleNamespace(triplet_arrays=([0], [False], [5.0]), num_users=2, num_items=2),
        SimpleNamespace(triplet_arrays=([0], [0], [True]), num_users=2, num_items=2),
        SimpleNamespace(triplet_arrays=([0], [0], np.array(["bad"], dtype=object)), num_users=2, num_items=2),
        SimpleNamespace(triplet_arrays=([0], [0], [5.0]), num_users=True, num_items=2),
        SimpleNamespace(triplet_arrays=([2], [0], [5.0]), num_users=2, num_items=2),
    ]
    for bad_case in malformed_cases:
        with pytest.raises(DataError):
            NMF(k_factors=2, n_epochs=5).fit(bad_case)


def test_nmf_duplicate_pairs_follow_keep_first_policy():
    # Dòng (0, 0) xuất hiện lặp với rating 2.0 rồi 5.0; phải giữ 2.0 thay vì cộng dồn thành 7.0
    with_duplicates = SimpleNamespace(
        triplet_arrays=([0, 0, 0, 1], [0, 0, 1, 1], [2.0, 5.0, 3.0, 4.0]),
        num_users=2,
        num_items=2,
    )
    deduplicated_first = SimpleNamespace(
        triplet_arrays=([0, 0, 1], [0, 1, 1], [2.0, 3.0, 4.0]),
        num_users=2,
        num_items=2,
    )
    model_dup = NMF(k_factors=2, n_epochs=40, reg=0.0, random_state=7).fit(with_duplicates)
    model_clean = NMF(k_factors=2, n_epochs=40, reg=0.0, random_state=7).fit(deduplicated_first)

    np.testing.assert_allclose(model_dup.score(0), model_clean.score(0))
    np.testing.assert_allclose(model_dup.score(1), model_clean.score(1))
    assert model_dup.score(0, 0) < 3.0
