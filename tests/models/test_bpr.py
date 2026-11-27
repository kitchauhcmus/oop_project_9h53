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
from recsys.models import BPR, BaseRecommender
from recsys.serving import app as serving_app


@pytest.fixture
def clustered_dataset():
    return Dataset.from_uir(
        [
            ("u1", "i1", 5.0),
            ("u1", "i2", 5.0),
            ("u2", "i1", 4.5),
            ("u2", "i2", 4.0),
            ("u2", "i3", 5.0),
            ("u3", "i4", 5.0),
            ("u3", "i5", 4.5),
            ("u4", "i4", 4.0),
            ("u4", "i5", 5.0),
        ],
        seed=42,
    )


def test_bpr_pairwise_ranking_and_candidate_alignment(clustered_dataset):
    model = BPR(
        k_factors=8,
        learning_rate=0.05,
        reg=0.001,
        n_epochs=80,
        batch_size=4,
        random_state=42,
    )
    assert isinstance(model, BaseRecommender)
    assert model.fit(clustered_dataset) is model
    assert model.is_fitted is True

    # Với từng user, mọi item dương trong tập train phải có điểm cao hơn item âm
    for uid in range(clustered_dataset.num_users):
        seen = clustered_dataset.get_seen_items(uid)
        unseen = set(range(clustered_dataset.num_items)) - seen
        scores = model.score(uid)
        assert scores.shape == (clustered_dataset.num_items,)
        assert min(scores[i] for i in seen) > max(scores[j] for j in unseen)

    ranked_items, sub_scores = model.rank(0, item_indices=[4, 0, 3])
    assert ranked_items[0] == 0
    np.testing.assert_allclose(sub_scores, [model.score(0, 4), model.score(0, 0), model.score(0, 3)])


def test_bpr_use_bias_toggle_and_reproducibility(clustered_dataset):
    no_bias = BPR(k_factors=4, n_epochs=20, use_bias=False, random_state=7).fit(clustered_dataset)
    np.testing.assert_array_equal(no_bias._i_bias, np.zeros(clustered_dataset.num_items, dtype=np.float32))

    with_bias_a = BPR(k_factors=4, n_epochs=20, use_bias=True, random_state=7).fit(clustered_dataset)
    with_bias_b = BPR(k_factors=4, n_epochs=20, use_bias=True, random_state=7).fit(clustered_dataset)
    assert np.any(with_bias_a._i_bias != 0.0)
    np.testing.assert_allclose(with_bias_a.score(0), with_bias_b.score(0))


def test_bpr_rating_threshold_filtering_and_empty_positives():
    dataset = Dataset.from_uir(
        [
            ("u1", "good_item", 5.0),
            ("u1", "bad_item", 1.0),
            ("u2", "good_item", 4.5),
            ("u2", "bad_item", 1.5),
            ("u2", "other_item", 2.0),
        ],
        seed=42,
    )
    model = BPR(
        k_factors=4,
        learning_rate=0.05,
        reg=0.001,
        n_epochs=60,
        rating_threshold=4.0,
        batch_size=1,
        random_state=12,
    ).fit(dataset)

    assert model.predict("u1", "good_item") > model.predict("u1", "bad_item")
    assert model.predict("u2", "good_item") > model.predict("u2", "bad_item")

    with pytest.raises(DataError, match="rating_threshold"):
        BPR(rating_threshold=5.5).fit(dataset)


def test_bpr_saturated_users_and_dense_negative_pool_do_not_hang():
    # Trường hợp 1: Mọi user đã tương tác với tất cả item (1 item duy nhất)
    single_item_ds = Dataset.from_uir([("u1", "only_item", 5.0)])
    model_single = BPR(k_factors=3, n_epochs=10, random_state=1).fit(single_item_ds)
    assert np.isfinite(model_single.predict("u1", "only_item"))
    assert model_single.recommend("u1", top_k=5, remove_seen=True) == []

    # Trường hợp 2: u1 bão hòa (3/3 items), u2 dày (> 50%: 2/3 items)
    mixed_ds = Dataset.from_uir(
        [
            ("u1", "a", 5.0),
            ("u1", "b", 5.0),
            ("u1", "c", 5.0),
            ("u2", "a", 5.0),
            ("u2", "b", 5.0),
        ]
    )
    model_mixed = BPR(k_factors=4, learning_rate=0.05, n_epochs=40, batch_size=2, random_state=3).fit(mixed_ds)
    assert model_mixed.predict("u2", "a") > model_mixed.predict("u2", "c")
    assert [iid for iid, _ in model_mixed.recommend("u2", top_k=2, remove_seen=True)] == ["c"]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"k_factors": 0},
        {"k_factors": -2},
        {"k_factors": 2.5},
        {"k_factors": True},
        {"learning_rate": 0.0},
        {"learning_rate": -0.1},
        {"learning_rate": np.inf},
        {"learning_rate": False},
        {"reg": -0.01},
        {"reg": np.nan},
        {"reg": True},
        {"n_epochs": 0},
        {"n_epochs": 1.5},
        {"n_epochs": True},
        {"use_bias": 1},
        {"use_bias": "true"},
        {"rating_threshold": np.nan},
        {"rating_threshold": np.inf},
        {"rating_threshold": True},
        {"rating_threshold": "4.0"},
        {"batch_size": 0},
        {"batch_size": -4},
        {"batch_size": 1.5},
        {"batch_size": True},
        {"random_state": 3.14},
        {"random_state": "42"},
        {"random_state": False},
        {"verbose": 1},
    ],
)
def test_bpr_invalid_hyperparameters(kwargs):
    with pytest.raises(InvalidParameterError):
        BPR(**kwargs)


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
        SimpleNamespace(
            uir_tuple=(np.array([0]), np.array([0]), np.array([np.nan])),
            num_users=1,
            num_items=1,
        ),
        SimpleNamespace(
            uir_tuple=(np.array([0]), np.array([0]), np.array([[5.0]])),
            num_users=1,
            num_items=1,
        ),
    ],
)
def test_bpr_rejects_invalid_training_data(bad_dataset):
    with pytest.raises(DataError):
        BPR(k_factors=2, n_epochs=5).fit(bad_dataset)


def test_bpr_refit_failure_unknown_entities_and_persistence(clustered_dataset, tmp_path):
    model = BPR(k_factors=4, n_epochs=15, rating_threshold=4.0, random_state=11)
    with pytest.raises(ModelNotFittedError):
        model.score(0)

    model.fit(clustered_dataset)
    with pytest.raises(UnknownEntityError):
        model.recommend("missing_user")
    with pytest.raises(UnknownEntityError):
        model.predict("u1", "missing_item")

    # Refit thất bại do không có tương tác nào đạt rating_threshold=4.0
    low_rating_ds = Dataset.from_uir([("x", "a", 1.0), ("y", "b", 2.0)])
    with pytest.raises(DataError):
        model.fit(low_rating_ds)
    assert model.is_fitted is False
    with pytest.raises(ModelNotFittedError):
        model.recommend("x")

    valid_ds = Dataset.from_uir([("x", "a", 5.0), ("y", "b", 4.5)])
    model.fit(valid_ds)
    saved_path = model.save(tmp_path / "weights")
    restored = BaseRecommender.load(saved_path)
    assert isinstance(restored, BPR)
    np.testing.assert_allclose(restored.score(0), model.score(0))


def test_bpr_experiment_and_serving_integration(tmp_path, monkeypatch):
    train = [
        ("u1", "a", 5.0),
        ("u1", "b", 4.5),
        ("u2", "b", 5.0),
        ("u2", "c", 4.5),
        ("u3", "c", 5.0),
        ("u3", "d", 4.5),
    ]
    test = [("u1", "c", 5.0), ("u2", "a", 4.5)]
    method = BaseMethod.from_splits(train, test, rating_threshold=4.0, exclude_unknowns=True, seed=42)

    bpr = BPR(k_factors=4, learning_rate=0.05, n_epochs=30, random_state=42)
    exp = Experiment(method, [bpr], [AUC(), NDCG(k=2), Recall(k=2)], show_validation=False, save_dir=tmp_path)
    results = exp.run()
    assert len(results) == 1
    assert results[0].model_name == "BPR"
    for metric_name in ("AUC", "NDCG@2", "Recall@2"):
        assert 0.0 <= results[0].metric_avg_results[metric_name] <= 1.0

    weight_dir = tmp_path / "model_weights"
    bpr.save(weight_dir)
    monkeypatch.setenv("MODEL_PATH", str(weight_dir / "BPR"))
    monkeypatch.setenv("FEEDBACK_PATH", str(tmp_path / "feedback.csv"))

    with TestClient(serving_app.app) as client:
        rec_resp = client.get("/recommend", params={"uid": "u1", "k": 2, "remove_seen": True})
        assert rec_resp.status_code == 200
        rec_items = {item for item, _ in rec_resp.json()["recommendations"]}
        assert rec_items == {"c", "d"}

        eval_resp = client.post(
            "/evaluate",
            json={"metrics": ["AUC()", "NDCG(k=2)", "Recall(k=2)"], "data": [["u1", "c", 5.0]], "rating_threshold": 4.0},
        )
        assert eval_resp.status_code == 200
        assert set(eval_resp.json()["result"]) == {"AUC", "NDCG@2", "Recall@2"}


def test_bpr_high_multiplicity_minibatch_does_not_diverge(tmp_path, monkeypatch):
    # Regression cho lỗi cộng dồn L2 khiến trọng số nổ sang ±inf/NaN khi item lặp dày trong batch
    rows = [(f"u{u}", "i0", 5.0) for u in range(300)] + [("u0", "i1", 5.0)]
    ds = Dataset.from_uir(rows, seed=42)
    model = BPR(
        k_factors=8,
        learning_rate=0.1,
        reg=0.1,
        n_epochs=350,
        batch_size=256,
        random_state=42,
    ).fit(ds)

    scores = model.score(1)
    assert np.isfinite(scores).all()
    assert scores[0] > scores[1]

    weight_dir = tmp_path / "bpr_weights"
    model.save(weight_dir)
    monkeypatch.setenv("MODEL_PATH", str(weight_dir / "BPR"))
    with TestClient(serving_app.app) as client:
        resp = client.get("/recommend", params={"uid": "u1", "k": 2, "remove_seen": False})
        assert resp.status_code == 200
        assert len(resp.json()["recommendations"]) == 2


def test_bpr_extreme_divergent_hyperparameters_raise_data_error():
    ds = Dataset.from_uir([("u1", "i1", 5.0), ("u2", "i2", 5.0)])
    model = BPR(k_factors=4, learning_rate=1e20, reg=1e20, n_epochs=20, random_state=1)
    with pytest.raises(DataError, match="tràn số"):
        model.fit(ds)
    assert model.is_fitted is False


@pytest.mark.parametrize(
    "bad_name",
    ["", "   ", None, 123, ".", "..", "../escape", "sub/model", "sub\\model"],
)
def test_bpr_rejects_invalid_or_unsafe_model_name(bad_name):
    with pytest.raises(InvalidParameterError):
        BPR(name=bad_name)


def test_bpr_triplet_arrays_adapter_invalid_dtypes_and_keep_first():
    valid_list_adapter = SimpleNamespace(
        triplet_arrays=([0, 1], [0, 1], [5.0, 4.5]),
        num_users=2,
        num_items=2,
    )
    fitted = BPR(k_factors=2, n_epochs=15, random_state=42).fit(valid_list_adapter)
    assert np.isfinite(fitted.score(0)).all()

    # Kiểm tra khử trùng lặp keep-first trước khi áp ngưỡng rating_threshold
    dup_adapter = SimpleNamespace(
        triplet_arrays=([0, 0, 1], [0, 0, 1], [1.0, 5.0, 2.0]),
        num_users=2,
        num_items=2,
    )
    with pytest.raises(DataError, match="rating_threshold"):
        BPR(rating_threshold=4.0).fit(dup_adapter)

    malformed_cases = [
        SimpleNamespace(triplet_arrays=([True], [0], [5.0]), num_users=2, num_items=2),
        SimpleNamespace(triplet_arrays=([0.5], [0], [5.0]), num_users=2, num_items=2),
        SimpleNamespace(triplet_arrays=([0], [False], [5.0]), num_users=2, num_items=2),
        SimpleNamespace(triplet_arrays=([0], [0], [True]), num_users=2, num_items=2),
        SimpleNamespace(triplet_arrays=([0], [0], np.array(["bad"], dtype=object)), num_users=2, num_items=2),
        SimpleNamespace(triplet_arrays=([0], [0], [5.0]), num_users=False, num_items=2),
        SimpleNamespace(triplet_arrays=([0], [-1], [5.0]), num_users=2, num_items=2),
    ]
    for bad_case in malformed_cases:
        with pytest.raises(DataError):
            BPR(k_factors=2, n_epochs=5).fit(bad_case)
