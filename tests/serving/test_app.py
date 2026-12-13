import csv
import importlib
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from recsys.data import BasketDataset, Dataset
from recsys.exceptions import DataError, InvalidParameterError, ModelNotFittedError, RecommendationError
from recsys.models import (
    BasketItemKNN,
    FPMC,
    GlobalAvgRecommender,
    MatrixFactorization,
    PopularityRecommender,
    UPCF,
    UserKNNRecommender,
)

serving = importlib.import_module("recsys.serving.app")


@pytest.fixture
def saved_model(tmp_path):
    train = Dataset.from_uir([("u", "a", 5), ("v", "b", 5), ("v", "c", 4)])
    return PopularityRecommender().fit(train).save(str(tmp_path / "models"))


@pytest.fixture
def client(saved_model, tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", saved_model)
    monkeypatch.delenv("TRAIN_SET", raising=False)
    monkeypatch.setenv("FEEDBACK_PATH", str(tmp_path / "feedback" / "ratings.csv"))
    with TestClient(serving.app) as test_client:
        yield test_client


@pytest.fixture
def error_client(client):
    """Inspect HTTP 500 responses while the main client owns the lifespan."""
    test_client = TestClient(serving.app, raise_server_exceptions=False)
    try:
        yield test_client
    finally:
        test_client.close()


def test_startup_loads_embedded_training_set(client):
    assert serving.train_set is serving.model.train_set
    assert serving.train_set.num_users == 2


def test_recommend_and_default_k(client):
    response = client.get("/recommend", params={"uid": "u", "k": 2})
    assert response.status_code == 200
    assert len(response.json()["recommendations"]) == 2
    assert response.json()["query"] == {"uid": "u", "k": 2, "remove_seen": False}
    response = client.get("/recommend", params={"uid": "u"})
    assert response.status_code == 200
    assert response.json()["query"]["k"] == 10


def test_remove_seen(client):
    response = client.get("/recommend", params={"uid": "u", "remove_seen": True})
    assert response.status_code == 200
    assert {item for item, score in response.json()["recommendations"]} == {"b", "c"}


@pytest.mark.parametrize("params, expected", [
    ({}, 422), ({"uid": ""}, 422), ({"uid": "u", "k": 0}, 422),
    ({"uid": "u", "k": -1}, 422), ({"uid": "u", "k": "two"}, 422),
    ({"uid": "u", "remove_seen": "maybe"}, 422), ({"uid": "missing"}, 404),
])
def test_recommend_invalid_query(client, params, expected):
    assert client.get("/recommend", params=params).status_code == expected


def test_feedback_then_evaluate(client):
    response = client.post("/feedback", params={"uid": "u", "iid": "b", "rating": 5})
    assert response.status_code == 200
    assert response.json()["message"] == "Feedback added"
    with serving._feedback_path().open(encoding="utf-8", newline="") as file:
        row = next(csv.reader(file))
    assert row[:3] == ["u", "b", "5.0"]
    response = client.post("/evaluate", json={"metrics": ["Recall(k=2)"]})
    assert response.status_code == 200
    assert response.json() == {
        "result": {"Recall@2": 1.0}, "user_result": {"Recall@2": {"u": 1.0}},
    }


def test_evaluate_supported_metrics(client):
    response = client.post("/evaluate", json={
        "metrics": ["Recall(k=2)", "NDCG(k=2)", "AUC()"],
        "data": [["u", "b", 5]], "exclude_unknowns": True,
    })
    assert response.status_code == 200
    assert response.json()["result"]["Recall@2"] == 1.0
    assert set(response.json()["result"]) == {"Recall@2", "NDCG@2", "AUC"}
    assert all("u" in scores for scores in response.json()["user_result"].values())


def test_evaluate_expands_metric_k(client):
    response = client.post("/evaluate", json={
        "metrics": ["Recall(k=[1, 2])"], "data": [["u", "b", 5]],
    })
    assert response.status_code == 200
    assert set(response.json()["result"]) == {"Recall@1", "Recall@2"}


@pytest.mark.parametrize("metric", [
    "UnknownMetric()", "Recall", "Recall(k=0)", "1", "Recall().__class__",
    "__import__('os')", "Recall(k=1+1)", "Recall(**{})", "Recall(k=1, k=2)",
])
def test_reject_invalid_metrics(client, metric):
    response = client.post("/evaluate", json={"metrics": [metric], "data": [["u", "b", 5]]})
    assert response.status_code == 400


@pytest.mark.parametrize("body", [
    {}, {"metrics": []}, {"metrics": ["Recall()"], "data": [["u", "b"]]},
    {"metrics": ["Recall()"], "data": [["u", "b", "bad"]]},
])
def test_evaluate_invalid_schema(client, body):
    assert client.post("/evaluate", json=body).status_code == 422


@pytest.mark.parametrize("exclude_unknowns", [True, False])
def test_unknown_data_does_not_mutate_train_maps(client, exclude_unknowns):
    old_users = serving.train_set.uid_map.copy()
    old_items = serving.train_set.iid_map.copy()
    response = client.post("/evaluate", json={
        "metrics": ["Recall(k=2)"], "data": [["new-user", "new-item", 5]],
        "exclude_unknowns": exclude_unknowns,
    })
    assert response.status_code == 400
    assert serving.train_set.uid_map == old_users
    assert serving.train_set.iid_map == old_items
    assert client.get("/recommend", params={"uid": "u"}).status_code == 200


@pytest.mark.parametrize("unknown_row", [["missing", "b", 5], ["u", "missing", 5]])
def test_unknown_user_or_item_is_rejected_when_filtering_is_disabled(client, unknown_row):
    response = client.post("/evaluate", json={
        "metrics": ["Recall(k=2)"], "data": [unknown_row], "exclude_unknowns": False,
    })
    assert response.status_code == 400


def test_unknown_rows_are_filtered_without_losing_known_rows(client):
    response = client.post("/evaluate", json={
        "metrics": ["Recall(k=2)"],
        "data": [["u", "b", 5], ["missing", "b", 5], ["u", "missing", 5]],
        "exclude_unknowns": True,
    })
    assert response.status_code == 200
    assert response.json()["user_result"]["Recall@2"] == {"u": 1.0}


def test_no_feedback(client):
    assert client.post("/evaluate", json={"metrics": ["Recall()"]}).status_code == 400


def test_explicit_empty_data_does_not_use_stored_feedback(client):
    client.post("/feedback", params={"uid": "u", "iid": "b", "rating": 5})
    response = client.post("/evaluate", json={"metrics": ["Recall()"], "data": []})
    assert response.status_code == 400


def test_malformed_feedback_returns_client_error(client):
    client.post("/feedback", params={"uid": "u", "iid": "b"})
    with serving._feedback_path().open("a", encoding="utf-8", newline="") as file:
        csv.writer(file).writerow(["u", "c", "invalid-rating"])
    assert client.post("/evaluate", json={"metrics": ["Recall()"]}).status_code == 400


@pytest.mark.parametrize("rating", ["nan", "inf", "-inf"])
def test_nonfinite_feedback_is_rejected(client, rating):
    response = client.post("/feedback", params={"uid": "u", "iid": "b", "rating": rating})
    assert response.status_code == 422
    assert not serving._feedback_path().exists()


@pytest.mark.parametrize(
    "params",
    [{}, {"uid": "u"}, {"iid": "a"}, {"uid": "", "iid": "a"}, {"uid": "u", "iid": ""}],
)
def test_feedback_requires_complete_identifiers(client, params):
    assert client.post("/feedback", params=params).status_code == 422


def test_auc_without_negatives_returns_null(client):
    response = client.post("/evaluate", json={"metrics": ["AUC()"], "data": [["v", "a", 5]]})
    assert response.status_code == 200
    assert response.json() == {"result": {"AUC": None}, "user_result": {"AUC": {"v": None}}}


def test_no_positive_feedback_returns_null(client):
    with pytest.warns(RuntimeWarning, match="No users"):
        response = client.post("/evaluate", json={
            "metrics": ["Recall(k=2)"], "data": [["u", "b", 1]], "rating_threshold": 4,
        })
    assert response.status_code == 200
    assert response.json() == {"result": {"Recall@2": None}, "user_result": {"Recall@2": {}}}


def test_service_unavailable(client, monkeypatch):
    monkeypatch.setattr(serving, "model", None)
    assert client.get("/recommend", params={"uid": "u"}).status_code == 503
    assert client.post("/evaluate", json={"metrics": ["Recall()"]}).status_code == 503


def test_unfitted_model_returns_service_unavailable(client, monkeypatch):
    monkeypatch.setattr(serving.model, "_is_fitted", False)
    assert client.get("/recommend", params={"uid": "u"}).status_code == 503
    response = client.post("/evaluate", json={
        "metrics": ["Recall(k=1)"], "data": [["u", "b", 5]],
    })
    assert response.status_code == 503


@pytest.mark.parametrize("missing_state", ["_is_fitted", "_train_set"])
def test_unready_model_is_rejected_even_without_positive_data(client, monkeypatch, missing_state):
    monkeypatch.setattr(serving.model, missing_state, False if missing_state == "_is_fitted" else None)
    response = client.post("/evaluate", json={
        "metrics": ["Recall(k=1)"], "data": [["u", "b", 1]], "rating_threshold": 4,
    })
    assert response.status_code == 503


def test_missing_evaluation_training_set_returns_503(client, monkeypatch):
    monkeypatch.setattr(serving, "train_set", None)
    assert client.post("/evaluate", json={
        "metrics": ["Recall(k=1)"], "data": [["u", "b", 5]],
    }).status_code == 503


@pytest.mark.parametrize("endpoint", ["/recommend", "/evaluate"])
def test_internal_mf_shape_error_returns_500(error_client, monkeypatch, caplog, endpoint):
    broken_model = MatrixFactorization(k_factors=1, n_epochs=1).fit(serving.train_set)
    broken_model._Q = np.zeros((serving.train_set.num_items, 2))
    monkeypatch.setattr(serving, "model", broken_model)
    if endpoint == "/recommend":
        response = error_client.get(endpoint, params={"uid": "u"})
    else:
        response = error_client.post(endpoint, json={
            "metrics": ["Recall(k=1)"], "data": [["u", "b", 5]],
        })
    assert response.status_code == 500
    assert response.json() == {"detail": "Internal server error."}
    assert any(record.exc_info and record.exc_info[0] is ValueError for record in caplog.records)


@pytest.mark.parametrize("error_type", [DataError, InvalidParameterError, RecommendationError])
def test_model_errors_during_evaluation_are_not_input_errors(error_client, monkeypatch, error_type):
    def fail_score(inner_uid):
        raise error_type("internal model failure")

    monkeypatch.setattr(serving.model, "_score_all_items", fail_score)
    response = error_client.post("/evaluate", json={
        "metrics": ["Recall(k=1)"], "data": [["u", "b", 5]],
    })
    assert response.status_code == 500
    assert response.json() == {"detail": "Internal server error."}


def test_late_model_not_fitted_error_returns_503(client, monkeypatch):
    def fail_score(inner_uid):
        raise ModelNotFittedError("Model became unavailable.")

    monkeypatch.setattr(serving.model, "_score_all_items", fail_score)
    assert client.post("/evaluate", json={
        "metrics": ["Recall(k=1)"], "data": [["u", "b", 5]],
    }).status_code == 503


@pytest.mark.parametrize("endpoint", ["/feedback", "/evaluate"])
def test_feedback_storage_failures_return_500(error_client, monkeypatch, endpoint, caplog):
    feedback_path = serving._feedback_path()
    feedback_path.parent.mkdir(parents=True, exist_ok=True)
    feedback_path.write_text("u,b,5\n", encoding="utf-8")
    original_open = Path.open

    def denied_open(path, *args, **kwargs):
        if path == feedback_path:
            raise PermissionError("private filesystem path")
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", denied_open)
    if endpoint == "/feedback":
        response = error_client.post(endpoint, params={"uid": "u", "iid": "b", "rating": 5})
    else:
        response = error_client.post(endpoint, json={"metrics": ["Recall(k=1)"]})
    assert response.status_code == 500
    assert response.json() == {"detail": "Internal server error."}
    assert any(record.exc_info and record.exc_info[0] is PermissionError for record in caplog.records)


def test_missing_model_path(monkeypatch):
    monkeypatch.delenv("MODEL_PATH", raising=False)
    with pytest.raises(ValueError, match="MODEL_PATH"):
        serving.load_model()


def test_explicit_train_set(client, monkeypatch, tmp_path):
    path = tmp_path / "train.pkl"
    serving.train_set.save(path)
    monkeypatch.setenv("TRAIN_SET", str(path))
    serving.load_model()
    assert serving.train_set.uid_map == serving.model.train_set.uid_map


def test_mismatched_train_set_rejected(client, monkeypatch, tmp_path):
    path = tmp_path / "train.pkl"
    Dataset.from_uir([("other", "item", 5)]).save(path)
    monkeypatch.setenv("TRAIN_SET", str(path))
    previous_model = serving.model
    with pytest.raises(ValueError, match="mappings"):
        serving.load_model()
    assert serving.model is previous_model


@pytest.mark.parametrize("model_class, kwargs", [
    (UserKNNRecommender, {"k_neighbors": 1}),
    (MatrixFactorization, {"k_factors": 1, "n_epochs": 1}),
    (GlobalAvgRecommender, {}),
])
def test_other_custom_models(tmp_path, monkeypatch, model_class, kwargs):
    train = Dataset.from_uir([("u", "a", 5), ("v", "b", 5), ("v", "c", 4)])
    path = model_class(**kwargs).fit(train).save(str(tmp_path))
    monkeypatch.setenv("MODEL_PATH", path)
    monkeypatch.delenv("TRAIN_SET", raising=False)
    with TestClient(serving.app) as client:
        assert client.get("/recommend", params={"uid": "u", "remove_seen": True}).status_code == 200
        assert client.post("/evaluate", json={
            "metrics": ["Recall(k=2)"], "data": [["u", "b", 5]],
        }).status_code == 200
    assert serving.model is None
    assert serving.train_set is None


def test_evaluate_supports_precision_and_rating_metrics(client):
    response = client.post("/evaluate", json={
        "metrics": ["Precision(k=2)", "MAE()", "MSE()", "RMSE()"],
        "data": [["u", "b", 5]],
        "exclude_unknowns": True,
    })
    assert response.status_code == 200
    result = response.json()["result"]
    assert set(result) == {"Precision@2", "MAE", "MSE", "RMSE"}
    assert all(score is not None for score in result.values())


def test_feedback_updates_live_seen_and_partial_fit_and_retrain(client):
    # Submitting feedback for item 'b' immediately hides 'b' when remove_seen=True
    fb = client.post("/feedback", params={"uid": "u", "iid": "b", "rating": 5.0, "basket_id": "bk1"})
    assert fb.status_code == 200
    body = fb.json()
    assert body["partial_fit_applied"] is True
    assert body["data"]["basket_id"] == "bk1"

    recs = client.get("/recommend", params={"uid": "u", "remove_seen": True})
    assert recs.status_code == 200
    assert {item for item, _ in recs.json()["recommendations"]} == {"c"}

    # Submitting feedback for a brand-new user and brand-new item skips partial_fit until retrain
    fb_new = client.post("/feedback", params={"uid": "new_user", "iid": "new_item", "rating": 5.0})
    assert fb_new.status_code == 200
    assert fb_new.json()["partial_fit_applied"] is False

    retrain_res = client.post("/retrain")
    assert retrain_res.status_code == 200
    assert retrain_res.json()["num_users"] == 3
    assert retrain_res.json()["num_items"] == 4

    recs_new = client.get("/recommend", params={"uid": "new_user", "k": 2, "remove_seen": True})
    assert recs_new.status_code == 200
    assert all(item != "new_item" for item, _ in recs_new.json()["recommendations"])


def test_recommend_within_basket_and_next_item_endpoints(tmp_path, monkeypatch):
    # 1. BasketItemKNN -> /recommend/within-basket
    basket_ds = BasketDataset.build([
        ("u1", "b1", "a", 10), ("u1", "b1", "b", 10),
        ("u2", "b1", "a", 10), ("u2", "b1", "b", 10),
        ("u3", "b1", "c", 10), ("u3", "b1", "d", 10),
    ], fmt="UBIT")
    knn_path = BasketItemKNN().fit(basket_ds).save(str(tmp_path / "basket_knn"))
    monkeypatch.setenv("MODEL_PATH", knn_path)
    monkeypatch.setenv("FEEDBACK_PATH", str(tmp_path / "fb1.csv"))
    with TestClient(serving.app) as test_client:
        res = test_client.post("/recommend/within-basket", json={"current_basket": ["a"], "k": 2})
        assert res.status_code == 200
        recs = res.json()["recommendations"]
        assert recs[0][0] == "b"
        assert all(item != "a" for item, _ in recs)

    # 2. UPCF -> basket-aware /recommend
    upcf_path = UPCF(recency=2, popularity_weight=0.8).fit(basket_ds).save(str(tmp_path / "upcf"))
    monkeypatch.setenv("MODEL_PATH", upcf_path)
    with TestClient(serving.app) as test_client:
        res = test_client.get("/recommend", params={"uid": "u1", "k": 2, "remove_seen": False})
        assert res.status_code == 200
        assert len(res.json()["recommendations"]) == 2

    # 3. FPMC -> /recommend/next-item
    uirt_ds = Dataset.from_uirt([
        ("u1", "a", 1.0, 10), ("u1", "b", 1.0, 20), ("u1", "c", 1.0, 30),
        ("u2", "a", 1.0, 10), ("u2", "b", 1.0, 20), ("u2", "d", 1.0, 30),
    ])
    fpmc_path = FPMC(k_factors=4, n_epochs=5, random_state=42).fit(uirt_ds).save(str(tmp_path / "fpmc"))
    monkeypatch.setenv("MODEL_PATH", fpmc_path)
    with TestClient(serving.app) as test_client:
        res = test_client.post("/recommend/next-item", json={"uid": "u1", "recent_items": ["a"], "k": 2})
        assert res.status_code == 200
        recs = res.json()["recommendations"]
        assert len(recs) == 2
        assert all(item != "a" for item, _ in recs)


def test_cold_start_fallback_and_retrain_persist_and_basket_retrain(tmp_path, monkeypatch):
    # 1. Cold-start fallback_popular + persist=True on /retrain
    ds = Dataset.from_uir([("u1", "a", 5.0), ("u2", "a", 4.0), ("u2", "b", 3.0)])
    model_path = PopularityRecommender().fit(ds).save(str(tmp_path / "pop_model"))
    fb_path = tmp_path / "fb_persist.csv"
    monkeypatch.setenv("MODEL_PATH", model_path)
    monkeypatch.setenv("FEEDBACK_PATH", str(fb_path))

    with TestClient(serving.app) as test_client:
        # Unknown user -> 404 by default, 200 with fallback_popular=true
        assert test_client.get("/recommend", params={"uid": "ghost"}).status_code == 404
        res = test_client.get("/recommend", params={"uid": "ghost", "k": 2, "fallback_popular": True})
        assert res.status_code == 200
        body = res.json()
        assert body["fallback"] is True
        assert body["recommendations"][0][0] == "a"

        # Add feedback for new user + retrain with persist=True
        assert test_client.post("/feedback", params={"uid": "ghost", "iid": "z", "rating": 5.0}).status_code == 200
        rt = test_client.post("/retrain", params={"persist": True})
        assert rt.status_code == 200
        assert rt.json()["persisted"] is True
        assert rt.json()["num_users"] == 3

    # Reload from persisted MODEL_PATH -> ghost is now a known user without fallback
    with TestClient(serving.app) as reloaded_client:
        res2 = reloaded_client.get("/recommend", params={"uid": "ghost", "k": 2})
        assert res2.status_code == 200
        assert "fallback" not in res2.json()

    # 2. BasketDataset retrain preserves basket structure for UPCF
    basket_ds = BasketDataset.build([
        ("u1", "b1", "a", 10), ("u1", "b1", "b", 10),
        ("u2", "b1", "b", 10), ("u2", "b1", "c", 10),
    ], fmt="UBIT")
    upcf_path = UPCF(recency=2, popularity_weight=0.5).fit(basket_ds).save(str(tmp_path / "upcf_rt"))
    monkeypatch.setenv("MODEL_PATH", upcf_path)
    monkeypatch.setenv("FEEDBACK_PATH", str(tmp_path / "fb_upcf.csv"))
    with TestClient(serving.app) as basket_client:
        assert basket_client.post(
            "/feedback", params={"uid": "u3", "iid": "a", "rating": 1.0, "basket_id": "bk9"}
        ).status_code == 200
        rt_b = basket_client.post("/retrain")
        assert rt_b.status_code == 200
        assert rt_b.json()["num_users"] == 3
        assert isinstance(serving.train_set, BasketDataset)
        rec_u3 = basket_client.get("/recommend", params={"uid": "u3", "k": 2})
        assert rec_u3.status_code == 200
        assert len(rec_u3.json()["recommendations"]) == 2
