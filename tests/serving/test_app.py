import os
import pytest
from fastapi.testclient import TestClient
from cornac.data import Dataset, Reader
from cornac.models import BPR
from recsys.serving.app import app



@pytest.fixture(scope="module")
def load_model(tmp_path_factory):
    save_dir = tmp_path_factory.mktemp("saved_models")

    triplet_data = Reader().read("tests/data.txt")
    train_set = Dataset.from_uir(triplet_data)
    model = BPR(k=10, max_iter=100, learning_rate=0.01, lambda_reg=0.01, seed=123)
    model.fit(train_set)
    saved_path = model.save(save_dir=str(save_dir), save_trainset=True)
    return saved_path

@pytest.fixture(scope="module")
def client(load_model):
    os.environ["MODEL_PATH"] = load_model
    os.environ["MODEL_CLASS"] = "cornac.models.BPR"

    # Gọi hàm startup để load model vào app
    from app import load_model as startup_load_model

    startup_load_model()

    # Khởi tạo TestClient của FastAPI
    with TestClient(app) as test_client:
        yield test_client

# TEST CASES

# Test endpoint GET /recommend
def test_recommend(client):
    response = client.get("/recommend?uid=930&k=5")
    assert response.status_code == 200

    data = response.json()
    assert len(data["recommendations"]) == 5
    assert data["query"]["uid"] == "930"
    assert data["query"]["k"] == 5
    assert data["query"]["remove_seen"] == False


# Test thiếu tham số uid ở GET /recommend
def test_recommend_missing_uid(client):
    response = client.get("/recommend?k=5")
    # FastAPI tự động trả về 422 Unprocessable Entity khi thiếu Query param bắt buộc
    assert response.status_code == 422


# Test endpoint POST /feedback
def test_feedback(client):
    response = client.post("/feedback?uid=930&iid=795&rating=5")
    assert response.status_code == 200
    assert response.json()["message"] == "Feedback added"


# Test POST /feedback thiếu uid
def test_feedback_missing_uid(client):
    response = client.post("/feedback?iid=795&rating=5")
    assert response.status_code == 422


# Test endpoint POST /evaluate
def test_evaluate_json(client):
    json_data = {"metrics": ["RMSE()", "Recall(k=5)"]}
    response = client.post("/evaluate", json=json_data)

    assert response.status_code == 200
    data = response.json()
    assert "RMSE" in data["result"]
    assert "Recall@5" in data["result"]
    assert "RMSE" in data["user_result"]


# Test phương thức HTTP không hợp lệ (GET thay vì POST)
def test_evaluate_incorrect_method(client):
    response = client.get("/evaluate")
    assert response.status_code == 405


# Test body JSON không đúng cấu trúc/thiếu metrics
def test_evaluate_missing_metrics(client):
    json_data = {}
    response = client.post("/evaluate", json=json_data)
    assert response.status_code == 422


# Test evaluate truyền danh sách dữ liệu tùy chỉnh
def test_evaluate_use_data(client):
    json_data = {
        "metrics": ["RMSE()", "Recall(k=5)"],
        "data": [["930", "795", 5.0], ["195", "795", 3.0]],
    }
    response = client.post("/evaluate", json=json_data)
    assert response.status_code == 200
    assert "RMSE" in response.json()["result"]
