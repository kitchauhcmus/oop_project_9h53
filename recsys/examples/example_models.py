import cornac
from recsys.models import PopularityRecommender, UserKNNRecommender, MatrixFactorization

def run_example():
    # Dữ liệu mẫu (User, Item, Rating)
    uir_data = [
        ("u1", "m1", 5.0), ("u1", "m2", 4.0),
        ("u2", "m1", 4.5), ("u2", "m3", 3.0),
        ("u3", "m2", 5.0), ("u3", "m3", 4.0), ("u3", "m4", 4.5),
        ("u4", "m1", 5.0), ("u4", "m4", 4.0),
    ]
    train_set = cornac.data.Dataset.from_uir(uir_data, seed=42)

    models = [
        PopularityRecommender(name="Popularity"),
        UserKNNRecommender(k_neighbors=2, name="UserKNN"),
        MatrixFactorization(k_factors=8, n_epochs=20, name="MatrixFactorization"),
    ]

    for model in models:
        model.fit(train_set)
        recs = model.recommend(raw_uid="u1", top_k=2, remove_seen=True)
        pred = model.predict(raw_uid="u1", raw_iid="m3")
        print(f"[{model.name}] Dự đoán (u1, m3) = {pred:.4f} | Top-2 Gợi ý cho u1: {recs}")

if __name__ == "__main__":
    run_example()