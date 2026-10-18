import pytest
import numpy as np
import cornac
from recsys.models import (
    PopularityRecommender,
    UserKNNRecommender,
    MatrixFactorization
)
from recsys.exceptions import (
    DataError,
    InvalidParameterError,
    ModelNotFittedError,
    UnknownEntityError
)

@pytest.fixture
def cornac_train_set():
    uir_data = [
        ("u1", "m1", 5.0), ("u1", "m2", 4.0),
        ("u2", "m1", 4.5), ("u2", "m3", 3.0),
        ("u3", "m2", 5.0), ("u3", "m3", 4.0),
        ("u4", "m1", 5.0), ("u4", "m4", 4.5),
    ]
    return cornac.data.Dataset.from_uir(uir_data, seed=42)

def test_models_fit_and_recommend(cornac_train_set):
    for model in [
        PopularityRecommender(),
        UserKNNRecommender(k_neighbors=2),
        MatrixFactorization(k_factors=4, n_epochs=10)
    ]:
        model.fit(cornac_train_set)
        assert model.is_fitted is True
        recs = model.recommend("u1", top_k=2, remove_seen=True)
        rec_ids = {iid for iid, _ in recs}
        # u1 đã xem m1, m2 -> chỉ được gợi ý m3, m4
        assert "m1" not in rec_ids and "m2" not in rec_ids
        assert rec_ids.issubset({"m3", "m4"})

def test_cornac_compatible_score_and_rank(cornac_train_set):
    mf = MatrixFactorization(k_factors=4, n_epochs=10).fit(cornac_train_set)
    scores = mf.score(user_idx=0)
    assert len(scores) == cornac_train_set.num_items
    single_score = mf.score(user_idx=0, item_idx=1)
    assert np.isclose(scores[1], single_score)

    ranked_items, _ = mf.rank(user_idx=0)
    assert len(ranked_items) == cornac_train_set.num_items

def test_request_before_training_raises_error():
    for model in [PopularityRecommender(), UserKNNRecommender(), MatrixFactorization()]:
        with pytest.raises(ModelNotFittedError):
            model.recommend("u1", top_k=2)
        with pytest.raises(ModelNotFittedError):
            model.score(0)

def test_invalid_hyperparameters():
    with pytest.raises(InvalidParameterError):
        MatrixFactorization(k_factors=0)
    with pytest.raises(InvalidParameterError):
        MatrixFactorization(learning_rate=-0.01)
    with pytest.raises(InvalidParameterError):
        MatrixFactorization(reg=-1.0)
    with pytest.raises(InvalidParameterError):
        MatrixFactorization(n_epochs=0)
    with pytest.raises(InvalidParameterError):
        UserKNNRecommender(k_neighbors=0)

def test_invalid_recommend_top_k(cornac_train_set):
    pop = PopularityRecommender().fit(cornac_train_set)
    with pytest.raises(InvalidParameterError):
        pop.recommend("u1", top_k=0)
    with pytest.raises(InvalidParameterError):
        pop.recommend("u1", top_k=-5)

def test_unknown_user_and_item_raises_error(cornac_train_set):
    mf = MatrixFactorization(k_factors=4, n_epochs=5).fit(cornac_train_set)
    with pytest.raises(UnknownEntityError):
        mf.recommend("unknown_user_999", top_k=2)
    with pytest.raises(UnknownEntityError):
        mf.predict("u1", "unknown_movie_999")
    with pytest.raises(UnknownEntityError):
        mf.score(user_idx=999)

def test_fit_with_none_raises_data_error():
    mf = MatrixFactorization()
    with pytest.raises(DataError):
        mf.fit(None)
