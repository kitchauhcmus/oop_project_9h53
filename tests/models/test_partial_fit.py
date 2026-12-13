import numpy as np
import pytest

from recsys.data import BasketDataset, Dataset
from recsys.exceptions import InvalidParameterError, ModelNotFittedError, UnknownEntityError
from recsys.models import (
    BPR,
    BaseRecommender,
    BasketItemKNN,
    FPMC,
    GlobalAvgRecommender,
    MatrixFactorization,
    NMF,
    PopularityRecommender,
    UPCF,
    UserKNNRecommender,
)


class _MinimalDummyModel(BaseRecommender):
    def _fit_internal(self, train_set):
        self._n = train_set.num_items

    def _score_all_items(self, inner_uid):
        return np.zeros(self._n, dtype=np.float32)


@pytest.fixture
def sample_dataset():
    return Dataset.from_uir([
        ("u1", "i1", 5.0),
        ("u1", "i2", 3.0),
        ("u2", "i2", 4.0),
        ("u2", "i3", 2.0),
        ("u3", "i1", 4.0),
        ("u3", "i3", 5.0),
    ])


@pytest.fixture
def sample_basket_dataset():
    return BasketDataset.build([
        ("u1", "b1", "i1", 10),
        ("u1", "b1", "i2", 10),
        ("u2", "b1", "i2", 10),
        ("u2", "b1", "i3", 10),
        ("u3", "b1", "i1", 10),
        ("u3", "b1", "i3", 10),
    ], fmt="UBIT")


def test_partial_fit_global_avg(sample_dataset):
    model = GlobalAvgRecommender().fit(sample_dataset)
    before = model.predict("u1", "i3")
    model.partial_fit("u1", "i3", 1.0)
    assert model.predict("u1", "i3") < before


def test_partial_fit_popularity(sample_dataset):
    model = PopularityRecommender().fit(sample_dataset)
    before = model.predict("u1", "i3")
    model.partial_fit("u1", "i3", 5.0)
    model.partial_fit("u2", "i3", 5.0)
    assert model.predict("u1", "i3") == pytest.approx(1.0)
    assert model.predict("u1", "i1") < before


@pytest.mark.parametrize(
    "model_factory",
    [
        lambda: UserKNNRecommender(k_neighbors=2),
        lambda: MatrixFactorization(k_factors=4, n_epochs=5, random_state=42),
        lambda: NMF(k_factors=4, n_epochs=5, random_state=42),
        lambda: NMF(k_factors=4, n_epochs=5, use_bias=True, random_state=42),
        lambda: BPR(k_factors=4, n_epochs=5, random_state=42),
        lambda: FPMC(k_factors=4, n_epochs=5, random_state=42),
    ],
)
def test_partial_fit_updates_scores_and_stays_finite(sample_dataset, model_factory):
    model = model_factory().fit(sample_dataset)
    before = model.score(0).copy()
    model.partial_fit("u1", "i3", 5.0)
    after = model.score(0)
    assert np.isfinite(after).all()
    assert not np.allclose(before, after)


def test_partial_fit_basket_models(sample_basket_dataset):
    upcf = UPCF(recency=2, popularity_weight=0.5).fit(sample_basket_dataset)
    u_before = upcf._U.toarray().copy()
    upcf.partial_fit("u1", "i3", 1.0)
    assert np.isfinite(upcf.score(0)).all()
    assert upcf._U.toarray()[0, 2] > u_before[0, 2]

    bknn = BasketItemKNN().fit(sample_basket_dataset)
    s_before = bknn._S.toarray().copy()
    bknn.partial_fit("u1", "i3", 1.0)
    assert np.isfinite(bknn.score(0)).all()
    assert bknn._S.toarray()[2, 0] > s_before[2, 0]


def test_partial_fit_errors(sample_dataset):
    with pytest.raises(ModelNotFittedError):
        PopularityRecommender().partial_fit("u1", "i1", 5.0)

    dummy = _MinimalDummyModel(name="Dummy").fit(sample_dataset)
    with pytest.raises(NotImplementedError):
        dummy.partial_fit("u1", "i1", 5.0)

    nmf = NMF(k_factors=2, n_epochs=2, random_state=42).fit(sample_dataset)
    with pytest.raises(InvalidParameterError):
        nmf.partial_fit("u1", "i1", -1.0)

    pop = PopularityRecommender().fit(sample_dataset)
    with pytest.raises(UnknownEntityError):
        pop.partial_fit("u1", "unknown_item", 5.0)
    with pytest.raises(InvalidParameterError):
        pop.partial_fit("u1", "i1", float("nan"))
    with pytest.raises(InvalidParameterError):
        pop.partial_fit("u1", "i1", True)
