import copy
from types import SimpleNamespace

import numpy as np
import pytest

from recsys.data import Dataset
from recsys.eval_methods import TimestampSplit
from recsys.exceptions import DataError, InvalidParameterError, ModelNotFittedError, UnknownEntityError
from recsys.metrics import NDCG
from recsys.models import (
    BPR,
    BasketItemKNN,
    BaseRecommender,
    FPMC,
    GlobalAvgRecommender,
    MatrixFactorization,
    NMF,
    PopularityRecommender,
    UPCF,
    UserKNNRecommender,
)


ALL_MODEL_CLASSES = [
    GlobalAvgRecommender,
    PopularityRecommender,
    UserKNNRecommender,
    MatrixFactorization,
    NMF,
    BPR,
    UPCF,
    FPMC,
    BasketItemKNN,
]


def _dataset_a():
    return Dataset.from_uir(
        [
            ("u1", "m1", 5.0),
            ("u1", "m2", 4.0),
            ("u2", "m1", 4.5),
            ("u2", "m3", 3.0),
            ("u3", "m2", 5.0),
            ("u3", "m3", 4.0),
            ("u4", "m1", 5.0),
            ("u4", "m4", 4.5),
        ],
        seed=42,
    )


def _dataset_b_rows():
    rng = np.random.default_rng(123)
    pairs = set()
    rows = []
    item_probs = 1.0 / (np.arange(1, 501) ** 1.2)
    item_probs /= item_probs.sum()
    for t in range(5000):
        u = int(rng.integers(0, 200))
        i = int(rng.choice(500, p=item_probs))
        if (u, i) in pairs:
            continue
        pairs.add((u, i))
        r = float(rng.choice([1, 2, 3, 4, 5], p=[0.06, 0.11, 0.27, 0.35, 0.21]))
        rows.append((f"u{u}", f"i{i}", r, t))
    return rows


@pytest.mark.parametrize("model_cls", ALL_MODEL_CLASSES)
@pytest.mark.parametrize("bad_name", ["", "  ", None, 123, ".", "..", "../x", "a/b", "a\\b"])
def test_all_models_reject_invalid_names(model_cls, bad_name):
    with pytest.raises(InvalidParameterError):
        model_cls(name=bad_name)


@pytest.mark.parametrize("model_cls", ALL_MODEL_CLASSES)
def test_all_models_reject_invalid_verbose(model_cls):
    with pytest.raises(InvalidParameterError):
        model_cls(verbose="yes")


def test_mf_and_user_knn_validation_consistency():
    with pytest.raises(InvalidParameterError):
        MatrixFactorization(use_bias="no")
    with pytest.raises(InvalidParameterError):
        MatrixFactorization(random_state=True)
    with pytest.raises(InvalidParameterError):
        MatrixFactorization(batch_size=0)

    ds = _dataset_a()
    knn = UserKNNRecommender(k_neighbors=np.int64(3)).fit(ds)
    assert knn.k_neighbors == 3
    assert isinstance(knn.k_neighbors, int)


def test_recommend_argpartition_matches_argsort_when_distinct_and_handles_large_k():
    class DistinctScoreModel(BaseRecommender):
        def _fit_internal(self, train_set):
            self._scores = np.array([0.1, 0.9, 0.3, 0.7], dtype=np.float32)

        def _score_all_items(self, inner_uid):
            return self._scores

    ds = _dataset_a()
    model = DistinctScoreModel(name="Distinct").fit(ds)
    recs_2 = model.recommend("u1", top_k=2, remove_seen=True)
    assert recs_2 == [("m4", pytest.approx(0.7)), ("m3", pytest.approx(0.3))]

    recs_all = model.recommend("u1", top_k=10, remove_seen=False)
    assert [iid for iid, _ in recs_all] == ["m2", "m4", "m3", "m1"]


def test_save_does_not_call_deepcopy(tmp_path, monkeypatch):
    ds = _dataset_a()
    model = PopularityRecommender().fit(ds)

    def fail_deepcopy(obj, *args, **kwargs):
        raise AssertionError("copy.deepcopy must not be called by save()")

    monkeypatch.setattr(copy, "deepcopy", fail_deepcopy)
    saved_path = model.save(tmp_path / "weights")
    loaded = BaseRecommender.load(saved_path)
    np.testing.assert_allclose(loaded.score(0), model.score(0))


def test_fit_exposes_val_set_inside_fit_internal_and_clears_after():
    class SpyModel(BaseRecommender):
        def __init__(self):
            super().__init__(name="Spy")
            self.seen_val_set = None

        def _fit_internal(self, train_set):
            self.seen_val_set = self._val_set

        def _score_all_items(self, inner_uid):
            return np.zeros(self._train_set.num_items, dtype=np.float32)

    ds_train = _dataset_a()
    ds_val = Dataset.from_uir([("u1", "m3", 4.0)], seed=1)
    spy = SpyModel().fit(ds_train, ds_val)
    assert spy.seen_val_set is ds_val
    assert spy._val_set is None


@pytest.mark.parametrize(
    "factory",
    [
        lambda es=False: MatrixFactorization(k_factors=4, n_epochs=10, random_state=7, early_stopping=es, patience=2),
        lambda es=False: NMF(k_factors=4, n_epochs=10, random_state=7, early_stopping=es, patience=2),
        lambda es=False: BPR(k_factors=4, n_epochs=10, random_state=7, early_stopping=es, patience=2),
    ],
)
def test_early_stopping_behavior_and_validation(factory):
    ds_train = _dataset_a()
    ds_val = Dataset.from_uir([("u1", "m3", 5.0), ("u2", "m2", 4.0)], seed=1)

    m_no_val = factory(False).fit(ds_train)
    m_with_val_off = factory(False).fit(ds_train, ds_val)
    np.testing.assert_array_equal(m_no_val.score(0), m_with_val_off.score(0))

    m_es = factory(True).fit(ds_train, ds_val)
    assert m_es._best_epoch is not None
    assert 1 <= m_es._best_epoch <= m_es._n_epochs

    with pytest.warns(RuntimeWarning, match="no validation data"):
        m_warn = factory(True).fit(ds_train, None)
    assert m_warn._best_epoch is None


@pytest.mark.parametrize(
    "model_cls",
    [MatrixFactorization, NMF, BPR],
)
@pytest.mark.parametrize(
    "bad_kwargs",
    [
        {"early_stopping": "yes"},
        {"patience": 0},
        {"patience": True},
        {"min_delta": -0.1},
        {"min_delta": np.nan},
    ],
)
def test_invalid_early_stopping_params(model_cls, bad_kwargs):
    with pytest.raises(InvalidParameterError):
        model_cls(**bad_kwargs)


def test_mf_minibatch_trains_and_beats_global_avg_rmse():
    ds = _dataset_a()
    u, i, r = ds.uir_tuple

    gavg = GlobalAvgRecommender().fit(ds)
    gavg_preds = np.array([gavg.score(int(uu), int(ii)) for uu, ii in zip(u, i)])
    gavg_rmse = float(np.sqrt(np.mean((r - gavg_preds) ** 2)))

    mf = MatrixFactorization(
        k_factors=4,
        learning_rate=0.05,
        reg=0.01,
        n_epochs=30,
        batch_size=64,
        random_state=42,
    ).fit(ds)
    mf_preds = np.array([mf.score(int(uu), int(ii)) for uu, ii in zip(u, i)])
    assert np.isfinite(mf_preds).all()
    mf_rmse = float(np.sqrt(np.mean((r - mf_preds) ** 2)))
    assert mf_rmse < gavg_rmse


def test_nmf_biased_improves_top10_support_and_ndcg_on_dataset_b():
    rows = _dataset_b_rows()
    ts = TimestampSplit(data=rows, test_size=0.2, val_size=0.1, fmt="UIRT", rating_threshold=4.0, seed=123)

    legacy = NMF(k_factors=10, n_epochs=20, reg=0.02, random_state=123, use_bias=False)
    biased = NMF(k_factors=10, n_epochs=20, reg=0.02, random_state=123, use_bias=True, bias_reg=10.0)

    legacy_res, _ = ts.evaluate(legacy, [NDCG(k=10)], show_validation=False)
    biased_res, _ = ts.evaluate(biased, [NDCG(k=10)], show_validation=False)

    assert np.all(biased._P >= 0.0)
    assert np.all(biased._Q >= 0.0)

    R = legacy.train_set.csr_matrix
    item_support = np.asarray(R.getnnz(axis=0)).ravel()
    legacy_sup = []
    biased_sup = []
    for u in range(20):
        l_top = np.argsort(legacy.score(u))[::-1][:10]
        b_top = np.argsort(biased.score(u))[::-1][:10]
        legacy_sup.append(float(np.mean(item_support[l_top])))
        biased_sup.append(float(np.mean(item_support[b_top])))

    assert np.mean(biased_sup) > np.mean(legacy_sup)
    assert biased_res.metric_avg_results["NDCG@10"] >= legacy_res.metric_avg_results["NDCG@10"] + 0.007


@pytest.mark.parametrize("factory", [UPCF, FPMC, BasketItemKNN])
def test_new_models_not_fitted_unknown_user_and_refit_lockout(factory, monkeypatch):
    ds = _dataset_a()
    model = factory()
    with pytest.raises(ModelNotFittedError):
        model.score(0)
    with pytest.raises(ModelNotFittedError):
        model.recommend("u1", top_k=2)

    model.fit(ds)
    with pytest.raises(UnknownEntityError):
        model.recommend("unknown_user", top_k=2)

    original_fit = model._fit_internal

    def fail_fit(data):
        original_fit(data)
        raise DataError("refit failed")

    monkeypatch.setattr(model, "_fit_internal", fail_fit)
    with pytest.raises(DataError, match="refit failed"):
        model.fit(ds)
    assert model.is_fitted is False
    with pytest.raises(ModelNotFittedError):
        model.score(0)
    with pytest.raises(ModelNotFittedError):
        model.recommend("u1", top_k=2)

    monkeypatch.setattr(model, "_fit_internal", original_fit)
    model.fit(ds)
    assert model.is_fitted is True
    assert np.isfinite(model.score(0)).all()


def test_nmf_rejects_invalid_bias_params():
    with pytest.raises(InvalidParameterError):
        NMF(use_bias="yes")
    with pytest.raises(InvalidParameterError):
        NMF(bias_reg=-1.0)
    with pytest.raises(InvalidParameterError):
        NMF(bias_reg=np.nan)
