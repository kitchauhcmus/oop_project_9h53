"""Compare compiled training with the original NumPy SGD, including row views."""
import sys

import numpy as np
import pytest

from recsys.data import Dataset
from recsys.exceptions import InvalidParameterError
from recsys.models import MatrixFactorization
from recsys.models._mf_sgd import get_epoch_kernel, numpy_epoch


def original_parameters(dataset, factors, epochs, use_bias):
    """Reference copied from the pre-optimization training algorithm."""
    rng = np.random.default_rng(42)
    P = rng.normal(0, .1, (dataset.num_users, factors)).astype(np.float32)
    Q = rng.normal(0, .1, (dataset.num_items, factors)).astype(np.float32)
    ub, ib = np.zeros(dataset.num_users, np.float32), np.zeros(dataset.num_items, np.float32)
    users, items, ratings = dataset.uir_tuple
    ratings = ratings.astype(np.float32)
    mean = float(dataset.global_mean) if use_bias else 0.
    order = np.arange(len(ratings))
    for _ in range(epochs):
        rng.shuffle(order)
        for idx in order:
            u, i, r = users[idx], items[idx], ratings[idx]
            pu, qi = P[u], Q[i]
            error = r - (mean + ub[u] + ib[i] + np.dot(pu, qi))
            if use_bias:
                ub[u] += .01 * (error - .02 * ub[u])
                ib[i] += .01 * (error - .02 * ib[i])
            P[u] = pu + .01 * (error * qi - .02 * pu)
            Q[i] = qi + .01 * (error * pu - .02 * qi)
    return P, Q, ub, ib


@pytest.mark.parametrize('backend', ['numpy', 'numba'])
@pytest.mark.parametrize('use_bias', [True, False])
@pytest.mark.parametrize('factors,epochs', [(1, 1), (10, 25)])
def test_matches_original_sgd(backend, use_bias, factors, epochs):
    if backend == 'numba':
        pytest.importorskip('numba')
    dataset = Dataset.build([('a', 'x', 5.), ('a', 'y', 2.), ('b', 'x', 1.),
                             ('b', 'z', 4.), ('c', 'y', 3.), ('c', 'z', 5.)])
    expected = original_parameters(dataset, factors, epochs, use_bias)
    model = MatrixFactorization(k_factors=factors, n_epochs=epochs,
                                use_bias=use_bias, backend=backend).fit(dataset)
    assert model.training_backend == backend
    for actual, reference in zip((model._P, model._Q, model._u_bias, model._i_bias), expected):
        np.testing.assert_allclose(actual, reference, rtol=2e-6, atol=2e-7)
    # Repeated fitting also resets the shuffled order and initialization.
    previous = model.score(0).copy()
    model.fit(dataset)
    np.testing.assert_array_equal(model.score(0), previous)


def test_missing_numba_falls_back_only_for_auto(monkeypatch):
    monkeypatch.setitem(sys.modules, 'numba', None)
    kernel, name = get_epoch_kernel('auto')
    assert kernel is numpy_epoch and name == 'numpy'
    with pytest.raises(ImportError, match='requirements-performance'):
        get_epoch_kernel('numba')


@pytest.mark.parametrize('backend', ['gpu', None, [], True])
def test_rejects_invalid_backend(backend):
    with pytest.raises(InvalidParameterError, match='backend'):
        MatrixFactorization(backend=backend)


def test_refit_snapshot_without_backend_fields():
    model = MatrixFactorization(backend='numpy', n_epochs=1)
    del model._backend
    del model._training_backend
    assert model.training_backend is None
    model.fit(Dataset.build([('a', 'x', 5.)]))
    assert model.is_fitted
