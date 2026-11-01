import numpy as np
import pytest

from recsys.utils import estimate_batches, get_rng, safe_indexing, validate_format


def test_safe_indexing_supports_sequences_and_arrays():
    assert safe_indexing(["a", "b", "c"], np.array([2, 0])) == ["c", "a"]
    array = np.array([[1, 2], [3, 4], [5, 6]])
    np.testing.assert_array_equal(safe_indexing(array, np.array([2, 0])), [[5, 6], [1, 2]])


def test_validate_format_returns_valid_value_and_rejects_invalid_value():
    assert validate_format("UIR", {"UIR", "UIRT"}) == "UIR"
    with pytest.raises(ValueError, match="not in valid formats"):
        validate_format("UI", {"UIR", "UIRT"})


@pytest.mark.parametrize("size, batch_size, expected", [(0, 3, 0), (1, 3, 1), (6, 3, 2), (7, 3, 3)])
def test_estimate_batches(size, batch_size, expected):
    assert estimate_batches(size, batch_size) == expected


@pytest.mark.parametrize("batch_size", [0, -1])
def test_estimate_batches_rejects_nonpositive_batch_size(batch_size):
    with pytest.raises(ValueError, match="positive"):
        estimate_batches(10, batch_size)


def test_get_rng_is_reproducible_and_accepts_existing_generator():
    first = get_rng(123)
    second = get_rng(np.int64(123))
    np.testing.assert_array_equal(first.randint(0, 100, 5), second.randint(0, 100, 5))
    existing = np.random.RandomState(1)
    assert get_rng(existing) is existing
    assert get_rng() is np.random.mtrand._rand


@pytest.mark.parametrize("seed", [1.5, "123", object()])
def test_get_rng_rejects_invalid_seed(seed):
    with pytest.raises(ValueError, match="cannot be used"):
        get_rng(seed)

