from collections import OrderedDict

import numpy as np
import pytest

from recsys.data import Dataset


INVALID_CASES = [
    "na_rating",
    "missing_user",
    "missing_item",
    "na_user",
    "na_item",
    "na_timestamp",
    "nan_rating",
    "positive_infinity",
    "negative_infinity",
]


def test_build_uir_maps_ids_statistics_and_sparse_matrices():
    dataset = Dataset.from_uir([
        ("u2", "i2", 2.0),
        ("u1", "i1", 4.0),
        ("u2", "i1", 5.0),
    ], seed=7)

    assert dataset.num_users == 2
    assert dataset.num_items == 2
    assert dataset.num_ratings == 3
    assert dataset.user_ids == ["u2", "u1"]
    assert dataset.item_ids == ["i2", "i1"]
    assert dataset.min_rating == 2.0
    assert dataset.max_rating == 5.0
    assert dataset.global_mean == pytest.approx(11 / 3)
    np.testing.assert_array_equal(dataset.uir_tuple[0], [0, 1, 0])
    np.testing.assert_array_equal(dataset.uir_tuple[1], [0, 1, 1])
    np.testing.assert_array_equal(dataset.uir_tuple[2], [2.0, 4.0, 5.0])
    np.testing.assert_array_equal(dataset.csr_matrix.toarray(), [[2.0, 5.0], [0.0, 4.0]])
    np.testing.assert_array_equal(dataset.csc_matrix.toarray(), dataset.csr_matrix.toarray())
    assert dataset.matrix is dataset.csr_matrix


def test_id_conversion_and_seen_items():
    dataset = Dataset.from_uir([("u", "a", 5), ("u", "b", 4), ("v", "b", 3)])

    assert dataset.to_inner_uid("u") == 0
    assert dataset.to_inner_iid("b") == 1
    assert dataset.to_raw_uid(1) == "v"
    assert dataset.to_raw_iid(0) == "a"
    assert dataset.get_seen_items(0) == {0, 1}
    with pytest.raises(KeyError):
        dataset.to_inner_uid("missing")
    with pytest.raises(IndexError):
        dataset.to_raw_iid(10)


def test_uirt_preserves_timestamps():
    dataset = Dataset.from_uirt([("u", "a", 5, 100), ("v", "b", 3, 200)])
    np.testing.assert_array_equal(dataset.timestamps, [100, 200])


def test_duplicate_pairs_keep_first_interaction():
    with pytest.warns(UserWarning, match="1 duplicate"):
        dataset = Dataset.from_uir([("u", "a", 5), ("u", "a", 1)])
    assert dataset.num_ratings == 1
    assert dataset.uir_tuple[2].tolist() == [5.0]


def test_shared_maps_and_unknown_filtering_do_not_add_ids():
    users = OrderedDict([("known", 0)])
    items = OrderedDict([("item", 0)])
    dataset = Dataset.build(
        [("known", "item", 5), ("new", "item", 4), ("known", "new", 3)],
        global_uid_map=users,
        global_iid_map=items,
        exclude_unknowns=True,
    )
    assert dataset.num_ratings == 1
    assert users == OrderedDict([("known", 0)])
    assert items == OrderedDict([("item", 0)])


@pytest.mark.parametrize("fmt", ["", "UI", "INVALID"])
def test_invalid_format_is_rejected(fmt):
    with pytest.raises(ValueError, match="fmt"):
        Dataset.build([("u", "i", 1)], fmt=fmt)


def test_invalid_or_empty_interactions_are_rejected():
    with pytest.raises(ValueError, match="at least 3"):
        Dataset.from_uir([("u", "i")])
    with pytest.raises(ValueError):
        Dataset.from_uir([("u", "i", "not-a-rating")])
    with pytest.raises(ValueError, match="timestamp"):
        Dataset.from_uirt([("u", "i", 1)])
    with pytest.raises(ValueError, match="empty"):
        Dataset.from_uir([])


@pytest.mark.parametrize("case", INVALID_CASES)
def test_invalid_fixture_rows_cannot_build_dataset(case, invalid_interaction_rows):
    row = invalid_interaction_rows[case]
    interaction = (row["userId"], row["movieId"], row["rating"], row["timestamp"])
    with pytest.raises(ValueError):
        Dataset.from_uirt([interaction])


def test_iteration_batches_and_seeded_shuffle_are_reproducible():
    rows = [(f"u{index}", f"i{index}", index) for index in range(5)]
    dataset = Dataset.from_uir(rows, seed=123)
    batches = list(dataset.uir_iter(batch_size=2))
    assert [len(batch[0]) for batch in batches] == [2, 2, 1]
    np.testing.assert_array_equal(np.concatenate([batch[2] for batch in batches]), range(5))

    first = np.concatenate([batch[0] for batch in dataset.reset().uir_iter(2, shuffle=True)])
    second = np.concatenate([batch[0] for batch in dataset.reset().uir_iter(2, shuffle=True)])
    np.testing.assert_array_equal(first, second)
    with pytest.raises(ValueError, match="positive"):
        list(dataset.uir_iter(batch_size=0))


def test_save_and_load_round_trip(tmp_path):
    dataset = Dataset.from_uirt([("u", "a", 5, 123)], seed=9)
    path = tmp_path / "nested" / "dataset.pkl"
    dataset.save(path)

    loaded = Dataset.load(path)
    assert loaded.uid_map == dataset.uid_map
    assert loaded.iid_map == dataset.iid_map
    assert loaded.seed == 9
    assert loaded.load_from == str(path)
    for actual, expected in zip(loaded.uir_tuple, dataset.uir_tuple):
        np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(loaded.timestamps, dataset.timestamps)

