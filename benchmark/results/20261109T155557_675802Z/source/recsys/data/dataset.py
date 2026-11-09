"""Interaction Dataset compatible with the Cornac data API used by the team."""

import pickle
import math
import warnings
from collections import OrderedDict
from pathlib import Path

import numpy as np


class Dataset:
    """Store user-item-rating interactions with shared integer ID mappings.

    This implements the ``Dataset`` surface currently used by the team's
    evaluation methods, models, examples, and serving code.
    """

    def __init__(
        self, num_users, num_items, uid_map, iid_map, uir_tuple,
        timestamps=None, seed=None,
    ):
        self.num_users = int(num_users)
        self.num_items = int(num_items)
        self.uid_map = uid_map
        self.iid_map = iid_map
        self.uir_tuple = uir_tuple
        self.timestamps = timestamps
        self.seed = seed
        self.rng = np.random.mtrand._rand if seed is None else np.random.RandomState(seed)
        ratings = uir_tuple[2]
        self.num_ratings = int(len(ratings))
        self.max_rating = float(np.max(ratings))
        self.min_rating = float(np.min(ratings))
        self.global_mean = float(np.mean(ratings))
        self._csr_matrix = None
        self._csc_matrix = None

    @property
    def user_ids(self):
        return list(self.uid_map.keys())

    @property
    def item_ids(self):
        return list(self.iid_map.keys())

    @property
    def matrix(self):
        return self.csr_matrix

    @property
    def csr_matrix(self):
        if self._csr_matrix is None:
            from scipy.sparse import csr_matrix

            users, items, ratings = self.uir_tuple
            self._csr_matrix = csr_matrix(
                (ratings, (users, items)), shape=(self.num_users, self.num_items)
            )
        return self._csr_matrix

    @property
    def csc_matrix(self):
        if self._csc_matrix is None:
            from scipy.sparse import csc_matrix

            users, items, ratings = self.uir_tuple
            self._csc_matrix = csc_matrix(
                (ratings, (users, items)), shape=(self.num_users, self.num_items)
            )
        return self._csc_matrix

    @classmethod
    def build(
        cls, data, fmt="UIR", global_uid_map=None, global_iid_map=None,
        seed=None, exclude_unknowns=False,
    ):
        """Build a dataset from UIR/ UIRT rows, optionally reusing global maps."""
        fmt = fmt.upper()
        if fmt not in {"UIR", "UIRT"}:
            raise ValueError("fmt must be 'UIR' or 'UIRT'")
        uid_map = OrderedDict() if global_uid_map is None else global_uid_map
        iid_map = OrderedDict() if global_iid_map is None else global_iid_map
        users, items, ratings, timestamps, seen = [], [], [], [], set()
        duplicate_count = 0

        missing_ids = {"", "n/a", "na", "null", "none"}
        for index, row in enumerate(data):
            if len(row) < 3:
                raise ValueError(f"Interaction at index {index} must have at least 3 fields")
            uid, iid, rating = row[:3]
            if uid is None or (isinstance(uid, str) and uid.strip().lower() in missing_ids):
                raise ValueError(f"Interaction at index {index} has a missing user ID")
            if iid is None or (isinstance(iid, str) and iid.strip().lower() in missing_ids):
                raise ValueError(f"Interaction at index {index} has a missing item ID")
            try:
                rating = float(rating)
            except (TypeError, ValueError) as error:
                raise ValueError(f"Interaction at index {index} has an invalid rating") from error
            if not math.isfinite(rating):
                raise ValueError(f"Interaction at index {index} has a non-finite rating")
            timestamp = None
            if fmt == "UIRT":
                if len(row) < 4:
                    raise ValueError(f"UIRT interaction at index {index} has no timestamp")
                try:
                    timestamp = int(row[3])
                except (TypeError, ValueError) as error:
                    raise ValueError(f"Interaction at index {index} has an invalid timestamp") from error
            if exclude_unknowns and (uid not in uid_map or iid not in iid_map):
                continue
            pair = (uid, iid)
            if pair in seen:
                duplicate_count += 1
                continue
            seen.add(pair)
            users.append(uid_map.setdefault(uid, len(uid_map)))
            items.append(iid_map.setdefault(iid, len(iid_map)))
            ratings.append(rating)
            if fmt == "UIRT":
                timestamps.append(timestamp)

        if duplicate_count:
            warnings.warn(f"{duplicate_count} duplicate user-item interactions were removed")
        if not ratings:
            raise ValueError("data is empty after filtering")

        uir_tuple = (
            np.asarray(users, dtype=np.int64),
            np.asarray(items, dtype=np.int64),
            np.asarray(ratings, dtype=np.float64),
        )
        return cls(
            num_users=len(uid_map), num_items=len(iid_map), uid_map=uid_map,
            iid_map=iid_map, uir_tuple=uir_tuple,
            timestamps=np.asarray(timestamps, dtype=np.int64) if fmt == "UIRT" else None,
            seed=seed,
        )

    @classmethod
    def from_uir(cls, data, seed=None):
        return cls.build(data=data, fmt="UIR", seed=seed)

    @classmethod
    def from_uirt(cls, data, seed=None):
        return cls.build(data=data, fmt="UIRT", seed=seed)

    def to_inner_uid(self, raw_uid):
        return self.uid_map[raw_uid]

    def to_inner_iid(self, raw_iid):
        return self.iid_map[raw_iid]

    def to_raw_uid(self, inner_uid):
        return self.user_ids[inner_uid]

    def to_raw_iid(self, inner_iid):
        return self.item_ids[inner_iid]

    def get_seen_items(self, inner_uid):
        users, items, _ = self.uir_tuple
        return set(items[users == inner_uid].tolist())

    def reset(self):
        self.rng = np.random.mtrand._rand if self.seed is None else np.random.RandomState(self.seed)
        return self

    def uir_iter(self, batch_size=1, shuffle=False):
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        indices = np.arange(self.num_ratings)
        if shuffle:
            self.rng.shuffle(indices)
        users, items, ratings = self.uir_tuple
        for start in range(0, len(indices), batch_size):
            batch = indices[start:start + batch_size]
            yield users[batch], items[batch], ratings[batch]

    def save(self, fpath):
        path = Path(fpath)
        if path.parent != Path("."):
            path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as file:
            pickle.dump(self, file, protocol=pickle.HIGHEST_PROTOCOL)

    @staticmethod
    def load(fpath):
        with Path(fpath).open("rb") as file:
            dataset = pickle.load(file)
        dataset.load_from = str(fpath)
        return dataset
