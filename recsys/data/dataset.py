"""Interaction Dataset compatible with the Cornac data API used by the team."""

import math
import pickle
import warnings
from collections import OrderedDict, defaultdict
from pathlib import Path

import numpy as np

_MISSING_IDS = {"", "n/a", "na", "null", "none"}


def _validate_id(value, index, label):
    if value is None or (isinstance(value, str) and value.strip().lower() in _MISSING_IDS):
        raise ValueError(f"Interaction at index {index} has a missing {label} ID")
    return value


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
        self._user_ids = tuple(uid_map.keys())
        self._item_ids = tuple(iid_map.keys())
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
        self._sequences = None

    def __setstate__(self, state):
        self.__dict__.update(state)
        if "_user_ids" not in self.__dict__:
            self._user_ids = tuple(self.uid_map.keys())
        if "_item_ids" not in self.__dict__:
            self._item_ids = tuple(self.iid_map.keys())
        if "_sequences" not in self.__dict__:
            self._sequences = None

    @property
    def user_ids(self):
        return list(self._user_ids)

    @property
    def item_ids(self):
        return list(self._item_ids)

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

    @property
    def sequences(self):
        """Per-user chronologically ordered inner item IDs derived from ``timestamps``."""
        if self.timestamps is None:
            raise ValueError(
                "Dataset.sequences requires timestamps; build the dataset with fmt='UIRT'"
            )
        if self._sequences is None:
            users, items, _ = self.uir_tuple
            grouped = defaultdict(list)
            for pos, (u, i, ts) in enumerate(
                zip(users.tolist(), items.tolist(), self.timestamps.tolist())
            ):
                grouped[u].append((ts, pos, i))
            self._sequences = {
                u: tuple(item for _, _, item in sorted(entries, key=lambda entry: (entry[0], entry[1])))
                for u, entries in grouped.items()
            }
        return self._sequences

    @classmethod
    def build(
        cls, data, fmt="UIR", global_uid_map=None, global_iid_map=None,
        seed=None, exclude_unknowns=False,
    ):
        """Build a dataset from UIR/UIRT rows, optionally reusing global maps."""
        fmt = fmt.upper()
        if fmt not in {"UIR", "UIRT"}:
            raise ValueError("fmt must be 'UIR' or 'UIRT'")
        uid_map = OrderedDict() if global_uid_map is None else global_uid_map
        iid_map = OrderedDict() if global_iid_map is None else global_iid_map
        users, items, ratings, timestamps, seen = [], [], [], [], set()
        duplicate_count = 0

        for index, row in enumerate(data):
            if len(row) < 3:
                raise ValueError(f"Interaction at index {index} must have at least 3 fields")
            uid, iid, rating = row[:3]
            _validate_id(uid, index, "user")
            _validate_id(iid, index, "item")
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
        return self._user_ids[inner_uid]

    def to_raw_iid(self, inner_iid):
        return self._item_ids[inner_iid]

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


class BasketDataset(Dataset):
    """First-class basket interaction dataset supporting ``UBI``, ``UBIT``, and ``UBITJson``."""

    def __init__(
        self,
        num_users,
        num_items,
        uid_map,
        iid_map,
        uir_tuple,
        baskets,
        extra_data=None,
        basket_timestamps=None,
        timestamps=None,
        seed=None,
    ):
        super().__init__(
            num_users=num_users,
            num_items=num_items,
            uid_map=uid_map,
            iid_map=iid_map,
            uir_tuple=uir_tuple,
            timestamps=timestamps,
            seed=seed,
        )
        self.baskets = baskets
        self.extra_data = extra_data
        self.basket_timestamps = basket_timestamps

    @classmethod
    def build(
        cls,
        data,
        fmt="UBI",
        global_uid_map=None,
        global_iid_map=None,
        seed=None,
        exclude_unknowns=False,
    ):
        """Build a ``BasketDataset`` from ``UBI``, ``UBIT``, or ``UBITJson`` rows."""
        if not isinstance(fmt, str):
            raise ValueError("fmt must be 'UBI', 'UBIT', or 'UBITJson'")
        fmt_key = fmt.upper()
        min_fields = {"UBI": 3, "UBIT": 4, "UBITJSON": 5}.get(fmt_key)
        if min_fields is None:
            raise ValueError("fmt must be 'UBI', 'UBIT', or 'UBITJson'")

        uid_map = OrderedDict() if global_uid_map is None else global_uid_map
        iid_map = OrderedDict() if global_iid_map is None else global_iid_map

        grouped = defaultdict(dict)
        for index, row in enumerate(data):
            if len(row) < min_fields:
                raise ValueError(
                    f"{fmt} interaction at index {index} must have at least {min_fields} fields"
                )
            uid, basket_id, iid = row[:3]
            _validate_id(uid, index, "user")
            _validate_id(basket_id, index, "basket")
            _validate_id(iid, index, "item")
            timestamp = 0
            if fmt_key in {"UBIT", "UBITJSON"}:
                try:
                    timestamp = int(row[3])
                except (TypeError, ValueError) as error:
                    raise ValueError(
                        f"Interaction at index {index} has an invalid timestamp"
                    ) from error
            extra = row[4] if fmt_key == "UBITJSON" else None

            if exclude_unknowns and (uid not in uid_map or iid not in iid_map):
                continue

            previous_time, basket_items = grouped[uid].setdefault(basket_id, (timestamp, {}))
            if iid not in basket_items:
                basket_items[iid] = extra
            grouped[uid][basket_id] = (max(previous_time, timestamp), basket_items)

        if not grouped:
            raise ValueError("data is empty after filtering")

        baskets = {}
        extra_data = {} if fmt_key == "UBITJSON" else None
        basket_timestamps = {} if fmt_key in {"UBIT", "UBITJSON"} else None
        users, items, ratings = [], [], []

        for uid, raw_baskets in grouped.items():
            inner_uid = uid_map.setdefault(uid, len(uid_map))
            ordered_baskets = list(raw_baskets.values())
            if fmt_key in {"UBIT", "UBITJSON"}:
                ordered_baskets.sort(key=lambda entry: entry[0])

            user_baskets = []
            user_extras = []
            user_timestamps = []
            seen_items = set()

            for ts, basket_items in ordered_baskets:
                inner_basket = []
                inner_extras = []
                for iid, extra in basket_items.items():
                    inner_iid = iid_map.setdefault(iid, len(iid_map))
                    inner_basket.append(inner_iid)
                    if fmt_key == "UBITJSON":
                        inner_extras.append(extra)
                    if inner_iid not in seen_items:
                        seen_items.add(inner_iid)
                        users.append(inner_uid)
                        items.append(inner_iid)
                        ratings.append(1.0)
                user_baskets.append(tuple(inner_basket))
                if fmt_key == "UBITJSON":
                    user_extras.append(tuple(inner_extras))
                if fmt_key in {"UBIT", "UBITJSON"}:
                    user_timestamps.append(ts)

            baskets[inner_uid] = tuple(user_baskets)
            if extra_data is not None:
                extra_data[inner_uid] = tuple(user_extras)
            if basket_timestamps is not None:
                basket_timestamps[inner_uid] = tuple(user_timestamps)

        uir_tuple = (
            np.asarray(users, dtype=np.int64),
            np.asarray(items, dtype=np.int64),
            np.asarray(ratings, dtype=np.float64),
        )
        return cls(
            num_users=len(uid_map),
            num_items=len(iid_map),
            uid_map=uid_map,
            iid_map=iid_map,
            uir_tuple=uir_tuple,
            baskets=baskets,
            extra_data=extra_data,
            basket_timestamps=basket_timestamps,
            timestamps=None,
            seed=seed,
        )

    @classmethod
    def from_baskets(
        cls,
        data,
        fmt="UBI",
        global_uid_map=None,
        global_iid_map=None,
        seed=None,
        exclude_unknowns=False,
    ):
        return cls.build(
            data=data,
            fmt=fmt,
            global_uid_map=global_uid_map,
            global_iid_map=global_iid_map,
            seed=seed,
            exclude_unknowns=exclude_unknowns,
        )

    @classmethod
    def from_ubi(cls, data, seed=None):
        return cls.build(data=data, fmt="UBI", seed=seed)

    @classmethod
    def from_ubit(cls, data, seed=None):
        return cls.build(data=data, fmt="UBIT", seed=seed)

    @classmethod
    def from_ubitjson(cls, data, seed=None):
        return cls.build(data=data, fmt="UBITJson", seed=seed)


class SequentialDataset(Dataset):
    """Timestamped interaction dataset exposing chronological per-user item sequences."""

    def __init__(
        self, num_users, num_items, uid_map, iid_map, uir_tuple,
        timestamps, seed=None,
    ):
        if timestamps is None:
            raise ValueError("SequentialDataset requires timestamps")
        super().__init__(
            num_users=num_users,
            num_items=num_items,
            uid_map=uid_map,
            iid_map=iid_map,
            uir_tuple=uir_tuple,
            timestamps=timestamps,
            seed=seed,
        )

    @classmethod
    def build(
        cls, data, fmt="UIRT", global_uid_map=None, global_iid_map=None,
        seed=None, exclude_unknowns=False,
    ):
        if not isinstance(fmt, str) or fmt.upper() != "UIRT":
            raise ValueError("SequentialDataset requires fmt='UIRT'")
        return super().build(
            data=data,
            fmt="UIRT",
            global_uid_map=global_uid_map,
            global_iid_map=global_iid_map,
            seed=seed,
            exclude_unknowns=exclude_unknowns,
        )
