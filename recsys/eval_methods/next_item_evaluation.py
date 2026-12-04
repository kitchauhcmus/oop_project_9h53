from collections import OrderedDict, defaultdict
from math import isfinite

import numpy as np

from ._context_ranking import evaluate_ranking_queries
from .base_method import BaseMethod
from ..data import SequentialDataset
from ..data.dataset import _validate_id
from ..metrics import RatingMetric


class NextItemEvaluation(BaseMethod):
    """Rank each held-out UIRT interaction using the user's preceding items."""

    def __init__(self, data=None, test_size=0.2, val_size=0.0, fmt='UIRT', **kwargs):
        if not isinstance(fmt, str) or fmt.upper() != 'UIRT':
            raise ValueError("NextItemEvaluation requires fmt='UIRT'")
        rows = None if data is None else list(data)
        super().__init__(data=rows, fmt='UIRT', **kwargs)
        self.rating_threshold = None  # Each next interaction defines a ranking target.
        if rows is not None:
            self._split(rows, test_size, val_size)

    def _split(self, rows, test_size, val_size):
        groups = defaultdict(list)
        for row in rows:
            timestamp = self._extract_timestamp(row)
            groups[row[0]].append((timestamp, row))

        train, val, test = [], [], []
        for interactions in groups.values():
            # The input order breaks timestamp ties.
            history = [row for _, row in sorted(interactions, key=lambda entry: entry[0])]
            count = len(history)
            test_count = min(self._size_to_count(test_size, 'test_size', count), count - 1)
            test_start = count - test_count
            val_count = min(self._size_to_count(val_size, 'val_size', count), test_start - 1)
            val_start = test_start - val_count
            train.extend(history[:val_start])
            val.extend(history[val_start:test_start])
            test.extend(history[test_start:])
        if not test:
            raise ValueError('test_size must produce at least one test interaction')
        self.build_datasets(train, test, val)
        self.train_size, self.val_size, self.test_size = len(train), len(val), len(test)

    @classmethod
    def from_splits(cls, train_data, test_data, val_data=None, fmt='UIRT', **kwargs):
        return super().from_splits(train_data, test_data, val_data, fmt=fmt, **kwargs)

    @classmethod
    def _check_split_overlap(cls, train_data, test_data, val_data):
        previous_end = {}
        for rows in (train_data, val_data, test_data):
            split_end = {}
            if rows is None:
                continue
            for row in rows:
                timestamp = cls._extract_timestamp(row)
                user = row[0]
                if timestamp < previous_end.get(user, timestamp):
                    raise ValueError('Per-user splits must be chronological')
                split_end[user] = max(timestamp, split_end.get(user, timestamp))
            previous_end.update(split_end)

    def _build_dataset(self, data, global_uid_map=None, global_iid_map=None,
                       exclude_unknowns=False):
        # Keep every event so the same item can occur more than once in a sequence.
        uid_map = OrderedDict() if global_uid_map is None else global_uid_map
        iid_map = OrderedDict() if global_iid_map is None else global_iid_map
        users, items, ratings, timestamps = [], [], [], []
        for index, row in enumerate(data):
            user, item, rating = row[:3]
            _validate_id(user, index, 'user')
            _validate_id(item, index, 'item')
            try:
                rating = float(rating)
            except (TypeError, ValueError, OverflowError) as error:
                raise ValueError(f'Interaction at index {index} has an invalid rating') from error
            if not isfinite(rating):
                raise ValueError(f'Interaction at index {index} has a non-finite rating')
            if exclude_unknowns and (user not in uid_map or item not in iid_map):
                continue
            users.append(uid_map.setdefault(user, len(uid_map)))
            items.append(iid_map.setdefault(item, len(iid_map)))
            ratings.append(rating)
            timestamps.append(self._extract_timestamp(row))
        if not ratings:
            raise ValueError('data is empty after filtering')
        return SequentialDataset(
            num_users=len(uid_map), num_items=len(iid_map), uid_map=uid_map, iid_map=iid_map,
            uir_tuple=(np.array(users, dtype=np.int64), np.array(items, dtype=np.int64),
                       np.array(ratings, dtype=np.float64)),
            timestamps=np.array(timestamps, dtype=np.int64), seed=self.seed,
        )

    @classmethod
    def organize_metrics(cls, metrics):
        organized = super().organize_metrics(metrics)
        if any(isinstance(metric, RatingMetric) for metric in organized):
            raise ValueError('NextItemEvaluation requires ranking metrics')
        return organized

    @staticmethod
    def _queries(train_set, test_set, val_set, candidates, exclude_unknowns):
        train_sequences = train_set.sequences
        val_sequences = {} if val_set is None else val_set.sequences
        for user, targets in test_set.sequences.items():
            if exclude_unknowns and user >= train_set.num_users:
                continue
            history = list(train_sequences.get(user, ()))
            history.extend(item for item in val_sequences.get(user, ()) if item < train_set.num_items)
            for item in targets:
                known_item = item < train_set.num_items
                if history and (known_item or not exclude_unknowns):
                    yield user, candidates, (item,), (tuple(history),)
                if known_item:
                    history.append(item)

    @classmethod
    def eval(cls, model, train_set, test_set, val_set, rating_threshold, exclude_unknowns,
             ranking_metrics, rating_metrics=()):
        if rating_metrics:
            raise ValueError('NextItemEvaluation requires ranking metrics')
        candidates = np.arange(train_set.num_items if exclude_unknowns else test_set.num_items)
        queries = cls._queries(train_set, test_set, val_set, candidates, exclude_unknowns)
        return evaluate_ranking_queries(
            model, train_set, ranking_metrics, queries, 'rank_next_item', anonymous_users=True,
            empty_message='No eligible next-item targets; metrics are undefined (NaN).',
        )
