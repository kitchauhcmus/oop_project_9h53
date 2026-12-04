from collections import defaultdict
from itertools import chain

import numpy as np

from ._context_ranking import evaluate_ranking_queries
from .base_method import BaseMethod
from ..data import BasketDataset
from ..data.dataset import _validate_id
from ..metrics import RatingMetric


class NextBasketEvaluation(BaseMethod):
    """Rank the last basket using the preceding baskets.

    By default, hold out recent baskets from each user's history.
    Set ``split_by='user'`` to assign each user to a single split.
    """

    _rank_method = 'rank_basket'
    _anonymous_users = False

    def __init__(self, data, test_size=0.2, val_size=0.0, fmt='UBI', *,
                 split_by='basket', **kwargs):
        if not isinstance(fmt, str) or fmt.upper() not in {'UBI', 'UBIT', 'UBITJSON'}:
            raise ValueError("fmt must be 'UBI', 'UBIT', or 'UBITJson'")
        if split_by not in ('user', 'basket'):
            raise ValueError("split_by must be 'user' or 'basket'")
        rows = [] if data is None else list(data)
        super().__init__(data=rows, fmt=fmt.upper(), **kwargs)
        self.split_by = split_by
        self._split(self._group_baskets(rows), test_size, val_size)

    def _group_baskets(self, rows):
        fields = {'UBI': 3, 'UBIT': 4, 'UBITJSON': 5}[self.fmt]
        groups = defaultdict(dict)
        for index, row in enumerate(rows):
            if len(row) != fields:
                raise ValueError(f'{self.fmt} rows must have {fields} fields')
            user, basket_id, item = row[:3]
            _validate_id(user, index, 'user')
            _validate_id(basket_id, index, 'basket')
            _validate_id(item, index, 'item')
            timestamp = self._extract_timestamp(row) if fields >= 4 else 0
            previous_time, basket_rows = groups[user].setdefault(basket_id, (timestamp, []))
            basket_rows.append(row)
            groups[user][basket_id] = (max(previous_time, timestamp), basket_rows)
        return [
            [rows for _, rows in sorted(baskets.values(), key=lambda entry: entry[0])]
            for baskets in groups.values()
        ]

    def _split(self, baskets, test_size, val_size):
        if self.split_by == 'user':
            self.train_size, self.val_size, self.test_size = self.validate_size(
                val_size, test_size, len(baskets),
            )
            if not self.test_size:
                raise ValueError('test_size must produce at least one test user')
            order = self.rng.permutation(len(baskets))
            test_start = self.train_size + self.val_size
            train = chain.from_iterable(baskets[index] for index in order[:self.train_size])
            val = chain.from_iterable(baskets[index] for index in order[self.train_size:test_start])
            test = chain.from_iterable(baskets[index] for index in order[test_start:])
        else:
            train, val, test = [], [], []
            for history in baskets:
                count = len(history)
                test_count = min(self._size_to_count(test_size, 'test_size', count), count - 1)
                test_start = count - test_count
                val_count = min(self._size_to_count(val_size, 'val_size', count), test_start - 1)
                val_start = test_start - val_count
                train.extend(history[:val_start])
                val.extend(history[val_start:test_start])
                test.extend(history[test_start:])
            if not test:
                raise ValueError('test_size must produce at least one test basket')
            self.train_size, self.val_size, self.test_size = len(train), len(val), len(test)

        self.build_datasets(
            list(chain.from_iterable(train)),
            list(chain.from_iterable(test)),
            list(chain.from_iterable(val)),
        )

    def build_datasets(self, train_data, test_data, val_data=None):
        if train_data is None or not len(train_data):
            raise ValueError('train_data is required but None or empty!')
        if test_data is None or not len(test_data):
            raise ValueError('test_data is required but None or empty!')
        train_set = BasketDataset.build(train_data, fmt=self.fmt, seed=self.seed)
        test_set = self._build_held_out(test_data, train_set, train_set.iid_map)
        val_set = None
        if val_data is not None and len(val_data):
            val_set = self._build_held_out(val_data, test_set, train_set.iid_map)
        latest_set = test_set if val_set is None else val_set
        self.global_uid_map = latest_set.uid_map.copy()
        self.global_iid_map = latest_set.iid_map.copy()
        self.train_set, self.test_set, self.val_set = train_set, test_set, val_set
        return self

    def _build_held_out(self, rows, previous_set, train_items):
        if self.exclude_unknowns:
            rows = (row for row in rows if len(row) < 3 or row[2] in train_items)
        return BasketDataset.build(
            rows, fmt=self.fmt, seed=self.seed,
            global_uid_map=previous_set.uid_map.copy(),
            global_iid_map=previous_set.iid_map.copy(),
        )

    @classmethod
    def organize_metrics(cls, metrics):
        organized = BaseMethod.organize_metrics(metrics)
        if any(isinstance(metric, RatingMetric) for metric in organized):
            raise ValueError(f'{cls.__name__} requires ranking metrics')
        return organized

    @staticmethod
    def _basket_histories(train_set, test_set, val_set):
        for user, baskets in test_set.baskets.items():
            history = train_set.baskets.get(user, ())
            if val_set is not None:
                history += val_set.baskets.get(user, ())
            yield user, history + baskets[:-1], baskets[-1]

    @classmethod
    def _queries(cls, train_set, test_set, val_set, candidates):
        for user, history, target in cls._basket_histories(train_set, test_set, val_set):
            yield user, candidates, target, (history,)

    @classmethod
    def eval(cls, model, train_set, test_set, val_set, rating_threshold, exclude_unknowns,
             ranking_metrics, rating_metrics=()):
        if rating_metrics:
            raise ValueError(f'{cls.__name__} requires ranking metrics')
        candidates = np.arange(train_set.num_items if exclude_unknowns else test_set.num_items)
        queries = cls._queries(train_set, test_set, val_set, candidates)
        return evaluate_ranking_queries(
            model, train_set, ranking_metrics, queries, cls._rank_method, cls._anonymous_users,
            empty_message='No eligible baskets; metrics are undefined (NaN).',
        )
