from collections import defaultdict
import warnings

import numpy as np

from .base_method import BaseMethod, _check_known_ids
from .ratio_split import _group_split_bounds
from .timestamp_split import _interaction_timestamp
from ..experiment.result import Result
from ..metrics import RatingMetric


class NextBasketEvaluation(BaseMethod):
    """Evaluate a user's next basket using only that user's preceding baskets.

    Sizes are applied to each user's basket count. A user keeps at least one
    training basket, and test takes priority over validation for short histories.
    """

    _allow_pair_overlap = True
    _allow_empty_eval = True

    @property
    def _dataset_format(self):
        return 'UIR'

    def __init__(self, data, test_size=0.2, val_size=0.0, fmt='UBI', **kwargs):
        basket_format = fmt.upper()
        if basket_format not in {'UBI', 'UBIT', 'UBITJSON'}:
            raise ValueError("fmt must be 'UBI', 'UBIT', or 'UBITJson'")
        rows = [] if data is None else list(data)
        super().__init__(data=rows, fmt=basket_format, **kwargs)
        baskets = self._group_baskets(rows)
        train, test, validation = {}, {}, {}
        for user, user_baskets in baskets.items():
            size = len(user_baskets)
            val_start, test_start = _group_split_bounds(size, test_size, val_size)
            train[user] = user_baskets[:val_start]
            if test_start < size:
                test[user] = user_baskets[test_start:]
            if val_start < test_start:
                validation[user] = user_baskets[val_start:test_start]

        if not test:
            raise ValueError('NextBasketEvaluation requires at least one held-out test basket')
        if val_size and not validation:
            raise ValueError('No user has enough baskets for the requested validation split')
        self.build_datasets(self._interactions(train), self._interactions(test),
                            self._interactions(validation))
        self.train_set.baskets = self._map_baskets(train, self.train_set)
        self.test_set.baskets = self._map_baskets(test, self.test_set)
        if self.val_set is not None:
            self.val_set.baskets = self._map_baskets(validation, self.val_set)

    def _group_baskets(self, rows):
        num_fields = {'UBI': 3, 'UBIT': 4, 'UBITJSON': 5}[self.fmt]
        groups = defaultdict(dict)
        for row in rows:
            if len(row) != num_fields:
                raise ValueError(f'{self.fmt} rows must have {num_fields} fields')
            user, basket_id, item = row[:3]
            if basket_id is None or (isinstance(basket_id, str) and not basket_id.strip()):
                raise ValueError('Each basket row must have a basket ID')
            timestamp = _interaction_timestamp(row) if num_fields >= 4 else 0
            previous_time, items = groups[user].setdefault(basket_id, (timestamp, {}))
            items[item] = None
            groups[user][basket_id] = (max(previous_time, timestamp), items)
        return {
            user: [tuple(items) for _, items in sorted(baskets.values(), key=lambda basket: basket[0])]
            for user, baskets in groups.items()
        }

    @staticmethod
    def _interactions(baskets):
        rows = []
        for user, history in baskets.items():
            items = dict.fromkeys(item for basket in history for item in basket)
            rows.extend((user, item, 1.0) for item in items)
        return rows

    @staticmethod
    def _map_baskets(baskets, dataset):
        return {
            dataset.uid_map[user]: tuple(
                tuple(dataset.iid_map[item] for item in basket if item in dataset.iid_map)
                for basket in history
            )
            for user, history in baskets.items() if user in dataset.uid_map
        }

    @staticmethod
    def organize_metrics(metrics):
        organized = BaseMethod.organize_metrics(metrics)
        if any(isinstance(metric, RatingMetric) for metric in organized):
            raise ValueError('NextBasketEvaluation requires ranking metrics')
        return organized

    @staticmethod
    def eval(model, train_set, test_set, val_set, rating_threshold, exclude_unknowns, ranking_metrics):
        if not ranking_metrics:
            return Result(model.name, {}, {})
        if not exclude_unknowns:
            _check_known_ids(train_set, test_set)
            _check_known_ids(train_set, val_set)

        candidates = np.arange(train_set.num_items)
        per_user = {metric.name: {} for metric in ranking_metrics}
        rank_basket = getattr(model, 'rank_basket', None)
        for user, targets in test_set.baskets.items():
            history = list(train_set.baskets[user])
            if val_set is not None:
                history.extend(basket for basket in val_set.baskets.get(user, ()) if basket)
            scores = [[] for _ in ranking_metrics]
            for basket in targets:
                if not basket:
                    continue
                positives = np.asarray(basket, dtype=int)
                negatives = np.setdiff1d(candidates, positives, assume_unique=True)
                if callable(rank_basket):
                    ranked, predictions = rank_basket(user, candidates, tuple(history))
                else:
                    ranked, predictions = model.rank(user_idx=user, item_indices=candidates)
                for metric, values in zip(ranking_metrics, scores):
                    values.append(metric.compute(
                        gt_pos=positives, gt_neg=negatives, pd_rank=ranked,
                        pd_scores=predictions, item_indices=candidates,
                    ))
                history.append(basket)
            for metric, values in zip(ranking_metrics, scores):
                if values:
                    per_user[metric.name][user] = float(np.mean(values))

        if not any(per_user.values()):
            warnings.warn('No baskets with known target items; metrics are undefined (NaN).',
                          RuntimeWarning, stacklevel=2)
        averages = {
            name: float(np.mean(list(scores.values()))) if scores else float('nan')
            for name, scores in per_user.items()
        }
        return Result(model.name, averages, per_user)
