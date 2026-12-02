from collections import defaultdict

import numpy as np

from .base_method import BaseMethod
from ..data import Dataset
from ..exceptions import UnknownEntityError
from ..experiment.result import Result
from ..metrics import RatingMetric


class NextBasketEvaluation(BaseMethod):
    """Chia theo người dùng và dự đoán giỏ cuối từ các giỏ trước đó."""

    def __init__(self, data, test_size=0.2, val_size=0.0, fmt='UBI', **kwargs):
        basket_format = fmt.upper()
        if basket_format not in {'UBI', 'UBIT', 'UBITJSON'}:
            raise ValueError("fmt must be 'UBI', 'UBIT', or 'UBITJson'")
        rows = [] if data is None else list(data)
        super().__init__(data=rows, fmt=basket_format, **kwargs)
        baskets = self._group_baskets(rows)
        self.train_size, self.val_size, self.test_size = self.validate_size(
            val_size, test_size, len(baskets),
        )
        if not self.test_size:
            raise ValueError('test_size must produce at least one test user')
        self._split(baskets)

    def _split(self, baskets):
        users = list(baskets)
        order = self.rng.permutation(len(users))
        val_end = self.train_size + self.val_size
        train = {users[index]: baskets[users[index]] for index in order[:self.train_size]}
        self.train_set = self._build_basket_dataset(train, {}, {})
        self.global_uid_map = self.train_set.uid_map.copy()
        self.global_iid_map = self.train_set.iid_map.copy()
        for target, indices in (('test_set', order[val_end:]),
                                ('val_set', order[self.train_size:val_end])):
            if len(indices):
                held_out = {users[index]: baskets[users[index]] for index in indices}
                setattr(self, target, self._build_basket_dataset(
                    held_out, self.global_uid_map, self.global_iid_map,
                    known_items=self.train_set.iid_map if self.exclude_unknowns else None,
                ))

    def _build_basket_dataset(self, baskets, uid_map, iid_map, known_items=None):
        if known_items is not None:
            baskets = {
                user: [tuple(item for item in basket if item in known_items) for basket in history]
                for user, history in baskets.items()
            }
        dataset = Dataset.build(self._interactions(baskets), seed=self.seed,
                                global_uid_map=uid_map, global_iid_map=iid_map)
        dataset.baskets = self._map_baskets(baskets, dataset)
        dataset.uid_map = dataset.uid_map.copy()
        dataset.iid_map = dataset.iid_map.copy()
        return dataset

    def _group_baskets(self, rows):
        num_fields = {'UBI': 3, 'UBIT': 4, 'UBITJSON': 5}[self.fmt]
        groups = defaultdict(dict)
        for row in rows:
            if len(row) != num_fields:
                raise ValueError(f'{self.fmt} rows must have {num_fields} fields')
            user, basket_id, item = row[:3]
            if basket_id is None or (isinstance(basket_id, str) and not basket_id.strip()):
                raise ValueError('Each basket row must have a basket ID')
            timestamp = self._extract_timestamp(row) if num_fields >= 4 else 0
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
                tuple(dataset.iid_map[item] for item in basket)
                for basket in history if basket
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
    def _rank_new_user(model, train_set, candidates):
        scores = np.full(len(candidates), train_set.global_mean)
        recommend_popular = getattr(model, 'recommend_popular', None)
        if callable(recommend_popular):
            popular_items = recommend_popular(top_k=train_set.num_items)
            scores.fill(popular_items[-1][1])
            for item, score in popular_items:
                scores[train_set.iid_map[item]] = score
        return candidates[np.argsort(scores)[::-1]], scores

    @staticmethod
    def eval(model, train_set, test_set, val_set, rating_threshold, exclude_unknowns,
             ranking_metrics, rating_metrics=()):
        if rating_metrics:
            raise ValueError('NextBasketEvaluation requires ranking metrics')
        per_user = {metric.name: {} for metric in ranking_metrics}
        if not per_user:
            return Result(model.name, {}, {})

        candidates = np.arange(train_set.num_items if exclude_unknowns else test_set.num_items)
        rank_basket = getattr(model, 'rank_basket', None)
        new_user_ranking = None
        for user, baskets in test_set.baskets.items():
            history, target = baskets[:-1], baskets[-1]
            if callable(rank_basket):
                ranked, predictions = rank_basket(user, candidates, history)
            else:
                try:
                    ranked, predictions = model.rank(user_idx=user, item_indices=candidates)
                except UnknownEntityError:
                    if user < train_set.num_users:
                        raise
                    if new_user_ranking is None:
                        new_user_ranking = NextBasketEvaluation._rank_new_user(
                            model, train_set, candidates,
                        )
                    ranked, predictions = new_user_ranking
            negatives = candidates[~np.isin(candidates, target)]
            for metric in ranking_metrics:
                per_user[metric.name][user] = metric.compute(
                    gt_pos=np.asarray(target), gt_neg=negatives, pd_rank=ranked,
                    pd_scores=predictions, item_indices=candidates,
                )
        averages = {
            name: sum(scores.values()) / len(scores)
            for name, scores in per_user.items()
        }
        return Result(model.name, averages, per_user)
