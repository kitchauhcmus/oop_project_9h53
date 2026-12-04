import unittest
from unittest.mock import patch

import numpy as np

from recsys.data import BasketDataset
from recsys.eval_methods import NextBasketEvaluation
from recsys.exceptions import UnknownEntityError
from recsys.metrics import RMSE, Recall
from recsys.models import BaseRecommender, PopularityRecommender


class HistoryModel(PopularityRecommender):
    def __init__(self):
        super().__init__()
        self.histories = []

    def rank_basket(self, user_idx, item_indices, history_baskets):
        self.histories.append(history_baskets)
        preferred = (self.train_set.iid_map['b'] if len(history_baskets) % 2 else
                     self.train_set.iid_map['a'])
        scores = (item_indices == preferred).astype(float)
        return item_indices[np.argsort(-scores)], scores


class TestNextBasketEvaluation(unittest.TestCase):
    def test_default_split_uses_each_users_earlier_baskets_for_training(self):
        rows = [('u', 'last', 'b', 30), ('u', 'first', 'a', 10),
                ('u', 'middle', 'a', 20), ('u', 'first', 'b', 10)]
        method = NextBasketEvaluation(rows, fmt='UBIT', test_size=1, val_size=1)
        model = HistoryModel()
        method.evaluate(model, [Recall()])

        user = method.train_set.uid_map['u']
        a, b = (method.train_set.iid_map[item] for item in ('a', 'b'))
        self.assertEqual(method.train_set.basket_timestamps[user], (10,))
        self.assertEqual(method.val_set.basket_timestamps[user], (20,))
        self.assertEqual(method.test_set.basket_timestamps[user], (30,))
        self.assertEqual(model.histories, [((a, b), (a,)), ((a, b),)])

    def test_eval_accepts_empty_rating_metrics_and_ignores_base_rank_basket(self):
        rows = [('u', 'first', 'a'), ('u', 'last', 'a')]
        method = NextBasketEvaluation(rows, test_size=1)
        model = PopularityRecommender().fit(method.train_set)

        def default_rank_basket(*args):
            raise AssertionError('The inherited base basket ranker was called')

        with patch.object(BaseRecommender, 'rank_basket', default_rank_basket, create=True):
            result = method.eval(
                model, method.train_set, method.test_set, None, 1, True,
                [Recall()], rating_metrics=(),
            )
        self.assertEqual(result.metric_avg_results['Recall@-1'], 1.0)

    def test_users_are_disjoint_and_only_last_basket_is_ranked(self):
        rows = [
            ('u', 'fourth', 'b', 40), ('u', 'third', 'a', 30), ('u', 'first', 'b', 10),
            ('u', 'second', 'b', 20), ('u', 'first', 'a', 10), ('u', 'third', 'unknown', 30),
            ('v', 'first', 'b', 10), ('v', 'second', 'b', 20),
            ('w', 'first', 'a', 10), ('w', 'first', 'b', 10), ('w', 'second', 'c', 20),
        ]
        rows = [(*row, {'quantity': 1}) for row in rows]
        method = NextBasketEvaluation(
            rows, fmt='UBITJson', test_size=1, val_size=1, split_by='user', seed=0,
        )
        model = HistoryModel()
        test, validation = method.evaluate(model, [Recall(1)])
        self.assertEqual(test.metric_avg_results['Recall@1'], 1)
        self.assertEqual(validation.metric_avg_results['Recall@1'], 1)
        self.assertEqual(method.train_set.num_ratings, 3)
        for dataset, user in ((method.train_set, 'w'), (method.test_set, 'u'), (method.val_set, 'v')):
            self.assertIsInstance(dataset, BasketDataset)
            self.assertEqual(set(dataset.baskets), {dataset.uid_map[user]})
            self.assertEqual(dataset.extra_data[dataset.uid_map[user]][0][0], {'quantity': 1})
        a, b = (method.train_set.iid_map[item] for item in ('a', 'b'))
        self.assertEqual(model.histories, [((b, a), (b,), (a,)), ((b,),)])
        with self.assertRaisesRegex(ValueError, 'requires ranking'):
            method.evaluate(model, [RMSE()])

    def test_unknown_only_target(self):
        rows = [('u', 'test', 'new'), ('v', 'train', 'a')]
        with self.assertRaisesRegex(ValueError, 'empty after filtering'):
            NextBasketEvaluation(rows, split_by='user', seed=0)
        method = NextBasketEvaluation(rows, exclude_unknowns=False, split_by='user', seed=0)
        result, _ = method.evaluate(PopularityRecommender(), [Recall()])
        self.assertEqual(result.metric_avg_results['Recall@-1'], 1)

    def test_evaluation_uses_popularity_for_a_new_user(self):
        rows = [('u', 'test', 'a'), ('v', 'train', 'a'),
                ('w', 'train', 'a'), ('w', 'train', 'b')]
        method = NextBasketEvaluation(rows, split_by='user', seed=0)
        model = PopularityRecommender()
        result, _ = method.evaluate(model, [Recall(1)])
        self.assertEqual(result.metric_avg_results['Recall@1'], 1)
        with self.assertRaises(UnknownEntityError):
            model.rank(method.test_set.uid_map['u'])
