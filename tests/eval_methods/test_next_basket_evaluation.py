import unittest

import numpy as np

from recsys.eval_methods import NextBasketEvaluation
from recsys.exceptions import UnknownEntityError
from recsys.metrics import RMSE, Recall
from recsys.models import PopularityRecommender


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
    def test_users_are_disjoint_and_only_last_basket_is_ranked(self):
        rows = [
            ('u', 'fourth', 'b', 40), ('u', 'third', 'a', 30), ('u', 'first', 'b', 10),
            ('u', 'second', 'b', 20), ('u', 'first', 'a', 10), ('u', 'third', 'unknown', 30),
            ('v', 'first', 'b', 10), ('v', 'second', 'b', 20),
            ('w', 'first', 'a', 10), ('w', 'first', 'b', 10), ('w', 'second', 'c', 20),
        ]
        rows = [(*row, {'quantity': 1}) for row in rows]
        method = NextBasketEvaluation(rows, fmt='UBITJson', test_size=1, val_size=1, seed=0)
        model = HistoryModel()
        test, validation = method.evaluate(model, [Recall(1)])
        self.assertEqual(test.metric_avg_results['Recall@1'], 1)
        self.assertEqual(validation.metric_avg_results['Recall@1'], 1)
        self.assertEqual(method.train_set.num_ratings, 3)
        for dataset, user in ((method.train_set, 'w'), (method.test_set, 'u'), (method.val_set, 'v')):
            self.assertEqual(set(dataset.baskets), {dataset.uid_map[user]})
        a, b = (method.train_set.iid_map[item] for item in ('a', 'b'))
        self.assertEqual(model.histories, [((b, a), (b,), (a,)), ((b,),)])
        with self.assertRaisesRegex(ValueError, 'requires ranking'):
            method.evaluate(model, [RMSE()])

    def test_unknown_only_target(self):
        rows = [('u', 'test', 'new'), ('v', 'train', 'a')]
        with self.assertRaisesRegex(ValueError, 'empty after filtering'):
            NextBasketEvaluation(rows, seed=0)
        method = NextBasketEvaluation(rows, exclude_unknowns=False, seed=0)
        result, _ = method.evaluate(PopularityRecommender(), [Recall()])
        self.assertEqual(result.metric_avg_results['Recall@-1'], 1)

    def test_evaluation_uses_popularity_for_a_new_user(self):
        rows = [('u', 'test', 'a'), ('v', 'train', 'a'),
                ('w', 'train', 'a'), ('w', 'train', 'b')]
        method = NextBasketEvaluation(rows, seed=0)
        model = PopularityRecommender()
        result, _ = method.evaluate(model, [Recall(1)])
        self.assertEqual(result.metric_avg_results['Recall@1'], 1)
        with self.assertRaises(UnknownEntityError):
            model.rank(method.test_set.uid_map['u'])
