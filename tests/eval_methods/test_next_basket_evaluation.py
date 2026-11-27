from math import isnan
import unittest

import numpy as np

from recsys.eval_methods import NextBasketEvaluation
from recsys.exceptions import EvaluationDataError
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
    rows = [('u', 'fourth', 'b', 40), ('u', 'third', 'a', 30), ('u', 'first', 'b', 10),
            ('u', 'second', 'b', 20), ('u', 'first', 'a', 10), ('u', 'third', 'unknown', 30),
            ('v', 'first', 'c', 5), ('u', 'first', 'a', 10)]

    def test_rank_each_basket_with_only_earlier_history(self):
        rows = [(*row, {'quantity': 1}) for row in self.rows]
        method = NextBasketEvaluation(rows, fmt='UBITJson', test_size=2, val_size=1)
        model = HistoryModel()
        test, validation = method.evaluate(model, [Recall(1)])
        self.assertEqual(test.metric_avg_results['Recall@1'], 1)
        self.assertEqual(validation.metric_avg_results['Recall@1'], 1)
        self.assertEqual(method.train_set.num_ratings, 3)
        a, b = (method.train_set.iid_map[item] for item in ('a', 'b'))
        self.assertEqual(model.histories, [((b, a), (b,)), ((b, a), (b,), (a,)), ((b, a),)])
        with self.assertRaisesRegex(ValueError, 'requires ranking'):
            method.evaluate(model, [RMSE()])

    def test_unknown_only_target(self):
        rows = [('u', 'first', 'a'), ('u', 'last', 'new')]
        method = NextBasketEvaluation(rows)
        with self.assertWarnsRegex(RuntimeWarning, 'No baskets'):
            result, _ = method.evaluate(PopularityRecommender(), [Recall(1)])
        self.assertTrue(isnan(result.metric_avg_results['Recall@1']))
        method = NextBasketEvaluation(rows, exclude_unknowns=False)
        with self.assertRaises(EvaluationDataError):
            method.evaluate(PopularityRecommender(), [Recall(1)])
