import unittest

import numpy as np

from recsys.eval_methods import NextItemEvaluation
from recsys.metrics import NDCG, RMSE, Recall
from recsys.models import FPMC, PopularityRecommender


class LastItemModel(PopularityRecommender):
    def __init__(self):
        super().__init__()
        self.histories = []

    def rank_next_item(self, user_idx, item_indices, history):
        self.histories.append((user_idx, history))
        scores = (item_indices == history[-1]).astype(float)
        return item_indices[np.argsort(-scores)], scores


class TestNextItemEvaluation(unittest.TestCase):
    def test_scores_each_event_using_only_earlier_items(self):
        rows = [
            ('u', 'b', 5, 4), ('u', 'a', 5, 1), ('u', 'a', 5, 1),
            ('u', 'a', 0, 2), ('u', 'a', 5, 3),
            ('v', 'b', 5, 1), ('v', 'b', 5, 2),
        ]
        method = NextItemEvaluation(rows, test_size=2, val_size=1)
        model = LastItemModel()
        test, validation = method.evaluate(model, [Recall(k=1)])

        u, v = (method.train_set.uid_map[user] for user in ('u', 'v'))
        a, b = (method.train_set.iid_map[item] for item in ('a', 'b'))
        self.assertEqual(method.train_set.sequences[u], (a, a))
        self.assertEqual(model.histories, [
            (u, (a, a, a)), (u, (a, a, a, a)), (v, (b,)), (u, (a, a)),
        ])
        self.assertEqual(test.metric_user_results['Recall@1'], {u: 0.5, v: 1.0})
        self.assertEqual(test.metric_avg_results['Recall@1'], 0.75)
        self.assertEqual(validation.metric_avg_results['Recall@1'], 1.0)

    def test_supports_fpmc_and_ranking_baselines(self):
        method = NextItemEvaluation.from_splits(
            train_data=[('u', 'a', 5, 1), ('u', 'b', 5, 2)],
            test_data=[('u', 'a', 5, 3)],
        )
        for model in (FPMC(k_factors=2, n_epochs=1), PopularityRecommender()):
            with self.subTest(model=model.name):
                test, validation = method.evaluate(model, [NDCG(k=2)])
                self.assertGreater(test.metric_avg_results['NDCG@2'], 0.0)
                self.assertIsNone(validation)
        with self.assertRaisesRegex(ValueError, 'requires ranking metrics'):
            method.evaluate(PopularityRecommender(), [RMSE()])

    def test_rejects_predefined_splits_that_expose_future_context(self):
        with self.assertRaisesRegex(ValueError, 'must be chronological'):
            NextItemEvaluation.from_splits(
                train_data=[('u', 'a', 5, 2)], test_data=[('u', 'a', 5, 1)],
            )

    def test_unknown_items_are_filtered_and_training_map_is_stable(self):
        method = NextItemEvaluation.from_splits(
            train_data=[('u', 'a', 5, 1)],
            test_data=[('u', 'new', 5, 2), ('u', 'a', 5, 3)],
            exclude_unknowns=True,
        )
        model = LastItemModel()
        method.evaluate(model, [Recall(k=1)])
        self.assertEqual(method.total_items, 1)
        self.assertEqual(model.histories, [(0, (0,))])
