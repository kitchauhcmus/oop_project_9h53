from math import isnan
import unittest

from recsys.eval_methods import TimestampSplit
from recsys.metrics import MAE, Recall
from recsys.models import GlobalAvgRecommender


class TestTimestampSplit(unittest.TestCase):
    rows = [('v', 'a', 4, '100'), ('u', 'c', 5, 20), ('u', 'a', 3, 1),
            ('v', 'c', 2, 100), ('u', 'b', 3, 2), ('v', 'b', 3, 3), ('w', 'c', 3, 4)]

    def test_cutoffs_and_sizes_keep_ties_together(self):
        for options in ({'test_timestamp': 100, 'val_timestamp': 20},
                        {'test_size': 1, 'val_size': 2}):
            with self.subTest(options=options):
                method = TimestampSplit(self.rows, **options)
                self.assertEqual(method.train_set.timestamps.tolist(), [1, 2, 3, 4])
                self.assertEqual(method.val_set.timestamps.tolist(), [20])
                self.assertEqual(method.test_set.timestamps.tolist(), [100, 100])

    def test_invalid_boundaries_and_timestamp(self):
        with self.assertRaisesRegex(ValueError, 'not both'):
            TimestampSplit(self.rows, test_timestamp=100, test_size=1)
        with self.assertRaisesRegex(ValueError, 'non-empty'):
            TimestampSplit(self.rows, val_timestamp=90, test_timestamp=100)
        with self.assertRaisesRegex(ValueError, 'integer timestamp'):
            TimestampSplit([('u', 'a', 1, 1.5), ('u', 'b', 1, 2)])

    def test_split_with_only_unknown_targets_returns_undefined_scores(self):
        method = TimestampSplit([('u', 'a', 3, 1), ('u', 'new', 5, 2)], test_timestamp=2)
        self.assertEqual(method.test_set.timestamps.tolist(), [])
        with self.assertWarns(RuntimeWarning):
            result, _ = method.evaluate(GlobalAvgRecommender(), [MAE(), Recall(1)])
        self.assertTrue(isnan(result.metric_avg_results['MAE']))
        self.assertTrue(isnan(result.metric_avg_results['Recall@1']))
