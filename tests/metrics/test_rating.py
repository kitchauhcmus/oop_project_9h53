from math import sqrt
import unittest

from recsys.metrics import MAE, MSE, RMSE


class TestRatingMetrics(unittest.TestCase):
    def test_metric_formulas(self):
        for metric, expected in [(MAE(), 1.5), (MSE(), 2.5), (RMSE(), sqrt(2.5))]:
            with self.subTest(metric=metric.name):
                self.assertFalse(metric.higher_better)
                self.assertAlmostEqual(metric.compute([4, 2], [2, 3]), expected)
                self.assertEqual(metric.compute([4, 2], [2, 3], weights=[0, 1]), 1)
                with self.assertRaises(ValueError):
                    metric.compute([4, 2], [2])
