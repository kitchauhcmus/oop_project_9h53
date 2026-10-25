"""Smoke test: use 9h53's Dataset in Cornac's evaluation/model pipeline."""

import unittest
from unittest.mock import patch

try:
    from cornac.eval_methods import RatioSplit
    from cornac.metrics import Recall
    from cornac.models import MF
    import cornac.eval_methods.base_method as cornac_base_method
except ImportError as error:
    raise ImportError(
        "This integration test needs Cornac installed in the active environment."
    ) from error

from data import Dataset


class CornacDataCompatibilityTest(unittest.TestCase):
    def test_our_dataset_runs_cornac_ratio_split_and_mf(self):
        # Inline interactions, following the model-layer tests in the team project.
        rows = [
            ("u1", "i1", 5.0), ("u1", "i2", 1.0), ("u1", "i3", 5.0),
            ("u2", "i1", 4.0), ("u2", "i3", 5.0), ("u2", "i2", 4.0),
            ("u3", "i2", 4.0), ("u3", "i3", 1.0), ("u3", "i1", 5.0),
        ]
        with patch.object(cornac_base_method, "Dataset", Dataset):
            evaluation = RatioSplit(
                data=rows,
                test_size=0.33,
                rating_threshold=4.0,
                seed=7,
                exclude_unknowns=True,
                verbose=False,
            )

        self.assertIs(type(evaluation.train_set), Dataset)
        self.assertIs(type(evaluation.test_set), Dataset)
        result, _ = evaluation.evaluate(
            model=MF(k=3, max_iter=2, seed=7, verbose=False),
            metrics=[Recall(k=1)],
            user_based=True,
        )
        self.assertIsNotNone(result)
        self.assertIn("Recall@1", result.metric_avg_results)


if __name__ == "__main__":
    unittest.main()
