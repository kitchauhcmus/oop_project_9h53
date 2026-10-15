from pathlib import Path
import unittest
from cornac.data import Reader
from recsys.eval_methods import RatioSplit
from cornac.models import PMF
from recsys.metrics import NDCG, Recall
from recsys.experiment.experiment import Experiment

class TestExperiment(unittest.TestCase):

    def setUp(self):
        self.data = Reader().read(str(Path(__file__).resolve().parents[1] / 'fixtures' / 'data.txt'))

    def test_with_ratio_split(self):
        # Kiểm tra Experiment chạy với RatioSplit và thử cấu hình thiếu model hoặc metric.
        Experiment(eval_method=RatioSplit(self.data + [(self.data[0][0], self.data[1][1], 5.0)], exclude_unknowns=True, seed=123, verbose=True), models=[PMF(1, 0)], metrics=[NDCG(2), Recall(2)], verbose=True).run()
        with self.assertRaises(ValueError):
            Experiment(None, None, None)

        with self.assertRaises(ValueError):
            Experiment(None, [PMF(1, 0)], None)


if __name__ == '__main__':
    unittest.main()
