import unittest
from cornac.data import Reader
from recsys.eval_methods import RatioSplit, CrossValidation
from cornac.models import PMF
from recsys.metrics import NDCG, Recall
from recsys.experiment.experiment import Experiment

class TestExperiment(unittest.TestCase):

    def setUp(self):
        self.data = Reader().read('./tests/cornac_port/fixtures/data.txt')

    def test_with_ratio_split(self):
        # Kiểm tra Experiment chạy với RatioSplit và thử cấu hình thiếu model hoặc metric.
        Experiment(eval_method=RatioSplit(self.data + [(self.data[0][0], self.data[1][1], 5.0)], exclude_unknowns=True, seed=123, verbose=True), models=[PMF(1, 0)], metrics=[NDCG(2), Recall(2)], verbose=True).run()
        try:
            Experiment(None, None, None)
        except ValueError:
            assert True
        try:
            Experiment(None, [PMF(1, 0)], None)
        except ValueError:
            assert True

    def test_with_cross_validation(self):
        # Kiểm tra Experiment chạy với CrossValidation, Recall và NDCG.
        Experiment(eval_method=CrossValidation(self.data + [(self.data[0][0], self.data[1][1], 5.0)], exclude_unknowns=False, verbose=True), models=[PMF(1, 0)], metrics=[Recall(1), NDCG(1)], verbose=True).run()
if __name__ == '__main__':
    unittest.main()
