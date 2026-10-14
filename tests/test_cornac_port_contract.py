"""Kiểm tra quy ước AUC và khả năng phối hợp các thành phần."""
import contextlib
import io
import tempfile
import unittest
from pathlib import Path
import numpy as np
from cornac.models import MostPop
from recsys.eval_methods import BaseMethod
from recsys.experiment import Experiment
from recsys.metrics import AUC, Recall

class TestCornacPortContract(unittest.TestCase):

    def test_auc_ties_follow_upstream_strict_comparison(self):
        # Kiểm tra cặp positive và negative hòa điểm đóng góp 0 vào AUC.
        metric = AUC()
        self.assertEqual(metric.compute(item_indices=np.array([0, 1]), pd_scores=np.array([1.0, 1.0]), gt_pos=np.array([0])), 0.0)

    def test_auc_explicit_negatives_exclude_unlisted_items(self):
        # Kiểm tra AUC chỉ xét negative được chỉ định, bỏ qua item ngoài danh sách.
        self.assertEqual(AUC().compute(item_indices=np.array([0, 1, 2]), pd_scores=np.array([2.0, 1.0, 9.0]), gt_pos=np.array([0]), gt_neg=np.array([1])), 1.0)

    def test_local_classes_work_with_cornac_model_and_results(self):
        # Kiểm tra các thành phần dự án chạy với MostPop, trả đúng điểm và từ chối metric sai.
        method = BaseMethod.from_splits(train_data=[('u', 'a', 5), ('v', 'b', 5), ('v', 'c', 5)], test_data=[('u', 'b', 5)], rating_threshold=4, seed=123)
        workspace_output = Path(__file__).resolve().parents[1] / 'output'
        workspace_output.mkdir(exist_ok=True)
        temporary = tempfile.TemporaryDirectory(dir=workspace_output)
        assert Path(temporary.name).resolve().is_relative_to(workspace_output.resolve())
        with temporary as output:
            with self.assertRaises(ValueError):
                Experiment(eval_method=method, models=[MostPop()], metrics=[object()])
            experiment = Experiment(eval_method=method, models=[MostPop()], metrics=[Recall(2), AUC()], save_dir=output)
            with contextlib.redirect_stdout(io.StringIO()):
                experiment.run()
            self.assertEqual(len(experiment.result), 1)
            result = experiment.result[0]
            self.assertEqual(result.model_name, 'MostPop')
            self.assertEqual(result.metric_avg_results['Recall@2'], 1.0)
            self.assertEqual(result.metric_avg_results['AUC'], 0.0)
if __name__ == '__main__':
    unittest.main()
