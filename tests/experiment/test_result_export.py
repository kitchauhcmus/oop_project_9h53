"""Kiểm tra định dạng kết quả dùng cho Recommendation System."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from types import SimpleNamespace
from unittest.mock import Mock
from recsys.experiment import Experiment
from recsys.experiment.result import Result, ExperimentResult
from recsys.metrics import AUC


class TestResultExport(unittest.TestCase):
    def test_numpy_seed_export(self):
        from recsys.eval_methods import BaseMethod
        from recsys.models import PopularityRecommender
        from recsys.metrics import Recall

        output = Path(__file__).resolve().parents[2] / 'output'
        output.mkdir(exist_ok=True)
        for seed in (np.int64(123), np.int32(123), 123, None):
            with self.subTest(seed=seed), tempfile.TemporaryDirectory(dir=output) as folder:
                method = BaseMethod.from_splits(
                    [('u', 'a', 5), ('v', 'b', 5), ('v', 'c', 5)],
                    [('u', 'b', 5)], seed=seed, exclude_unknowns=True,
                )
                experiment = Experiment(method, [PopularityRecommender()], [Recall(2)], save_dir=folder)
                with contextlib.redirect_stdout(io.StringIO()):
                    experiment.run()
                report = json.loads(experiment.output_file.read_text(encoding='utf-8'))
                self.assertEqual(report['seed'], None if seed is None else 123)
                self.assertEqual(report['test'][0]['metrics']['Recall@2'], 1.0)

    def test_export_values(self):
        # Giữ nguyên độ chính xác của điểm và chuyển giá trị không xác định thành null.
        results = ExperimentResult([Result('A', {'AUC': 0.123456789, 'Recall@10': float('nan')}, {}),
                                    Result('B', {'AUC': 1.0, 'Recall@10': 0.5}, {})])
        records = results.to_records()
        self.assertEqual(records[0]['metrics'], {'AUC': 0.123456789, 'Recall@10': None})
        self.assertEqual(records[1]['model'], 'B')
        json.dumps(records, allow_nan=False)
        self.assertIn('Model', str(results))


    def test_save_results(self):

        # Lưu JSON và bảng kết quả cho nhiều model, không gọi model.save().
        models = [SimpleNamespace(name=n, fit=Mock(), rank=Mock(), save=Mock())
                  for n in ('A', 'B')]
        method = SimpleNamespace(val_set=None, rating_threshold=4, exclude_unknowns=True, seed=123)
        method.evaluate = Mock(side_effect=[(Result(n, {'AUC': score}, {}), None)
                                            for n, score in [('A', 0.5), ('B', 1.0)]])
        output = Path(__file__).resolve().parents[2] / 'output'
        output.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=output) as tmp:
            experiment = Experiment(method, models, [AUC()], save_dir=str(Path(tmp) / 'nested'))
            with contextlib.redirect_stdout(io.StringIO()) as stdout:
                experiment.run()
            report = json.loads(experiment.output_file.read_text(encoding='utf-8'))
            self.assertEqual(report['test'], [{'model': 'A', 'metrics': {'AUC': 0.5}},
                                             {'model': 'B', 'metrics': {'AUC': 1.0}}])
            self.assertEqual(report['rating_threshold'], 4)
            self.assertEqual(report['validation'], [])
            self.assertIn('Model', stdout.getvalue())
            self.assertTrue(experiment.output_file.with_suffix('.txt').exists())
            self.assertEqual(method.evaluate.call_count, 2)
            for model in models:
                model.save.assert_not_called()

    def test_invalid_models(self):

        # Báo lỗi khi không có model hoặc model không đáp ứng giao diện.
        for models in ([], [object()]):
            with self.assertRaises(ValueError):
                Experiment(None, models, [AUC()])

    def test_demo_export(self):
        # Báo cáo riêng của demo cũng phải ghi được điểm không xác định.
        from examples.movielens_experiment import serialize_result
        result = Result('demo', {'AUC': float('nan'), 'Recall@10': 0.5}, {})
        values = serialize_result(result)
        self.assertEqual(values, {'AUC': None, 'Recall@10': 0.5})
        json.dumps(values, allow_nan=False)
