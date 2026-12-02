import json
from numbers import Integral
from pathlib import Path
from datetime import datetime
from .result import ExperimentResult
from ..metrics import RankingMetric, RatingMetric
from ..utils import get_cache_dir

class Experiment:
    """Chạy nhiều model với cùng phương pháp đánh giá và danh sách metric."""

    def __init__(
        self,
        eval_method,  # Đối tượng chuẩn bị split và đánh giá từng model.
        models,  # Danh sách model cần so sánh trên cùng các tập dữ liệu.
        metrics,  # Danh sách metric cần tính cho model.
        show_validation=True,  # Có tính và trả thêm điểm validation hay không.
        save_dir=None,  # JSON/TXT root; None uses data/experiment.
    ):
        self.eval_method = eval_method
        self.metrics = self._validate_metrics(metrics)
        self.models = self._validate_models(models, self.metrics)
        self.show_validation = show_validation
        self.save_dir = save_dir
        self.result = None
        self.val_result = None
        self.output_file = None

    @staticmethod
    def _validate_models(input_models, metrics):
        if not hasattr(input_models, '__len__'):
            raise ValueError('models have to be an array but {}'.format(type(input_models)))
        if not input_models:
            raise ValueError('At least one model is required')
        required = ['fit']
        if any(isinstance(metric, RankingMetric) for metric in metrics):
            required.append('rank')
        if any(isinstance(metric, RatingMetric) for metric in metrics):
            required.append('score')
        for model in input_models:
            if not isinstance(getattr(model, 'name', None), str) or not model.name:
                raise ValueError('Every model must have a non-empty name')
            for method in required:
                if not callable(getattr(model, method, None)):
                    raise ValueError(f'Model {model.name} must implement {method}()')
        return list(input_models)

    @staticmethod
    def _validate_metrics(input_metrics):
        if not hasattr(input_metrics, '__len__'):
            raise ValueError('metrics have to be an array but {}'.format(type(input_metrics)))
        valid_metrics = []
        for metric in input_metrics:
            if not isinstance(metric, (RankingMetric, RatingMetric)):
                raise ValueError('Only RankingMetric or RatingMetric instances are supported')
            valid_metrics.append(metric)
        return valid_metrics

    def _create_result(self):
        self.result = ExperimentResult()
        if self.show_validation and self.eval_method.val_set is not None:
            self.val_result = ExperimentResult()

    def run(self):
        """Chạy các model, in bảng điểm và lưu kết quả theo cấu hình."""
        self.val_result = None
        self._create_result()
        for model in self.models:
            test_result, val_result = self.eval_method.evaluate(model=model, metrics=self.metrics, show_validation=self.show_validation)
            self.result.append(test_result)
            if self.val_result is not None:
                self.val_result.append(val_result)
        output = ''
        if self.val_result is not None:
            output += '\nVALIDATION:\n...\n{}'.format(self.val_result)
        output += '\nTEST:\n...\n{}'.format(self.result)
        print(output)

        timestamp = datetime.now().strftime('%Y-%m-%d_%H-%M-%S-%f')
        save_dir = get_cache_dir() if self.save_dir is None else Path(self.save_dir)
        output_dir = save_dir / "experiment"
        output_dir.mkdir(parents=True, exist_ok=True)

        self.output_file = output_dir / f"evaluation-{timestamp}.json"
        
        seed = getattr(self.eval_method, 'seed', None)
        if isinstance(seed, Integral):
            seed = int(seed)  # Chuyển số nguyên NumPy thành kiểu JSON hỗ trợ.
        threshold = getattr(self.eval_method, 'rating_threshold', None)
        exclude_unknowns = getattr(self.eval_method, 'exclude_unknowns', None)
        report = {
            'schema_version': 1,
            'evaluation_method': type(self.eval_method).__name__,
            'rating_threshold': None if threshold is None else float(threshold),
            'exclude_unknowns': None if exclude_unknowns is None else bool(exclude_unknowns),
            'seed': seed,
            'undefined_value': None,
            'test': self.result.to_records(),
            'validation': self.val_result.to_records() if self.val_result is not None else [],
        }
        split_by = getattr(self.eval_method, 'split_by', None)
        if split_by is not None:
            report['split_by'] = split_by
        self.output_file.write_text(json.dumps(report, ensure_ascii=False, indent=2,
                                               allow_nan=False), encoding='utf-8')
        self.output_file.with_suffix('.txt').write_text(output, encoding='utf-8')
        return self.result
