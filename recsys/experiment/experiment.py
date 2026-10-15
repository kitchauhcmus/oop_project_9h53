import json
from pathlib import Path
from datetime import datetime
from .result import ExperimentResult
from ..metrics.ranking import RankingMetric

class Experiment:
    """Chạy nhiều model với cùng phương pháp đánh giá và danh sách metric."""

    def __init__(
        self,
        eval_method,  # Đối tượng chuẩn bị split và đánh giá từng model.
        models,  # Danh sách model cần so sánh trên cùng các tập dữ liệu.
        metrics,  # Danh sách metric cần tính cho model.
        show_validation=True,  # Có tính và trả thêm điểm validation hay không.
        verbose=False,  # Bật để in thông tin và tiến trình chạy.
        save_dir=None,  # Thư mục lưu JSON/TXT; None dùng output/evaluation.
    ):
        self.eval_method = eval_method
        self.models = self._validate_models(models)
        self.metrics = self._validate_metrics(metrics)
        self.show_validation = show_validation
        self.verbose = verbose
        self.save_dir = save_dir
        self.result = None
        self.val_result = None
        self.output_file = None

    @staticmethod
    def _validate_models(input_models):
        if not hasattr(input_models, '__len__'):
            raise ValueError('models have to be an array but {}'.format(type(input_models)))
        if not input_models:
            raise ValueError('At least one model is required')
        for model in input_models:
            if not isinstance(getattr(model, 'name', None), str) or not model.name:
                raise ValueError('Every model must have a non-empty name')
            for method in ('fit', 'rank', 'transform'):
                if not callable(getattr(model, method, None)):
                    raise ValueError(f'Model {model.name} must implement {method}()')
        return list(input_models)

    @staticmethod
    def _validate_metrics(input_metrics):
        if not hasattr(input_metrics, '__len__'):
            raise ValueError('metrics have to be an array but {}'.format(type(input_metrics)))
        valid_metrics = []
        for metric in input_metrics:
            if not isinstance(metric, RankingMetric):
                raise ValueError('Only recsys.metrics.RankingMetric instances are supported')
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
        if self.verbose:
            self.eval_method.verbose = self.verbose
            for model in self.models:
                model.verbose = self.verbose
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
        save_dir = Path('output/evaluation' if self.save_dir is None else self.save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        self.output_file = save_dir / f'evaluation-{timestamp}.json'
        report = {
            'schema_version': 1,
            'evaluation_method': type(self.eval_method).__name__,
            'rating_threshold': getattr(self.eval_method, 'rating_threshold', None),
            'exclude_unknowns': getattr(self.eval_method, 'exclude_unknowns', None),
            'seed': getattr(self.eval_method, 'seed', None),
            'undefined_value': None,
            'test': self.result.to_records(),
            'validation': self.val_result.to_records() if self.val_result is not None else [],
        }
        self.output_file.write_text(json.dumps(report, ensure_ascii=False, indent=2,
                                               allow_nan=False), encoding='utf-8')
        self.output_file.with_suffix('.txt').write_text(output, encoding='utf-8')
        return self.result
