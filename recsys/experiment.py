"""Điều phối nhiều model trên cùng một phép chia dữ liệu."""
from typing import Mapping, Sequence
from collections.abc import Mapping as MappingABC
from .contracts import Split, ScoringModel, validate_split
from .metrics import Metric
from .evaluator import Evaluator
from .result import EvaluationResult


class Experiment:
    """Dùng cùng train/test cho mọi model; giữ nguyên ngoại lệ để phát hiện lỗi."""
    def __init__(self, split: Split, metrics: Sequence[Metric], threshold: float = 4.0):
        validate_split(split)
        Evaluator(metrics, threshold)
        self.split, self.metrics, self.threshold = split, tuple(metrics), threshold

    def run(self, models: Mapping[str, ScoringModel]) -> dict[str, EvaluationResult]:
        if not isinstance(models, MappingABC) or not models:
            raise ValueError("Supply at least one model")
        for name, model in models.items():
            if not isinstance(name, str) or not name:
                raise ValueError("Model names must be non-empty strings")
            if not callable(getattr(model, "fit", None)) or not callable(getattr(model, "score", None)):
                raise ValueError(f"Model {name} must implement fit and score")
        return {name: Evaluator(self.metrics, self.threshold).fit(model, self.split.train).evaluate(self.split.test)
                for name, model in models.items()}
