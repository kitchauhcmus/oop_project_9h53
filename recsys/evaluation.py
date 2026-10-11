"""Điểm import chung, giữ tương thích với ví dụ và mã tích hợp ban đầu.

Công thức và luồng đánh giá đã được tách sang các module theo trách nhiệm.
"""
from .contracts import Interaction, Split, ScoringModel, validate
from .metrics import Metric, TopKMetric, RecallAtK, NDCGAtK, AUC
from .splitting import RatioSplitter
from .result import EvaluationResult
from .evaluator import Evaluator
from .experiment import Experiment

__all__ = [
    "Interaction", "Split", "ScoringModel", "validate", "Metric", "TopKMetric",
    "RecallAtK", "NDCGAtK", "AUC", "RatioSplitter", "EvaluationResult",
    "Evaluator", "Experiment",
]
