"""Huấn luyện và đánh giá một model theo chính sách ứng viên thống nhất."""
import warnings
from collections.abc import Mapping
from typing import Sequence
from .contracts import Interaction, ScoringModel, validate, validate_number
from .metrics import Metric
from .result import EvaluationResult


class Evaluator:
    """Đánh giá user/item đã biết, loại toàn bộ item user đã thấy trong train.

    Positive là item test có rating >= threshold. Ứng viên chưa quan sát
    được coi là negative theo quy ước offline, không có nghĩa là bị ghét.
    Giá trị không xác định bị bỏ khỏi trung bình; báo riêng số user hợp lệ.
    """
    def __init__(self, metrics: Sequence[Metric], threshold: float = 4.0):
        if not isinstance(metrics, (list, tuple)) or any(not isinstance(m, Metric) for m in metrics):
            raise ValueError("Metrics must be a list or tuple of Metric objects")
        if not metrics or len({m.name for m in metrics}) != len(metrics):
            raise ValueError("Supply non-empty metrics with unique names")
        validate_number(threshold, "Threshold")
        self.metrics = tuple(metrics)
        self.threshold = threshold
        self._model = None

    def fit(self, model: ScoringModel, train: Sequence[Interaction]):
        """Huấn luyện bằng train; chỉ ghi nhận model sau khi fit thành công."""
        self._model = None
        validate(train)
        if not callable(getattr(model, "fit", None)) or not callable(getattr(model, "score", None)):
            raise ValueError("Model must implement callable fit and score")
        if not train:
            raise ValueError("Training data cannot be empty")
        seen = {}
        for row in train:
            seen.setdefault(row.user_id, set()).add(row.item_id)
        model.fit(tuple(train))
        self._seen = seen
        self._items = {row.item_id for row in train}
        self._model = model
        return self

    def evaluate(self, test: Sequence[Interaction]) -> EvaluationResult:
        """Chấm từng user trên cùng chính sách ứng viên rồi lấy trung bình hợp lệ."""
        if self._model is None:
            raise RuntimeError("Call Evaluator.fit before evaluate")
        validate(test)
        if not test:
            raise ValueError("Test data cannot be empty")
        users = {}
        for row in test:
            if row.item_id in self._seen.get(row.user_id, set()):
                raise ValueError("Train/test user-item overlap (data leakage)")
            users.setdefault(row.user_id, []).append(row)
        totals = {m.name: 0.0 for m in self.metrics}
        counts = {m.name: 0 for m in self.metrics}
        undefined = {m.name: 0 for m in self.metrics}
        unknown_users = unknown_items = no_positives = 0
        for user, rows in users.items():
            unknown_items += sum(row.item_id not in self._items for row in rows)
            if user not in self._seen:
                unknown_users += 1
                continue
            candidates = sorted(self._items - self._seen[user])
            # Chỉ positive thuộc catalog train mới có thể được model đánh giá.
            positives = {r.item_id for r in rows if r.rating >= self.threshold and r.item_id in self._items}
            if not positives:
                no_positives += 1
                continue
            scores = self._model.score(user, tuple(candidates))
            if not isinstance(scores, Mapping):
                raise ValueError("Model.score must return a mapping, not a list of pairs")
            scores = dict(scores)
            if scores.keys() != set(candidates):
                raise ValueError("Model must return exactly one score for every candidate")
            for metric in self.metrics:
                value = metric.compute(scores, positives)
                if value is not None:
                    validate_number(value, f"Metric {metric.name} result")
                    totals[metric.name] += value
                    counts[metric.name] += 1
                else:
                    undefined[metric.name] += 1
        empty_metrics = [name for name, count in counts.items() if count == 0]
        if empty_metrics:
            warnings.warn(
                f"No eligible users for {', '.join(empty_metrics)}; values remain None. "
                "Inspect skipped/undefined user counts and unknown-item interactions.",
                UserWarning, stacklevel=2,
            )
        return EvaluationResult(
            {name: totals[name] / count if count else None for name, count in counts.items()},
            counts, unknown_users, unknown_items, no_positives, len(users), undefined,
        )
