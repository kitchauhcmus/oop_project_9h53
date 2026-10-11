"""Ba metric xếp hạng tự triển khai, không phụ thuộc Cornac."""
from abc import ABC, abstractmethod
from math import log2
from typing import Mapping
from collections.abc import Mapping as MappingABC
from .contracts import validate_number


class Metric(ABC):
    """Giao diện chung: kiểm tra đầu vào rồi gọi công thức của lớp con."""
    @property
    @abstractmethod
    def name(self) -> str:
        pass

    def compute(self, scores: Mapping[str, float], positives: set[str]) -> float | None:
        """Nhận điểm theo ID và tập positive; None nghĩa là không đủ dữ liệu để chấm."""
        if not isinstance(scores, MappingABC):
            raise ValueError("Scores must be a mapping from item IDs to numbers")
        if not isinstance(positives, (set, frozenset)):
            raise ValueError("Positives must be a set of item IDs")
        if any(not isinstance(item, str) or not item for item in scores):
            raise ValueError("Candidate IDs must be non-empty strings")
        if any(not isinstance(item, str) or not item for item in positives):
            raise ValueError("Positive IDs must be non-empty strings")
        for value in scores.values():
            validate_number(value, "Score")
        if not positives <= scores.keys():
            raise ValueError("Every positive must belong to the candidate set")
        if not positives:
            return None
        return self._compute(scores, positives)

    @abstractmethod
    def _compute(self, scores: Mapping[str, float], positives: set[str]) -> float | None:
        pass


class TopKMetric(Metric):
    """Quản lý K hợp lệ và cách lấy danh sách K item có điểm cao nhất."""
    def __init__(self, k: int = 10):
        if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
            raise ValueError("k must be a positive integer")
        self._k = k

    @property
    def k(self):
        return self._k

    def ranked(self, scores):
        # Khi hòa điểm, xếp ID item theo thứ tự từ điển để kết quả ổn định.
        return sorted(scores, key=lambda item: (-scores[item], item))[:self.k]


class RecallAtK(TopKMetric):
    """Tỷ lệ item positive tìm được trong K vị trí đầu."""
    @property
    def name(self):
        return f"Recall@{self.k}"

    def _compute(self, scores, positives):
        # Giao hai tập cho số item đúng; mẫu số là toàn bộ positive, không phải K.
        return len(set(self.ranked(scores)) & positives) / len(positives)


class NDCGAtK(TopKMetric):
    """Chấm thứ tự xếp hạng bằng độ liên quan nhị phân, chuẩn hóa về [0, 1]."""
    @property
    def name(self):
        return f"NDCG@{self.k}"

    def _compute(self, scores, positives):
        # enumerate bắt đầu từ 0 nên vị trí + 1 trong công thức trở thành i + 2.
        dcg = sum(1 / log2(i + 2) for i, item in enumerate(self.ranked(scores)) if item in positives)
        # Danh sách lý tưởng đặt nhiều nhất min(K, số positive) item đúng lên đầu.
        ideal = sum(1 / log2(i + 2) for i in range(min(self.k, len(positives))))
        return dcg / ideal


class AUC(Metric):
    """Tỷ lệ thắng của cặp positive-negative; hòa được nửa điểm."""
    @property
    def name(self):
        return "AUC"

    def _compute(self, scores, positives):
        # Gom theo điểm rồi duyệt tăng dần: O(n log n); mỗi cặp hòa được 0,5 điểm.
        negative_count = len(scores) - len(positives)
        if not negative_count:
            return None
        groups = {}
        for item, score in scores.items():
            group = groups.setdefault(score, [0, 0])
            group[0 if item in positives else 1] += 1
        wins = 0.0
        negatives_below = 0
        for score in sorted(groups):
            positive, negative = groups[score]
            # Positive thắng mọi negative ở nhóm điểm thấp hơn, hòa nhóm hiện tại.
            wins += positive * (negatives_below + 0.5 * negative)
            negatives_below += negative
        return wins / (len(positives) * negative_count)
