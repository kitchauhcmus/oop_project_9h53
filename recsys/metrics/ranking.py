from abc import ABC, abstractmethod
from functools import lru_cache
from numbers import Integral, Real

import numpy as np


@lru_cache(maxsize=32)
def _position_discounts(length):
    return np.log2(np.arange(length) + 2)

class RankingMetric(ABC):
    """Lớp trừu tượng quy định giao diện chung cho các metric xếp hạng."""

    def __init__(
        self,
        name=None,  # Tên metric hiển thị trong kết quả.
        k=-1,  # Số item Top-K; -1 xét toàn bộ danh sách.
        higher_better=True,  # True nếu điểm càng lớn thì chất lượng càng tốt.
    ):
        values = k if isinstance(k, (list, tuple, np.ndarray)) else [k]
        if isinstance(values, np.ndarray) and values.ndim != 1:
            raise ValueError('K must be an integer or a one-dimensional list of integers')
        if len(values) == 0 or any(
            isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral)
            or (value != -1 and value <= 0) for value in values
        ):
            raise ValueError('Each K must be a positive integer or -1; K lists cannot be empty')
        self.type = 'ranking'
        self.name = name
        self.k = k
        self.higher_better = higher_better

    @abstractmethod
    def compute(self, **kwargs):
        pass

class NDCG(RankingMetric):
    """Đo mức ưu tiên item liên quan ở các vị trí đầu danh sách."""

    def __init__(self, k=-1):
        super().__init__(name='NDCG@{}'.format(k), k=k)

    @staticmethod
    def dcg_score(
        gt_pos,  # ID các item positive trong dữ liệu đánh giá của user.
        pd_rank,  # ID item do model xếp theo điểm giảm dần.
        k=-1,  # Số item Top-K; -1 xét toàn bộ danh sách.
    ):
        """Tính tổng độ liên quan có giảm trọng số theo vị trí."""
        if k > 0:
            truncated_pd_rank = pd_rank[:k]
        else:
            truncated_pd_rank = pd_rank
        ranked_scores = np.isin(truncated_pd_rank, gt_pos).astype(int)
        gain = 2 ** ranked_scores - 1
        discounts = _position_discounts(len(ranked_scores))
        return np.sum(gain / discounts)

    def compute(
        self,
        gt_pos,  # ID các item positive trong dữ liệu đánh giá của user.
        pd_rank,  # ID item do model xếp theo điểm giảm dần.
        **kwargs,  # Nhận tham số bổ sung để dùng chung giao diện gọi metric.
    ):
        """Tính điểm metric từ các item liên quan và dự đoán của model."""
        dcg = self.dcg_score(gt_pos, pd_rank, self.k)
        idcg = self.dcg_score(gt_pos, gt_pos, self.k)
        ndcg = dcg / idcg
        return ndcg

class Recall(RankingMetric):
    """Đo tỷ lệ item liên quan được tìm thấy trong K vị trí đầu."""

    def __init__(self, k=-1):
        super().__init__(name='Recall@{}'.format(k), k=k)

    def compute(
        self,
        gt_pos,  # ID các item positive trong dữ liệu đánh giá của user.
        pd_rank,  # ID item do model xếp theo điểm giảm dần.
        **kwargs,  # Nhận tham số bổ sung để dùng chung giao diện gọi metric.
    ):
        """Tính điểm metric từ các item liên quan và dự đoán của model."""
        top_items = pd_rank[:self.k] if self.k > 0 else pd_rank
        return np.sum(np.isin(top_items, gt_pos)) / len(gt_pos)

class AUC(RankingMetric):
    """Compare positive and negative scores, with optional credit for ties."""

    def __init__(self, tie_weight=0.0):
        if (isinstance(tie_weight, (bool, np.bool_)) or not isinstance(tie_weight, Real)
                or not 0 <= tie_weight <= 1):
            raise ValueError('tie_weight must be a number between 0 and 1')
        self.tie_weight = float(tie_weight)
        name = 'AUC' if not self.tie_weight else f'AUC(tie_weight={self.tie_weight})'
        super().__init__(name=name)

    def compute(
        self,
        item_indices,  # ID các item ứng viên được xét khi tính AUC.
        pd_scores,  # Điểm dự đoán theo đúng thứ tự item_indices.
        gt_pos,  # ID các item positive trong dữ liệu đánh giá của user.
        gt_neg=None,  # ID item negative; None dùng các ứng viên ngoài gt_pos.
        **kwargs,  # Nhận tham số bổ sung để dùng chung giao diện gọi metric.
    ):
        """Tính điểm metric từ các item liên quan và dự đoán của model."""
        gt_pos_mask = np.isin(item_indices, gt_pos)
        gt_neg_mask = np.logical_not(gt_pos_mask) if gt_neg is None else np.isin(item_indices, gt_neg)
        scores = np.asarray(pd_scores)
        pos_scores = scores[gt_pos_mask]
        neg_scores = scores[gt_neg_mask]
        if len(pos_scores) == 0 or len(neg_scores) == 0:
            return float('nan')
        valid_pos = pos_scores[~np.isnan(pos_scores)]
        valid_neg = neg_scores[~np.isnan(neg_scores)]
        if len(valid_pos) == 0 or len(valid_neg) == 0:
            return 0.0
        sorted_neg = np.sort(valid_neg)
        lower = np.searchsorted(sorted_neg, valid_pos, side='left')
        wins = lower.sum()
        if self.tie_weight:
            upper = np.searchsorted(sorted_neg, valid_pos, side='right')
            wins += self.tie_weight * (upper - lower).sum()
        return float(wins / (len(pos_scores) * len(neg_scores)))
