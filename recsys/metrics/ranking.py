from abc import ABC, abstractmethod
import numpy as np

class RankingMetric(ABC):
    """Lớp trừu tượng quy định giao diện chung cho các metric xếp hạng."""

    def __init__(
        self,
        name=None,  # Tên metric hiển thị trong kết quả.
        k=-1,  # Số item Top-K; -1 xét toàn bộ danh sách.
        higher_better=True,  # True nếu điểm càng lớn thì chất lượng càng tốt.
    ):
        assert hasattr(k, '__len__') or k == -1 or k > 0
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
        discounts = np.log2(np.arange(len(ranked_scores)) + 2)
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
    """Đo tỷ lệ cặp có điểm positive cao hơn negative; hòa điểm tính là 0."""

    def __init__(self):
        super().__init__(name='AUC')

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
        pos_scores = pd_scores[gt_pos_mask]
        neg_scores = pd_scores[gt_neg_mask]
        ui_scores = np.repeat(pos_scores, len(neg_scores))
        uj_scores = np.tile(neg_scores, len(pos_scores))
        return (ui_scores > uj_scores).sum() / len(uj_scores)
