from abc import ABC, abstractmethod
from functools import lru_cache
from numbers import Integral, Real

import numpy as np


_MAX_PRECOMPUTED_K = 65_536


@lru_cache(maxsize=32)
def _position_discounts(length):
    return 1.0 / np.log2(np.arange(length) + 2)


class RankingMetric(ABC):
    """Define the shared interface for ranking metrics."""

    def __init__(
        self,
        name=None,
        k=-1,  # Use -1 to include the full ranking.
        higher_better=True,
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
    """Reward rankings that place relevant items near the top."""

    def __init__(self, k=-1):
        super().__init__(name='NDCG@{}'.format(k), k=k)
        if isinstance(k, Integral) and 0 < k <= _MAX_PRECOMPUTED_K:
            _position_discounts(int(k))

    @staticmethod
    def dcg_score(
        gt_pos,
        pd_rank,
        k=-1,
    ):
        """Sum the position discounts of relevant items in the ranking."""
        top_items = pd_rank[:k] if k > 0 else pd_rank
        relevant = np.isin(top_items, gt_pos)
        # Large cutoffs only need as many discounts as there are ranked items.
        length = int(k) if 0 < k <= _MAX_PRECOMPUTED_K else len(relevant)
        discounts = _position_discounts(length)[:len(relevant)]
        return np.sum(relevant * discounts)

    def compute(self, gt_pos, pd_rank, **kwargs):
        """Divide the predicted ranking's gain by the ideal ranking's gain."""
        dcg = self.dcg_score(gt_pos, pd_rank, self.k)
        idcg = self.dcg_score(gt_pos, gt_pos, self.k)
        ndcg = dcg / idcg
        return ndcg

class Recall(RankingMetric):
    """Measure the fraction of relevant items retrieved in the top K."""

    def __init__(self, k=-1):
        super().__init__(name='Recall@{}'.format(k), k=k)

    def compute(self, gt_pos, pd_rank, **kwargs):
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
        item_indices,
        pd_scores,
        gt_pos,
        gt_neg=None,
        **kwargs,
    ):
        """Compare aligned candidate scores, using other items as negatives by default."""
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
