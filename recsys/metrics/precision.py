"""Precision at K, with the fixed-K denominator used by Cornac."""

from numbers import Integral

import numpy as np

from .ranking import RankingMetric


class Precision(RankingMetric):
    """Fraction of requested recommendation slots occupied by positive items."""

    def __init__(self, k=-1):
        super().__init__(name=f"Precision@{k}", k=k, higher_better=True)

    def compute(self, gt_pos, pd_rank, **kwargs):
        if gt_pos is None or pd_rank is None:
            raise ValueError("gt_pos and pd_rank are required")
        positives, ranking = np.asarray(gt_pos), np.asarray(pd_rank)
        if positives.ndim != 1 or ranking.ndim != 1:
            raise ValueError("gt_pos and pd_rank must be one-dimensional")
        if not isinstance(self.k, Integral):
            raise ValueError("compute requires a scalar K; expand K lists with BaseMethod")
        top_items = ranking[:self.k] if self.k > 0 else ranking
        denominator = self.k if self.k > 0 else len(top_items)
        if denominator == 0:
            return float("nan")
        return float(np.count_nonzero(np.isin(top_items, positives)) / denominator)
