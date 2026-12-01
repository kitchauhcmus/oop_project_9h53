"""A global-rating-average baseline, also available as Cornac GlobalAvg."""

import numpy as np

from .base import BaseRecommender
from ..exceptions import DataError


class GlobalAvgRecommender(BaseRecommender):
    """Predict the training-rating mean for every known user-item pair."""

    def __init__(self, name="GlobalAvgRecommender", verbose: bool = False):
        super().__init__(name=name, verbose=verbose)
        self._mean = 0.0

    def _fit_internal(self, train_set):
        _, _, ratings = self._extract_triplets(train_set)
        if ratings.ndim != 1 or not np.isfinite(ratings).all():
            raise DataError("ratings must be a finite one-dimensional array")
        self._mean = float(np.mean(ratings, dtype=np.float64))

    def _score_all_items(self, inner_uid):
        return np.full(self._train_set.num_items, self._mean, dtype=float)
