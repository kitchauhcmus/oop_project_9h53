from abc import ABC, abstractmethod

import numpy as np


class RatingMetric(ABC):
    """Base class for metrics that compare observed and predicted ratings."""

    def __init__(self, name=None, higher_better=False):
        self.type = 'rating'
        self.name = name
        self.higher_better = higher_better

    @abstractmethod
    def compute(self, gt_ratings, pd_ratings, **kwargs):
        pass

    @staticmethod
    def _errors(gt_ratings, pd_ratings):
        actual = np.asarray(gt_ratings, dtype=float)
        predicted = np.asarray(pd_ratings, dtype=float)
        if actual.ndim != 1 or actual.shape != predicted.shape:
            raise ValueError('Ratings must be one-dimensional arrays of equal length')
        return actual - predicted


class MAE(RatingMetric):
    """Mean absolute error."""

    def __init__(self):
        super().__init__(name='MAE')

    def compute(self, gt_ratings, pd_ratings, weights=None, **kwargs):
        errors = self._errors(gt_ratings, pd_ratings)
        return float(np.average(np.abs(errors), weights=weights))


class MSE(RatingMetric):
    """Mean squared error."""

    def __init__(self):
        super().__init__(name='MSE')

    def compute(self, gt_ratings, pd_ratings, weights=None, **kwargs):
        errors = self._errors(gt_ratings, pd_ratings)
        return float(np.average(np.square(errors), weights=weights))


class RMSE(MSE):
    """Root mean squared error."""

    def __init__(self):
        super().__init__()
        self.name = 'RMSE'

    def compute(self, gt_ratings, pd_ratings, weights=None, **kwargs):
        return float(np.sqrt(super().compute(gt_ratings, pd_ratings, weights)))
