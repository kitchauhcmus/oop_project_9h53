import numpy as np
from cornac.utils.common import safe_indexing
from ..experiment.result import CVResult
from cornac.utils import get_rng
from cornac.data import Dataset
from .base_method import BaseMethod

class CrossValidation(BaseMethod):
    """Đánh giá qua nhiều phần dữ liệu rồi tổng hợp kết quả."""

    def __init__(self, data, n_folds=5, rating_threshold=1.0, partition=None, seed=None, exclude_unknowns=True, verbose=False, **kwargs):
        BaseMethod.__init__(self, data=data, rating_threshold=rating_threshold, seed=seed, exclude_unknowns=exclude_unknowns, verbose=verbose, **kwargs)
        self.n_folds = n_folds
        self.n_ratings = len(self.data)
        self.current_fold = 0
        self.current_split = None
        self._partition = self._validate_partition(partition)

    def _partition_data(self):
        """Gán mỗi tương tác vào một lượt đánh giá."""
        fold_size = int(self.n_ratings / self.n_folds)
        remain_size = self.n_ratings - fold_size * self.n_folds
        partition = np.repeat(np.arange(self.n_folds), fold_size)
        self.rng.shuffle(partition)
        if remain_size > 0:
            remain_partition = self.rng.choice(self.n_folds, size=remain_size, replace=True, p=None)
            partition = np.concatenate((partition, remain_partition))
        return partition

    def _validate_partition(self, partition):
        if partition is None:
            return self._partition_data()
        elif len(partition) != self.n_ratings:
            raise ValueError('The partition length must be equal to the number of ratings')
        elif len(set(partition)) != self.n_folds:
            raise ValueError('Number of folds in given partition different from %s' % self.n_folds)
        return partition

    def _get_train_test(self):
        if self.verbose:
            print('Fold: {}'.format(self.current_fold + 1))
        test_idx = np.where(self._partition == self.current_fold)[0]
        train_idx = np.where(self._partition != self.current_fold)[0]
        train_data = safe_indexing(self.data, train_idx)
        test_data = safe_indexing(self.data, test_idx)
        self.build(train_data=train_data, test_data=test_data, val_data=test_data)

    def _next_fold(self):
        if self.current_fold < self.n_folds - 1:
            self.current_fold = self.current_fold + 1
        else:
            self.current_fold = 0

    def evaluate(self, model, metrics, show_validation):
        result = CVResult(model.name)
        for _ in range(self.n_folds):
            self._get_train_test()
            new_model = model.clone()
            fold_result, _ = BaseMethod.evaluate(self, new_model, metrics, show_validation=False)
            result.append(fold_result)
            self._next_fold()
        result.organize()
        return (result, None)
