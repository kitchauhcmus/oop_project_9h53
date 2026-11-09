from math import ceil, isfinite
from numbers import Integral, Real
from .base_method import BaseMethod
from ..utils import safe_indexing

class RatioSplit(BaseMethod):
    """Chia ngẫu nhiên tương tác theo tỷ lệ train, validation và test."""

    def __init__(
        self,
        data,  # Dữ liệu tương tác đầu vào để chia và đánh giá.
        test_size=0.2,  # Tỷ lệ test nếu < 1; từ 1 trở lên là số tương tác.
        val_size=0.0,  # Tỷ lệ validation nếu < 1; từ 1 trở lên là số tương tác.
        rating_threshold=1.0,  # Rating từ ngưỡng này trở lên được xem là positive.
        seed=None,  # Seed để tái lập thao tác ngẫu nhiên với cùng dữ liệu.
        exclude_unknowns=True,  # Bật để loại user/item chưa có trong train khi tạo dữ liệu đánh giá.
        **kwargs,  # Tùy chọn cho BaseMethod; data_size nếu có phải bằng len(data).
    ):
        if data is None:
            raise ValueError('data must be a non-empty sized collection')
        try:
            actual_data_size = len(data)
        except TypeError as error:
            raise ValueError('data must be a non-empty sized collection') from error
        if actual_data_size == 0:
            raise ValueError('data must be a non-empty sized collection')
        if 'data_size' in kwargs and kwargs.pop('data_size') != actual_data_size:
            raise ValueError('data_size must equal len(data)')
        pairs = [(row[0], row[1]) for row in data]
        if len(set(pairs)) != len(pairs):
            raise ValueError('Duplicate user-item pairs must be resolved before splitting')
        super().__init__(data=data, rating_threshold=rating_threshold, seed=seed, exclude_unknowns=exclude_unknowns, **kwargs)
        self.train_size, self.val_size, self.test_size = self.validate_size(
            val_size=val_size, test_size=test_size, data_size=actual_data_size,
        )
        self._split()

    @staticmethod
    def validate_size(
        val_size,  # Tỷ lệ validation nếu < 1; từ 1 trở lên là số tương tác.
        test_size,  # Tỷ lệ test nếu < 1; từ 1 trở lên là số tương tác.
        data_size,  # Tổng số tương tác dùng để tính kích thước các tập.
    ):
        if isinstance(data_size, bool) or not isinstance(data_size, Integral) or data_size <= 0:
            raise ValueError('data_size must be a positive integer')

        def interaction_count(size, name):
            if size is None:
                return 0
            if isinstance(size, bool) or not isinstance(size, Real) or not isfinite(size) or size < 0:
                raise ValueError(f'{name} must be a finite non-negative number')
            if size < 1:
                return ceil(size * data_size)
            if size != int(size):
                raise ValueError(f'{name} must be a whole interaction count when >= 1')
            return int(size)

        val_size = interaction_count(val_size, 'val_size')
        test_size = interaction_count(test_size, 'test_size')
        val_test_size = val_size + test_size
        if val_test_size >= data_size:
            raise ValueError(f'val_size + test_size ({val_test_size}) should be smaller than data_size={data_size}')
        train_size = data_size - (val_size + test_size)
        return (int(train_size), int(val_size), int(test_size))

    def _split(self):
        if self.test_size == 0:
            raise ValueError("test_size must produce at least one test interaction")
        data_idx = self.rng.permutation(len(self.data))
        train_idx = data_idx[:self.train_size]
        test_idx = data_idx[-self.test_size:]
        val_idx = data_idx[self.train_size:-self.test_size]
        train_data = safe_indexing(self.data, train_idx)
        test_data = safe_indexing(self.data, test_idx)
        val_data = safe_indexing(self.data, val_idx) if len(val_idx) > 0 else None
        self.build_datasets(train_data=train_data, test_data=test_data, val_data=val_data)
