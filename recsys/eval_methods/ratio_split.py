from math import ceil
from .base_method import BaseMethod
from cornac.utils.common import safe_indexing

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
        verbose=False,  # Bật để in thông tin và tiến trình chạy.
        **kwargs,  # Tùy chọn cho BaseMethod và data_size dùng tính kích thước split.
    ):
        super().__init__(data=data, rating_threshold=rating_threshold, seed=seed, exclude_unknowns=exclude_unknowns, verbose=verbose, **kwargs)
        self.train_size, self.val_size, self.test_size = self.validate_size(val_size=val_size, test_size=test_size, data_size=kwargs.get('data_size', len(data)))
        self._split()

    @staticmethod
    def validate_size(
        val_size,  # Tỷ lệ validation nếu < 1; từ 1 trở lên là số tương tác.
        test_size,  # Tỷ lệ test nếu < 1; từ 1 trở lên là số tương tác.
        data_size,  # Tổng số tương tác dùng để tính kích thước các tập.
    ):
        if val_size is None:
            val_size = 0.0
        elif val_size < 0:
            raise ValueError('val_size={} should be greater than zero'.format(val_size))
        elif val_size >= data_size:
            raise ValueError(f'val_size={val_size} should be smaller than data_size={data_size}')
        if test_size is None:
            test_size = 0.0
        elif test_size < 0:
            raise ValueError(f'test_size={test_size} should be greater than zero')
        elif test_size >= data_size:
            raise ValueError(f'test_size={test_size} should be smaller than data_size={data_size}')
        if val_size < 1:
            val_size = ceil(val_size * data_size)
        if test_size < 1:
            test_size = ceil(test_size * data_size)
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
        self.build(train_data=train_data, test_data=test_data, val_data=val_data)
