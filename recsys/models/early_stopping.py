from typing import Callable

import numpy as np


class EarlyStopping:
    """Theo dõi chỉ số validation qua từng epoch và lưu lại trạng thái tốt nhất."""

    def __init__(
        self,
        patience: int = 3,
        min_delta: float = 0.0,
        higher_better: bool = False,
    ) -> None:
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.higher_better = bool(higher_better)
        self.best_value: float | None = None
        self.best_epoch: int | None = None
        self.best_state: dict[str, np.ndarray] | None = None
        self._no_improve_count: int = 0

    def update(
        self,
        value: float,
        epoch: int,
        snapshot: Callable[[], dict[str, np.ndarray]],
    ) -> bool:
        """Cập nhật kết quả epoch hiện tại; trả về True nếu cần dừng sớm."""
        metric_val = float(value)
        if not np.isfinite(metric_val):
            self._no_improve_count += 1
            return self._no_improve_count >= self.patience

        if self.best_value is None:
            improved = True
        elif self.higher_better:
            improved = metric_val > self.best_value + self.min_delta
        else:
            improved = metric_val < self.best_value - self.min_delta

        if improved:
            self.best_value = metric_val
            self.best_epoch = int(epoch)
            self.best_state = {k: v.copy() for k, v in snapshot().items()}
            self._no_improve_count = 0
            return False

        self._no_improve_count += 1
        return self._no_improve_count >= self.patience
