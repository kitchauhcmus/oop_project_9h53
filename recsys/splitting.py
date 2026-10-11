"""Chia dữ liệu độc lập với việc huấn luyện và tính metric."""
from random import Random
import warnings
from typing import Sequence
from .contracts import Interaction, Split, validate, validate_number


class RatioSplitter:
    """Chia theo từng user, giữ ít nhất một tương tác trong train.

    User chỉ có một tương tác nằm hoàn toàn trong train. Item mới có thể
    xuất hiện trong test; evaluator sẽ loại và đếm rõ các bản ghi đó.
    """
    def __init__(self, test_size: float = 0.2, seed: int = 123):
        validate_number(test_size, "test_size")
        if isinstance(test_size, bool) or not 0 < test_size < 1:
            raise ValueError("test_size must be between 0 and 1")
        self.test_size, self.seed = test_size, seed
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError("seed must be an integer for reproducibility")

    def split(self, data: Sequence[Interaction]) -> Split:
        validate(data)
        if not data:
            raise ValueError("Cannot split empty data")
        users = {}
        for row in data:
            users.setdefault(row.user_id, []).append(row)
        rng = Random(self.seed)
        train, test = [], []
        for user in sorted(users):
            rows = sorted(users[user], key=lambda row: row.item_id)
            rng.shuffle(rows)
            n = min(len(rows) - 1, max(1, int(len(rows) * self.test_size)))
            test.extend(rows[:n])
            train.extend(rows[n:])
        if not test:
            raise ValueError("Empty test: each user has only one interaction; collect more data or supply an explicit split")
        train_items = {row.item_id for row in train}
        unknown = sum(row.item_id not in train_items for row in test)
        if unknown == len(test):
            warnings.warn(
                f"All {unknown} test interactions have unknown items; warm-start metrics will be undefined. "
                "Use more overlapping data or an explicitly agreed split; no rows were moved.",
                UserWarning, stacklevel=2,
            )
        return Split(tuple(train), tuple(test))
