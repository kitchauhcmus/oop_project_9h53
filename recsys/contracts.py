"""Kiểu dữ liệu và hợp đồng nối phần đánh giá với data/model của nhóm."""
from dataclasses import dataclass
from math import isfinite
from numbers import Real
from collections.abc import Sequence as SequenceABC
from typing import Mapping, Protocol, Sequence


@dataclass(frozen=True)
class Interaction:
    """Một tương tác bất biến; ID là chuỗi, rating là số hữu hạn."""
    user_id: str
    item_id: str
    rating: float


def validate_number(value, name: str) -> None:
    """Từ chối bool, chuỗi, số phức và số không hữu hạn trước khi tính toán."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real number")
    try:
        finite = isfinite(value)
    except OverflowError:
        finite = False
    if not finite:
        raise ValueError(f"{name} must be a finite real number")


def validate(data: Sequence[Interaction]) -> None:
    """Kiểm tra hợp đồng ở biên; bên gọi tự quyết định có cho phép rỗng không."""
    if not isinstance(data, SequenceABC) or isinstance(data, (str, bytes)):
        raise ValueError("Data must be a sequence of Interaction objects")
    seen = set()
    for row in data:
        if not isinstance(row, Interaction):
            raise ValueError("Each row must be an Interaction")
        if not isinstance(row.user_id, str) or not row.user_id or not isinstance(row.item_id, str) or not row.item_id:
            raise ValueError("User/item IDs must be non-empty strings")
        validate_number(row.rating, "Rating")
        key = (row.user_id, row.item_id)
        if key in seen:
            raise ValueError("Duplicate user-item interaction; aggregate duplicates first")
        seen.add(key)


@dataclass(frozen=True)
class Split:
    """Giữ cố định các bản ghi train/test để tái sử dụng cho nhiều model."""
    train: tuple[Interaction, ...]
    test: tuple[Interaction, ...]

    def __post_init__(self):
        """Chụp bản ghi thành tuple để sửa list đầu vào không làm đổi thí nghiệm."""
        validate(self.train)
        validate(self.test)
        object.__setattr__(self, "train", tuple(self.train))
        object.__setattr__(self, "test", tuple(self.test))


def validate_split(split: Split) -> None:
    """Kiểm tra phép chia trước khi Experiment huấn luyện bất kỳ model nào."""
    if not isinstance(split, Split):
        raise ValueError("Expected a Split")
    if not split.train or not split.test:
        raise ValueError("Train and test must both be non-empty")
    train_pairs = {(row.user_id, row.item_id) for row in split.train}
    if any((row.user_id, row.item_id) in train_pairs for row in split.test):
        raise ValueError("Train/test user-item overlap (data leakage)")


class ScoringModel(Protocol):
    """Hợp đồng cho model; có thể đáp ứng bằng adapter, không cần kế thừa."""
    def fit(self, train: Sequence[Interaction]) -> object: ...
    def score(self, user_id: str, item_ids: Sequence[str]) -> Mapping[str, float]: ...
