"""Đối tượng lưu kết quả; không huấn luyện model hoặc tính metric."""
from dataclasses import dataclass, field


@dataclass
class EvaluationResult:
    """Điểm trung bình và thống kê; None không có nghĩa là điểm 0.

    excluded_unknown_items đếm bản ghi test có item mới (kể cả user mới),
    không đếm số ID item duy nhất. undefined_users đếm theo từng metric,
    chỉ sau khi đã loại user mới và user không có positive hợp lệ.
    """
    values: dict[str, float | None]
    evaluated_users: dict[str, int]
    skipped_unknown_users: int
    excluded_unknown_items: int
    skipped_no_positives: int
    total_test_users: int = 0
    undefined_users: dict[str, int] = field(default_factory=dict)
