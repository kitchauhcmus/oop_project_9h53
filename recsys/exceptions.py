class RecSysException(Exception):
    """Lớp ngoại lệ cơ sở cho toàn hệ thống gợi ý."""
    pass

class DataError(RecSysException):
    """Lỗi khi dữ liệu rỗng, thiếu hoặc sai định dạng."""
    pass

class InvalidParameterError(RecSysException):
    """Lỗi khi tham số cấu hình hoặc tham số truy vấn không hợp lệ."""
    pass

class ModelNotFittedError(RecSysException):
    """Lỗi khi gọi dự đoán/gợi ý trước khi huấn luyện mô hình."""
    pass

class UnknownEntityError(RecSysException):
    """Lỗi khi truy vấn User hoặc Item không tồn tại trong tập huấn luyện."""
    pass

class RecommendationError(Exception):
    """Lỗi trong quá trình Recommend"""


class DataFormatError(RecommendationError, ValueError):
    """Lỗi khi Data không đúng Format"""
