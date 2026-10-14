# Evaluation Methods

**Luồng thực hiện:** dữ liệu tương tác → RatioSplit chia dữ liệu → BaseMethod tạo Dataset → huấn luyện model → xếp hạng và tính metrics → trả Result.

Class **RatioSplit** trong [ratio_split.py](ratio_split.py) kế thừa BaseMethod,
chia ngẫu nhiên dữ liệu thành train, validation và test. `__init__()` gọi
`validate_size()` để kiểm tra và tính kích thước các tập, rồi gọi `_split()`
để xáo trộn dữ liệu bằng seed và chia theo các kích thước đó. `_split()` gọi
`build()` của class cha để tạo Dataset.

Class **BaseMethod** trong [base_method.py](base_method.py) chuẩn bị dữ liệu,
huấn luyện và đánh giá model. `__init__()` khởi tạo cấu hình; `build()` kiểm tra
train/test, bỏ validation cũ và gọi `_build_datasets()` để tạo các Dataset dùng
chung ánh xạ ID. `from_splits()` được dùng khi bên gọi đã có các tập chia sẵn.

Khi Experiment gọi `evaluate()`, BaseMethod gọi `_reset()` để đặt lại trạng thái,
cho model học bằng `fit()` rồi đánh giá trên test và validation nếu được yêu cầu.
`organize_metrics()` kiểm tra loại metric, mở rộng các giá trị K và sắp danh sách.
Hàm `eval()` gọi `ranking_eval()` để tính điểm, rồi đóng gói thành Result;
`evaluate()` bổ sung thời gian chạy và trả kết quả test/validation.

Hàm **ranking_eval()** xác định positive theo ngưỡng rating, tạo tập ứng viên
và negative, gọi `model.rank()` rồi truyền kết quả cho từng metric qua `compute()`.
Sau đó hàm lấy trung bình điểm qua các user được đánh giá. User không có positive
trong tập kiểm tra được bỏ qua; nếu không có user hợp lệ, hàm cảnh báo và trả NaN,
không đổi thành 0. Khi bật `exclude_unknowns`, Dataset loại tương tác có user/item
chưa biết và bước đánh giá giới hạn ứng viên trong các item của train.
