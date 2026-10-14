# Experiment và Result

**Luồng thực hiện:** nhận phương pháp đánh giá, models và metrics → kiểm tra đầu vào → đánh giá từng model → gom Result → in bảng và lưu JSON/TXT.

Class **Experiment** trong [experiment.py](experiment.py) chạy nhiều model
trên cùng phương pháp đánh giá và các tập dữ liệu đã chuẩn bị.
`__init__()` nhận cấu hình; `_validate_models()` kiểm tra tên model và các phương
thức `fit`, `rank`, `transform`; `_validate_metrics()` kiểm tra các đối tượng
RankingMetric.

Hàm `run()` gọi `_create_result()` để chuẩn bị nơi chứa kết quả, rồi lần lượt gọi
`eval_method.evaluate()` cho từng model. Kết quả test được thêm vào `result`;
kết quả validation được thêm vào `val_result` khi có sử dụng. Cuối cùng hàm
in bảng, lưu file và trả danh sách kết quả test. Mỗi hàng là một model;
các cột là metrics đã chọn cùng thời gian huấn luyện/đánh giá.

Class **Result** trong [result.py](result.py) chứa kết quả của một model:
`model_name` là tên, `metric_avg_results` chứa điểm trung bình và thời gian,
còn `metric_user_results` chứa điểm của từng user. `__str__()` gọi hàm
`_table_format()` để trình bày thành bảng.

Class **ExperimentResult** chứa nhiều Result. `__str__()` ghép thành bảng so sánh,
còn `to_records()` chuyển thành danh sách bản ghi gồm `model` và `metrics` để ghi
JSON. Số được giữ đầy đủ độ chính xác khi xuất JSON; giá trị không xác định được
ghi thành `null`, không phải 0. Bảng hiển thị làm tròn đến bốn chữ số thập phân.
