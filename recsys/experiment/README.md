# Experiment và Result

## Class Experiment

`__init__()`: nhận phương pháp đánh giá, models, metrics và cấu hình lưu kết quả; kiểm tra đầu vào và lưu cấu hình.

`_validate_models()`: kiểm tra danh sách model không rỗng, mỗi model có tên và hai phương thức `fit()`, `rank()`; trả danh sách model hợp lệ.

`_validate_metrics()`: kiểm tra mỗi metric thuộc lớp RankingMetric; trả danh sách metric hợp lệ.

`_create_result()`: khởi tạo nơi chứa kết quả test và validation nếu có sử dụng.

`run()`: lần lượt đánh giá các model, gom kết quả, in bảng và lưu JSON/TXT; trả ExperimentResult chứa kết quả test.

## Class Result

`__init__()`: lưu tên model, điểm trung bình của từng metric và điểm chi tiết theo user.

`__str__()`: chuyển kết quả một model thành chuỗi bảng để hiển thị.

## Class ExperimentResult

`to_records()`: chuyển kết quả nhiều model thành danh sách bản ghi gồm tên model và điểm tổng hợp để lưu JSON; giá trị không xác định được chuyển thành `null` khi ghi file.

`__str__()`: chuyển kết quả nhiều model thành chuỗi bảng so sánh.

## Hàm hỗ trợ

`_table_format()`: nhận dữ liệu, tiêu đề và nhãn hàng, căn chỉnh các cột rồi trả chuỗi bảng văn bản.

## Luồng sử dụng

```text
RatioSplit(...) hoặc BaseMethod.from_splits(...)
→ kiểm tra dữ liệu và tạo Dataset
→ Experiment(eval_method=..., models=[...], metrics=[...])
→ run()
→ evaluate() cho từng model
→ Result của từng model → ExperimentResult → bảng và JSON/TXT
```

Các model dùng cùng đối tượng chia dữ liệu để so sánh trên cùng train/test/validation.
Truyền metrics dạng list, ví dụ `[AUC(), Recall(10), NDCG([5, 10])]`.
K được kiểm tra khi tạo metric; `evaluate()` gọi `organize_metrics()` để mở rộng
nhiều K trước khi huấn luyện. Quy tắc chia tập xem trong
[Eval Methods](../eval_methods/README.md), cách tính điểm xem trong
[Metrics](../metrics/README.md).

`run()` mặc định lưu vào `output/evaluation`; truyền `save_dir` để đổi nơi lưu.
Đây là kết quả đánh giá, không phải file model để Serving nạp.
