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

## Ghi chú chạy thử

Chạy tại thư mục gốc repo sau khi cài thư viện chung:

```powershell
python -m pip install -r requirements.txt
python -m examples.evaluation_demo
python -m examples.movielens_experiment --data "C:\data\ml-100k\u.data" --iterations 1
```

Data Layer nằm trong `recsys/data`, `recsys/datasets`, `recsys/utils`.
Ví dụ MovieLens đọc UIRT, chia ngẫu nhiên với RatioSplit, chạy các model và xuất
AUC, NDCG@10, Recall@10 cùng thời gian. Timestamp được giữ trong Dataset;
RatioSplit không chia theo thời gian. `--iterations 1` dùng để chạy thử nhanh.

Bảng và JSON/TXT do Experiment xuất ra là kết quả dùng để báo cáo hoặc đối chiếu
benchmark. Khi so sánh với hệ thống khác, cần cùng dữ liệu chia tập, ngưỡng rating,
K và quy tắc chọn ứng viên. Các unit test chỉ kiểm tra tính đúng của code;
không chạy Cornac để tạo bảng benchmark. Xem [hướng dẫn test](../../tests/README.md).

Khi xuất JSON, seed kiểu số nguyên NumPy được chuyển thành số nguyên Python; seed `None` được ghi thành `null`.
