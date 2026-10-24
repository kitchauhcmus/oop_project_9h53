# Eval Methods

## Class RatioSplit

`__init__()`: nhận dữ liệu và cấu hình chia tập, khởi tạo phần chung qua BaseMethod, tính kích thước rồi gọi `_split()`.

`validate_size()`: nhận tỷ lệ hoặc số lượng tương tác, kiểm tra tính hợp lệ rồi trả `(train_size, val_size, test_size)`.

`_split()`: xáo trộn vị trí các tương tác theo seed, chia thành train, validation và test rồi gọi `build_datasets()`.

## Class BaseMethod

`__init__()`: lưu cấu hình đánh giá, khởi tạo bộ sinh số ngẫu nhiên, các bảng ánh xạ ID và trạng thái Dataset.

`total_users`, `total_items`: trả tổng số user và item trong bảng ánh xạ ID chung; đây là các property.

`build_datasets()`: kiểm tra train/test và từ chối cặp user–item xuất hiện ở nhiều tập, gọi `Dataset.build()` với ánh xạ tạm và chỉ thay trạng thái khi tất cả Dataset được tạo thành công của Data Layer để tạo các Dataset dùng chung ánh xạ ID; trả `self`.

`from_splits()`: nhận dữ liệu đã chia sẵn, tạo đối tượng BaseMethod và gọi `build_datasets()`; trả đối tượng đã có các Dataset.

`_reset()`: đặt lại bộ sinh số ngẫu nhiên và trạng thái test Dataset trước khi đánh giá; không đặt lại trọng số model.

`organize_metrics()`: kiểm tra danh sách metric, mở rộng các giá trị K, bỏ K trùng trong từng metric và sắp xếp theo tên; trả danh sách metric đã chuẩn hóa.

`eval()`: đánh giá model **đã huấn luyện trên một tập dữ liệu**, gọi `ranking_eval()` để tính điểm rồi trả một `Result`.

`evaluate()`: điều phối **huấn luyện → đánh giá test → đánh giá validation nếu yêu cầu → bổ sung thời gian chạy**, rồi trả `(test_result, val_result)`.

```text
evaluate()
├── model.fit(train_set, val_set)
├── eval(test_set) → test_result
└── eval(val_set)  → val_result [nếu yêu cầu và có validation]
```

## Các hàm hỗ trợ

`ranking_eval()`: xác định positive/negative của từng user, gọi model xếp hạng, tính các metric rồi trả điểm trung bình và điểm chi tiết theo user, thứ tự hai danh sách khớp với thứ tự metrics.

`pos_items()`: hàm con trong `ranking_eval()`, nhận ma trận tương tác và ID user, trả các item có rating từ ngưỡng positive trở lên; trả danh sách rỗng nếu tập không có user.

`_check_known_ids()`: kiểm tra user/item trong một Dataset có thuộc phạm vi train không; báo lỗi nếu có ID chưa biết. Được gọi khi không bật lọc unknown.

## Quy tắc đầu vào

- `RatioSplit` lấy kích thước từ `len(data)`. Nếu truyền `data_size`, giá trị phải bằng kích thước thực.
- `test_size`, `val_size` từ 0 đến dưới 1 là tỷ lệ, làm tròn lên; từ 1 trở lên là số lượng nguyên (ví dụ 2 hoặc 2.0). Không nhận 1.5, số âm, NaN, vô cực hoặc boolean.
- Train phải còn ít nhất một tương tác; test phải có ít nhất một tương tác. Validation có thể bằng 0 hoặc None.
- `RatioSplit` báo lỗi nếu đầu vào trùng cặp user–item, kể cả khác rating/timestamp. Người gọi cần quyết định giữ bản ghi nào trước khi chia; Evaluation không tự chọn.
- `build_datasets()` và `from_splits()` báo lỗi nếu train, test hoặc validation chứa chung cặp user–item, trước khi lọc unknown. Trùng trong riêng một tập vẫn do Dataset xử lý.
- `exclude_unknowns=True` có thể làm số dòng Dataset thực tế ít hơn kích thước chia ban đầu.
- `metrics` là list, ví dụ `[AUC(), Recall(10), NDCG([5, 10])]`. `organize_metrics()` mở rộng list K trước khi tính điểm.

Nếu tạo lại Dataset thất bại, train/test/validation và ánh xạ ID của lần tạo trước được giữ nguyên.
