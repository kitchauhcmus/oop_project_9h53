# Evaluation Layer

## 1. Giải thích code

Class **BaseMethod** chuẩn bị dữ liệu, huấn luyện và đánh giá model. Trong đó,
`__init__()` khởi tạo cấu hình; `build()` kiểm tra train/test, xóa trạng thái
validation cũ và gọi `_build_datasets()` để tạo các Dataset dùng chung ánh xạ ID.
`organize_metrics()` kiểm tra, mở rộng các giá trị K và sắp danh sách metric.
`evaluate()` điều phối việc huấn luyện, đánh giá và đo thời gian; `eval()` gọi
`ranking_eval()` rồi đóng gói điểm thành `Result`. Hàm `ranking_eval()` tạo tập
ứng viên cho từng user, gọi model xếp hạng và lấy trung bình metrics. Nếu không
có user có positive để đánh giá, hàm cảnh báo và trả NaN, không đổi thành 0.
`from_splits()` tạo đối tượng từ các tập đã chia sẵn; `_reset()` đặt lại trạng thái
trước mỗi lần đánh giá.

Class **RatioSplit** kế thừa BaseMethod, chia ngẫu nhiên dữ liệu thành train,
validation và test. `__init__()` gọi `validate_size()` để tính kích thước các tập,
rồi gọi `_split()` để xáo trộn bằng seed và chia dữ liệu. Sau đó `_split()` gọi
`build()` của class cha để tạo Dataset. Tập test phải có ít nhất một tương tác;
validation có thể không dùng. Cách chia này không bảo đảm tất cả user/item trong
test đã xuất hiện trong train.

Class **RankingMetric** quy định giao diện `compute()` chung cho các metric.
Các class **AUC**, **NDCG** và **Recall** triển khai cách tính riêng; NDCG dùng
thêm `dcg_score()` để tính DCG và IDCG. Công thức, dữ liệu đầu vào và ý nghĩa
được trình bày ở phần 2.

Class **Experiment** chạy nhiều model trên cùng phương pháp đánh giá.
`_validate_models()` và `_validate_metrics()` kiểm tra đối tượng được truyền vào;
`_create_result()` chuẩn bị nơi chứa kết quả. `run()` lần lượt gọi `evaluate()`,
in bảng so sánh và lưu kết quả JSON cùng bảng TXT trong `save_dir` (mặc định
`output/evaluation`). Đường dẫn JSON nằm ở `output_file`; hàm không tự lưu model.

Class **Result** lưu tên model, điểm trung bình và điểm từng user.
Class **ExperimentResult** chứa kết quả của nhiều model; `__str__()` và hàm
`_table_format()` tạo bảng hiển thị, còn `to_records()` chuyển kết quả sang dạng
có thể ghi JSON. Giá trị không xác định được xuất thành `null`, không phải 0.

File `examples/evaluation_demo.py` minh họa luồng đánh giá bằng dữ liệu nhỏ;
`examples/movielens_experiment.py` chạy RatioSplit trên MovieLens.
Reader, Dataset, model chạy thử và một số tiện ích hiện vẫn dùng Cornac;
chưa kiểm thử tích hợp Data Layer/Models của nhóm vì các bạn chưa gửi code.

## 2. Recall@K, NDCG@K và AUC

**Input:** 

- **Recall và NDCG:** `gt_pos` là tập các item thực sự được xác định là positive trong dữ liệu đánh giá;
  `pd_rank` là danh sách các item được model xếp hạng theo điểm dự đoán từ cao xuống thấp.
  Truyền K khi tạo metric, ví dụ `Recall(k=3)`, `NDCG(k=3)`.
- **AUC:** `item_indices` chứa các item cần đánh giá, `pd_scores` chứa điểm dự đoán tương ứng theo cùng thứ tự. `gt_pos` chứa các item positive, còn `gt_neg` chứa các item negative. Nếu không truyền `gt_neg`, những item không thuộc `gt_pos` sẽ được xem là negative. AUC đánh giá trên toàn bộ tập ứng viên, không sử dụng K.

| Metric | Cách tính | Ý nghĩa |
| --- | --- | --- |
| **Recall@K** | Số positive trong Top-K / tổng số positive | Tìm đúng bao nhiêu item |
| **NDCG@K** | DCG / IDCG. DCG cộng `1/log2(vị trí+1)` cho mỗi positive trong Top-K; IDCG là điểm tối đa khi xếp positive lên đầu. | Xếp item phù hợp cao đến đâu |
| **AUC** | Số cặp có điểm positive **lớn hơn** điểm negative / tổng số cặp positive-negative. | Phân biệt positive và negative tốt đến mức nào |

**Quy ước AUC:** cặp hòa điểm đóng góp **0** vào tử số.
Ví dụ, nếu chỉ có một positive và một negative cùng điểm thì AUC bằng 0.

**Ví dụ:** Model xếp hạng A, B, C, D, E theo điểm giảm dần, không hòa điểm;
positive là {A, C, E}; negative là {B, D}; K = 3.

*Lưu ý:* Các item không thuộc tập positive được xem là negative để tính toán, nhưng không có nghĩa người dùng thực sự không thích chúng. Trong ví dụ này, item positive được tính là 1, item negative được tính là 0; vị trí xếp hạng bắt đầu từ 1.

**Recall@3**

- **Cách tính:** Top-3 là A, B, C, có 2 positive là A và C.
  Vậy `Recall@3 = 2/3 ≈ 0.6667`.
- **Ý nghĩa:** Model có tìm được nhiều item trong A, C, E ở Top-3 không?
  Đánh giá khả năng tìm lại item phù hợp, hạn chế bỏ sót.

**NDCG@3**

- **Cách tính:** A ở vị trí 1, C ở vị trí 3 nên
  `DCG = 1/log2(2) + 1/log2(4) = 1.5`. Xếp lý tưởng ba positive lên đầu thì
  `IDCG = 1 + 1/log2(3) + 1/log2(4) ≈ 2.1309`. Vậy `NDCG@3 ≈ 0.7039`.
- **Ý nghĩa:** Model có đưa A, C, E lên những vị trí đầu không?
  Đánh giá khả năng ưu tiên item phù hợp ở vị trí cao trong danh sách gợi ý.

**AUC**

- **Cách tính:** Có `3 × 2 = 6` cặp positive-negative. Positive có điểm cao hơn
  negative ở 3 cặp: (A, B), (A, D), (C, D). Không có cặp hòa nên `AUC = 3/6 = 0.5`.
- **Ý nghĩa:** Model có chấm điểm A, C, E cao hơn B, D không?
  Đánh giá khả năng phân biệt positive và negative trên toàn bộ tập ứng viên.

**Output:** Khi dữ liệu hợp lệ, Recall@K, NDCG@K và AUC trả về điểm từ **0 đến 1**, càng cao càng tốt. Recall@K và NDCG@K có thể trả `NaN` khi không có positive; AUC có thể trả `NaN` khi không có positive hoặc negative. Đây là kết quả không xác định, không phải điểm 0. Đầu vào không hợp lệ cũng có thể gây lỗi.

