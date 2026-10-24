# Ranking Metrics

## 1. Giải thích các hàm

### Class RankingMetric

`__init__()`: kiểm tra K rồi lưu tên metric, giá trị K và quy ước điểm cao hơn có tốt hơn hay không. K phải là số nguyên dương hoặc -1; có thể truyền list/tuple/mảng một chiều không rỗng gồm các K hợp lệ. Không chấp nhận boolean, số thực hoặc chuỗi. Sai cấu hình sẽ báo ValueError ngay khi tạo metric.

Ví dụ `Recall([5, 10])` cần đi qua `organize_metrics()` để thành hai metric trước khi gọi `compute()`. `compute()` của Recall/NDCG tính cho một K mỗi lần.

`compute()`: phương thức trừu tượng quy định giao diện tính điểm; các lớp metric con phải triển khai.

### Class NDCG

`__init__()`: nhận K và khởi tạo metric NDCG tại K.

`dcg_score()`: nhận các item positive và danh sách xếp hạng, tính tổng điểm liên quan có giảm trọng số theo vị trí; trả điểm DCG.

`compute()`: tính DCG của danh sách dự đoán và IDCG của thứ tự lý tưởng, trả `DCG / IDCG` cho một user.

### Class Recall

`__init__()`: nhận K và khởi tạo metric Recall tại K.

`compute()`: nhận các item positive và danh sách xếp hạng, trả tỷ lệ positive tìm được trong Top-K trên tổng số positive của một user.

### Class AUC

`__init__()`: khởi tạo metric AUC, không dùng giới hạn Top-K.

`compute()`: nhận ID ứng viên, điểm dự đoán tương ứng và các item positive/negative; trả tỷ lệ cặp có điểm positive lớn hơn negative. Trong code hiện tại, cặp hòa điểm đóng góp 0.

**Lưu ý chung:** các hàm `compute()` tính điểm cho một user; `ranking_eval()` tổng hợp điểm qua các user. Các hàm `__init__()` khởi tạo trạng thái, không trả kết quả đánh giá.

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

