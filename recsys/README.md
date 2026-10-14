# Evaluation Layer


## 1. Luồng xử lý

| Bước | File phụ trách và công việc |
| --- | --- |
| 1. Chuẩn bị | `examples/movielens_experiment.py` đọc MovieLens, chọn cách chia, model và metric. `examples/cornac_style_demo.py` dùng dữ liệu nhỏ có sẵn trong code. |
| 2. Chia dữ liệu | Trong `recsys/eval_methods/`: `ratio_split.py` chia ngẫu nhiên theo tỷ lệ; `stratified_split.py` chia trong từng nhóm người dùng hoặc item; `timestamp_split.py` chia theo thời gian; `cross_validation.py` chia nhiều lượt, lần lượt dùng từng phần làm test. Nếu đã chia sẵn, dùng `BaseMethod.from_splits()` trong `base_method.py`. |
| 3. Chạy model | `recsys/experiment/experiment.py` điều phối từng model và gọi phương pháp đánh giá. `base_method.py` gọi model học trên train, sau đó dự đoán và xếp hạng item cho từng người dùng. Các ví dụ dùng model từ Cornac: MostPop dựa vào độ phổ biến, MF học sở thích người dùng–item. |
| 4. Chấm điểm | `ranking_eval()` trong `base_method.py` xác định item phù hợp theo ngưỡng đánh giá (`rating_threshold`), gọi công thức trong `recsys/metrics/ranking.py` và lấy điểm trung bình qua các người dùng được đánh giá. Có thể tính thêm điểm validation. |
| 5. Xuất kết quả | `recsys/experiment/result.py` chứa kết quả và tạo bảng điểm; `experiment.py` in bảng, ghi log và lưu model khi có cấu hình. Ví dụ MovieLens ghi thêm file JSON vào `output/cornac_style/`. |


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

## 3. Chạy test

Thư mục `tests/` kiểm tra công thức và cách các thành phần phối hợp.

| File/thư mục | Mục đích |
| --- | --- |
| `tests/cornac_port/` | 36 test dựa trên Cornac gồm kiểm tra metric, chia dữ liệu và Experiment trong `recsys` |
| `tests/test_cornac_port_contract.py` | 3 test bổ sung: AUC tính hòa điểm là 0, chỉ xét negative được chỉ định và các thành phần dự án phối hợp được với model Cornac. |
| `tests/dataset/test_movielens.py` | 2 test trên MovieLens: cách chia khớp Cornac, không trùng cặp người dùng–item giữa các tập; điểm ba metric của MostPop/MF khớp Cornac trên test và validation. |

`tests/dataset/` chứa code test, không chứa dữ liệu thật. Các test nhỏ dùng dữ liệu
trong code hoặc `tests/cornac_port/fixtures/data.txt`, nên cần giữ file mẫu này.
Bộ 39 test nhỏ và bộ 2 test MovieLens chạy riêng để test nhỏ không cần tải dataset.

Mở Terminal trong VS Code chạy các lệnh dưới đây

**Chạy ví dụ nhỏ, không cần dataset:**

```powershell
.\.venv\Scripts\python.exe -m examples.cornac_style_demo
```

**Kiểm tra code:** 39 test nhỏ gồm công thức và cách các thành phần phối hợp, cuối mỗi lệnh có `OK` nghĩa là các test đã qua.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

**Chạy 2 test MovieLens:** cần dữ liệu tại `output/ml-100k/u.data`. Tải
[MovieLens 100K](https://files.grouplens.org/datasets/movielens/ml-100k.zip),
giải nén rồi đặt `u.data` đúng đường dẫn trên.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests/dataset -v
```

Báo cáo đối chiếu được lưu tại `output/dataset-tests/comparison.json`.

**Chạy MostPop và MF trên dữ liệu thật, xem AUC, NDCG@10, Recall@10:**

```powershell
.\.venv\Scripts\python.exe -m examples.movielens_experiment --data output/ml-100k/u.data --method ratio --iterations 25
```

