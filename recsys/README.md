# Evaluation Layer


## 1. Luồng xử lý

**Đầu vào:** dữ liệu người dùng–item–điểm đánh giá (thêm thời gian nếu cần),
model và danh sách metric. **Đầu ra:** điểm AUC, NDCG@K, Recall@K của từng model
trên test và, nếu có yêu cầu, validation.

**Luồng chính:** đọc dữ liệu → chia các tập → gọi Experiment → model học →
xếp hạng và tính metric cho từng người dùng → tổng hợp kết quả.
Train dùng để học; validation hỗ trợ chọn cấu hình; test dùng để đánh giá cuối cùng.

Ví dụ với `movielens_experiment.py --method ratio`, có thể đọc code theo thứ tự:

| Bước | File / hàm | Công việc |
| --- | --- | --- |
| 1. Chuẩn bị | `examples/movielens_experiment.py` | Đọc MovieLens bằng Reader của Cornac; chọn RatioSplit, model MostPop/MF và ba metric. Demo nhỏ trong `examples/cornac_style_demo.py` dùng dữ liệu đã chia sẵn. |
| 2. Tạo các tập dữ liệu | `recsys/eval_methods/ratio_split.py` và `base_method.py` | RatioSplit chia dữ liệu; BaseMethod dùng Dataset của Cornac để tạo train, validation, test và ánh xạ mã người dùng/item sang chỉ số. |
| 3. Điều phối và huấn luyện | `recsys/experiment/experiment.py` → `Experiment.run()` → `BaseMethod.evaluate()` trong `base_method.py` | Experiment lần lượt đưa từng model vào phương pháp đánh giá. BaseMethod gọi `model.fit(train_set, val_set)` để model học; validation có thể được model dùng trong quá trình học. |
| 4. Dự đoán và chấm điểm | `ranking_eval()` trong `base_method.py` → `recsys/metrics/ranking.py` | Với từng người dùng, lấy item phù hợp theo `rating_threshold`, tạo tập item cần xét, gọi `model.rank()` để lấy thứ hạng và điểm dự đoán. Sau đó gọi từng metric và lấy trung bình điểm qua những người dùng được đánh giá. Bỏ qua người không có positive trong tập đang đánh giá. |
| 5. Tổng hợp và xuất | `recsys/experiment/result.py`, `experiment.py` | Đóng gói điểm và thời gian chạy; Experiment gom kết quả của các model, in bảng và ghi log. Khi có `save_dir`, lưu model cho cách đánh giá không phải CrossValidation. Ví dụ MovieLens ghi thêm JSON vào `output/cornac_style/`. |


Các lựa chọn thay cho RatioSplit trong `recsys/eval_methods/`:

| File / cách dùng | Khi nào dùng? |
| --- | --- |
| `ratio_split.py` | Chia ngẫu nhiên theo tỷ lệ hoặc số lượng. |
| `stratified_split.py` | Chia trong từng nhóm người dùng hoặc item; có thể theo thời gian. |
| `timestamp_split.py` | Chia theo thời gian để dữ liệu cũ nằm trước dữ liệu mới. |
| `cross_validation.py` | Chạy nhiều lượt, lần lượt dùng từng phần làm test rồi tổng hợp điểm các lượt. |
| `BaseMethod.from_splits()` trong `base_method.py` | Nhận train/test và validation nếu có, khi dữ liệu đã chia sẵn. |

**Phạm vi code:** chia dữ liệu, đánh giá, công thức metric và tổng hợp kết quả dùng
các module trong `recsys`. Reader, Dataset và model MostPop/MF dùng thư viện Cornac cài sẵn.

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

