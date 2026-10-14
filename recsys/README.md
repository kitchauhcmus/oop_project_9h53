# Evaluation Layer


## 1. Luồng xử lý

Dữ liệu là người dùng
đã chấm điểm item nào (ví dụ item là phim), chọn model và ba cách chấm điểm:
AUC, NDCG, Recall. Chạy xong sẽ có bảng điểm để so sánh các model.

**Luồng chạy:** đọc dữ liệu → chia dữ liệu → cho model học → model xếp hạng item
→ tính điểm → in kết quả.

Dữ liệu được chia thành **train** để model học, **validation** để xem thử và
chọn cấu hình, **test** để kiểm tra kết quả cuối cùng.

Ví dụ khi chạy `movielens_experiment.py --method ratio`, cần dữ liệu tại `output/ml-100k/u.data`. Tải
[MovieLens 100K](https://files.grouplens.org/datasets/movielens/ml-100k.zip),
giải nén rồi đặt `u.data` đúng đường dẫn trên. Code đi theo các bước này:

| Bước | File phụ trách | File này làm gì? |
| --- | --- | --- |
| 1. Đọc dữ liệu | `examples/movielens_experiment.py` | Đọc dữ liệu MovieLens từ `u.data` để chạy hai model MostPop và MF, rồi tính AUC, NDCG@10 và Recall@10. Còn `examples/cornac_style_demo.py` là ví dụ nhỏ chạy MostPop với dữ liệu viết sẵn, không cần tải dataset. |
| 2. Chia dữ liệu | `recsys/eval_methods/ratio_split.py` và `base_method.py` | RatioSplit chia dữ liệu thành ba phần: train để học, validation để xem thử và chọn cấu hình, test để kiểm tra cuối cùng. BaseMethod chuyển từng phần sang dạng Dataset của Cornac, tức là sắp dữ liệu theo dạng model đọc được. |
| 3. Cho model học | `recsys/experiment/experiment.py` và `recsys/eval_methods/base_method.py` | Experiment cho các model chạy lần lượt, ví dụ chạy MostPop rồi đến MF. Với mỗi model, BaseMethod gọi `model.fit()` để model học từ dữ liệu train. Nếu có validation, tập này cũng được đưa vào để model dùng khi cần trong lúc học. |
| 4. Xem model gợi ý thế nào | `ranking_eval()` trong `base_method.py` và `recsys/metrics/ranking.py` | Với mỗi người dùng, model dự đoán điểm và xếp hạng các item. Code dùng AUC, NDCG và Recall để so kết quả đó với những item được xem là phù hợp từ đánh giá thật của người dùng, ví dụ chấm từ 4 sao trở lên nếu đặt ngưỡng là 4. Điểm cuối cùng là trung bình điểm metric của các người dùng được xét; ai không có item phù hợp trong tập đang kiểm tra thì được bỏ qua. |
| 5. In và lưu kết quả | `recsys/experiment/result.py` và `experiment.py` | `result.py` giữ điểm của từng model, thời gian chạy và tạo bảng để dễ xem. `experiment.py` in bảng ra Terminal, đồng thời ghi lại vào file log. Nếu chọn thư mục lưu bằng `save_dir`, code lưu thêm model đã học để dùng lại (không lưu model khi chạy CrossValidation). Ví dụ MovieLens còn ghi điểm vào file JSON trong `output/cornac_style/` để mở xem sau. |


Trong `recsys/eval_methods/`, mỗi file chia dữ liệu theo một cách:

| File / hàm | Cách chia |
| --- | --- |
| `ratio_split.py` | Chia ngẫu nhiên, ví dụ 70% train, 10% validation, 20% test. |
| `stratified_split.py` | Chia riêng trong dữ liệu của từng người dùng hoặc từng item; có thể chia theo thời gian. |
| `timestamp_split.py` | Chia theo thời gian: dùng dữ liệu cũ để học, dữ liệu mới hơn để kiểm tra. |
| `cross_validation.py` | Chia thành nhiều phần rồi chạy nhiều lượt, mỗi lượt lấy một phần làm test và các phần còn lại làm train. Sau đó gom điểm các lượt. |
| `BaseMethod.from_splits()` trong `base_method.py` | Dùng khi đã có train/test và validation nếu cần, không phải chia lại. |

Code chia dữ liệu, tính metric và chạy
đánh giá nằm trong `recsys`.
Phần đọc dữ liệu (Reader), tạo bộ dữ liệu (Dataset) và model MostPop/MF vẫn dùng
thư viện Cornac đã cài.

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

