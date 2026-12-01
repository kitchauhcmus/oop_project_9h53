# Tầng Model — Các cải tiến, mô hình mới & Trạng thái bàn giao

Tài liệu này tổng hợp các bản sửa lỗi, cải tiến hiệu năng và các mô hình gợi ý theo ngữ cảnh mới đã được triển khai trong [`recsys/models/`](../models/) trên nhánh `feat/model-layer-improvements`, cùng danh sách các hạng mục liên tầng được tách riêng để tránh xung đột với các thành viên khác.

---

## 1. Tổng quan trạng thái

| # | Độ ưu tiên | Hạng mục | File liên quan |
| :--- | :--- | :--- | :--- |
| 1 | **P0** | Gom kiểm tra `name` & `verbose` về `BaseRecommender` và đồng bộ kiểm tra tham số ở các lớp con | `base.py`, `nmf.py`, `bpr.py`, `matrix_factorization.py`, `user_knn.py`, `popularity.py`, `global_avg.py` |
| 2 | **P0** | Bổ sung mô hình Next-Basket thực thụ (`UPCF` cài đặt `rank_basket()`) | `base_sequential.py`, `upcf.py`, `__init__.py` |
| 3 | **P1** | Bổ sung mini-batch SGD vector hóa (`batch_size`) cho `MatrixFactorization` | `matrix_factorization.py` |
| 4 | **P1** | Chẩn đoán & khắc phục suy giảm Top-10 ranking của `NMF` (`use_bias` + `bias_reg`) | `nmf.py` |
| 5 | **P1** | Tối ưu `BaseRecommender.recommend()` (`argpartition`) & `save()` (bỏ `deepcopy`) | `base.py`, `popularity.py` |
| 6 | **P1** | Bổ sung mô hình Next-Item (`FPMC` cài đặt `rank_next_item()`) | `base_sequential.py`, `fpmc.py`, `__init__.py` |
| 7 | **P2** | Bổ sung mô hình Within-Basket (`BasketItemKNN` cài đặt `rank_within_basket()`) | `base_sequential.py`, `basket_item_knn.py`, `__init__.py` |
| 8 | **P2** | Bổ sung `partial_fit()` tùy chọn trên `BaseRecommender` để cập nhật phản hồi trực tuyến | `base.py`, `recsys/serving/app.py` |
| 9 | **P2** | Truyền `val_set` vào quá trình huấn luyện (`self._val_set`) để hỗ trợ dừng sớm cho `MF`, `NMF`, `BPR` | `base.py`, `early_stopping.py`, `matrix_factorization.py`, `nmf.py`, `bpr.py` |
| 10 | **P2** | Hỗ trợ suy giảm theo thời gian / metadata `UBITJson` (`quantity`, `price`) | `recsys/data/`, các mô hình tương lai |

---

## 2. Chi tiết các lỗi đã sửa & tái cấu trúc

### 2.1 Tập trung hóa kiểm tra tham số khởi tạo (`P0`)
- **Vấn đề:** `NMF` và `BPR` lặp lại cùng một hàm `_validate_name_and_verbose()`, trong khi `MatrixFactorization`, `UserKNNRecommender`, `PopularityRecommender`, và `GlobalAvgRecommender` bỏ qua kiểm tra đường dẫn trên `name` và không nhận tham số `verbose`. `MatrixFactorization` cũng thiếu kiểm tra `use_bias` và `random_state`, còn `UserKNNRecommender` từ chối các giá trị `numpy.integer` như `np.int64`.
- **Cách khắc phục:**
  - Chuyển `_validate_name_and_verbose(name, verbose)` vào [`BaseRecommender.__init__()`](../models/base.py), từ chối chuỗi rỗng, không phải `str`, `.`, `..`, `/`, `\`, và tên chứa tiền tố đường dẫn bằng `InvalidParameterError`, đồng thời yêu cầu `verbose` phải là boolean.
  - Xóa hàm kiểm tra trùng lặp khỏi [`nmf.py`](../models/nmf.py) và [`bpr.py`](../models/bpr.py).
  - Mở tham số `verbose: bool = False` nhất quán ở `MatrixFactorization`, `UserKNNRecommender`, `PopularityRecommender`, và `GlobalAvgRecommender`.
  - Bổ sung kiểm tra `use_bias`, `random_state`, và `batch_size` trong [`MatrixFactorization._validate_params()`](../models/matrix_factorization.py), và chuyển `UserKNNRecommender` sang dùng `numbers.Integral` (loại trừ `bool`).
- **Kiểm thử:** `test_all_models_reject_invalid_names`, `test_all_models_reject_invalid_verbose`, và `test_mf_and_user_knn_validation_consistency` trong [`tests/models/test_model_layer_improvements.py`](../../tests/models/test_model_layer_improvements.py).

### 2.2 Dùng `argpartition` cho Top-K trong `recommend()` & bỏ `deepcopy` trong `save()` (`P1`)
- **Vấn đề:** `BaseRecommender.recommend()` (và `PopularityRecommender.recommend_popular()`) sắp xếp toàn bộ điểm danh mục bằng `np.argsort`, còn `BaseRecommender.save()` gọi `copy.deepcopy(self)` ngay trước `pickle.dump()`, làm tăng gấp đôi lượng RAM đỉnh không cần thiết.
- **Cách khắc phục:**
  - Thêm `BaseRecommender._top_k_indices(scores, k)`: dùng `np.argpartition(-scores, k - 1)[:k]` rồi chỉ sắp xếp ổn định trên `k` phần tử đứng đầu (khi `k >= len(scores)` thì dùng `np.argsort(-scores, kind="stable")`).
  - Cập nhật `recommend()` và `recommend_popular()` để gọi `_top_k_indices()`.
  - Xóa `copy.deepcopy(self)` trong `BaseRecommender.save()` và pickle trực tiếp `self`.
- **Lưu ý:** Thứ tự giữa các item hòa điểm đúng tại biên Top-K có thể khác với `np.argsort` đảo ngược, trong khi điểm số và toàn bộ thứ hạng không hòa vẫn giữ nguyên.
- **Kiểm thử:** `test_recommend_argpartition_matches_argsort_when_distinct_and_handles_large_k`, `test_save_does_not_call_deepcopy`, cùng phép đối chiếu golden-snapshot trên cả 6 model cũ.

### 2.3 Truyền `val_set` qua `self._val_set` & `EarlyStopping` (`P2`)
- **Vấn đề:** `BaseMethod.evaluate()` truyền `val_set` vào `model.fit(train_set, val_set)`, nhưng `BaseRecommender.fit()` bỏ qua `val_set` trước khi gọi `_fit_internal(train_set)`.
- **Cách khắc phục:**
  - Lưu `self._val_set = val_set` bên trong `fit()` với khối `try ... finally` đặt lại `self._val_set = None` sau khi `_fit_internal(train_set)` kết thúc (nhờ đó `_fit_internal(train_set)` giữ nguyên chữ ký 1 tham số tương thích ngược và `val_set` không bị pickle theo model).
  - Thêm `BaseRecommender._validation_triplets()` (lọc bỏ user/item chưa biết và xử lý gọn `_EmptyEvaluationDataset`) cùng `_validate_early_stopping(early_stopping, patience, min_delta)`.
  - Tạo [`recsys/models/early_stopping.py`](../models/early_stopping.py) (`EarlyStopping(patience, min_delta, higher_better)`).
  - Bổ sung tùy chọn `early_stopping=False, patience=3, min_delta=0.0` cho `MatrixFactorization`, `NMF` (theo dõi validation RMSE, thấp hơn là tốt hơn), và `BPR` (theo dõi sampled validation AUC bằng bộ sinh ngẫu nhiên tách biệt, cao hơn là tốt hơn).
  - **Tương thích ngược:** Khi `early_stopping=False` (mặc định), luồng sinh số ngẫu nhiên khi train và trọng số học được giống hệt từng bit dù có truyền `val_set` hay không. Khi `early_stopping=True` mà không có bộ ba validation hợp lệ, mô hình phát `RuntimeWarning` và chạy đủ `n_epochs`.
- **Kiểm thử:** `test_fit_exposes_val_set_inside_fit_internal_and_clears_after`, `test_early_stopping_behavior_and_validation`, `test_invalid_early_stopping_params`.

### 2.4 Tùy chọn mini-batch SGD vector hóa trong `MatrixFactorization` (`P1`)
- **Vấn đề:** `MatrixFactorization._fit_internal()` chạy vòng lặp SGD từng tương tác bằng Python thuần (~11.12s cho 20 epochs trên MovieLens 100K, ~171s trên Ta Feng).
- **Cách khắc phục:** Thêm `batch_size: int | None = None` vào [`MatrixFactorization`](../models/matrix_factorization.py).
  - `batch_size=None` (mặc định) giữ nguyên vòng lặp từng tương tác cũ.
  - Giá trị `batch_size` nguyên dương bật mini-batch SGD vector hóa với `np.add.at` chuẩn hóa theo số lần xuất hiện của user/item trong batch (`lr / bincount`), giúp giảm thời gian train MovieLens 100K (20 epochs) từ `11.12s` xuống `1.93s` (nhanh hơn `~5.8x` với `batch_size=256`).
- **Kiểm thử:** `test_mf_minibatch_trains_and_beats_global_avg_rmse`.

### 2.5 Chẩn đoán & khắc phục tùy chọn suy giảm Top-10 ranking ở `NMF` (`P1`)
- **Nguyên nhân gốc đã xác định:** Trong [`nmf.py`](../models/nmf.py), phép cập nhật nhân áp dụng điều chuẩn L2 không trọng số (`reg * P`, `reg * Q`) và không có bias user/item. Trên dữ liệu thưa phân phối power-law với mặc định `reg=0.02`, các item chỉ có `1–3` lượt đánh giá trong tập train nhận lực kìm hãm rất nhỏ ở mẫu số `(R_hat.T @ P) + reg * Q`, làm chuẩn vector đặc trưng của item bị thổi phồng và đẩy điểm dự đoán lên `5.28–10.23` (vượt thang `1–5`). Những item đuôi dài nhiễu này chiếm gần như toàn bộ Top-10 (`mean_top10_support = 2.15` trên Dataset B tổng hợp), khiến `NDCG@10` sụp về gần 0 dù `AUC` và `MAE` vẫn ở mức chấp nhận được trên các item phổ biến ở tập test.
- **Cách khắc phục:** Thêm tùy chọn `use_bias: bool = False` và `bias_reg: float = 10.0` cho [`NMF`](../models/nmf.py).
  - Mặc định `use_bias=False` giữ nguyên toàn bộ hành vi cũ và các test tái tạo ma trận hiện có (`reg=0.0`).
  - Khi `use_bias=True`, mỗi epoch cập nhật nghiệm đóng có điều chuẩn cho bias user/item (`bu`, `bi` chia theo `bias_reg + degree`) và học `P, Q >= 0` bằng phép cập nhật nhân trên phần dư không âm `max(R - mu - bu - bi, 0)`. Khi dự đoán cộng thêm `mu + bu[u] + bi`.
  - `_score_all_items()` đọc `_use_bias` và `_mu` qua `getattr(..., default)` để các file pickle cũ vẫn nạp lại bình thường.
- **Kiểm thử:** `test_nmf_biased_improves_top10_support_and_ndcg_on_dataset_b`, `test_nmf_rejects_invalid_bias_params`.

---

## 3. Các mô hình & hướng gợi ý mới

Tất cả các mô hình mới được cài đặt thuần NumPy/SciPy, kế thừa `BaseRecommender` thông qua các lớp trừu tượng theo từng bài toán trong [`recsys/models/base_sequential.py`](../models/base_sequential.py), đồng thời vẫn tương thích với `save()`/`load()` và cơ chế dự phòng tĩnh `rank()`/`recommend()`.

> **Quy tắc đặt phương thức quan trọng:** `rank_basket()` **chỉ** được định nghĩa trên `BaseNextBasketRecommender` (không đặt trên `BaseRecommender`, `BaseNextItemRecommender`, hay `BaseWithinBasketRecommender`) để `NextBasketEvaluation.eval()` giữ nguyên bộ nhớ đệm xếp hạng tĩnh cho các mô hình không dùng lịch sử giỏ hàng.

### 3.1 `UPCF` — Next-Basket (`recsys/models/upcf.py`)
- **Lớp cơ sở:** `BaseNextBasketRecommender` (`rank_basket(user_idx, item_indices, history_baskets)`).
- **Thuật toán (dựa theo UP-CF@r, Faggioli et al., UMAP 2020):**
  - Độ phổ biến theo người dùng $\text{UP}(h)_i$: tỷ lệ xuất hiện của item $i$ trong `recency` giỏ hàng khác rỗng gần nhất.
  - Độ tương đồng bất đối xứng giữa người dùng trên ma trận thưa CSR $U$:
    $$\text{sim}(q, u) = \left(\frac{q \cdot U_u}{\|q\|_2^{2\alpha}\,\|U_u\|_2^{2(1-\alpha)}}\right)^{\text{locality}}, \quad \text{sim}(q, u_{\text{self}}) = 0$$
  - Tùy chọn giữ Top-`k_neighbors` láng giềng, chuẩn hóa điểm lọc cộng tác $\text{CF}$, và tính điểm cuối:
    $$\hat{s} = w \cdot \text{UP} + (1 - w) \cdot \text{CF} + 10^{-6} \cdot \text{pop}$$
- **Tham số:** `recency=1`, `locality=1.0`, `asymmetry=0.25`, `popularity_weight=0.5`, `k_neighbors=None`, `name="UPCF"`, `verbose=False`.
- **Cách đánh giá hiện tại:** Được `NextBasketEvaluation.evaluate()` hỗ trợ trực tiếp và tự động gọi `rank_basket()`.
- **Kiểm thử:** [`tests/models/test_upcf.py`](../../tests/models/test_upcf.py).

### 3.2 `FPMC` — Next-Item (`recsys/models/fpmc.py`)
- **Lớp cơ sở:** `BaseNextItemRecommender` (`rank_next_item(user_idx, item_indices, item_history)` và hàm tiện ích theo raw ID `recommend_next_item(recent_items, top_k=10, raw_uid=None, remove_seen=False)`).
- **Thuật toán (Rendle et al., WWW 2010, thuần NumPy BPR):**
  - Phân rã đồng thời sở thích dài hạn user–item ($V_{UI}, V_{IU}$) và xác suất chuyển tiếp Markov bậc một item–item ($V_{IL}, V_{LI}$):
    $$\hat{x}(u, l, i) = \langle V_{UI}[u], V_{IU}[i] \rangle + \mathbf{1}[l \ge 0]\,\langle V_{LI}[l], V_{IL}[i] \rangle$$
  - Huấn luyện bằng BPR theo mini-batch (`np.add.at`) trên các cặp chuyển tiếp liên tiếp $(u, i_{t-1}, i_t)$.
- **Thứ tự ưu tiên nguồn chuỗi trong `_fit_internal(train_set)`:**
  1. `train_set.baskets` (trải phẳng theo thứ tự thời gian từng user, bỏ trùng lặp liên tiếp).
  2. `train_set.timestamps` (sắp theo `(user, timestamp, original_index)`).
  3. Thứ tự sẵn có của `train_set.uir_tuple` (sắp ổn định theo user).
- **Tham số:** `k_factors=20`, `learning_rate=0.05`, `reg=0.01`, `n_epochs=30`, `batch_size=256`, `random_state=42`, `name="FPMC"`, `verbose=False`.
- **Cách đánh giá hiện tại & giới hạn:** `rank_next_item()` và `recommend_next_item()` hoạt động trực tiếp; qua `Experiment`, `TimestampSplit` và `NextBasketEvaluation` đánh giá `FPMC` bằng fallback `rank()` dựa trên item huấn luyện cuối cùng của mỗi user (`_last_item[u]`). Đánh giá tuần tự từng bước cần thêm `NextItemEvaluation`.
- **Kiểm thử:** [`tests/models/test_fpmc.py`](../../tests/models/test_fpmc.py).

### 3.3 `BasketItemKNN` — Within-Basket / Hoàn thiện giỏ hàng (`recsys/models/basket_item_knn.py`)
- **Lớp cơ sở:** `BaseWithinBasketRecommender` (`rank_within_basket(user_idx, item_indices, current_basket, history_baskets=None)` và hàm tiện ích `recommend_within_basket(current_basket, top_k=10, raw_uid=None)`).
- **Thuật toán:**
  - Xây ma trận nhị phân thưa `(num_baskets x num_items)` $M$ từ `train_set.baskets` (hoặc ma trận user–item từ `uir_tuple` nếu không có `baskets`), chuẩn hóa cột để tính ma trận cosine item–item $S = M_{\text{norm}}^T M_{\text{norm}}$ với đường chéo bằng 0 và tùy chọn giữ Top-`k_neighbors` mỗi hàng.
  - Tính điểm ứng viên theo $\sum_{j \in \text{query}} S_{j, \cdot} + 10^{-6}\,\text{pop}$, che các item đã nằm trong `current_basket` bằng `-inf` trong `rank_within_basket()` và `recommend_within_basket()`. Khi `current_basket` rỗng, tự lùi về giỏ cuối của `history_baskets` hoặc độ phổ biến toàn cục.
- **Tham số:** `k_neighbors=None`, `name="BasketItemKNN"`, `verbose=False`.
- **Cách đánh giá hiện tại & giới hạn:** `rank_within_basket()` và `recommend_within_basket()` hoạt động trực tiếp trên giỏ hàng đang chọn; `Experiment` dùng fallback `rank()` dựa trên giỏ huấn luyện cuối hoặc các item đã xem của user. Đánh giá tách giỏ chuyên biệt cần thêm `WithinBasketEvaluation`.
- **Kiểm thử:** [`tests/models/test_basket_item_knn.py`](../../tests/models/test_basket_item_knn.py).

---

## 4. Kết quả thực nghiệm ghi nhận

### 4.1 Chẩn đoán `TimestampSplit` trên tập tổng hợp Power-Law (so sánh bias của `NMF`)
200 users, 500 items, 5,000 lượt rút mẫu UIRT (`test_size=0.2`, `val_size=0.1`, `rating_threshold=4.0`, `seed=123`, `k_factors=10`, `n_epochs=20`, `reg=0.02`):

| Biến thể | MAE | NDCG@10 | Recall@10 | Mean Top-10 Train Support |
| :--- | ---: | ---: | ---: | ---: |
| `NMF(use_bias=False)` *(cũ)* | 1.2214 | 0.0014 | 0.0033 | 2.15 |
| `NMF(use_bias=True, bias_reg=5.0)` | 1.1298 | 0.0145 | 0.0340 | 5.86 |
| `NMF(use_bias=True, bias_reg=10.0)` | 1.1089 | 0.0163 | 0.0373 | 6.79 |
| `NMF(use_bias=True, bias_reg=25.0)` | **1.0918** | **0.0224** | **0.0559** | **8.93** |

### 4.2 MovieLens 100K (`UIRT` + `TimestampSplit`)
`test_size=0.2`, `val_size=0.1`, `rating_threshold=4.0`, `seed=123`, `n_epochs=20`:

| Model | MAE | AUC | NDCG@10 | Precision@10 | Recall@10 | Train (s) | Test (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `NMF(use_bias=False)` *(cũ)* | 0.8604 | 0.7315 | 0.0000 | 0.0000 | 0.0000 | 0.1392 | 0.0355 |
| `NMF(use_bias=True, bias_reg=10.0)` | 0.8566 | 0.7193 | 0.0009 | 0.0012 | 0.0008 | 0.2200 | 0.0224 |
| `FPMC(k=10, lr=0.05, reg=0.01)` | 2.9541 | **0.7481** | 0.1036 | 0.0741 | 0.0936 | 1.5027 | 0.0207 |
| `MatrixFactorization(batch_size=None)` | **0.7979** | 0.7469 | **0.1205** | **0.0815** | **0.1179** | 11.1235 | 0.0222 |
| `MatrixFactorization(batch_size=256, lr=0.05)` | 0.8388 | 0.7206 | 0.0460 | 0.0309 | 0.0529 | 1.9272 | 0.0278 |

### 4.3 Ta Feng Grocery (`UBIT` + `NextBasketEvaluation`)
`test_size=0.2`, `val_size=0.1`, `seed=123`:

| Model | AUC | NDCG@10 | Precision@10 | Recall@10 | Train (s) | Test (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `UPCF(recency=1, locality=1.0, asymmetry=0.25, pop_w=0.5, k=50)` | **0.8650** | **0.0771** | **0.0405** | **0.0844** | 0.3392 | 59.9930 |
| `FPMC(k=10, n_epochs=20, lr=0.05, reg=0.01)` *(fallback tĩnh)* | 0.8558 | 0.0534 | 0.0230 | 0.0592 | 14.1459 | 17.4756 |
| `BasketItemKNN(k_neighbors=50)` *(fallback tĩnh)* | 0.8548 | 0.0143 | 0.0091 | 0.0153 | 0.4881 | 14.0259 |

*(Tham chiếu các baseline tĩnh tốt nhất trước đó trong [`experiments-and-eval-methods.md`](experiments-and-eval-methods.md): `BPR` đạt `AUC=0.8643, NDCG@10=0.0695, Recall@10=0.0669`; `UserKNN` đạt `Precision@10=0.0322, Recall@10=0.0688`.)*

---

## 5. Bàn giao cho các tầng khác (ngoài phạm vi đợt sửa này)

Để tránh xung đột khi merge giữa các nhánh của nhóm, những phần tích hợp liên tầng sau được giữ nguyên cho từng tầng phụ trách:
- **Tầng Data (`recsys/data/`):** Thêm `Dataset.sequences` cho dữ liệu tuần tự và chuẩn hóa `BasketDataset` (xem [`data-layer-improvements.md`](data-layer-improvements.md)).
- **Tầng Evaluation (`recsys/eval_methods/`):** Cài đặt `NextItemEvaluation` (gọi `model.rank_next_item()`) và `WithinBasketEvaluation` (gọi `model.rank_within_basket()`) (xem [`eval-and-metrics-improvements.md`](eval-and-metrics-improvements.md)).
- **Tầng Serving (`recsys/serving/app.py`):** Hỗ trợ `rank_basket()` trong `GET /recommend`, bổ sung `POST /recommend/next-item` và `POST /recommend/within-basket`, cùng cập nhật trực tuyến qua `partial_fit()` (xem [`serving-layer-improvements.md`](serving-layer-improvements.md)).
- **Các script thực nghiệm (`examples/`):** Đưa `UPCF`, `FPMC`, và `NMF(use_bias=True)` vào các runner sau khi các tầng khác merge xong.
- **Hướng mở rộng tiếp theo ở tầng Model:** Cài đặt `partial_fit()` cho các mô hình và bổ sung trọng số suy giảm theo thời gian / metadata `UBITJson` (`quantity`, `price`).

---

## 6. Lệnh kiểm thử

```powershell
python -m pytest tests/models -q
python -m pytest tests -q
```
