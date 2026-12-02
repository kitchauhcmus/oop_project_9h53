# 🧠 Models — Các thuật toán gợi ý

Tầng model huấn luyện các thuật toán gợi ý trên dữ liệu tương tác và tạo danh sách item được xếp hạng cho từng người dùng. Tầng này cung cấp một lớp cơ sở trừu tượng dùng chung và ba thuật toán chính — Popularity, UserKNN, và Matrix Factorization — cùng với một ví dụ mở rộng GlobalAvg.

## 1. Các file

```text
recsys/models/
├── __init__.py               # Công bố API công khai của tầng model
├── base.py                   # BaseRecommender: vòng đời, tính điểm, lưu/tải, và adapter
├── base_sequential.py        # BaseNextBasketRecommender, BaseNextItemRecommender, BaseWithinBasketRecommender
├── early_stopping.py         # EarlyStopping theo dõi validation metric qua từng epoch
├── popularity.py             # PopularityRecommender: baseline theo tần suất item
├── user_knn.py               # UserKNNRecommender: lọc cộng tác dựa trên Cosine Similarity
├── matrix_factorization.py   # MatrixFactorization: nhân tố ẩn tối ưu bằng SGD và bias
├── nmf.py                    # NMF: phân rã ma trận không âm (tùy chọn use_bias)
├── bpr.py                    # BPR: xếp hạng cặp đôi Bayesian Personalized Ranking
├── upcf.py                   # UPCF: Next-Basket dựa trên User-wise Popularity + CF
├── fpmc.py                   # FPMC: Next-Item dựa trên Factorized Personalized Markov Chains
├── basket_item_knn.py        # BasketItemKNN: Within-Basket dựa trên đồng xuất hiện giỏ hàng
├── global_avg.py             # GlobalAvgRecommender: baseline trung bình toàn cục (ví dụ mở rộng)
└── README.md                 # Tài liệu kiến trúc, thuật toán và cách sử dụng
```

| File | Nhiệm vụ cốt lõi | Vai trò trong kiến trúc |
| :--- | :--- | :--- |
| `base.py` | Lớp cơ sở trừu tượng `BaseRecommender`. Quản lý toàn bộ vòng đời mô hình: `fit`, `score`, `rank`, `predict`, `recommend`, `save`, `load`. | Nền tảng của mọi thuật toán. Đảm bảo giao diện thống nhất và tương thích kép với `Dataset` tự viết lẫn `cornac.data.Dataset`. |
| `base_sequential.py` | Các lớp cơ sở cho Next-Basket (`rank_basket`), Next-Item (`rank_next_item`), và Within-Basket (`rank_within_basket`). | Chuẩn hóa giao diện mở rộng mà không làm ảnh hưởng static ranking cache của các model cũ. |
| `early_stopping.py` | Lớp tiện ích `EarlyStopping` theo dõi validation loss/metric và lưu trạng thái tốt nhất. | Dùng chung cho các model lặp (`MatrixFactorization`, `NMF`, `BPR`). |
| `popularity.py` | `PopularityRecommender` — gợi ý theo độ phổ biến của item. | Baseline nhanh nhất, giải quyết bài toán Cold-Start. Thước đo nền để đánh giá các thuật toán phức tạp hơn. |
| `user_knn.py` | `UserKNNRecommender` — lọc cộng tác dựa trên bộ nhớ với Cosine Similarity thưa (CSR). | Đại diện cho nhóm thuật toán dựa trên sự tương đồng trực tiếp giữa người dùng. |
| `matrix_factorization.py` | `MatrixFactorization` — phân rã ma trận với bias, tối ưu bằng SGD / mini-batch SGD. | Đại diện cho nhóm khai phá đặc trưng ẩn, xử lý tốt độ thưa của dữ liệu. |
| `nmf.py` | `NMF` — phân rã ma trận không âm với cập nhật nhân, tùy chọn `use_bias` và early stopping. | Dự đoán rating không âm; `use_bias=True` giúp ổn định Top-10 trên tập thưa. |
| `bpr.py` | `BPR` — tối ưu hóa xếp hạng cặp đôi (pairwise ranking) trên dữ liệu ngầm/ngưỡng hóa. | Phù hợp cho bài toán Top-K ranking trên dữ liệu phản hồi ẩn. |
| `upcf.py` | `UPCF` — User-wise Popularity + Collaborative Filtering cho bài toán Next-Basket. | Khai thác lịch sử giỏ hàng cá nhân và láng giềng qua `rank_basket()`. |
| `fpmc.py` | `FPMC` — Factorized Personalized Markov Chains thuần NumPy cho bài toán Next-Item. | Kết hợp sở thích dài hạn và chuyển tiếp tuần tự $i_t \to i_{t+1}$. |
| `basket_item_knn.py` | `BasketItemKNN` — ItemKNN trên ma trận đồng xuất hiện giỏ hàng cho bài toán Within-Basket. | Gợi ý bổ sung sản phẩm còn thiếu dựa trên giỏ hàng hiện tại (`current_basket`). |
| `global_avg.py` | `GlobalAvgRecommender` — dự đoán bằng trung bình điểm toàn tập huấn luyện. | Ví dụ mở rộng phụ lục; xem [hướng dẫn thêm model](../docs/add-model.md). |

---

## 2. Tầng model giải quyết vấn đề gì

Một pipeline gợi ý cần nhiều thuật toán có thể so sánh công bằng với nhau. Nếu không có lớp cơ sở chung, mỗi thuật toán phải tự viết lại logic ánh xạ ID, lọc item đã xem, kiểm tra tham số, sắp xếp Top-K và lưu mô hình — dẫn đến code trùng lặp và kết quả so sánh không nhất quán.

Tầng này cung cấp một vòng đời dùng chung để:

- mọi model đều có cùng giao diện `fit()`, `rank()`, `score()`, `predict()`, `recommend()`, `save()`, `load()`;
- tầng đánh giá gọi `model.rank()` mà không cần biết thuật toán bên dưới là gì;
- tầng serving tải bất kỳ model đã lưu nào và gọi `model.recommend()` qua cùng một đường code;
- lọc item đã xem và trích xuất Top-K hoạt động giống nhau cho mọi thuật toán;
- các model được huấn luyện trên `Dataset` tự viết cũng hoạt động bên trong `cornac.Experiment` mà không cần lớp Wrapper trung gian nào.

---

## 3. Cách tầng model hoạt động

```text
Dữ liệu huấn luyện (Dataset)
        │
        ▼
  BaseRecommender.fit()
        ├── Kiểm tra: không None, không rỗng
        ├── Lưu train_set
        └── Gọi _fit_internal(train_set)   ← hook của lớp con
                │
                ├── PopularityRecommender  → đếm tần suất item, chuẩn hóa
                ├── UserKNNRecommender     → xây ma trận R, tính ma trận tương đồng S
                └── MatrixFactorization    → khởi tạo P, Q, bias; chạy SGD
        │
        ▼
  BaseRecommender.recommend(raw_uid, top_k, remove_seen)
        ├── Kiểm tra top_k và remove_seen
        ├── Ánh xạ raw_uid → inner_uid
        ├── Gọi _score_all_items(inner_uid)   ← hook của lớp con
        │       ├── Popularity  → trả vector điểm đã chuẩn hóa theo tần suất
        │       ├── UserKNN     → tổng có trọng số theo láng giềng
        │       └── MF          → μ + b_u + b_i + p_u · q_i  cho toàn bộ item
        ├── Che item đã xem bằng −∞ (nếu remove_seen=True)
        ├── argsort giảm dần, lấy top_k phần tử đầu
        └── Ánh xạ inner_iid → raw_iid, trả về [(raw_iid, score), ...]
```

### Tại sao dùng `_score_all_items` thay vì `_score_single_item`

Lớp cơ sở yêu cầu trả về **vector điểm của toàn bộ items** thay vì một điểm đơn lẻ, vì bước gợi ý luôn cần Top-K từ hàng nghìn items. Tính điểm từng cặp `(u, i)` bằng vòng lặp Python chậm hơn hàng chục lần so với một phép tính ma trận NumPy. Cả ba thuật toán đều trả `np.ndarray` hình `(num_items,)` và tận dụng được tính toán song song ở tầng BLAS.

### Kỹ thuật che item đã xem bằng −∞

Thay vì xóa phần tử khỏi mảng (thay đổi kích thước, sai lệch toàn bộ chỉ số inner ID, tốn bộ nhớ copy), code chỉ gán `scores[seen_iid] = -np.inf`. Khi chạy `np.argsort(scores)[::-1]`, các item bị che tự động bị đẩy xuống cuối mà không làm lệch chỉ số gốc.

---

## 4. Các đặc tính OOP đã áp dụng

### 4.1. Tính Trừu tượng (Abstraction)

`BaseRecommender` kế thừa `ABC` và khai báo hai `@abstractmethod`: `_fit_internal()` và `_score_all_items()`. Mọi model con phải trả lời đúng hai câu hỏi — *"học gì từ dữ liệu?"* và *"tính điểm cho toàn bộ item của một user như thế nào?"* — trong khi lớp cơ sở xử lý mọi bước còn lại. Các tầng trên (Evaluator, Experiment, Serving) chỉ làm việc với khái niệm `BaseRecommender`; chúng không bao giờ cần kiểm tra thuật toán đang được nạp là gì.

### 4.2. Tính Đóng gói (Encapsulation)

Toàn bộ trạng thái có thể thay đổi đều dùng tiền tố `_` theo quy ước protected: `_is_fitted`, `_train_set`, `_P`, `_Q`, `_sim_matrix`, `_popularity_scores`. Quyền truy cập chỉ đọc được cung cấp qua `@property`. Property `train_set` tự động gọi `_check_fitted()` trước khi trả về, nên code bên ngoài không thể nhận về `None` mà không gặp `ModelNotFittedError` trước.

### 4.3. Tính Kế thừa (Inheritance)

`PopularityRecommender`, `UserKNNRecommender`, và `MatrixFactorization` đều kế thừa `BaseRecommender`. Mỗi lớp con không cần viết lại logic ánh xạ ID, lọc item đã xem, trích xuất Top-K, quản lý trạng thái huấn luyện, và lưu/tải — lớp cơ sở đã cung cấp sẵn. Lớp con chỉ tập trung 100% vào phần toán học của thuật toán, giảm hơn 70% lượng code trùng lặp.

### 4.4. Tính Đa hình (Polymorphism)

Tầng đánh giá và experiment đặt `[PopularityRecommender(), UserKNNRecommender(), MatrixFactorization()]` vào một danh sách và gọi `model.fit()` và `model.rank()` qua cùng một vòng lặp. Thêm thuật toán mới chỉ cần tạo lớp con kế thừa `BaseRecommender`; không cần sửa gì ở Evaluator, Experiment hay Serving.

---

## 5. Các Design Patterns đã áp dụng

### Template Method

`fit()`, `recommend()`, `rank()`, `score()` trong `BaseRecommender` là các Template Method. Mỗi hàm định nghĩa một chuỗi bước cố định và ủy quyền bước tính toán thuật toán cho hook của lớp con:

| Template Method | Bước cố định | Hook lớp con |
| :--- | :--- | :--- |
| `fit()` | Kiểm tra → lưu `train_set` → tắt cờ fitted → gọi hook → bật cờ fitted | `_fit_internal(train_set)` |
| `recommend()` | Kiểm tra tham số → ánh xạ ID → tính điểm → che item → sắp xếp | `_score_all_items(inner_uid)` |

Cơ chế này đảm bảo mọi model đều tuân thủ cùng một quy trình kiểm soát lỗi và chuẩn đầu ra, trong khi vẫn tự do triển khai thuật toán bên trong hook.

### Adapter

Nhóm các phương thức `_extract_triplets()`, `_get_global_mean()`, `_to_inner_uid()`, `_to_inner_iid()`, `_to_raw_iid()`, `_get_seen_items()` trong `base.py` tạo thành một nhóm adapter nội bộ. Chúng dùng `hasattr()` để phát hiện `train_set` truyền vào theo giao diện `Dataset` tự viết (`triplet_arrays`, `to_inner_uid()`) hay giao diện Cornac (`uir_tuple`, `uid_map`), rồi tự động chọn cách đọc phù hợp.

Logic adapter được tập trung tại một chỗ duy nhất; lớp con và các phương thức vòng đời chỉ gọi một API thống nhất bất kể dataset nào được truyền vào. Cơ chế này tạo ra **khả năng tương thích kép**: các model tự viết có thể chạy trong `Experiment` nội bộ lẫn `cornac.Experiment` để benchmark chéo mà không cần viết thêm bất kỳ lớp Wrapper trung gian nào.

### Strategy

Mỗi model cụ thể là một chiến lược tính điểm có thể hoán đổi sau giao diện chung `BaseRecommender`. Vòng lặp đánh giá chọn chiến lược bằng cách đặt đối tượng model vào danh sách; nó không phân nhánh theo loại thuật toán. Tầng serving chọn chiến lược bằng cách tải file đã lưu từ `MODEL_PATH`.

---

## 6. Chi tiết thuật toán

### 6.1. `BaseRecommender` (`base.py`)

Giao diện công khai:

| Phương thức | Chữ ký | Mô tả |
| :--- | :--- | :--- |
| `fit` | `fit(train_set, val_set=None) → self` | Kiểm tra, lưu, và huấn luyện. Trả về `self` để nối chuỗi lệnh. |
| `score` | `score(user_idx, item_idx=None) → float \| ndarray` | Điểm theo inner index cho một hoặc tất cả item. |
| `rank` | `rank(user_idx, item_indices=None) → (ranked_items, scores)` | Sắp xếp danh sách item ứng viên theo điểm giảm dần. |
| `predict` | `predict(raw_uid, raw_iid) → float` | Điểm cho một cặp user-item theo raw ID. |
| `recommend` | `recommend(raw_uid, top_k=10, remove_seen=True) → list[(iid, score)]` | Top-K gợi ý cho một raw user ID. |
| `save` | `save(save_dir=None) → str` | Lưu model bằng pickle; trả về đường dẫn file. |
| `load` | `load(file_path) → BaseRecommender` | Class method. Tải file `.pkl` mới nhất từ thư mục, hoặc một file cụ thể. |

Hợp đồng lỗi:

| Tình huống | Exception |
| :--- | :--- |
| `fit()` nhận `None` hoặc dữ liệu rỗng | `DataError` |
| Gọi `score()` / `rank()` / `recommend()` trước `fit()` | `ModelNotFittedError` |
| Raw user ID hoặc item ID chưa có trong tập huấn luyện | `UnknownEntityError` |
| `top_k` không phải số nguyên dương, hoặc `remove_seen` không phải bool | `InvalidParameterError` |

---

### 6.2. `PopularityRecommender` (`popularity.py`)

**Cách cài đặt:** Đếm tần suất xuất hiện của mỗi item trong tập huấn luyện và chuẩn hóa về đoạn $[0, 1]$:

$$\text{score}(i) = \frac{\text{count}(i)}{\max\bigl(\max_{j \in I}\,\text{count}(j),\;1.0\bigr)}$$

Phép `max(..., 1.0)` ngăn chia cho $0$ khi tập huấn luyện rỗng. Chỉ cần một lần duyệt qua dữ liệu huấn luyện là đủ.

**Phương thức bổ sung:** `recommend_popular(top_k)` trả danh sách Top-K toàn cục mà không cần `raw_uid`, giải quyết bài toán Cold-Start User — người dùng mới chưa có trong hệ thống vẫn nhận được gợi ý.

**Khởi tạo:** `PopularityRecommender()` — không có siêu tham số.

---

### 6.3. `UserKNNRecommender` (`user_knn.py`)

**Cách cài đặt:**

1. Xây dựng ma trận tương tác User × Item $R \in \mathbb{R}^{M \times N}$ từ bộ ba tương tác huấn luyện.
2. Chuẩn hóa L2 từng hàng của $R$, sau đó tính ma trận tương đồng Cosine $S \in \mathbb{R}^{M \times M}$ bằng **một phép nhân ma trận**:

$$S_{u,v} = \frac{\mathbf{r}_u \cdot \mathbf{r}_v}{\lVert\mathbf{r}_u\rVert_2\,\lVert\mathbf{r}_v\rVert_2}$$

3. Với user truy vấn $u$, chọn K user có độ tương đồng cao nhất (loại $u$ khỏi tập láng giềng) và tính tổng có trọng số của các dòng rating:

$$\hat{\mathbf{r}}_u = \frac{\displaystyle\sum_{v \in N_K(u)} S_{u,v}\,\mathbf{r}_v}{\displaystyle\sum_{v \in N_K(u)} |S_{u,v}| + 10^{-8}}$$

**Các biện pháp bảo vệ số học:**
- User có norm bằng 0 được đặt norm thành `1.0` trước khi chia, nên hàng chuẩn hóa thành vector zero thay vì `NaN`.
- Đường chéo chính của $S$ được đặt về `0.0` để một user không tự chọn mình làm láng giềng (ngăn Data Leakage).
- Hằng số làm trơn $\varepsilon = 10^{-8}$ trong mẫu số đảm bảo kết quả không bao giờ là `NaN` ngay cả khi tổng độ tương đồng bằng $0$.

**Tối ưu vectorization:** Thay vì 2 vòng lặp lồng để tính `cosine` từng cặp user, một phép nhân ma trận `np.dot(R_norm, R_norm.T)` thực hiện toàn bộ bảng Cosine Similarity trong một bước.

**Khởi tạo:** `UserKNNRecommender(k_neighbors=20)`.

---

### 6.4. `MatrixFactorization` (`matrix_factorization.py`)

**Cách cài đặt:** Phân rã ma trận rating thưa thành tích của ma trận nhân tố user $P \in \mathbb{R}^{M \times K}$ và nhân tố item $Q \in \mathbb{R}^{N \times K}$, kết hợp với thiên lệch toàn cục $\mu$, thiên lệch người dùng $b_u$, và thiên lệch sản phẩm $b_i$:

$$\hat{r}_{u,i} = \mu + b_u + b_i + \mathbf{p}_u^\top \mathbf{q}_i$$

Tối ưu hàm mất mát bình phương có điều chuẩn L2 bằng **SGD** qua từng tương tác quan sát được $(u, i, r_{u,i})$:

$$e_{u,i} = r_{u,i} - \hat{r}_{u,i}$$

$$\begin{aligned}
b_u &\leftarrow b_u + \gamma\,(e_{u,i} - \lambda\,b_u) \\
b_i &\leftarrow b_i + \gamma\,(e_{u,i} - \lambda\,b_i) \\
\mathbf{p}_u &\leftarrow \mathbf{p}_u + \gamma\,(e_{u,i}\,\mathbf{q}_i - \lambda\,\mathbf{p}_u) \\
\mathbf{q}_i &\leftarrow \mathbf{q}_i + \gamma\,(e_{u,i}\,\mathbf{p}_u - \lambda\,\mathbf{q}_i)
\end{aligned}$$

**Tại sao dùng SGD thay vì SVD cổ điển?** Ma trận rating trong bài toán gợi ý thực tế cực kỳ thưa (> 95% ô trống). SVD cổ điển yêu cầu điền số $0$ vào các ô trống — gây tốn bộ nhớ và làm lệch kết quả phân rã. SGD chỉ duyệt qua $n_{\text{interactions}}$ tương tác thực sự tồn tại, giữ bộ nhớ tỷ lệ với kích thước dữ liệu thay vì $M \times N$.

**Tại sao thêm Bias?** Có những người dùng luôn chấm điểm thấp ($b_u < 0$) và những bộ phim bom tấn luôn được đánh giá cao ($b_i > 0$) bất kể sở thích cá nhân. Tách riêng phần bias giúp hai ma trận $P$ và $Q$ không phải "gánh" độ lệch tổng quát này, từ đó tập trung học đúng tương tác sở thích thực sự giữa user và item.

**Khởi tạo:** `MatrixFactorization(k_factors=10, n_epochs=100, learning_rate=0.01, reg_lambda=0.02, random_state=None)`.

---

### 6.5. `GlobalAvgRecommender` (`global_avg.py`)

Dự đoán trung bình điểm rating toàn bộ tập huấn luyện cho mọi cặp user-item. Không cá nhân hóa xếp hạng. Đây là ví dụ mở rộng phụ lục tương ứng baseline `GlobalAvg` của Cornac. Xem [hướng dẫn thêm model](../docs/add-model.md) để biết toàn bộ quy trình triển khai và kiểm thử.

**Khởi tạo:** `GlobalAvgRecommender()` — không có siêu tham số.

---

## 7. Cài đặt

```powershell
python -m pip install -r requirements.txt
```

Các model dùng NumPy và SciPy. Cornac **không** cần thiết để huấn luyện, đánh giá, hay phục vụ các model này — Cornac chỉ cần cho benchmark so sánh chéo giữa hai thư viện.

---

## 8. Cách sử dụng

### Chạy pipeline đầy đủ

```python
from recsys.datasets import movielens
from recsys.eval_methods import RatioSplit
from recsys.models import MatrixFactorization, PopularityRecommender, UserKNNRecommender
from recsys.metrics import AUC, NDCG, Recall
from recsys.experiment import Experiment

ratings = movielens.load_feedback()

evaluation = RatioSplit(
    data=ratings,
    test_size=0.2,
    rating_threshold=4.0,
    seed=123,
)

models = [
    MatrixFactorization(k_factors=10, n_epochs=100, random_state=42),
    PopularityRecommender(),
    UserKNNRecommender(k_neighbors=10),
]

metrics = [Recall(k=10), NDCG(k=10), AUC()]
experiment = Experiment(eval_method=evaluation, models=models, metrics=metrics)
experiment.run()

for model in models:
    model.save()
```

```powershell
python main.py
```

### Dùng một model đơn lẻ

```python
from recsys.data import Dataset
from recsys.models import UserKNNRecommender

train = Dataset.from_uir([
    ("alice", "movie-1", 5.0),
    ("alice", "movie-2", 3.0),
    ("bob",   "movie-1", 4.0),
    ("bob",   "movie-3", 5.0),
])

model = UserKNNRecommender(k_neighbors=1)
model.fit(train)

print(model.recommend("alice", top_k=2, remove_seen=True))
# ví dụ: [("movie-3", 0.95)]

print(model.predict("alice", "movie-3"))
```

### Gợi ý Cold-Start (không cần biết user)

```python
from recsys.models import PopularityRecommender

model = PopularityRecommender()
model.fit(train)

# User mới chưa có lịch sử vẫn nhận được gợi ý
print(model.recommend_popular(top_k=5))
```

### Lưu và tải model

```python
model.save()
# Lưu vào data/model_weights/UserKNNRecommender/<timestamp>.pkl

from recsys.models import BaseRecommender
loaded = BaseRecommender.load("data/model_weights/UserKNNRecommender")
print(loaded.recommend("alice", top_k=3))
```

Model đã lưu bao gồm cả dataset huấn luyện và ánh xạ ID. Không cần file dataset riêng để phục vụ model.

---

## 9. Cấu hình siêu tham số

| Model | Siêu tham số | Mặc định | Mô tả |
| :--- | :--- | :--- | :--- |
| `UserKNNRecommender` | `k_neighbors` | `20` | Số láng giềng gần nhất dùng để dự đoán |
| `MatrixFactorization` | `k_factors` | `20` | Số chiều không gian ẩn K |
| `MatrixFactorization` | `learning_rate` | `0.01` | Tốc độ học SGD (γ) |
| `MatrixFactorization` | `reg` | `0.02` | Hệ số điều chuẩn L2 (λ) |
| `MatrixFactorization` | `n_epochs` | `15` | Số lần duyệt toàn bộ tương tác huấn luyện |
| `MatrixFactorization` | `use_bias` | `True` | Bật/tắt bias toàn cục, user và item |
| `MatrixFactorization` | `random_state` | `42` | Seed để khởi tạo tham số có thể tái lập |
| `MatrixFactorization` | `batch_size` | `None` | `None` dùng SGD từng mẫu; số nguyên dương bật mini-batch vector hóa |
| `MatrixFactorization` | `early_stopping` / `patience` / `min_delta` | `False` / `3` / `0.0` | Dừng sớm theo validation RMSE khi có `val_set` |
| `NMF` | `k_factors` / `n_epochs` / `reg` / `random_state` | `15` / `50` / `0.02` / `42` | Phân rã không âm bằng multiplicative updates |
| `NMF` | `use_bias` / `bias_reg` | `False` / `10.0` | Tùy chọn bias thu gọn (shrinkage) giúp ổn định Top-K trên dữ liệu thưa |
| `NMF` | `early_stopping` / `patience` / `min_delta` | `False` / `3` / `0.0` | Dừng sớm theo validation RMSE |
| `BPR` | `k_factors` / `learning_rate` / `reg` / `n_epochs` | `20` / `0.01` / `0.01` / `50` | Huấn luyện pairwise BPR-MF |
| `BPR` | `use_bias` / `rating_threshold` / `batch_size` / `random_state` | `True` / `None` / `256` / `42` | Bias item, ngưỡng lọc positive và kích thước batch |
| `BPR` | `early_stopping` / `patience` / `min_delta` | `False` / `3` / `0.0` | Dừng sớm theo sampled validation AUC |
| `UPCF` | `recency` / `locality` / `asymmetry` / `popularity_weight` / `k_neighbors` | `1` / `1.0` / `0.25` / `0.5` / `None` | Trọng số gần đây, lũy thừa tương đồng, độ bất đối xứng, tỷ lệ UP vs CF |
| `FPMC` | `k_factors` / `learning_rate` / `reg` / `n_epochs` / `batch_size` / `random_state` | `20` / `0.05` / `0.01` / `30` / `256` / `42` | Nhân tố MF + Markov transition tối ưu bằng BPR |
| `BasketItemKNN` | `k_neighbors` | `None` | Giới hạn Top-K item tương đồng mỗi hàng (hoặc giữ toàn bộ khi `None`) |

---

## 10. Kiểm tra lỗi đầu vào

Tầng model từ chối:

- Tập huấn luyện là `None` → `DataError`;
- Tập huấn luyện rỗng (không có tương tác nào) → `DataError`;
- Dataset không có `triplet_arrays` hay `uir_tuple` (cấu trúc không hợp lệ) → `DataError`;
- Gọi `score()`, `rank()`, `predict()`, `recommend()` trước khi `fit()` → `ModelNotFittedError`;
- Raw user ID hoặc item ID không có trong ánh xạ huấn luyện → `UnknownEntityError`;
- `top_k` không phải số nguyên dương, hoặc `remove_seen` không phải bool → `InvalidParameterError`.

**Bảo vệ khi refit thất bại:** Khi `_fit_internal()` ném lỗi trong lần huấn luyện thứ hai, lớp cơ sở tắt cờ `_is_fitted` trước khi gọi hook và chỉ bật lại sau khi hook hoàn tất thành công. Điều này ngăn tầng đánh giá quan sát các tham số đã cập nhật một phần từ lần huấn luyện thất bại.

---

## 11. Kiểm thử

Chạy kiểm thử tầng model từ thư mục gốc repository:

```powershell
python -m pytest tests/models -v
```

Bộ kiểm thử bao gồm:

- `fit`, `score`, `rank`, `predict`, `recommend` thành công cho cả ba model chính;
- `GlobalAvgRecommender`: huấn luyện, dự đoán, và lưu/tải;
- Lọc item đã xem (`remove_seen=True`);
- Phục hồi sau refit thất bại: model phải từ chối cho điểm sau khi refit thất bại dù lần fit trước thành công;
- Lưu và tải đầy đủ, bao gồm chọn file mới nhất từ thư mục;
- Toàn bộ trường hợp đầu vào không hợp lệ: `None`, rỗng, gọi trước khi fit, ID không xác định, `top_k` sai, `remove_seen` sai.

Chạy toàn bộ bộ kiểm thử của repository:

```powershell
python -m pytest tests -q
```

---

## 12. Mở rộng tầng model

Để thêm thuật toán gợi ý mới:

1. Tạo file mới trong `recsys/models/`, ví dụ `item_knn.py`.
2. Định nghĩa lớp kế thừa từ `BaseRecommender`.
3. Cài đặt `_fit_internal(self, train_set)` để huấn luyện và lưu tham số vào `self`.
4. Cài đặt `_score_all_items(self, inner_uid)` để trả về `np.ndarray` hình `(num_items,)`.
5. Thêm import và entry vào `__all__` trong `recsys/models/__init__.py`.
6. Viết kiểm thử trong `tests/models/` cho trường hợp bình thường, đầu vào không hợp lệ, và lưu/tải.

Lớp cơ sở xử lý mọi thứ còn lại: kiểm tra, ánh xạ ID, che item đã xem, sắp xếp, và lưu pickle. Xem [hướng dẫn thêm model](../docs/add-model.md) để có quy trình đầy đủ với `GlobalAvgRecommender` làm ví dụ minh họa.

---

## 13. Phạm vi tương thích với Cornac

Nhóm adapter trong `base.py` cho phép các model tự viết chạy bên trong `cornac.Experiment`. Benchmark (`benchmark/`) sử dụng khả năng này để so sánh các model tự viết với Cornac trên cùng một bộ split tương tác.

Trùng tên constructor không có nghĩa là hai cài đặt tương đương nhau. README của benchmark và báo cáo nộp tài liệu hóa cấu hình chính xác, quy tắc chọn item ứng viên, và định nghĩa metric được dùng để so sánh.
