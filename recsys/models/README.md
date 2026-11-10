# 🧠 Models

File README.md này mô tả chi tiết về thiết kế hệ thống, thuật toán, các đặc tính OOP và Design Patterns được áp dụng trong phần `models`.

---

## 📁 1. Niệm vụ của các File

| Tên File | Nhiệm vụ cốt lõi | Vai trò trong kiến trúc |
| :--- | :--- | :--- |
| `base.py` | Chứa lớp cơ sở trừu tượng `BaseRecommender`. Quản lý vòng đời mô hình (`fit`, `score`, `rank`, `predict`, `recommend`), kiểm tra tính hợp lệ và chuyển đổi dữ liệu. | Cơ sở của toàn bộ các thuật toán. Đảm bảo tính nhất quán và khả năng tương thích với `InteractionDataset` tự viết và cả `cornac.data.Dataset`. |
| `popularity.py` | Mô hình gợi ý theo độ phổ biến (`PopularityRecommender` - tương đương `MostPop`). |Là mô hình đơn giản làm thước đo cơ sở để đánh giá xem các mô hình nâng cao hơn có thực sự hiệu quả không, đồng thời giải quyết bài toán Cold-Start. |
| `user_knn.py` | Mô hình lọc cộng tác dựa trên láng giềng với độ đo Cosine Similarity. | Đại diện cho nhóm thuật toán gợi ý dựa trên bộ nhớ và sự tương đồng trực tiếp giữa những người dùng. |
| `matrix_factorization.py` | Mô hình Phân rã ma trận (`MatrixFactorization`) tối ưu hóa bằng Stochastic Gradient Descent (SGD). | Đại diện cho nhóm khai phá đặc trưng ẩn, giải quyết triệt để độ thưa của dữ liệu. |
| `global_avg.py` | `GlobalAvgRecommender` dự đoán bằng trung bình điểm toàn bộ tập huấn luyện, không cá nhân hóa. | Ví dụ mở rộng nhẹ, cùng baseline GlobalAvg có trong Cornac; xem [hướng dẫn và test](../docs/add-model.md). |

---

## 🏛️ 2. Các đặc tính OOP & Design Patterns

### 2.1. Bốn đặc trưng cơ sở

1. **Tính Trừu tượng (Abstraction):**
   * **Nằm ở:** Lớp `BaseRecommender(ABC)` trong `base.py` với 2 phương thức `@abstractmethod` là `_fit_internal()` và `_score_all_items()`.
   * **Vì sao có:** Bắt buộc mọi mô hình con khi thêm vào hệ thống đều phải định nghĩa rõ 2 việc: *"Học cái gì từ dữ liệu?"* và *"Tính điểm cho toàn bộ item của 1 user như thế nào?"*. Nhờ lớp trừu tượng này, các tầng cao hơn (như `Evaluation` hay `UI/API`) chỉ cần làm việc với khái niệm `BaseRecommender` mà không cần quan tâm thuật toán bên dưới là thuật toán gì dù là KNN hay Matrix Factorization.

2. **Tính Kế thừa (Inheritance):**
   * **Nằm ở** Cả 3 lớp `PopularityRecommender`, `UserKNNRecommender`, và `MatrixFactorization` đều kế thừa từ `BaseRecommender`.
   * **Vì sao có:** Thay vì phải viết lại logic lọc các item đã xem, kiểm tra mô hình đã huấn luyện chưa (`_check_fitted`), ánh xạ Raw ID $\leftrightarrow$ Inner ID, hay sắp xếp lấy Top-K ở cả 3 mô hình, ta chỉ cần viết một lần tại `base.py`. Các lớp con giảm được hơn 70% lượng code thừa, chỉ tập trung 100% vào toán học.

3. **Tính Đóng gói (Encapsulation):**
   * **Nằm ở:** 
     * Toàn bộ thuộc tính trạng thái và siêu tham số đều đặt tiền tố `_` (protected/private convention) như `_is_fitted`, `_train_set`, `_P`, `_Q`, `_sim_matrix`.
     * Cung cấp quyền truy cập chỉ đọc an toàn qua `@property` (`name`, `is_fitted`, `train_set`, `k_neighbors`). Đặc biệt, property `train_set` tự động gọi `_check_fitted()` trước khi trả về.
   * **Vì sao có:** Bảo vệ tính toàn vẹn của mô hình. Ngăn chặn việc code bên ngoài vô tình ghi đè làm hỏng dữ liệu quan trọng, hoặc truy cập vào dữ liệu khi mô hình chưa được huấn luyện (gây lỗi `NoneType`).

4. **Tính Đa hình (Polymorphism):**
   * **Nằm ở:** Khi chạy pipeline đánh giá mô hình, ta có thể đưa một danh sách `[PopularityRecommender(), UserKNNRecommender(), MatrixFactorization()]` vào vòng lặp và gọi cùng một lệnh `model.recommend(uid)` hoặc `model.rank(user_idx)`.
   * **Vì sao có:** Khi muốn thử nghiệm thêm thuật toán mới (ví dụ: ItemKNN, BPR, NeuMF), ta chỉ cần kế thừa `BaseRecommender` mà không phải sửa bất kỳ dòng code nào ở phần chấm điểm (Evaluator).

---

### 2.2. Các Design Patterns đã áp dụng

#### 1. Template Method
* **Vị trí:** Phương thức `fit()`, `score()`, `rank()`, và `recommend()` trong `BaseRecommender` (`base.py`).
* **Cách hoạt động:** 
  * Hàm `fit()` định nghĩa sẵn một quy trình cố định: Kiểm tra `train_set` khác `None` $\rightarrow$ Kiểm tra dữ liệu không rỗng $\rightarrow$ Lưu `self._train_set` $\rightarrow$ Gọi hook **`self._fit_internal(train_set)`** $\rightarrow$ Bật cờ `self._is_fitted = True` $\rightarrow$ Trả về `self`.
  * Tương tự, `recommend()` định nghĩa sẵn khung: Kiểm tra lỗi $\rightarrow$ Ánh xạ ID $\rightarrow$ Gọi hook **`self._score_all_items(inner_uid)`** $\rightarrow$ Loại bỏ item đã xem bằng `-np.inf` $\rightarrow$ Sắp xếp trả về Top-K.
* **Tối ưu:** Đảm bảo 100% các mô hình tuân thủ cùng một quy trình kiểm soát lỗi và chuẩn đầu ra, nhưng vẫn cho phép mỗi thuật toán tự do tùy biến bước tính toán cốt lõi bên trong `_fit_internal` và `_score_all_items`.

#### 🔌 2. Adapter Pattern
* **Vị trí:** Nhóm các phương thức `_extract_triplets()`, `_get_global_mean()`, `_to_inner_uid()`, `_to_inner_iid()`, `_to_raw_iid()`, `_get_seen_items()` trong `base.py`.
* **Cách hoạt động:** Sử dụng `hasattr()` để kiểm tra linh hoạt cấu trúc của đối tượng `train_set` truyền vào. Ví dụ: Nếu là Dataset tự viết thì đọc thuộc tính `triplet_arrays` và hàm `to_inner_uid()`; nếu là Dataset của thư viện **Cornac** thì tự động chuyển sang đọc `uir_tuple` và dictionary `uid_map`.
* **Tối ưu:** Tạo ra **Khả năng tương thích kép**. Các mô hình tự cài đặt trong project có thể chạy độc lập trên cấu trúc dữ liệu tự viết, vừa có thể cắm trực tiếp vào `cornac.Experiment` để benchmark chéo với các thuật toán chuẩn mà không cần viết thêm bất kỳ lớp Wrapper trung gian nào.

#### ♟️ 3. Strategy Pattern
* **Vị trí:** Toàn bộ hệ thống phân cấp `BaseRecommender` và các lớp con.
* **Cách hoạt động:** Mỗi lớp con (`PopularityRecommender`, `UserKNNRecommender`, `MatrixFactorization`) đóng vai trò là một Strategy tính điểm gợi ý khác nhau nhưng có chung Interface.
* **Tối ưu:** Cho phép thay đổi thuật toán gợi ý linh hoạt ngay tại thời điểm chạy tùy theo ngữ cảnh (ví dụ: nếu user mới chưa có lịch sử thì gọi Strategy `PopularityRecommender.recommend_popular()`, nếu user cũ thì dùng `MatrixFactorization`).

---

## ⚙️ 3. Chi tiết cài đặt các Models:

### 3.1. `BaseRecommender` (`base.py`)
* **Vì sao bắt các lớp con cài đặt `_score_all_items(inner_uid)` (trả về vector điểm của toàn bộ items) thay vì `_score_single_item(u, i)`?**
  * **Tối ưu hóa Vectorization:** Trong bài toán Recommendation (đặc biệt là bước `recommend` và `rank`), chúng ta luôn cần tính điểm cho hàng nghìn items để lấy Top-K. Nếu viết hàm tính điểm từng cặp `(u, i)` rồi dùng vòng lặp `for` để quét qua toàn bộ items, tốc độ sẽ rất chậm. Việc ép các lớp con tính điểm theo vector (`np.ndarray`) giúp tận dụng tối đa khả năng tính toán ma trận song song cấp thấp của **NumPy**, giúp tối ưu thời gian hơn việc sử dụng vòng lặp `for` như bình thường
  * **Gán `-np.inf` khi lọc item đã xem (`remove_seen=True`):**
  * Thay vì xóa phần tử khỏi mảng (làm thay đổi kích thước mảng, tốn bộ nhớ copy và làm lệch toàn bộ chỉ số index `inner_iid`), ta chỉ cần gán `scores[seen_iid] = -np.inf`. Khi chạy `np.argsort(scores)[::-1]`, các item này tự động bị đẩy xuống cuối mảng mà vẫn giữ nguyên chỉ số index gốc.

---

### 3.2. `PopularityRecommender` (`popularity.py`)
* **Cách cài đặt:** Đếm tần suất xuất hiện của mỗi item trong tập huấn luyện và chuẩn hóa về đoạn $[0, 1]$ theo công thức:
  $$\text{score}(i) = \frac{\text{count}(i)}{\max_{j \in I} \text{count}(j)}$$
* **Các tối ưu**
  * **Chuẩn hóa Min-Max theo `max(max_count, 1.0)`:** Đưa điểm số về thang $[0, 1]$ giúp dễ dàng kết hợp với các mô hình khác, đồng thời `max(..., 1.0)` giúp chống lỗi chia cho $0$.
  * **Mở rộng hàm `recommend_popular(top_k)`:** Giải quyết bài toán **Cold-Start User** (người dùng mới chưa có `raw_uid` trong hệ thống vẫn nhận được gợi ý).

---

### 3.3. `UserKNNRecommender` (`user_knn.py`)
* **Cách cài đặt:** 
  1. Xây dựng ma trận tương tác User-Item $R \in \mathbb{R}^{M \times N}$.
  2. Tính ma trận tương đồng Cosine giữa mọi cặp người dùng $S \in \mathbb{R}^{M \times M}$:
     $$S_{u, v} = \frac{\mathbf{r}_u \cdot \mathbf{r}_v}{\|\mathbf{r}_u\|_2 \|\mathbf{r}_v\|_2}$$
  3. Dự đoán điểm của user $u$ cho toàn bộ items dựa trên trung bình có trọng số của $K$ người dùng giống $u$ nhất ($N_K(u)$):
     $$\hat{\mathbf{r}}_u = \frac{\sum_{v \in N_K(u)} S_{u, v} \cdot \mathbf{r}_v}{\sum_{v \in N_K(u)} |S_{u, v}| + 10^{-8}}$$
* **Các tối ưu**
  * **Tính Cosine Similarity bằng Nhân Ma trận:** Thay vì dùng 2 vòng lặp lồng nhau để tính `scipy.spatial.distance.cosine` giữa từng cặp user, code đã chuẩn hóa từng dòng của ma trận $R$ về độ dài đơn vị (`R_normalized = R / norms`), sau đó chỉ dùng **1 phép nhân ma trận** `np.dot(R_normalized, R_normalized.T)`. Cách này biến toàn bộ phép tính Cosine thành phép nhân ma trận cực kỳ tối ưu.
  * **Xử lý số học** 
    * Xử lý các user không có tương tác (`norms[norms == 0.0] = 1.0`) trước khi chia.
    * Đặt đường chéo chính về $0$ (`np.fill_diagonal(self._sim_matrix, 0.0)`) để một user không tự lấy chính mình làm "láng giềng" gần nhất (tránh Data Leakage).
    * Cộng hằng số làm trơn $\epsilon = 10^{-8}$ vào mẫu số `sim_sum` để tuyệt đối không bao giờ xảy ra lỗi `NaN` khi các láng giềng có độ tương đồng bằng $0$.
  * **Tính điểm tất cả items cùng lúc bằng tích vô hướng:** Biểu thức `np.dot(top_k_sims, self._R[top_k_users])` nhân một vector $(1 \times K)$ với ma trận con $(K \times N)$ để tạo ra ngay vector điểm $(1 \times N)$ cho toàn bộ items chỉ trong một bước.

---

### 3.4. `MatrixFactorization` (`matrix_factorization.py`)
* **Cách cài đặt:** Phân rã ma trận đánh giá thưa thành tích của hai ma trận không gian ẩn chiều thấp $P \in \mathbb{R}^{M \times K}$ (User factors) và $Q \in \mathbb{R}^{N \times K}$ (Item factors), kết hợp với thiên lệch (Bias) toàn cục $\mu$, thiên lệch người dùng $b_u$ và thiên lệch sản phẩm $b_i$:
  $$\hat{r}_{u, i} = \mu + b_u + b_i + \mathbf{p}_u^T \mathbf{q}_i$$
  Tối ưu hóa hàm mất mát bình phương có điều chuẩn $L_2$ bằng **Stochastic Gradient Descent (SGD)** qua từng tương tác đã biết $(u, i, r_{u,i})$:
  $$e_{u,i} = r_{u,i} - \hat{r}_{u,i}$$
  $$\begin{aligned}
  b_u &\leftarrow b_u + \gamma (e_{u,i} - \lambda b_u) \\
  b_i &\leftarrow b_i + \gamma (e_{u,i} - \lambda b_i) \\
  \mathbf{p}_u &\leftarrow \mathbf{p}_u + \gamma (e_{u,i} \mathbf{q}_i - \lambda \mathbf{p}_u) \\
  \mathbf{q}_i &\leftarrow \mathbf{q}_i + \gamma (e_{u,i} \mathbf{p}_u - \lambda \mathbf{q}_i)
  \end{aligned}$$
* **Các tối ưu**
  * **Tại sao dùng SGD thay vì SVD cổ điển?** Trong bài toán gợi ý thực tế, ma trận tương tác cực kỳ thưa (>95% là ô trống). SVD cổ điển yêu cầu điền số $0$ vào các ô trống (gây tốn bộ nhớ). Việc sử dụng SGD chỉ duyệt qua các tương tác thực sự tồn tại (`n_interactions`) giúp độ phức tạp, tiết kiệm RAM và chính xác hơn rất nhiều.
  * **Tại sao thêm Bias ($\mu, b_u, b_i$)?** Trong thực tế, có những người dùng luôn chấm điểm rất khắt khe ($b_u < 0$) và có những bộ phim bom tấn luôn được điểm cao ($b_i > 0$) bất kể sở thích cá nhân. Việc tách riêng phần Bias giúp hai ma trận ẩn $P$ và $Q$ không phải "gánh" phần độ lệch tổng quát này, từ đó tập trung học đúng tương tác sở thích thực sự giữa user và item.
