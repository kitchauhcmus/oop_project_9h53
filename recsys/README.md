# Pipeline design

Evaluation Layer đánh giá chất lượng xếp hạng của các model bằng Recall@K,
NDCG@K và AUC. Đầu vào là tương tác user–item, model và cấu hình đánh giá;
đầu ra là điểm trung bình cùng thống kê dữ liệu bị loại. Phần này được triển
khai độc lập; Cornac chỉ dùng làm external benchmark khi thực hiện đối chứng.

## 1. Luồng xử lý tổng thể

```mermaid
flowchart TD
    A["1. Nhận dữ liệu<br/>contracts.py — Interaction<br/>Danh sách hoặc tuple các tương tác.<br/>Mỗi bản ghi gồm user_id, item_id, rating."] --> B
    B["2. Kiểm tra dữ liệu<br/>contracts.py — validate và validate_number<br/>• User ID và Item ID là chuỗi không rỗng.<br/>• Rating là số hữu hạn, không phải bool, NaN hay Infinity.<br/>• Không trùng cặp user–item trong cùng tập."] --> C
    C["3. Chia dữ liệu theo từng user<br/>splitting.py — RatioSplitter.split<br/>Xáo trộn bằng seed để tái lập phép chia.<br/>Giữ ít nhất một interaction train cho mỗi user.<br/>User có một interaction chỉ nằm trong train.<br/>Test rỗng: ValueError; item test vẫn có thể là unknown."] --> D
    E["Cách thay thế: dùng split chuẩn bị sẵn<br/>Bên gọi cung cấp train/test đã thống nhất.<br/>Tạo Split trực tiếp, không chạy RatioSplitter.<br/>Định dạng dữ liệu vẫn được kiểm tra."] --> D
    D["4. Giữ train/test cố định<br/>contracts.py — Split<br/>Kiểm tra dữ liệu từng tập, chuyển thành tuple.<br/>Các bản ghi Interaction là bất biến.<br/>Các model dùng cùng train/test."] --> F
    F["5. Điều phối thí nghiệm<br/>experiment.py — Experiment và run<br/>Kiểm tra train/test không rỗng và không trùng cặp giữa hai tập.<br/>Kiểm tra metrics, threshold và giao diện fit/score.<br/>Tạo Evaluator riêng cho từng model."] --> G
    G["6. Huấn luyện model<br/>evaluator.py — Evaluator.fit<br/>Gọi model.fit với dữ liệu train.<br/>Lưu catalog và item mỗi user đã thấy.<br/>Chỉ ghi nhận model sau khi fit thành công.<br/>Lỗi fit được truyền ra ngoài."] --> H
    H["7. Chuẩn bị đánh giá từng user<br/>evaluator.py — Evaluator.evaluate<br/>Chưa fit gây RuntimeError.<br/>Test rỗng hoặc trùng cặp với train gây ValueError.<br/>Gom test theo user và xét lần lượt từng user."] --> I
    I["8. Lọc dữ liệu và tạo candidate, positive<br/>evaluator.py — bên trong evaluate<br/>Đếm bản ghi item unknown; bỏ user unknown.<br/>Candidate = catalog train trừ mọi item user đã thấy.<br/>Positive = item test đã biết có rating ≥ threshold.<br/>Không còn positive: bỏ user và đếm riêng.<br/>User bị bỏ không đi tiếp đến bước lấy điểm."] --> J
    J["9. Lấy điểm dự đoán<br/>Model.score; kiểm tra tại Evaluator và Metric<br/>Gọi score với user_id và danh sách candidate.<br/>Nhận mapping item_id → điểm số hữu hạn.<br/>Thiếu/thừa item hoặc điểm sai gây ValueError.<br/>Ví dụ: A = 0.9, B = 0.7."] --> K
    K["10. Tính metric cho user<br/>metrics.py — Metric.compute và các lớp con<br/>Recall@K: positive trong top K / tổng positive hợp lệ.<br/>NDCG@K: thưởng vị trí đầu, chuẩn hóa theo thứ tự lý tưởng.<br/>AUC: so positive–negative; hòa đóng góp 0.5.<br/>AUC thiếu negative trả None; top K hòa xếp theo ID chuỗi."] --> L
    L["11. Tổng hợp sau vòng lặp user<br/>evaluator.py — tổng điểm và số user hợp lệ<br/>Từng metric: tổng điểm / số user có điểm hợp lệ.<br/>None được đếm vào undefined, không thay bằng 0.<br/>Không có user hợp lệ: None và cảnh báo.<br/>Mỗi user hợp lệ có trọng số như nhau."] --> M
    M["12. Giữ kết quả một model<br/>result.py — EvaluationResult<br/>Lưu điểm trung bình, số user hợp lệ, tổng user test.<br/>Lưu số user unknown, thiếu positive và undefined.<br/>Lưu số bản ghi test có item unknown.<br/>Chỉ giữ kết quả, không huấn luyện hay tính metric."] --> N
    N["13. Trả kết quả các model<br/>experiment.py — Experiment.run<br/>Thực hiện bước 6–12 cho từng model.<br/>Trả dict: tên model → EvaluationResult.<br/>Bên gọi dùng kết quả để hiển thị và so sánh.<br/>Ví dụ sử dụng: examples/evaluation_demo.py."]
```

`Experiment` điều phối toàn bộ việc chạy nhiều model. Mỗi model có một
`Evaluator` riêng và nhận cùng train/test. `Experiment` không tự chia lại
dữ liệu. Bên gọi có thể dùng `RatioSplitter` hoặc cung cấp `Split` có sẵn.

## 2. Demo đánh giá model

File demo: [examples/evaluation_demo.py](../examples/evaluation_demo.py).
Chạy từ thư mục gốc repository:

```bash
python -m examples.evaluation_demo
```

### Các hàm trong demo

| Hàm | Vai trò |
|---|---|
| `FixedScoreDemo.fit(train)` | Không thực hiện huấn luyện (`pass`), chỉ đáp ứng giao diện model để minh họa pipeline. |
| `FixedScoreDemo.score(user_id, item_ids)` | Trả điểm cố định cho các item được yêu cầu: A=5, B=4, C=3, D=2, E=1. Điểm không phụ thuộc user. |
| `main()` | Tạo dữ liệu train/test, đóng gói bằng `Split`, cấu hình `RecallAtK(3)`, `NDCGAtK(3)`, `AUC()`, rồi chạy `Experiment` với model tên `fixed_scores_demo`. Chuyển kết quả thành dictionary bằng `asdict()` và in JSON. |

### Dữ liệu và kết quả kỳ vọng

Trong train, user `demo` đã thấy item `seen`; user `catalog` đã tương tác
với A, B, C, D, E. Vì vậy catalog train gồm `seen` và A–E.
Trong test, user `demo` chấm A, C, E là 5. Demo dùng `Split` có sẵn,
không gọi `RatioSplitter`.

Với threshold mặc định = 4 và K = 3:

1. Candidate của `demo` là A, B, C, D, E vì `seen` đã nằm trong lịch sử train.
2. Positive là A, C, E; negative là B, D.
3. Model giả lập trả điểm A=5, B=4, C=3, D=2, E=1.
4. Top 3 là A, B, C: tìm được 2 trong 3 positive nên Recall@3 = 2/3.
5. NDCG@3 = `(1 + 1/log2(4)) / (1 + 1/log2(3) + 1/log2(4))` ≈ 0.703918.
6. AUC có 3 cặp đúng trong 6 cặp positive–negative nên bằng 0.5.

Kết quả JSON có `values` chứa ba điểm trên, `evaluated_users` bằng 1 cho
từng metric và `total_test_users` bằng 1. Các bộ đếm user bị bỏ, item unknown
và user có metric không xác định đều bằng 0.
Demo chỉ có một user test hợp lệ, nên trung bình bằng điểm của user đó.
Đây là điểm giả lập để minh họa pipeline, chưa phải kết quả model trên dataset thật.

### Quy ước dùng khi đánh giá

- **Catalog** gồm item xuất hiện trong train của tất cả user. Candidate loại
  mọi item user đã thấy, kể cả rating thấp; không chỉ lấy item trong test.
- **Positive threshold** mặc định là 4.0. Candidate còn lại được xem là
  negative theo quy ước offline, không khẳng định user thực sự không thích.
- **Top K** dùng K nguyên dương, mặc định 10; demo đặt K=3. Nếu K lớn hơn số
  candidate thì xét hết candidate. AUC xét toàn bộ candidate, không giới hạn top K.
- **Unknown item:** khi dùng `RatioSplitter`, item test không được bảo đảm
  có trong train. Nếu tất cả item test đều mới, splitter cảnh báo và giữ nguyên phép chia.

## 3. Giải thích các hàm kiểm thử

File kiểm thử: [tests/test_evaluation.py](../tests/test_evaluation.py).
File dùng `unittest`, gồm 10 hàm trong `MetricTests` và 21 hàm trong
`PipelineTests`. Chạy riêng file này từ thư mục gốc repository:

```bash
python -m unittest discover -s tests -p "test_evaluation.py" -v
```

### Các hàm hỗ trợ

| Hàm | Vai trò |
|---|---|
| `FixedModel.fit(train)` | Lưu dữ liệu train vào `self.train` để kiểm tra dữ liệu model nhận được. |
| `FixedModel.score(user_id, item_ids)` | Trả điểm giả A=3, B=2, C=1; các item khác nhận 0. Đây là model phục vụ kiểm thử. |
| `PipelineTests.setUp()` | Chạy trước mỗi test của lớp: tạo train gồm `(u, C, 5)`, `(v, A, 5)`, `(v, B, 3)`; test gồm `(u, A, 5)`; dùng Recall@1, NDCG@1 và AUC. |

### `MetricTests` — Kiểm tra công thức và đầu vào metric

| Hàm kiểm thử | Nội dung và kết quả cần bảo đảm |
|---|---|
| `test_hand_calculation` | Đối chiếu với phép tính tay của demo: Recall@3 = 2/3, NDCG@3 ≈ 0.703918, AUC = 0.5. |
| `test_perfect_and_reversed` | Với hai item và một positive, xếp đúng cho cả ba metric bằng 1; đảo thứ tự cho cả ba bằng 0 khi K=1. |
| `test_auc_tie_and_undefined` | AUC cho cặp hòa điểm bằng 0.5; thiếu negative trả `None`; cả ba metric trả `None` khi candidate và positive đều rỗng. |
| `test_large_k_and_deterministic_tie` | K lớn hơn số candidate vẫn tính đúng; khi hòa điểm, top K ưu tiên ID theo thứ tự từ điển. |
| `test_invalid_inputs` | Từ chối K không hợp lệ, điểm NaN và positive không thuộc candidate bằng `ValueError`. |
| `test_auc_against_pairwise_oracle` | Sinh 100 bộ điểm ngẫu nhiên với seed cố định; so AUC với cách tính tham chiếu bằng cách liệt kê từng cặp positive–negative. |
| `test_auc_exhaustive_small_oracle` | Duyệt mọi tổ hợp điểm -1, 0, 1 cho bốn item và mọi tập positive có 1–3 item; đối chiếu AUC với phép đếm từng cặp độc lập. |
| `test_ndcg_reversed_multiple_positions` | Kiểm tra mức giảm NDCG khi positive nằm ở vị trí thấp, Recall@2 bằng 0 khi top 2 không có positive và NDCG@2 bằng 1 khi top 2 đều là positive. |
| `test_metric_input_contracts` | Cả ba metric từ chối điểm sai kiểu/không hữu hạn, scores không phải mapping, positives không phải set và ID không hợp lệ; tập positive rỗng trả `None`. |
| `test_all_top_k_invalid_and_ties` | Kiểm tra cả Recall và NDCG với nhiều K sai kiểu/giá trị, cách phá hòa theo ID và K vượt số candidate. |

### `PipelineTests` — Kiểm tra luồng đánh giá và xử lý lỗi

| Hàm kiểm thử | Nội dung và kết quả cần bảo đảm |
|---|---|
| `test_split_reproducibility_and_disjointness` | Đảo thứ tự đầu vào vẫn cho cùng split; train/test không giao nhau, không mất bản ghi và mọi user đều có dữ liệu train. |
| `test_invalid_split` | Từ chối tỷ lệ chia không hợp lệ, dữ liệu rỗng, cặp user–item trùng và user ID rỗng. |
| `test_experiment` | Chạy toàn bộ `Experiment` với `FixedModel`; cả ba metric bằng 1 và mỗi metric có một user hợp lệ. |
| `test_unknown_and_no_positive_counts` | Đếm đúng một user unknown, một bản ghi item unknown và một user không có positive hợp lệ. |
| `test_training_required_and_overlap` | Đánh giá trước fit gây `RuntimeError`; test trùng cặp với train hoặc test rỗng gây `ValueError`. |
| `test_bad_model_and_config` | Từ chối model trả thiếu điểm, danh sách metric rỗng và tên metric trùng nhau. |
| `test_no_evaluable_users_returns_none` | Khi không có positive đạt threshold, phát cảnh báo, trả `None` cho các điểm và số user hợp lệ bằng 0. |
| `test_sparse_split_reports_all_unknown_without_moving_rows` | Khi toàn bộ item test là unknown, splitter cảnh báo nhưng không chuyển bản ghi; đánh giá đếm đúng hai item unknown, hai user thiếu positive và trả điểm `None`. |
| `test_singleton_users_produce_clear_error` | Nếu mỗi user chỉ có một tương tác nên không tạo được test, báo `ValueError` có thông điệp `Empty test`. |
| `test_split_seed_and_input_preservation` | Cùng seed cho cùng split; hai seed được thử cho split khác nhau; dữ liệu đầu vào không bị sửa; 40 tương tác được chia thành 32 train và 8 test. |
| `test_invalid_data_types_and_values` | Cả `Evaluator.fit()` và splitter từ chối container/bản ghi sai kiểu, item ID rỗng và rating không hợp lệ. |
| `test_invalid_configuration_types` | Từ chối tỷ lệ chia, seed, threshold và danh sách metric sai kiểu hoặc giá trị. |
| `test_score_missing_extra_and_wrong_container` | Model trả thiếu item, thừa item, list hoặc `None` thay cho mapping điểm đều gây `ValueError`. |
| `test_invalid_model_scores` | Từ chối điểm model là `None`, chuỗi, bool, số phức, NaN hoặc vô cực. |
| `test_fit_failure_invalidates_previous_model` | Fit lại thất bại phải truyền đúng ngoại lệ và hủy trạng thái model đã fit trước đó; không cho tiếp tục evaluate bằng model cũ. |
| `test_score_failure_propagates` | Ngoại lệ từ `model.score()` được truyền nguyên ra ngoài. |
| `test_empty_duplicate_and_overlap` | Từ chối train/test rỗng, cặp user–item trùng trong từng tập và cặp trùng giữa train/test, kể cả khi rating khác nhau. |
| `test_statistics_and_per_metric_denominators` | Kiểm tra các bộ đếm và mẫu số riêng: Recall/NDCG có hai user hợp lệ, AUC chỉ có một vì user còn lại thiếu negative; xác nhận công thức tổng số user cho từng metric. |
| `test_macro_average_and_candidate_exclusion` | Hai user có trọng số ngang nhau nên điểm trung bình bằng 0.5; mọi item đã thấy, kể cả rating thấp, bị loại khỏi candidate. Rating bằng threshold vẫn là positive. |
| `test_experiment_snapshots_split_and_reuses_same_data` | Xóa list đầu vào không làm đổi dữ liệu trong `Split`; hai model nhận cùng đối tượng train và cho kết quả bằng nhau. |
| `test_experiment_rejects_bad_inputs_before_fit` | Từ chối split sai, train/test rỗng hoặc chồng lặp, danh sách model sai/rỗng, tên model rỗng và model thiếu giao diện trước khi huấn luyện model hợp lệ. |

Một số test định nghĩa model phụ ngay trong hàm: `BadModel`/`OutputModel`
trả đầu ra sai để kiểm tra validation; `FailingModel` phát sinh ngoại lệ;
`RecordingModel.score()` ghi lại các candidate được yêu cầu rồi gọi model cha.
Các model này giúp kiểm tra hành vi của pipeline trong từng tình huống cụ thể.


## 4. Các tính chất OOP đã sử dụng

Bảng dưới đây đối chiếu các tính chất được yêu cầu với mã nguồn hiện tại của Evaluation Layer.

| Tính chất | Đã sử dụng / Chưa sử dụng | Vị trí và cách áp dụng |
|---|---|---|
| **Encapsulation — Đóng gói** | Đã sử dụng | Trong [metrics.py](metrics.py), `TopKMetric` kiểm tra K khi khởi tạo, lưu trong `_k` và cung cấp property `k` chỉ đọc. Trong [evaluator.py](evaluator.py), `Evaluator` quản lý trạng thái nội bộ `_model`, `_seen`, `_items` qua `fit()` và `evaluate()`. Dấu `_` là quy ước nội bộ của Python, không phải cơ chế cấm truy cập tuyệt đối. |
| **Abstraction — Trừu tượng hóa** | Đã sử dụng | Trong [metrics.py](metrics.py), `Metric` dùng `ABC`, khai báo `name` và `_compute()` trừu tượng, cung cấp giao diện chung `compute()`. Trong [contracts.py](contracts.py), `ScoringModel` dùng `Protocol` mô tả hợp đồng `fit()` và `score()` cho model. |
| **Composition — Hợp thành** | Đã sử dụng theo cách kết hợp các đối tượng | Trong [experiment.py](experiment.py), `Experiment` giữ `Split`, các `Metric` và tạo `Evaluator` cho từng model. Trong [evaluator.py](evaluator.py), `Evaluator` kết hợp model và các metric để đánh giá. Các đối tượng được truyền vào có thể tồn tại độc lập; đây là kết hợp đối tượng theo nghĩa rộng, chưa thể hiện ràng buộc vòng đời chặt của composition trong UML. |
| **Inheritance — Kế thừa** | Đã sử dụng | Trong [metrics.py](metrics.py), `TopKMetric` kế thừa `Metric`; `RecallAtK` và `NDCGAtK` kế thừa `TopKMetric`; `AUC` kế thừa trực tiếp `Metric`. |
| **Polymorphism — Đa hình** | Đã sử dụng | Trong [evaluator.py](evaluator.py), `Evaluator` gọi cùng giao diện `metric.compute(scores, positives)` cho các metric. Phương thức này gọi `_compute()` tương ứng của `RecallAtK`, `NDCGAtK` hoặc `AUC` trong [metrics.py](metrics.py), không cần phân nhánh theo loại metric. |
| **Separation of responsibilities — Phân chia trách nhiệm** | Đã sử dụng | [contracts.py](contracts.py) định nghĩa và kiểm tra dữ liệu; [splitting.py](splitting.py) chia train/test; [metrics.py](metrics.py) tính metric; [evaluator.py](evaluator.py) huấn luyện và đánh giá một model; [experiment.py](experiment.py) điều phối nhiều model; [result.py](result.py) lưu kết quả. |
| **Exception handling — Xử lý ngoại lệ** | Đã sử dụng | Trong [contracts.py](contracts.py), `validate_number()` bắt `OverflowError` từ `isfinite()` và báo `ValueError` cho giá trị không hợp lệ. Các bước kiểm tra dữ liệu/cấu hình phát sinh `ValueError`; `Evaluator.evaluate()` phát sinh `RuntimeError` nếu chưa fit. Lỗi từ model được truyền ra bên gọi, không bị bỏ qua hoặc thay bằng điểm số giả. |

## 5. Cách đọc thống kê

- `evaluated_users`: số user có kết quả hợp lệ, riêng cho từng metric.
- `skipped_unknown_users`: số user test chưa xuất hiện trong train.
- `skipped_no_positives`: số user đã biết nhưng không có positive hợp lệ.
- `excluded_unknown_items`: số bản ghi test có item ngoài catalog train,
  kể cả bản ghi của user unknown; không phải số ID item phân biệt.
- `undefined_users`: số user qua các bước lọc nhưng metric trả `None`.
- `total_test_users`: tổng số user phân biệt trong test trước lọc.

Theo từng metric:
`total_test_users = skipped_unknown_users + skipped_no_positives + undefined_users + evaluated_users`.
Không cộng số bản ghi item bị loại vào phép đếm user này.


## 6. Cách chạy và giới hạn

Tests nằm ở [test_evaluation.py](../tests/test_evaluation.py), demo ở [evaluation_demo.py](../examples/evaluation_demo.py).

Chạy từ thư mục gốc repository, nơi có `recsys/`, `tests/` và `examples/`:

```bash
python -m unittest discover -s tests -v
python -m examples.evaluation_demo
```

Chưa có validation/cross-validation hoặc đánh giá cold-start. Chưa xác nhận
benchmark Cornac trên dataset thật và tích hợp đầy đủ Data Layer, model,
serving của các thành viên. Khi benchmark phải dùng chung split, candidate,
threshold, K, quy ước hòa điểm và cách tổng hợp metrics.
