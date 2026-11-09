# Hồ sơ benchmark 2026-11-08

Thời gian bắt đầu: 2026-11-08T01:32:23.447938+07:00; kết thúc: 2026-11-08T01:35:06.327429+07:00.
Múi giờ: Asia/Saigon (UTC+07:00). Thư mục đầy đủ: `output/benchmarks/2026-11-08_01-32-07`.

## Kết quả đo được

| Hệ thống | Mô hình | AUC | NDCG@10 | Recall@10 | Train (s) | Test (s) |
|---|---|---:|---:|---:|---:|---:|
| RecSys | Popularity | 0.868115 | 0.144417 | 0.120718 | 0.001298 | 0.661696 |
| RecSys | UserKNN | 0.848170 | 0.226367 | 0.186774 | 0.060975 | 0.792213 |
| RecSys | MF | 0.714040 | 0.030975 | 0.022130 | 139.828917 | 0.623881 |
| Cornac | MostPop | 0.868115 | 0.144417 | 0.120718 | 0.005429 | 0.535220 |
| Cornac | UserKNN | 0.695988 | 0.000509 | 0.000876 | 0.134033 | 4.005907 |
| Cornac | MF | 0.718268 | 0.037462 | 0.026934 | 0.384976 | 0.715545 |

## Điều kiện chạy

- CPU: 13th Gen Intel(R) Core(TM) i5-13420H; 12 CPU logic.
- RAM hệ điều hành nhận diện: 23.7 GiB.
- Hệ điều hành: Windows-11-10.0.26200-SP0; Python 3.14.5; NumPy 2.5.4; SciPy 1.18.1; Cornac 3.0.1.
- CPU cho cả hai bên; Cornac MF dùng backend=cpu, optimizer=sgd, early_stop=False.
- OPENBLAS_NUM_THREADS=1, OMP_NUM_THREADS=1, MKL_NUM_THREADS=1 được đặt trước khi import.
- Các DLL OpenBLAS được truy vấn trực tiếp: [{"library": "libscipy_openblas64_-ed4f167a5330424524f45258e7ca2c8d.dll", "query_symbol": "scipy_openblas_get_num_threads64_", "effective_num_threads": 1}, {"library": "libscipy_openblas-197ee2fc9b4d071f7e048078cac74115.dll", "query_symbol": "scipy_openblas_get_num_threads", "effective_num_threads": 1}].
- Mỗi mô hình được đo một lần, không warm-up, thứ tự cố định: RecSys/PopularityRecommender, RecSys/UserKNNRecommender, RecSys/MatrixFactorization, Cornac/MostPop, Cornac/UserKNN, Cornac/MF.
- Thời gian fit/test do framework báo cáo; total_wall_seconds dùng perf_counter. Không tính import, chuẩn bị dữ liệu hoặc kiểm tra chéo sau fit.
- Không cố định CPU affinity hoặc chế độ nguồn; ứng dụng khác và tải hệ thống có thể ảnh hưởng thời gian.

## Giao thức và dữ liệu

- MovieLens 100K, UIRT; 100000 tương tác, 943 người dùng, 1682 phim; điểm gốc 1–5.
- Train/test 80/20; seed chia tập 123; không có validation, không tìm siêu tham số.
- Train 80000, test giữ lại 19971 sau khi lọc 29 tương tác có ID chưa biết; 1656 phim trong train.
- Ngưỡng positive 4, NDCG/Recall tại K=10; AUC xét mọi cặp đủ điều kiện; không negative sampling.
- Cả ba độ đo dùng 918 người dùng. Lấy trung bình theo người dùng; AUC ties nhận 0.
- MF: 10 factors, 100 epochs, learning_rate=0.01, reg=0.02, bias=True, seed=42.
- UserKNN: 10 láng giềng; cosine. Cornac mean_centered=False, weighting=None, seed=42, num_threads=1.
- SHA256 dữ liệu: `06416e597f82b7342361e41163890c81036900f418ad91315590814211dca490`.
- SHA256 train thô: `eacce3ce2f4d5dbd9f141f916f40db33a5c539a863adf1dd0ea31f1a678878ec`.
- SHA256 test thô: `e84f4b07bb9d9acbf0c96c6eb7e3e4e1ff031e2fc0e0d10732a5697d54464c43`.
- Mã băm tập thô dùng JSON UTF-8 với ensure_ascii=False và thứ tự dòng sau hoán vị.

## Kiểm chứng

- Mapping ID, toàn bộ mảng user/item/rating và timestamps của hai framework giống nhau.
- Popularity và MostPop khớp ba độ đo trong atol=1e-12, rtol=0.
- Với mỗi mô hình, điểm đã học được giữ cố định và đưa vào hai evaluator: điểm trung bình và từng người dùng khớp trong atol=1e-12.
- Chênh lệch lớn nhất theo người dùng ở kiểm tra cùng điểm: 0. Các bước này chạy ngoài phạm vi đo thời gian.
- Mã nguồn và dữ liệu không thay đổi trong lúc benchmark. Git HEAD: `461928d50c1c296c4aeab57862aede4bfa6e15aa`; working tree có thể có thay đổi chưa commit, xem git_status trong JSON và bản sao source/.
- SHA256 MF đang đo: `532cca57994577e88e7bd3467056be5c72cafe3cb1df92ad7425e1725b4e1048`.

## Giải thích khi được hỏi

- MF hiện dùng pu=P[u].copy(): cập nhật P và Q đều dùng giá trị yếu tố trước cập nhật. Kết quả mới thay thế bảng đo trên phiên bản cũ.
- Cùng seed không tạo cùng khởi tạo: đồ án dùng default_rng và std=0.1, Cornac dùng RandomState và std=0.01. Đồ án xáo trộn mỗi epoch; Cornac CPU giữ thứ tự tương tác đầu vào.
- KNN khác full-vector/co-rated cosine, láng giềng cố định/theo sản phẩm, điểm gốc/độ lệch trung bình và mẫu số chuẩn hóa. mean_centered=False của Cornac điều khiển ma trận similarity; dự đoán explicit vẫn trừ trung bình.
- Vòng SGD đồ án thực hiện 80000 × 100 = 8000000 cập nhật ở mức Python; Cornac CPU dùng vòng lặp Cython. Đây là khác biệt cài đặt; thời gian của một lần đo không chứng minh tốc độ ổn định trên mọi máy.
- Một seed và một lần đo chưa đủ kiểm định ý nghĩa thống kê hay tuyên bố thuật toán tốt hơn nói chung; không diễn giải chênh lệch nhỏ là tương đương thống kê.

## Tệp đi kèm

- benchmark.json: kết quả đầy đủ và metadata; benchmark.log: log stdout/stderr.
- environment.json và numpy-config.txt: phần cứng, package versions, BLAS configuration.
- source/ và source-manifest.json: bản sao mã đã chạy và SHA256 của từng tệp.
- *-per-user.json: điểm từng độ đo theo ID nội bộ; đối chiếu mapping trong bản sao mã/dữ liệu.
- previous-report/: kết quả và nội dung trước khi ghi đè, nếu được lưu trong lần chạy này.
- report-generation/: chương trình và dữ liệu sinh bảng LaTeX.

## Chạy lại

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File report/evidence/run_benchmark.ps1
.\.venv\Scripts\python.exe report/evidence/update_benchmark_report.py
powershell -NoProfile -ExecutionPolicy Bypass -File report/vi/build.ps1
```

Mỗi lần chạy tạo thư mục timestamp mới rồi thay benchmark.json/log chính trong report/evidence khi thành công. Chương trình cập nhật sinh số liệu và metadata dùng chung cho báo cáo; phần diễn giải vẫn cần kiểm tra nếu đổi dữ liệu hoặc thuật toán.
