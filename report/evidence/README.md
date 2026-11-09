# Bằng chứng thực nghiệm và chuẩn bị benchmark

Thư mục này lưu chương trình so sánh RecSys với Cornac, kết quả đo và nguồn
số liệu cho báo cáo. Các lệnh dưới đây chạy bằng PowerShell **từ thư mục gốc
dự án**, không phải từ `report/evidence/`.

## Số liệu đang được sử dụng

| Hồ sơ | Ngày chạy | Vai trò |
| --- | --- | --- |
| [benchmark-legacy.json](benchmark-legacy.json) | 04/11/2026 | Số liệu đang được chọn trong báo cáo |
| [results.tex](results.tex), [benchmark-info.tex](benchmark-info.tex) | Theo bản 04/11 | Macro bảng, biểu đồ và metadata dùng chung cho hai ngôn ngữ |
| [benchmark.json](benchmark.json), [benchmark.log](benchmark.log) | 08/11/2026 | Lần benchmark mới nhất đã hoàn tất, được giữ riêng |
| [benchmark-notes.md](benchmark-notes.md) | 08/11/2026 | Điều kiện chạy, kết quả và giải thích của lần đo mới nhất |

Chạy benchmark mới chỉ thay `benchmark.json/log` khi thành công.
`update_benchmark_report.py` là bước riêng, **thay số liệu báo cáo đang chọn**.
Không chạy bước đó nếu chỉ muốn đo thử hoặc giữ báo cáo ngày 04/11.
MF đã thay đổi cách cập nhật vector kể từ hồ sơ cũ; không kỳ vọng mã hiện
tại tái lập nguyên vẹn kết quả MF ngày 04/11.

## Cấu trúc thư mục

| Tệp / thư mục | Nội dung |
| --- | --- |
| [benchmark.py](benchmark.py) | Chia dữ liệu, đo sáu mô hình và kiểm chứng chéo evaluator |
| [run_benchmark.ps1](run_benchmark.ps1) | Tạo thư mục lần chạy, sao lưu hồ sơ trước đó và ghi log |
| [requirements-benchmark.txt](requirements-benchmark.txt) | Dependency dự án và Cornac dùng để đối chứng |
| [update_benchmark_report.py](update_benchmark_report.py) | Sinh LaTeX, ghi chú và metadata từ JSON mới |
| [manifest.json](manifest.json) | Nguồn gốc tài liệu, hồ sơ lịch sử và tham chiếu benchmark |
| [terminology.md](terminology.md) | Quy ước thuật ngữ của báo cáo tiếng Việt |
| [archive/](archive/README.md) | Chẩn đoán cũ, log kiểm thử và các lần kiểm tra PDF |
| `../../output/benchmarks/<timestamp>/` | Hồ sơ đầy đủ của từng lần chạy, ngoài thư mục báo cáo |

## 1. Chuẩn bị môi trường

Cần Python, Git và PowerShell. Script bao dùng `.venv/Scripts/python.exe`
trên Windows; không cần kích hoạt môi trường. Nếu chưa có `.venv`:

```powershell
python -m venv .venv
```

Cài dependency và kiểm tra import:

```powershell
.\.venv\Scripts\python.exe -m pip install -r report/evidence/requirements-benchmark.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -c "import sys, numpy, scipy, cornac; print(sys.version); print(numpy.__version__, scipy.__version__, cornac.__version__)"
```

Hồ sơ 08/11 ghi nhận Python 3.14.5, NumPy 2.5.4, SciPy 1.18.1 và Cornac
3.0.1. Danh sách package đầy đủ nằm trong `environment.json` của lần chạy.
Tệp requirements chưa khóa toàn bộ dependency bắc cầu; khi đổi Python/package,
cần ghi nhận đó là môi trường mới. Cornac chỉ phục vụ đối chứng, không cần
cho ứng dụng RecSys thông thường.

## 2. Chuẩn bị MovieLens 100K

Benchmark đọc tệp có sẵn, không tự tải dữ liệu. Dùng loader của dự án để
tải và cache riêng dữ liệu tương tác, không cần chạy `main.py` hay huấn luyện trước:

```powershell
.\.venv\Scripts\python.exe -c "from recsys.datasets import movielens; rows = movielens.load_feedback(fmt='UIRT', variant='100K', cache_dir='data'); print('Interactions:', len(rows))"
Get-FileHash -LiteralPath data/movielens/100K/u.data -Algorithm SHA256
```

Lần đầu cần mạng; các lần sau dùng cache. Đầu vào là `u.data` gốc,
100.000 dòng, bốn cột phân cách bằng tab: `user_id`, `item_id`, `rating`,
`timestamp`, không có header. Không sắp xếp, lấy mẫu hoặc chuyển định dạng
vì thứ tự dòng ảnh hưởng cách chia tập. SHA256 dùng trong hai hồ sơ hiện có:

```text
06416e597f82b7342361e41163890c81036900f418ad91315590814211dca490
```

Có thể truyền tệp cục bộ qua `-DataPath`. Giao thức và chương trình sinh
ghi chú hiện được viết cho MovieLens 100K; nếu đổi dữ liệu, cần rà lại
các mô tả và số lượng được ghi cố định trong chương trình sinh báo cáo.

## 3. Kiểm tra và chạy benchmark

Hoàn tất thay đổi mã nguồn, đóng tác vụ nặng và giữ điều kiện nguồn điện/tải
máy tương đối ổn định trước khi đo. Script kiểm tra nguồn và dữ liệu không
đổi trong khi chạy; không sửa chúng trong thời gian đo. Nếu vừa đổi thuật
toán hoặc evaluator, nên chạy kiểm thử trước và lưu log riêng cho phiên bản đó:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-test.txt
.\.venv\Scripts\python.exe -m pytest tests -q
```

Chạy với đường dẫn mặc định:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File report/evidence/run_benchmark.ps1
```

Hoặc chỉ định tệp khác:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File report/evidence/run_benchmark.ps1 -DataPath 'C:\datasets\ml-100k\u.data'
```

Mỗi lần chạy tạo `output/benchmarks/yyyy-MM-dd_HH-mm-ss/` theo UTC+07:00.
Trên máy của hồ sơ 08/11, lần chạy mất khoảng ba phút; thời gian thực tế
phụ thuộc môi trường. Cuối log thành công có dòng
`All six models, identical-dataset checks and same-score evaluator checks passed.`
Chỉ sau khi Python trả mã thành công, script mới sao chép JSON/log vào
`report/evidence/`. Nếu lỗi, xem log trong thư mục lần chạy;
`partial-results.json` (nếu có) chưa phải benchmark hoàn tất.

## Giao thức đang được đo

| Thành phần | Cấu hình |
| --- | --- |
| Chia tập | Train/test 80/20, seed 123, không có validation |
| Dữ liệu giữ lại trong hồ sơ 08/11 | 80.000 train, 19.971 test; loại 29 tương tác có ID chưa biết |
| Đánh giá | Positive khi rating ≥ 4; AUC, NDCG@10, Recall@10; trung bình theo người dùng |
| Ứng viên | Loại tương tác train khi xếp hạng; không negative sampling; AUC ties nhận 0 |
| Mô hình | RecSys Popularity, UserKNN, MF và Cornac MostPop, UserKNN, MF |
| UserKNN | 10 láng giềng, cosine; Cornac `mean_centered=False`, `weighting=None` |
| MF | 10 factors, 100 epochs, learning rate 0,01, regularization 0,02, bias bật, seed 42 |
| Tài nguyên | CPU; BLAS/OMP/MKL đặt 1 luồng trước import; Cornac cấu hình 1 luồng |
| Số lần đo | Một lần mỗi mô hình, thứ tự cố định, không warm-up, không tìm siêu tham số |

Script xác nhận mapping ID, mảng tương tác và timestamp của hai framework
giống nhau. Popularity/MostPop phải khớp cả ba độ đo. Với từng mô hình, cùng
ma trận điểm được đưa vào hai evaluator để đối chiếu trung bình và từng
người dùng, sai số tuyệt đối tối đa `1e-12`.

`Train (s)` và `Test (s)` do từng framework đo; `total_wall_seconds` đo quanh
`evaluate()`. Các thời gian này không tính import, chuẩn bị dữ liệu và kiểm
chứng chéo sau đánh giá. KNN/MF khác nhau về công thức, khởi tạo và thứ tự
cập nhật giữa hai thư viện; cùng siêu tham số/seed không tạo cùng mô hình
đã học. Một lần đo chưa đủ kết luận về ý nghĩa thống kê hoặc tốc độ ổn định;
xem giải thích chi tiết trong `benchmark-notes.md`.

## Hồ sơ của một lần chạy

- `benchmark.json`, `benchmark.log`: kết quả đầy đủ và stdout/stderr.
- `environment.json`, `numpy-config.txt`: Python, package, phần cứng, BLAS và số luồng.
- `source/`, `source-manifest.json`: bản sao nguồn và SHA256; dùng kèm `git_head`, `git_status` trong JSON vì working tree có thể chưa commit.
- `*-per-user.json`: giá trị độ đo theo ID người dùng nội bộ.
- `partial-results.json`: tiến độ các mô hình, kể cả khi lần chạy bị gián đoạn.
- `previous-report/`: JSON/log, LaTeX và manifest trước khi chạy.
- `report-generation/`: chỉ xuất hiện sau bước sinh số liệu báo cáo.

Dữ liệu gốc không được sao chép vào `source/`; cần giữ `u.data` có SHA256
tương ứng để tái lập. Khi bàn giao, sao lưu cả thư mục lần chạy vì chỉ
`benchmark.json/log` không chứa toàn bộ artifact.

## 4. Đưa kết quả mới vào báo cáo (tùy chọn)

Chỉ thực hiện khi muốn chuyển báo cáo sang lần đo mới và các kiểm chứng đã đạt:

```powershell
.\.venv\Scripts\python.exe report/evidence/update_benchmark_report.py
powershell -NoProfile -ExecutionPolicy Bypass -File report/vi/build.ps1
```

Generator mặc định đọc `benchmark.json`; có thể chọn JSON đầy đủ của lần
chạy bằng `--input output/benchmarks/<timestamp>/benchmark.json` (thay timestamp
thực tế). JSON lịch sử `benchmark-legacy.json` không đủ các trường generator yêu cầu.

Bước sinh ghi đè `results.tex`, `benchmark-info.tex`, `benchmark-notes.md`,
cập nhật `latest_benchmark` trong manifest và lưu bản sao sinh báo cáo vào
thư mục lần chạy. Nó **không tự cập nhật** phần diễn giải ở chương 4–6,
README, phụ lục, trường `report_selected_benchmark` hoặc hồ sơ kiểm tra PDF.
Cần đối chiếu và cập nhật chúng theo kết quả thực tế trước khi phát hành.
Hai bản ngôn ngữ dùng chung macro số liệu, nên cần rà cả hai nếu sử dụng.

PDF tiếng Việt nằm tại `output/pdf/report-vi.pdf`, log tại `tmp/latex-vi/`.
Phụ lục benchmark hiện bị tắt trong `main-vi.tex`; còn tệp nguồn không có
nghĩa là có phụ lục trong PDF. Kiểm tra bảng/biểu đồ, ngày chạy, môi trường,
tham chiếu và bố cục trên PDF mới; lưu kết quả kiểm tra cùng SHA256 PDF đó.

## Xử lý lỗi thường gặp

| Hiện tượng | Cách kiểm tra |
| --- | --- |
| Không tìm thấy Python | Tạo `.venv` tại gốc dự án; script bao không dùng Python hệ thống |
| `No module named cornac` | Cài `requirements-benchmark.txt` bằng đúng `.venv/Scripts/python.exe` |
| Không tìm thấy `u.data` | Tải dữ liệu hoặc truyền `-DataPath`; kiểm tra thư mục đang đứng |
| Lỗi tải HTTPS | Kiểm tra mạng, proxy và `certifi`; giữ xác minh chứng chỉ |
| Assertion về dữ liệu/evaluator/nguồn | Đọc log, đối chiếu hash và phiên bản; xử lý nguyên nhân rồi chạy lại |
| PDF vẫn có số liệu cũ | Đo benchmark và sinh macro là hai bước riêng; kiểm tra JSON được chọn và biên dịch lại |

Log kiểm thử và kiểm tra PDF trong [archive](archive/README.md) chỉ chứng
minh cho phiên bản được ghi nhận, không thay thế kiểm tra của mã hoặc PDF mới.
