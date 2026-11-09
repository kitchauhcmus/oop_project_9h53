# Bằng chứng thực nghiệm

`benchmark.json` và `benchmark.log` là kết quả benchmark mới nhất đã hoàn tất.
`benchmark-notes.md` ghi cấu hình, môi trường, kiểm chứng, các khác biệt giữa
hai thư viện và cách giải thích kết quả. Phụ lục tiếng Việt dùng các thông tin
này trong `report/vi/appendices/benchmark.tex`.

Mỗi lần chạy lưu đầy đủ trong thư mục `output/benchmarks/<timestamp>/`, gồm
JSON, log, môi trường, điểm từng người dùng và bản sao mã nguồn có SHA256.
Benchmark không sửa thuật toán trong `recsys/`.

Chạy từ thư mục gốc:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File report/evidence/run_benchmark.ps1
.\.venv\Scripts\python.exe report/evidence/update_benchmark_report.py
powershell -NoProfile -ExecutionPolicy Bypass -File report/vi/build.ps1
```

Chương trình cập nhật sinh `results.tex` và `benchmark-info.tex` từ JSON.
Cả báo cáo tiếng Việt và tiếng Anh dùng chung các số liệu này. Phần diễn giải
cần được đối chiếu lại khi đổi thuật toán hoặc giao thức đánh giá.

`tests.log` và các trường gốc trong `manifest.json` thuộc lần lập báo cáo
ngày 4/11/2026. Trường `latest_benchmark` trong manifest nhận diện benchmark
thay thế; không xem nhật ký kiểm thử cũ là kết quả của lần benchmark mới.

Các tệp `diagnose.py` và `reproduction-findings.md` ghi quá trình chẩn đoán
trước đây. Khi đọc chúng, cần đối chiếu phiên bản MF vì mã cập nhật vector
người dùng đã thay đổi kể từ lần chẩn đoán ban đầu.
