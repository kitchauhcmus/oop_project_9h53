# Hồ sơ lưu trữ

Giữ bằng chứng cũ để truy nguyên; không dùng các tệp này như kết quả kiểm
tra mới nhất của mã nguồn hoặc PDF hiện tại. Hướng dẫn benchmark đang dùng
nằm trong [README chính](../README.md).

| Tệp | Phạm vi |
| --- | --- |
| [diagnostics/reproduction-findings.md](diagnostics/reproduction-findings.md) | Tái lập và chẩn đoán ngày 05/11/2026, trước thay đổi cập nhật vector MF |
| [diagnostics/diagnose.py](diagnostics/diagnose.py) | Mã chẩn đoán đi kèm; không phải runner benchmark chính |
| [report-review/tests.log](report-review/tests.log) | Log kiểm thử thuộc hồ sơ báo cáo ngày 04/11 |
| [report-review/benchmark-report-checks.json](report-review/benchmark-report-checks.json) | Kiểm tra PDF 50 trang dùng benchmark 08/11, trước khôi phục số liệu lịch sử |
| [report-review/restored-report-checks.json](report-review/restored-report-checks.json) | Kiểm tra PDF 43 trang sau khôi phục số liệu 04/11; có SHA256 nhận diện PDF |
| [report-review/pagination-checks.json](report-review/pagination-checks.json) | Kiểm tra đánh số trang ở lần rà soát trước |
| [report-review/report-review.md](report-review/report-review.md) | Nội dung rà soát báo cáo tiếng Việt ngày 08/11 |

Các đường dẫn hoặc lệnh trong hồ sơ phản ánh quá trình làm việc lúc đó.
Mã chẩn đoán đã chuyển vị trí; nếu cần xem CLI, chạy từ gốc dự án:

```powershell
.\.venv\Scripts\python.exe -m report.evidence.archive.diagnostics.diagnose --help
```

Chạy lại mã chẩn đoán trên nguồn hiện tại tạo một thí nghiệm mới, không xác
nhận lại tự động các nhận định lịch sử. Các script QA trong `tmp/` cũng có
giả định về PDF và số liệu cụ thể; cần rà lại trước khi dùng cho bản khác.
