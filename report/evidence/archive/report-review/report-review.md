# Rà soát báo cáo tiếng Việt ngày 08/11/2026

Rà soát thuật ngữ bổ sung: đã thống nhất ánh xạ ID, véc-tơ, các tập huấn
luyện/kiểm thử/xác thực, tên các lớp cơ sở và tên thành phần Serving.
Quy ước tên gọi và sự phân biệt giữa điểm đánh giá, điểm dự đoán, giá trị
độ đo được ghi tại chương 1 và `report/evidence/terminology.md`.

Phạm vi: main-vi.tex, tóm tắt, danh mục ký hiệu, chương 1–6 và tệp phụ lục
benchmark. Đối chiếu mô tả chính với mã nguồn hiện tại của Dataset, Reader,
BaseRecommender, MF, UserKNN, các độ đo và bộ đánh giá; số liệu lịch sử đối
chiếu với benchmark-legacy.json. Không chạy lại benchmark hay bộ kiểm thử.

## Những điểm đã sửa

- Tóm tắt: sửa lỗi chính tả “trừu tựng”; làm rõ vai trò Dataset và lớp cơ sở
  BaseRecommender. Thay khẳng định “chạy hoàn toàn ổn định” bằng kết quả cụ
  thể của log kiểm thử ngày 04/11: 227 test và 50 subtest đạt.
- Danh mục: UIR là bộ ba và UIRT là bộ bốn, không phải tên một bộ dữ liệu.
- Chương 3: làm rõ Experiment điều phối fit/rank thông qua bộ đánh giá.
- Chương 4: bổ sung môi trường ghi nhận trong JSON cũ, nhận diện rõ tệp
  benchmark-legacy.json. Không gán phần cứng hoặc số luồng của lần 08/11
  cho số liệu ngày 04/11.
- Chương 5: phân biệt thời gian huấn luyện và kiểm thử của mô hình cơ sở;
  hạ mức khẳng định nguyên nhân chênh lệch UserKNN; nói rõ mẫu số chung
  không tự làm tăng metric. Không quy toàn bộ thời gian MF cho một thao
  tác riêng khi chưa có phép đo tách thành phần.
- Chương 6: làm rõ quan hệ giữa tổng điểm có trọng số, mẫu số chung và thứ
  tự gợi ý; tránh gán lợi thế xếp hạng riêng cho phép chuẩn hóa.

## Kiểm tra kết quả

Biên dịch bằng report/vi/build.ps1. Kiểm tra số liệu và render PDF bằng
tmp/review_restored_report.py; kết quả máy đọc nằm trong
report/evidence/archive/report-review/restored-report-checks.json. Đối chiếu 18 giá trị độ đo,
12 giá trị thời gian, 20 giá trị tọa độ biểu đồ và 20 giá trị của macro
bảng so sánh dự phòng. Kiểm tra cảnh báo tham chiếu không xác định, tràn
khung, thiếu ký tự; rà hình ảnh các trang PDF.

## Các giới hạn còn giữ nguyên

- Phụ lục đang bị comment trong main-vi.tex, nên không xuất hiện trong PDF.
  Tệp phụ lục vẫn được giữ riêng. Đây là cấu hình tài liệu hiện tại.
- Hồ sơ ngày 04/11 không đủ để xác nhận chính xác toàn bộ mã nguồn và điều
  kiện phần cứng đã chạy. Không khẳng định mã hiện tại tái lập nguyên vẹn
  kết quả cũ; kiểm tra bổ sung 08/11 là bằng chứng riêng.
- Một bộ dữ liệu, một seed chia tập, một bản ghi mỗi mô hình và không chọn
  siêu tham số trên tập xác thực chưa đủ cho kết luận tổng quát về ưu thế
  của mô hình. Nội dung chỉ diễn giải kết quả trong cấu hình được ghi nhận.
