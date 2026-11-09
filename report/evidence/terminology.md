# Quy ước thuật ngữ của báo cáo tiếng Việt

| Đối tượng/khái niệm | Cách gọi thống nhất |
|---|---|
| Hệ thống do nhóm xây dựng | Hệ thống của đồ án; RecSys trong bảng và biểu đồ |
| PopularityRecommender | Popularity khi nói về mô hình; tên lớp đầy đủ khi nói về thiết kế lớp |
| UserKNNRecommender | UserKNN khi nói về mô hình; tên lớp đầy đủ khi nói về thiết kế lớp |
| MatrixFactorization | MF hoặc phân rã ma trận; tên lớp đầy đủ khi nói về thiết kế lớp |
| BaseRecommender | Lớp cơ sở trừu tượng của các mô hình |
| RankingMetric | Lớp cơ sở trừu tượng của các độ đo |
| Dataset | Lớp/đối tượng Dataset; phân biệt với bộ dữ liệu MovieLens |
| ID mapping | Ánh xạ ID; ID gốc và chỉ số nội bộ |
| Train/test/validation | Tập huấn luyện/kiểm thử/xác thực trong lời văn |
| Item | Sản phẩm trong mô tả thư viện; phim khi nói cụ thể về MovieLens |
| Rating | Điểm đánh giá do người dùng cung cấp |
| Predicted score | Điểm dự đoán do mô hình tính |
| Metric result | Giá trị độ đo; không lẫn với điểm đánh giá đầu vào |
| Vector | vector |
| Similarity | Độ tương đồng; độ tương đồng cosine |
| Threshold | Ngưỡng xác định mẫu dương |
| Serving | Thành phần dịch vụ HTTP |
| Evaluation Method | Thành phần đánh giá; BaseMethod và RatioSplit là các lớp cụ thể được mô tả riêng |
| Test runtime in benchmark | Thời gian kiểm thử, tức thời gian đánh giá trên tập kiểm thử |

Tên lớp, hàm, thuộc tính, tham số, đường dẫn, khóa JSON và giá trị mã nguồn
(train_set, val_set, metrics, seed, mean_centered...) được giữ nguyên.
“Kiểm thử” phần mềm trong chương 3 và “tập kiểm thử” trong thực nghiệm là
hai ngữ cảnh khác nhau. “Xác thực” truy cập trong Serving cũng khác “tập
xác thực” dùng lựa chọn mô hình; không thay từ máy móc giữa hai ngữ cảnh.
