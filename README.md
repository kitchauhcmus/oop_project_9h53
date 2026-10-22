# Recommendation System Project

Oriented Object Programming - CS10003 - Theory class project

9h53 Team from 25TNT1 HCMUS and contribution:
- Nguyễn Xuân Hoàng -- 25122021 -- Leader, Recommendation System
- Nguyễn Châu Tuấn Kiệt -- 25122026 -- Evaluation Layer
- Đặng Lê Hưng Thịnh -- 25122042 -- Data Layer
- Ngô Phạm Hồng Thức -- 25122044 -- Recommendation Models

## Evaluation Layer

Hướng dẫn cài đặt và chạy: [EVALUATION_SETUP.md](EVALUATION_SETUP.md).

- [Eval Methods](recsys/eval_methods/README.md): chia dữ liệu, kiểm tra trùng giữa các tập và điều phối đánh giá.
- [Metrics](recsys/metrics/README.md): cấu hình K và cách tính Recall, NDCG, AUC.
- [Experiment](recsys/experiment/README.md): chạy nhiều model và xuất kết quả.
- [Tests](tests/README.md): kiểm tra Evaluation và đối chiếu MovieLens.

Evaluation sử dụng Data Layer và Models trong `recsys`. Serving hiện còn dùng
Cornac và cần được phần phụ trách Serving tích hợp riêng.
