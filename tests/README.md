# Kiểm thử Evaluation

Cấu trúc thư mục tương ứng với recsys: metrics, eval_methods, experiment.
fixtures chứa dữ liệu mẫu dùng chung. dataset là bộ đối chiếu Cornac trên
MovieLens.

Chạy bộ test thường: `python -m unittest discover -s tests -v`.
Chạy đối chiếu: `python -m unittest discover -s tests/dataset -v`.

