# Chạy Evaluation với Data Layer và Models của nhóm

Data Layer nằm trong `recsys/data`, `recsys/datasets` và `recsys/utils`.

Mở PowerShell tại thư mục gốc dự án:

```powershell
python -m pip install -r requirements-evaluation.txt
python -c "from recsys.data import Dataset, Reader; from recsys.models import MatrixFactorization; print('Imports OK')"
python -m examples.evaluation_demo
python -m unittest discover -s tests -v
```

Chạy MovieLens 100K từ file `u.data` đã có:

```powershell
python -m examples.movielens_experiment --data "C:\data\ml-100k\u.data" --iterations 1
```

Ví dụ này đọc UIRT bằng Reader của nhóm, chia ngẫu nhiên bằng RatioSplit,
chạy ba model nhóm và lưu AUC, NDCG@10, Recall@10 cùng thời gian vào
`output/evaluation` (JSON và bảng TXT). `--iterations 1` chỉ chạy nhanh để kiểm tra;
có thể tăng số epoch để huấn luyện MF. Timestamp được giữ trong Dataset;
RatioSplit vẫn chia ngẫu nhiên, không chia theo thời gian.

Đối chiếu với Cornac (chỉ bộ test này cần Cornac):

```powershell
python -m pip install cornac==3.0.1
$env:MOVIELENS_DATA = "C:\data\ml-100k\u.data"
python -m unittest discover -s tests/dataset -v
```


