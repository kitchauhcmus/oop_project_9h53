# Test

Các thư mục `eval_methods`, `experiment`, `metrics` kiểm tra phần Evaluation.
`fixtures/data.txt` là dữ liệu nhỏ dùng chung; `test_team_models.py` kiểm tra
tích hợp cả ba model của nhóm, validation, bảng kết quả và JSON.

Cài các thư viện và chạy từ gốc dự án theo
[EVALUATION_SETUP.md](../EVALUATION_SETUP.md). Test Evaluation dùng Dataset/Reader
của nhóm; riêng bộ đối chiếu MovieLens cần cài Cornac làm tham chiếu.

Chạy tại thư mục gốc repo:

```powershell
python -m unittest discover -s tests -v
```

Bộ MovieLens cần file `u.data` local:

```powershell
$env:MOVIELENS_DATA = "C:\data\ml-100k\u.data"
python -m unittest discover -s tests/dataset -v
```

Test MovieLens kiểm tra split và đối chiếu ba metric với Evaluation Cornac
trên **cùng dự đoán của model nhóm** ở cả test và validation. Không yêu cầu
model nhóm cho điểm giống model Cornac. Kết quả nằm trong `output/dataset-tests`.

`tests/models` và `tests/serving` thuộc các phần khác, dùng pytest:

```powershell
python -m pytest tests/models tests/serving -v
```

Lệnh unittest ở trên không chạy các test viết dưới dạng hàm pytest này.

Các test bổ sung kiểm tra: từ chối dữ liệu trùng trước khi chia, từ chối
`data_size` khác kích thước thực, kiểm tra số lượng tương tác hợp lệ,
train/test/validation không giao nhau và phủ đủ dữ liệu khi không lọc unknown.
`from_splits()` được kiểm tra trùng ở cả ba cặp tập; metric được kiểm tra K sai
kiểu, K rỗng và K không hợp lệ. `organize_metrics()` nhận list, không nhận dictionary.
