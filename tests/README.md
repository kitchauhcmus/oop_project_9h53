# Test

Các thư mục `eval_methods`, `experiment`, `metrics` kiểm tra phần Evaluation.
`fixtures/data.txt` là dữ liệu nhỏ dùng chung; `experiment/test_model_integration.py`
kiểm tra tích hợp các model, validation, bảng kết quả và JSON.

Cài thư viện và chạy tại thư mục gốc repo:

```powershell
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Bộ MovieLens cần file `u.data` local:

```powershell
$env:MOVIELENS_DATA = "C:\data\ml-100k\u.data"
python -m unittest discover -s tests/dataset -v
```

Test MovieLens dùng Reader, RatioSplit, Models và Metrics trong repo, không import
Cornac. Test kiểm tra cùng seed tạo cùng split, giữ rating/timestamp, không trùng
cặp user-item giữa các tập, chỉ lọc các tương tác unknown, điểm hợp lệ và JSON/TXT
khớp kết quả Experiment. Kết quả được lưu trong `output/dataset-tests`.
Đây là test tích hợp, không phải benchmark so sánh với Cornac.

`tests/models` và `tests/serving` thuộc các phần khác, dùng pytest:

```powershell
python -m pip install -r requirements-test.txt
python -m pytest tests/models tests/serving -v
```

Lệnh unittest ở trên không chạy các test viết dưới dạng hàm pytest này.

Các test Evaluation kiểm tra: từ chối dữ liệu trùng trước khi chia, từ chối
`data_size` khác kích thước thực, kiểm tra số lượng tương tác hợp lệ,
train/test/validation không giao nhau và phủ đủ dữ liệu khi không lọc unknown.
`from_splits()` được kiểm tra trùng ở cả ba cặp tập; metric được kiểm tra K sai
kiểu, K rỗng và K không hợp lệ. `organize_metrics()` nhận list, không nhận dictionary.
