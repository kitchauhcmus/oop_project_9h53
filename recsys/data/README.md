# 📦 Data — Đọc và biểu diễn dữ liệu tương tác

Folder `recsys/data` chịu trách nhiệm đưa dữ liệu tương tác thô (người dùng, sản phẩm/phim, điểm đánh giá và tùy chọn thời gian) vào dạng thống nhất để các mô hình, bộ đánh giá và tầng serving sử dụng. Folder này không chứa bộ dữ liệu MovieLens tải sẵn; phần tải bộ dữ liệu nằm ở `recsys/datasets`.

## 1. Các file

| File | Vai trò |
| :--- | :--- |
| `__init__.py` | Công bố API công khai: `Dataset`, `Reader`, `RatingReader`, `ubit_parser`, `ubitjson_parser`. |
| `reader.py` | Đọc file tương tác (`UIR`, `UIRT`, `UBIT`, `UBITJson`) có tiêu đề hoặc không có tiêu đề; hỗ trợ CSV và các dấu phân cách như tab, `::`. |
| `dataset.py` | Lưu tương tác dưới dạng mảng NumPy, tạo ánh xạ ID thô sang ID số nguyên, cung cấp ma trận thưa và các thao tác tiện ích cho mô hình. |
| `cache.py` | Cầu nối tương thích ngược: tái xuất các hàm cache từ `recsys.utils.download`. Mã mới nên cân nhắc import trực tiếp từ `recsys.utils`. |

## 2. Đọc dữ liệu với `Reader`

Dữ liệu đầu ra là danh sách tuple theo một trong bốn định dạng:

- `UIR`: `(user_id, item_id, rating)`.
- `UIRT`: `(user_id, item_id, rating, timestamp)`.
- `UBIT`: `(user_id, basket_id, item_id, timestamp)` — phân tích bởi `ubit_parser`.
- `UBITJson`: `(user_id, basket_id, item_id, timestamp, extra_data)` — phân tích bởi `ubitjson_parser` (hỗ trợ JSON chuẩn và dict literal).

Ví dụ với file CSV MovieLens có tiêu đề:

```python
from recsys.data import Reader

rows = Reader().read("ratings.csv", fmt="UIRT", sep=",")
print(rows[0])  # ví dụ: ('1', '31', 2.5, 1260759144)
```

Ví dụ với file không có tiêu đề, phân tách bằng tab:

```python
rows = Reader().read("u.data", fmt="UIRT", sep="\t")
```

`Reader.read(file_path, fmt="UIR", sep="\t", skip_lines=0, encoding="utf-8")` kiểm tra định dạng, dấu phân cách, số dòng bỏ qua và sự tồn tại của file. Reader nhận diện tiêu đề dựa trên các tên cột thường gặp như `userId`/`user_id`, `movieId`/`item_id`, `rating`/`score` và `timestamp`/`time`. Nếu dòng dữ liệu sai định dạng, nó phát sinh `DataFormatError` kèm đường dẫn và số dòng. File không tồn tại gây `FileNotFoundError`; định dạng hoặc tùy chọn không hợp lệ gây `ValueError`.

`RatingReader` là lớp tương thích với cách gọi cũ `RatingReader(path).get_data()`. Lớp này đọc theo định dạng `UIRT`; có thể truyền đường dẫn lúc khởi tạo hoặc lúc gọi `get_data(path)`.

## 3. Tạo và sử dụng `Dataset`

`Dataset` giữ ba mảng trong `uir_tuple`: inner user IDs, inner item IDs và ratings. Các ID thô (thường là chuỗi) được ánh xạ sang số nguyên liên tiếp để sử dụng hiệu quả trong mảng và ma trận.

```python
from recsys.data import Dataset

train = Dataset.from_uir([
    ("user-a", "movie-1", 4.0),
    ("user-a", "movie-2", 3.5),
    ("user-b", "movie-1", 5.0),
])

inner_user = train.to_inner_uid("user-a")
seen = train.get_seen_items(inner_user)
ratings_matrix = train.csr_matrix
```

Các phương thức tạo dataset:

- `Dataset.build(data, fmt="UIR", global_uid_map=None, global_iid_map=None, seed=None, exclude_unknowns=False)` nhận các dòng `UIR` hoặc `UIRT`.
- `Dataset.from_uir(data, seed=None)` là cách gọi gọn cho `UIR`.
- `Dataset.from_uirt(data, seed=None)` là cách gọi gọn cho `UIRT`.

Khi dùng chung `global_uid_map` và `global_iid_map`, các tập dữ liệu có thể chia sẻ một hệ ID nhất quán. Với `exclude_unknowns=True`, các dòng chứa user hoặc item chưa có trong map sẽ bị loại trước khi thêm tương tác. Các cặp user-item trùng lặp chỉ được giữ lần đầu và phát sinh cảnh báo; đầu vào rỗng sau lọc sẽ gây `ValueError`. Mỗi dòng cần tối thiểu ba trường; `UIRT` cần trường timestamp thứ tư.

### Thuộc tính và thao tác chính

- `num_users`, `num_items`, `num_ratings`: số user, item và tương tác.
- `uid_map`, `iid_map`: ánh xạ ID thô sang inner ID; `user_ids`, `item_ids` trả về danh sách ID theo thứ tự ánh xạ.
- `min_rating`, `max_rating`, `global_mean`: thống kê ratings.
- `timestamps`: mảng thời gian cho dữ liệu `UIRT`, hoặc `None` cho `UIR`.
- `to_inner_uid()` / `to_inner_iid()` và `to_raw_uid()` / `to_raw_iid()`: chuyển đổi hai chiều giữa ID thô và inner ID.
- `get_seen_items(inner_uid)`: tập inner item ID đã xuất hiện với user.
- `csr_matrix` và `csc_matrix`: ma trận tương tác SciPy dạng thưa, được tạo khi truy cập lần đầu. `matrix` là bí danh cho `csr_matrix`.
- `uir_iter(batch_size=1, shuffle=False)`: duyệt dữ liệu theo batch, trả từng bộ ba mảng `(users, items, ratings)`. Batch size phải dương.
- `reset()`: đưa bộ sinh số ngẫu nhiên về trạng thái ban đầu theo `seed`.
- `save(fpath)` / `Dataset.load(fpath)`: lưu và đọc dataset bằng pickle. `save` tự tạo thư mục cha nếu cần.

## 4. Lưu ý khi tích hợp

- Dùng đúng kiểu ID nhất quán giữa lúc tạo dataset và lúc tra cứu. `Reader` trả ID dạng chuỗi, vì vậy không nên tự đổi sang số ở một phía mà không đổi đồng bộ map.
- `to_inner_uid`/`to_inner_iid` sẽ phát sinh `KeyError` nếu ID thô không có trong map.
- `Dataset` tính thống kê từ ratings ngay khi khởi tạo; do đó dataset phải có ít nhất một tương tác hợp lệ.
- Ma trận CSR/CSC được tạo lười. Chỉ truy cập khi cần để tránh chiếm thêm bộ nhớ không cần thiết.
- File pickle chỉ nên được tải từ nguồn đáng tin cậy.

Luồng dữ liệu thường là: file CSV/TSV → `Reader` → danh sách tuple → `Dataset` → mô hình hoặc evaluator.