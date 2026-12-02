# 📦 Data — Đọc và biểu diễn dữ liệu tương tác

Folder `recsys/data` chịu trách nhiệm đưa dữ liệu tương tác thô (người dùng, sản phẩm/phim, giỏ hàng, phiên làm việc, điểm đánh giá và tùy chọn thời gian/metadata) vào dạng thống nhất để các mô hình, bộ đánh giá và tầng serving sử dụng. Folder này không chứa bộ dữ liệu tải sẵn; phần tải bộ dữ liệu nằm ở `recsys/datasets`.

## 1. Các file

| File | Vai trò |
| :--- | :--- |
| `__init__.py` | Công bố API công khai: `Dataset`, `BasketDataset`, `SequentialDataset`, `Reader`, `RatingReader`, `ubi_parser`, `ubit_parser`, `ubitjson_parser`, `usit_parser`, `usitjson_parser`, `sit_parser`, `sitjson_parser`. |
| `reader.py` | Đọc file tương tác theo cơ chế streaming (tránh nhân bản toàn bộ file trong RAM) cho các định dạng `UIR`, `UIRT`, `UBI`, `UBIT`, `UBITJson`, `USIT`, `USITJson`, `SIT`, `SITJson`; hỗ trợ lọc tần suất & giỏ hàng kiểu Cornac. |
| `dataset.py` | Lưu tương tác dưới dạng mảng NumPy, ánh xạ ID hai chiều $O(1)$, ma trận thưa, chuỗi tương tác theo thời gian (`Dataset.sequences` / `SequentialDataset`) và dữ liệu giỏ hàng (`BasketDataset`). |
| `cache.py` | Cầu nối tương thích ngược: tái xuất các hàm cache từ `recsys.utils.download`. Mã mới nên cân nhắc import trực tiếp từ `recsys.utils`. |

## 2. Đọc dữ liệu với `Reader`

Dữ liệu đầu ra là danh sách tuple theo một trong các định dạng:

- `UIR`: `(user_id, item_id, rating)`.
- `UIRT`: `(user_id, item_id, rating, timestamp)`.
- `UBI`: `(user_id, basket_id, item_id)` — phân tích bởi `ubi_parser`.
- `UBIT`: `(user_id, basket_id, item_id, timestamp)` — phân tích bởi `ubit_parser`.
- `UBITJson`: `(user_id, basket_id, item_id, timestamp, extra_data)` — phân tích bởi `ubitjson_parser` (hỗ trợ JSON chuẩn và dict/list literal).
- `USIT` / `USITJson`: `(user_id, session_id, item_id, timestamp[, extra_data])` — phân tích bởi `usit_parser` / `usitjson_parser`.
- `SIT` / `SITJson`: `(session_id, item_id, timestamp[, extra_data])` — phân tích bởi `sit_parser` / `sitjson_parser`.

### Lọc tần suất và lọc giỏ hàng (kiểu Cornac)

`Reader` hỗ trợ các tham số lọc tùy chọn trong hàm khởi tạo (mặc định giữ nguyên 100% dữ liệu để tương thích ngược):

```python
from recsys.data import Reader

reader = Reader(
    min_user_freq=1,
    min_item_freq=10,
    min_basket_size=3,
    max_basket_size=50,
    min_basket_sequence=2,
)
rows = reader.read("basket.txt", fmt="UBITJson", sep="\t")
```

### Lưu ý về `UBITJson` với `sep=","` (CSV)

Khi dùng `sep=","` cho file `UBITJson` (hoặc `USITJson` / `SITJson`):

- **Khuyến nghị:** đặt chuỗi JSON trong dấu ngoặc kép theo chuẩn CSV (ví dụ: `u1,b1,i1,100,"{""qty"": 1, ""price"": 10}"`), đặc biệt bắt buộc khi file có tiêu đề mà cột JSON không nằm ở cột cuối.
- **Trường hợp JSON không bọc ngoặc kép ở cột cuối** (ví dụ file không tiêu đề `u1,b1,i1,100,{"qty": 1, "price": 10}`): `Reader` tự động ghép lại phần JSON bị tách bởi dấu phẩy ở cột cuối để giữ nguyên payload JSON hợp lệ.

### Ví dụ đọc file CSV / TSV

```python
from recsys.data import Reader

rows = Reader().read("ratings.csv", fmt="UIRT", sep=",")
print(rows[0])  # ví dụ: ('1', '31', 2.5, 1260759144)

baskets = Reader().read("baskets.tsv", fmt="UBI", sep="\t")
```

`Reader.read(file_path, fmt="UIR", sep="\t", skip_lines=0, encoding="utf-8")` đọc trực tiếp từng dòng từ file stream (không tạo nhiều bản sao toàn bộ file trong RAM), tự nhận diện tiêu đề dựa trên các tên cột phổ biến (`userId`/`user_id`, `basket_id`, `session_id`, `movieId`/`item_id`, `rating`/`score`, `timestamp`/`time`, `json`/`metadata`). Nếu dòng sai định dạng, phát sinh `DataFormatError` kèm đường dẫn và đúng số dòng vật lý trong file.

`RatingReader` là lớp tương thích với cách gọi cũ `RatingReader(path).get_data()` (đọc theo định dạng `UIRT`).

## 3. Tạo và sử dụng `Dataset`, `BasketDataset`, `SequentialDataset`

### `Dataset`
`Dataset` giữ ba mảng trong `uir_tuple`: inner user IDs, inner item IDs và ratings. Các ID thô được ánh xạ sang số nguyên liên tiếp và lưu cache dưới dạng tuple để `to_raw_uid()` / `to_raw_iid()` chạy trong $O(1)$.

```python
from recsys.data import Dataset

train = Dataset.from_uirt([
    ("user-a", "movie-2", 3.5, 200),
    ("user-a", "movie-1", 4.0, 100),
    ("user-b", "movie-1", 5.0, 150),
])

inner_user = train.to_inner_uid("user-a")
seen = train.get_seen_items(inner_user)
seqs = train.sequences  # {0: (1, 0), 1: (1,)} — sắp tăng dần theo timestamp
```

- `Dataset.build(data, fmt="UIR", global_uid_map=None, global_iid_map=None, seed=None, exclude_unknowns=False)`
- `Dataset.from_uir(data, seed=None)` / `Dataset.from_uirt(data, seed=None)`
- `Dataset.sequences`: trả về `dict[int, tuple[int, ...]]` ánh xạ `inner_uid` sang chuỗi `inner_iid` theo thứ tự thời gian (tạo lười và cache lại). Phát sinh `ValueError` nếu dataset không có `timestamps`.

### `SequentialDataset(Dataset)`
Lớp con chuyên biệt cho dữ liệu tuần tự `UIRT`, đảm bảo luôn có `timestamps` và thuộc tính `sequences`.

### `BasketDataset(Dataset)`
Lớp con chuyên biệt cho dữ liệu giỏ hàng (`UBI`, `UBIT`, `UBITJson`), hỗ trợ lưu trữ trực tiếp `baskets`, `basket_timestamps` và `extra_data` (từ `UBITJson`) cùng khả năng lưu/tải bằng `save()` / `Dataset.load()`:

```python
from recsys.data import BasketDataset

basket_ds = BasketDataset.from_baskets(rows, fmt="UBITJson")
print(basket_ds.baskets)      # {inner_uid: ((inner_iid, ...), ...)}
print(basket_ds.extra_data)   # {inner_uid: ((meta, ...), ...)}
```

## 4. Lưu ý khi tích hợp

- Dùng đúng kiểu ID nhất quán giữa lúc tạo dataset và lúc tra cứu (`Reader` trả ID dạng chuỗi).
- `to_inner_uid`/`to_inner_iid` phát sinh `KeyError` nếu ID thô không có trong map; `to_raw_uid`/`to_raw_iid` chạy trong $O(1)$ và phát sinh `IndexError` nếu chỉ số ngoài phạm vi.
- Ma trận `csr_matrix` / `csc_matrix` và thuộc tính `sequences` được tính lười và cache lại khi truy cập lần đầu.
- File pickle chỉ nên được tải từ nguồn đáng tin cậy.
