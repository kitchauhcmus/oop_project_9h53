# 🎬 Datasets — Nạp bộ dữ liệu MovieLens

Folder `recsys/datasets` cung cấp hàm tiện dụng để nạp tương tác và thông tin phim MovieLens. Khi không chỉ định file cục bộ, dữ liệu được lấy từ nguồn MovieLens và lưu vào cache thông qua `recsys.utils.download`. Việc đọc file tương tác được giao cho `Reader` trong `recsys/data`.

## 1. Các file

| File | Vai trò |
| :--- | :--- |
| `__init__.py` | Công bố `load_feedback` và `load_movies`. |
| `movielens.py` | Khai báo thông tin các phiên bản MovieLens, tải/đọc ratings và metadata phim. |

## 2. Các hàm công khai

### `load_feedback`

```python
from recsys.datasets import load_feedback

interactions = load_feedback(fmt="UIR", variant="100K")
print(interactions[0])  # (user_id, movie_id, rating)
```

Chữ ký: `load_feedback(fmt="UIR", variant="100K", reader=None, *, path=None, cache_dir=None, timeout=60)`.

- `fmt`: `"UIR"` trả `(user, item, rating)`; `"UIRT"` trả thêm timestamp.
- `variant`: phiên bản MovieLens: `"small"`, `"100K"`, `"1M"`, `"10M"`, `"20M"` (không phân biệt chữ hoa/thường).
- `path`: nếu có, đọc file tương tác cục bộ đã cung cấp thay vì lấy ratings của phiên bản từ xa.
- `reader`: reader tương thích với giao diện `read`; mặc định dùng `recsys.data.Reader`.
- `cache_dir`: được chuyển tiếp tới tầng cache. Lưu ý phần triển khai cache hiện tại vẫn lưu tại `REPO_ROOT/data`; tham số này chưa được áp dụng trong `get_cache_dir`.
- `timeout`: thời gian chờ tải xuống tính bằng giây.

Khi dùng `path`, hàm gọi `reader.read(path, fmt=fmt)` với tùy chọn mặc định của reader. Khi tải tự động, hàm áp dụng dấu phân cách và số dòng tiêu đề phù hợp với từng phiên bản. ID trong kết quả được giữ dạng chuỗi bởi Reader.

### `load_movies`

```python
from recsys.datasets import load_movies

movies = load_movies(variant="100K")
print(movies[0])  # dict metadata của một phim
```

Chữ ký: `load_movies(path=None, *, variant="100K", cache_dir=None, timeout=60)`.

- `path`: đọc metadata từ file cục bộ. File này được đọc như CSV có tiêu đề.
- Nếu không truyền `path`, hàm lấy metadata từ phiên bản MovieLens tương ứng.
- Kết quả là danh sách dictionary; cấu trúc trường phụ thuộc định dạng nguồn. Với dữ liệu 100K, mỗi phần tử có `movie_id`, `title`, `genres` (genres là các trường thể loại tách từ dòng nguồn). Với CSV, các cột được trả về theo tên tiêu đề trong file.
- Một số phiên bản không cung cấp metadata qua cấu hình hiện tại; khi đó hàm báo `ValueError`.

## 3. Các phiên bản hỗ trợ

| `variant` | Nguồn ratings | Dấu phân cách | Metadata phim |
| :--- | :--- | :--- | :--- |
| `small` | MovieLens latest-small, `ratings.csv` trong ZIP | Dấu phẩy | `movies.csv` trong cùng ZIP |
| `100K` | `u.data` | Tab | `u.item` |
| `1M` | `ratings.dat` trong ZIP | `::` | `movies.dat` trong ZIP |
| `10M` | `ratings.dat` trong ZIP | `::` | `movies.dat` trong ZIP |
| `20M` | `ratings.csv` trong ZIP | Dấu phẩy | `movies.csv` trong ZIP |

Tên biến thể được chuẩn hóa thành chữ hoa trước khi tra cứu. Biến thể không được hỗ trợ gây `ValueError` với danh sách lựa chọn hợp lệ. Cấu hình metadata có thể khác khả năng cung cấp thực tế của nguồn; hàm sẽ báo lỗi nếu `movies_path` không được khai báo.

## 4. Cache và lỗi thường gặp

- Tải tự động có thể cần kết nối mạng ở lần chạy đầu; lần sau file đã cache được tái sử dụng nếu tồn tại và không rỗng.
- Cache được quản lý bởi `recsys.utils.download.cached_file`; xem README của `recsys/utils` để biết vị trí cache và giới hạn hiện tại của tham số `cache_dir`.
- Lỗi mạng, timeout, file không hợp lệ hoặc member ZIP không tồn tại sẽ phát sinh lỗi từ tầng tải/giải nén.
- `FileNotFoundError` thường chỉ ra đường dẫn cục bộ sai hoặc file nguồn chưa có.
- `DataFormatError` từ Reader thường chỉ ra dòng ratings không đúng định dạng mong đợi.
- MovieLens 100K dùng mã hóa Latin-1 cho metadata; các phiên bản CSV dùng UTF-8.

## 5. Phân chia trách nhiệm

`recsys.datasets` chọn nguồn và chuẩn bị file MovieLens; `recsys.data.Reader` phân tích dòng ratings; `recsys.data.Dataset` mã hóa ID và tạo cấu trúc tương tác dùng trong thuật toán. Metadata phim được trả về riêng, không tự động gắn vào `Dataset`.
