# 🧰 Utils — Tiện ích dùng chung và tải/cache dữ liệu

Folder `recsys/utils` chứa các hàm nhỏ được dùng ở nhiều phần của hệ thống: xử lý batch, quản lý random state, chọn phần tử theo chỉ số, kiểm tra định dạng và lấy/tải file vào cache.

## 1. Các file

| File | Vai trò |
| :--- | :--- |
| `__init__.py` | Công bố các tiện ích chung và hàm cache qua namespace `recsys.utils`. |
| `common.py` | Các hàm thao tác dữ liệu và số ngẫu nhiên, không phụ thuộc cấu trúc cụ thể của một mô hình. |
| `download.py` | Xác định thư mục cache, tải file, trích một member từ ZIP và cung cấp hàm tương thích `cache`. |

## 2. Tiện ích trong `common.py`

### `safe_indexing(data, indices)`

Chọn hàng theo chỉ số nguyên. Nếu đối tượng có thuộc tính `shape`, hàm dùng cú pháp indexing của đối tượng (phù hợp với NumPy); nếu không, nó tạo list từ sequence.

```python
from recsys.utils import safe_indexing

subset = safe_indexing(["a", "b", "c"], [0, 2])
```

### `validate_format(input_format, valid_formats)`

Kiểm tra `input_format` có nằm trong `valid_formats` hay không. Giá trị hợp lệ được trả lại; sai định dạng gây `ValueError`.

### `estimate_batches(input_size, batch_size)`

Tính số batch cần để chứa `input_size` phần tử, làm tròn lên. `batch_size` phải lớn hơn 0.

```python
from recsys.utils import estimate_batches

num_batches = estimate_batches(input_size=101, batch_size=32)  # 4
```

### `get_rng(seed=None)`

Trả về `numpy.random.RandomState`:

- `None`: dùng bộ sinh số ngẫu nhiên toàn cục của NumPy.
- Số nguyên: tạo `RandomState` mới với seed đó để có thể tái lập kết quả.
- Một đối tượng `RandomState`: trả lại chính đối tượng đó.
- Kiểu khác: gây `ValueError`.

## 3. Tiện ích tải/cache trong `download.py`

### `get_cache_dir(cache_dir=None)`

Trả về thư mục cache hiện tại. **Theo code hiện tại, đối số `cache_dir` chưa được dùng; hàm luôn trả `REPO_ROOT/data`**, trong đó `REPO_ROOT` được xác định từ vị trí mã `recsys/utils/download.py`. Vì vậy, không nên kỳ vọng truyền `cache_dir` sẽ đổi vị trí cache cho đến khi phần triển khai được cập nhật.

### `cached_file(url, relative_path, *, archive_member=None, cache_dir=None, timeout=60)`

Lấy file từ cache hoặc tải/giải nén file cần thiết:

- `relative_path` là đường dẫn tương đối bên trong cache; đường dẫn tuyệt đối hoặc có thành phần `..` bị từ chối.
- Nếu đích đã tồn tại và có dung lượng khác 0, file được dùng lại.
- Không có `archive_member`: tải URL trực tiếp tới đường dẫn đích.
- Có `archive_member`: tải ZIP vào thư mục `archives`, sau đó trích đúng member vào đường dẫn đích.
- Ghi tạm bằng hậu tố `.part` rồi đổi tên sau khi hoàn tất để tránh dùng file tải dở.
- `timeout` đặt thời gian chờ của yêu cầu tải.

Ví dụ:

```python
from recsys.utils import cached_file

path = cached_file(
    "https://example.org/data.csv",
    "example/data.csv",
    timeout=30,
)
```

### `cache(url, unzip=False, relative_path=None, cache_dir=None, timeout=60)`

Hàm tương thích với kiểu gọi cache của Cornac. Nếu không chỉ định `relative_path`, tên cuối URL được dùng. Khi `unzip=True`, `relative_path` cũng được dùng làm tên member cần lấy trong ZIP; hãy kiểm tra cấu trúc archive để đường dẫn member chính xác.

## 4. Ví dụ sử dụng các tiện ích chung

```python
from recsys.utils import estimate_batches, get_rng, safe_indexing, validate_format

fmt = validate_format("UIR", ["UIR", "UIRT"])
rng = get_rng(42)
indices = rng.permutation(10)
selected = safe_indexing(list(range(10)), indices[:3])
print(fmt, estimate_batches(10, 4), selected)
```

## 5. Lưu ý vận hành

- Vị trí cache mặc định hiện là thư mục `data` ở gốc repository; dữ liệu tải xuống có thể được tạo ở đó khi chạy loader.
- Các hàm tải cần truy cập mạng khi file chưa có trong cache.
- Tải xuống dùng file tạm `.part`; nếu lỗi mạng hoặc lỗi giải nén, file tạm được dọn trước khi lỗi được báo lại.
- `cached_file` kiểm soát đường dẫn đích và đường dẫn member để ngăn đường dẫn thoát khỏi cache/archive.
- Hàm tải tạo thư mục cha khi cần; vì vậy gọi loader có thể tạo dữ liệu cache trên đĩa.
- `recsys/data/cache.py` giữ các import cũ; API hiện tại được công bố từ `recsys.utils`.
