# Báo Cáo Phase 2 — Data Layer: Mở Rộng Kiến Trúc Cho Bài Toán Next-Basket Recommendation

> **Phạm vi phụ trách:** `recsys/data`, `recsys/datasets`, `recsys/utils` (nhánh `data/processing`)  
> **Mục tiêu Phase 2:** Thích ứng (adapt) tầng dữ liệu từ Phase 1 để hỗ trợ bài toán **Next-Basket Recommendation** với bộ dữ liệu **Ta Feng Grocery**, đồng thời đảm bảo khả năng mở rộng tương tự cho **Within-Basket** và **Next-Item Recommendation** mà không phá vỡ các tính năng cũ.

---

## 1. Đặt vấn đề: Vì sao cần thích ứng từ Phase 1 sang Phase 2?

### 1.1. Hạn chế của Data Layer ở Phase 1
Ở **Phase 1**, hệ thống được thiết kế cho bài toán gợi ý truyền thống (Common / General Recommendation) trên dữ liệu đánh giá phẳng (MovieLens, Netflix Prize):
- `Reader` chỉ hỗ trợ 2 định dạng:
  - **`UIR`**: `(user_id, item_id, rating)`
  - **`UIRT`**: `(user_id, item_id, rating, timestamp)`
- Mọi tương tác được xem là độc lập giữa một người dùng và một sản phẩm, **không có thông tin gom nhóm sản phẩm vào cùng một giỏ hàng (basket)** và **không hỗ trợ dữ liệu kèm theo dạng JSON** (như số lượng, đơn giá, danh mục sản phẩm tại thời điểm mua).

### 1.2. Yêu cầu của bài toán Next-Basket Recommendation ở Phase 2
Trong bài toán **Next-Basket Recommendation** (dự đoán giỏ hàng tiếp theo người dùng sẽ mua — ví dụ kết hợp với mô hình `UPCF` và phương pháp đánh giá chia theo thời gian):
1. Dữ liệu bắt buộc phải có **mã giỏ hàng (`basket_id`)** để biết những sản phẩm nào được mua cùng nhau trong một lần giao dịch.
2. Cần có **dấu thời gian (`timestamp`)** để sắp xếp đúng thứ tự chuỗi các giỏ hàng theo thời gian của từng người dùng.
3. Cần khả năng đọc **metadata mở rộng dạng JSON/dict** (ví dụ giá, số lượng mua) cho từng dòng giao dịch nếu mô hình hoặc bước tiền xử lý cần khai thác thêm.

### 1.3. Lý do lựa chọn bộ dữ liệu Ta Feng Grocery Dataset
- **Ta Feng Grocery Dataset** là tập dữ liệu giao dịch siêu thị thực tế tại Đài Loan (từ 11/2000 đến 02/2001), được sử dụng rộng rãi làm benchmark chuẩn cho bài toán Next-Basket Recommendation (và được tích hợp sẵn trong thư viện tham khảo **PreferredAI/Cornac**).
- Dữ liệu Ta Feng sau khi tiền xử lý có cấu trúc chuẩn phân tách bằng tab (`\t`): `user_id`, `basket_id`, `item_id`, `timestamp`, và chuỗi JSON thông tin bổ sung — khớp hoàn toàn với yêu cầu thiết kế định dạng **`UBIT`** và **`UBITJson`**.

---

## 2. Chi tiết cách Data Layer đã thích ứng (Adapt) ở Phase 2

Thay vì viết lại từ đầu hoặc tạo một nhánh code tách biệt gây trùng lặp, Data Layer được mở rộng theo nguyên lý **Open/Closed Principle (OCP)** và **Single Responsibility Principle (SRP)**: **mở rộng tính năng mới trong khi giữ nguyên 100% hạ tầng tải/cache và luồng `UIR`/`UIRT` cũ**.

### Sơ đồ luồng dữ liệu sau khi mở rộng

```mermaid
flowchart LR
    subgraph Utils["recsys/utils (Tái sử dụng 100%)"]
        U1["download.py<br/>cached_file() + .part + ZIP"]
    end

    subgraph Datasets["recsys/datasets"]
        D1["Phase 1:<br/>movielens.py, netflix.py"]
        D2["Phase 2 (Mới):<br/>tafeng.py — load_basket()"]
    end

    subgraph Data["recsys/data"]
        R1["Reader.read()<br/>_FORMAT_KEYS & _COLUMN_ALIASES"]
        P1["Phase 1: UIR / UIRT"]
        P2["Phase 2 (Mới):<br/>ubit_parser / ubitjson_parser"]
    end

    subgraph Downstream["Tầng Evaluation & Model"]
        E1["Phase 1: Dataset -> RatioSplit -> MF / KNN / PR"]
        E2["Phase 2: NextBasket Eval / Timestamp Split -> UPCF"]
    end

    D1 --> U1
    D2 --> U1
    U1 --> R1
    R1 --> P1 --> E1
    R1 --> P2 --> E2
```

---

### 2.1. Mở rộng `Reader` với `UBIT` và `UBITJson` Parser (`recsys/data/reader.py`, `recsys/data/__init__.py`)

1. **Tách riêng 2 hàm parser độc lập (theo chuẩn Cornac, dễ kiểm thử và tái sử dụng):**
   - `ubit_parser(tokens)` → trả về tuple 4 phần tử `(user, basket, item, timestamp)` với ID dạng `str` và `timestamp` dạng `int`.
   - `ubitjson_parser(tokens)` → tái sử dụng `ubit_parser` cho 4 trường đầu và dùng `_parse_json_payload()` cho trường thứ 5, trả về `(user, basket, item, timestamp, extra_data)`.
   - Hàm `_parse_json_payload()` xử lý linh hoạt cả hai chuẩn thực tế: thử `json.loads()` trước (JSON chuẩn dùng dấu nháy kép `{"price": 50}`), nếu không hợp lệ sẽ fallback sang `ast.literal_eval()` (dict Python dùng dấu nháy đơn `{'price': 50}` như trong dữ liệu Cornac), đồng thời bắt buộc kết quả phải là `dict` hoặc `list`.

2. **Tổng quát hóa cơ chế định dạng trong `Reader`:**
   - Thêm bảng ánh xạ `_FORMAT_KEYS`:
     - `"UIR": ("U", "I", "R")`
     - `"UIRT": ("U", "I", "R", "T")`
     - `"UBIT": ("U", "B", "I", "T")`
     - `"UBITJSON": ("U", "B", "I", "T", "J")`
   - Mở rộng `_COLUMN_ALIASES` thêm nhận diện tên cột tiêu đề cho giỏ hàng `"B"` (`basketid`, `basket_id`, `basket`) và metadata `"J"` (`json`, `extra`, `extra_data`, `metadata`).
   - Nhờ vậy, `UBIT` và `UBITJson` **thừa hưởng trọn vẹn** toàn bộ năng lực sẵn có của `Reader`:
     - Không phân biệt chữ hoa/thường ở tham số `fmt` (`"UBITJson"` hay `"ubitjson"` đều hợp lệ).
     - Tự động nhận diện file có dòng tiêu đề (kể cả khi đảo thứ tự cột) lẫn file không tiêu đề (lấy theo thứ tự mặc định `0, 1, 2, 3(, 4)`).
     - Kiểm duyệt dữ liệu chặt chẽ qua `_require_id()` (chặn rỗng, `na`, `n/a`, `null`, `none`), ép kiểu `timestamp` nguyên, kiểm tra JSON hợp lệ; mọi lỗi đều ném **`DataFormatError`** kèm tên file và số dòng chính xác (`<file>:<line>`).

3. **Công bố API & Ghi chú về `UBI`:**
   - Export `ubit_parser` và `ubitjson_parser` trong `recsys/data/__init__.py`.
   - *Ghi chú về `UBI`:* Trong triển khai hiện tại đã hoàn thiện `UBIT` và `UBITJson` để phục vụ trực tiếp bài toán Next-Basket theo thời gian với Ta Feng. Khi cần thêm định dạng `UBI` (không có timestamp), kiến trúc `_FORMAT_KEYS` cho phép bổ sung chỉ bằng vài dòng (`"UBI": ("U", "B", "I")` và hàm `ubi_parser` 3 trường) mà không ảnh hưởng luồng xử lý chung.

---

### 2.2. Bổ sung Bộ nạp dữ liệu Ta Feng (`recsys/datasets/tafeng.py`, `recsys/datasets/__init__.py`)

- Xây dựng module `recsys/datasets/tafeng.py` theo đúng chuẩn thiết kế của `movielens.py`, `netflix.py` và tài liệu `recsys/docs/add-dataset.md`:
  ```python
  def load_basket(fmt="UBITJson", reader=None, *, path=None, cache_dir=None, timeout=60):
  ```
- **Luồng thực thi:**
  1. Kiểm tra `fmt` phải là `"UBIT"` hoặc `"UBITJson"` (không phân biệt hoa/thường) — nếu sai, báo `ValueError` ngay trước khi thực hiện I/O hoặc tải mạng.
  2. Nếu không truyền `path`, gọi `cached_file()` tải `basket.zip` và giải nén đúng member `tafeng/basket.txt` vào thư mục cache riêng `data/tafeng/basket.txt` (file nén lưu tại `data/archives/tafeng.zip`, không xung đột với MovieLens hay Netflix).
  3. Hỗ trợ **Dependency Injection** qua tham số `reader=None` (mặc định dùng `Reader()`) và đọc cục bộ qua `path=` (thuận tiện khi chạy offline hoặc khi dùng dữ liệu tải từ Kaggle).
  4. Ủy quyền việc đọc và kiểm lỗi cho `active_reader.read(path, fmt=fmt, sep="\t")`.
- **Tái sử dụng tối đa:** Không phải sửa bất kỳ dòng code nào ở `recsys/utils/download.py`, `recsys/utils/common.py` hay `recsys/data/dataset.py`.

---

### 2.3. Giao tiếp giữa Data Layer với Evaluation Layer & Model Layer

- Data Layer trả về danh sách tuple sạch, đồng nhất theo định dạng chuẩn:
  - `UBIT`: `[('u1', 'b1', 'i1', 973036800), ...]`
  - `UBITJson`: `[('u1', 'b1', 'i1', 973036800, {'qty': 1, 'price': 50}), ...]`
- Từ đầu ra này, **Evaluation Layer** có thể trực tiếp gom nhóm các dòng theo `(user_id, basket_id)`, sắp xếp chuỗi giỏ theo `timestamp`, chia tập train/val/test theo thời gian, rồi cung cấp cho **Model Layer** (như `UPCF` cho Next-Basket Recommendation).

---

## 3. Khả năng mở rộng tương tự sang Within-Basket & Next-Item Recommendation

Nhờ tách biệt rõ **tầng đọc dữ liệu (`Reader` + `datasets`)** khỏi **tầng chia dữ liệu & thuật toán (`eval_methods` + `models`)**, việc thích ứng cho 2 bài toán còn lại đi theo đúng cùng khuôn mẫu đã làm với Next-Basket:

| Bài toán gợi ý | Định dạng dữ liệu đầu vào | Mức độ thay đổi ở Data Layer | Điểm khác biệt chủ yếu nằm ở đâu? |
| :--- | :--- | :--- | :--- |
| **Next-Basket Recommendation** *(trọng tâm Phase 2)* | `UBIT` / `UBITJson` (Ta Feng) | **Đã hoàn thiện:** thêm `ubit_parser`, `ubitjson_parser`, `tafeng.load_basket()`. | Evaluation chia chuỗi giỏ theo thời gian (dự đoán giỏ $t+1$ từ các giỏ $1 \dots t$); Model như `UPCF`. |
| **Within-Basket Recommendation** | `UBIT` / `UBITJson` (hoặc `UBI`) | **Tái sử dụng nguyên vẹn** đầu ra từ `Reader` và `tafeng.load_basket()` (có thể thêm `UBI` nếu bộ dữ liệu không có `timestamp`). | Evaluation giữ nguyên cùng một giỏ hàng nhưng che bớt 1 phần item trong giỏ để dự đoán các món còn thiếu; Model học đồng xuất hiện trong giỏ. |
| **Next-Item Recommendation** | `UIRT` *(đã có từ Phase 1)* hoặc `UIT` | **Tái sử dụng ngay `UIRT`** có sẵn từ Phase 1 (hoặc thêm `"UIT": ("U", "I", "T")` vào `_FORMAT_KEYS` theo đúng cách đã thêm `UBIT`). | Evaluation sắp xếp chuỗi item của từng user theo `timestamp` để dự đoán item kế tiếp (sequential split); Model tuần tự (Sequential RecSys). |

---

## 4. Kiểm thử & Đảm bảo tính tương thích ngược (Verification)

Để xác minh cả chức năng mới lẫn việc không gây xung đột với Phase 1, bộ unit test đã được bổ sung theo đúng phong cách kiểm thử của dự án:

- **`tests/data/test_reader.py` (34 test cases PASS):**
  - Kiểm thử trực tiếp `ubit_parser` và `ubitjson_parser` (JSON chuẩn, dict nháy đơn, JSON array, thiếu trường).
  - Kiểm thử `Reader.read()` cho `UBIT`/`UBITJson` với file TSV không tiêu đề và file có tiêu đề đảo thứ tự cột.
  - Kiểm thử 9 kịch bản dòng lỗi (thiếu cột, thiếu user/basket/item, `N/A`, `null`, timestamp không nguyên, JSON thiếu/hỏng/sai kiểu) đều ném `DataFormatError` kèm đúng `<filename>:<line>`.
  - Giữ nguyên toàn bộ test `UIR`/`UIRT` và `RatingReader` của Phase 1.
- **`tests/datasets/test_tafeng.py` (27 test cases PASS):**
  - Đọc file cục bộ với `UBIT` / `UBITJson` (không phân biệt hoa/thường, có và không có header).
  - Truyền `reader` tùy biến (không kích hoạt tải mạng).
  - Từ chối `fmt` không hợp lệ (`UIR`, `UIRT`, `CSV`, `None`, `[]`) bằng `ValueError` trước khi I/O.
  - Kiểm tra đúng tham số ủy quyền cho `cached_file()`, cơ chế tải ZIP & tái sử dụng cache (chỉ tải 1 lần), lan truyền lỗi mạng (`TimeoutError`, `HTTPError` 403/404), xử lý file rỗng / chỉ có header và `FileNotFoundError`.
- **Kết quả chạy tổng hợp:**
  ```powershell
  python -m pytest tests/data tests/datasets tests/utils -q
  # 147 passed in 3.38s
  ```