# 9h53 data utilities

`9h53` cung cấp phần dữ liệu để project khác sử dụng:

- `data/`: `Dataset` và `Reader`.
- `datasets/`: hàm tải và đọc MovieLens.
- `utils/`: tiện ích dùng chung, random, indexing, download và cache.

Evaluation, metrics và models thuộc project tích hợp, không nằm trong thư viện dữ liệu này.

## Yêu cầu và cài đặt

Cần Python, `numpy`, `scipy`; cài `requirements.txt` trong repo này. Project dùng models Cornac cần cài thêm Cornac và các dependency riêng của project đó trong cùng Python environment.

Tại thư mục `9h53`, tạo venv và cài dependencies:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Nếu PowerShell chặn activation script, gọi trực tiếp `.\.venv\Scripts\python.exe`; không bắt buộc activate venv. Dùng cùng interpreter để cài dependencies và chạy project.

Không cần cài `9h53` bằng pip. Hãy clone repo cạnh project đang dùng:

```text
Project/
  9h53/
  oop_project_9h53/
```

Tại PowerShell trong `oop_project_9h53`, thêm repo dữ liệu vào `PYTHONPATH`:

```powershell
$env:PYTHONPATH = "$((Resolve-Path ..\9h53).Path);$env:PYTHONPATH"
```

Biến này chỉ có hiệu lực trong terminal hiện tại. Kiểm tra import:

```powershell
python -c "from nineh53.data import Dataset, Reader; from nineh53.datasets import load_feedback, load_movies; from nineh53.utils import get_rng, safe_indexing; print('nineh53 imports OK')"
```

## Thay import Cornac

Thay các import chỉ khi chúng được dùng cho phần dữ liệu:

| Trước | Sau |
| --- | --- |
| `from cornac.data import Dataset` | `from nineh53.data import Dataset` |
| `from cornac.data import Reader` | `from nineh53.data import Reader` |
| `from cornac.utils import get_rng` | `from nineh53.utils import get_rng` |
| `from cornac.utils.common import safe_indexing` | `from nineh53.utils import safe_indexing` |

Dùng MovieLens loader như sau:

```python
from nineh53.datasets import load_feedback, load_movies
ratings = load_feedback(fmt="UIRT", variant="100K")
movies = load_movies(variant="small")
```

Thư mục `9h53` bắt đầu bằng số nên không thể import trực tiếp; dùng alias `nineh53`.

Giữ các import Cornac vẫn cần cho model/API khác, ví dụ `from cornac.models import MF, MostPop`. Thay `cornac.data` không thay thế `cornac.models` và không tự cài Cornac.

Nếu chuyển script từ `--data` local sang MovieLens loader, bỏ argparse bắt buộc `--data` và kiểm tra `args.data.is_file()`, rồi dùng `load_feedback(...)` như ví dụ trên.

Ví dụ chạy từ `oop_project_9h53` (hai repo nằm cạnh nhau):

```powershell
$env:PYTHONPATH = "$((Resolve-Path ..\9h53).Path);$env:PYTHONPATH"
python .\examples\movielens_experiment.py --output "$env:TEMP\nineh53-manual-check" --iterations 1
```

## MovieLens và cache

Lần tải MovieLens đầu cần Internet. Mặc định dữ liệu được cache ngoài repo tại `~/.9h53` (Windows: `C:\Users\<user>\.9h53`). Đặt `NINEH53_DATA_HOME` để đổi thư mục cache. License/citation ở [`datasets/data/README.txt`](datasets/data/README.txt).

Variants: `small`, `100K`, `1M`, `10M`, `20M`. `load_feedback` mặc định trả MovieLens 100K định dạng `UIR`.

