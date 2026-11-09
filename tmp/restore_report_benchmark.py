import json
import re
import shutil
from datetime import datetime
from pathlib import Path

root = Path(__file__).resolve().parents[1]
evidence = root / 'report/evidence'
old = root / 'output/benchmarks/2026-11-08_01-32-07/previous-report'
backup = root / 'output/report-restoration' / datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
backup.mkdir(parents=True)
targets = [evidence/'results.tex', evidence/'benchmark-info.tex', evidence/'README.md']
targets += list((root/'report/vi').rglob('*.tex'))
for source in targets:
    dest = backup / source.relative_to(root)
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, dest)
data = json.loads((old/'benchmark.json').read_text(encoding='utf-8'))
shutil.copy2(old/'benchmark.json', evidence/'benchmark-legacy.json')
(evidence/'results.tex').write_text('% Restored from the archived benchmark dated 2026-11-04.\n\\input{evidence/benchmark-info}\n'+(old/'results.tex').read_text(encoding='utf-8'), encoding='utf-8')
macros = {
    'BenchmarkDateVi': 'ngày 4 tháng 11 năm 2026',
    'BenchmarkDateEn': '4 November 2026',
    'BenchmarkPython': data['environment']['python'],
    'BenchmarkNumpy': data['environment']['numpy'],
    'BenchmarkScipy': data['environment']['scipy'],
    'BenchmarkCornac': data['environment']['cornac'],
    'BenchmarkOS': data['environment']['platform'],
    'BenchmarkEligibleUsers': '918',
    'BenchmarkRunPath': r'output/benchmarks/2026-11-08\_01-32-07/previous-report',
    'BenchmarkDatasetSha': data['dataset_sha256'],
    'BenchmarkTrainSha': data['split_sha256']['train'],
    'BenchmarkTestSha': data['split_sha256']['test'],
    'BenchmarkMFTrainingRatio': f"{data['results'][2]['metrics']['Train (s)']/data['results'][5]['metrics']['Train (s)']:.1f}",
}
for idx, prefix in [(2,'NativeMF'), (5,'CornacMF'), (1,'NativeKNN'), (4,'CornacKNN')]:
    values = data['results'][idx]['metrics']
    for metric, suffix in [('AUC','Auc'), ('NDCG@10','Ndcg'), ('Recall@10','Recall'), ('Train (s)','Train')]:
        macros['Benchmark'+prefix+suffix] = f"{values[metric]:.{3 if suffix == 'Train' else 6}f}"
(evidence/'benchmark-info.tex').write_text('% Metadata for the archived 2026-11-04 benchmark; newer run remains archived separately.\n'+''.join('\\newcommand{\\'+k+'}{'+v+'}\n' for k,v in macros.items()), encoding='utf-8')

def replace(rel, before, after):
    path = root/rel
    text = path.read_text(encoding='utf-8')
    if before not in text:
        if after not in text:
            print('Already edited or changed independently:', rel)
        return
    path.write_text(text.replace(before,after),encoding='utf-8')

replace('report/vi/chapters/05-results.tex',
    'đồ dưới đây dùng cùng một lần chạy, với phiên bản MF đã sao chép vector P\ntrước khi cập nhật. Hồ sơ đầy đủ được nêu ở Phụ lục~\\ref{app:benchmark}.',
    'đồ dưới đây khôi phục số liệu của lần chạy ngày 4/11/2026 từ bản lưu JSON.\nĐây là kết quả lịch sử, không được xem là phép đo lại mã nguồn hiện tại.\nNguồn số liệu và giới hạn hồ sơ được nêu ở Phụ lục~\\ref{app:benchmark}.')
replace('report/vi/chapters/05-results.tex',
    'ba độ đo. Ngoài ra, với từng mô hình đã huấn luyện, benchmark giữ cố định\nđiểm dự đoán và đưa cùng kết quả xếp hạng vào hai bộ đánh giá.\nĐiểm trung bình và điểm từng người dùng đều khớp cho cả sáu mô hình.',
    'ba độ đo. Hồ sơ ngày 4/11 ghi nhận việc đối chiếu dữ liệu giữa hai thư viện.\nKiểm tra giữ cố định điểm dự đoán và xếp hạng cho cả sáu mô hình thuộc\nlần chạy bổ sung ngày 8/11, được trình bày riêng trong phụ lục; kiểm tra đó\nkhông phải bằng chứng được ghi nhận trực tiếp cho các mô hình của bảng cũ.')
replace('report/vi/chapters/05-results.tex',
    'thấy hai bộ đánh giá nhất quán trên lần chạy này; chênh lệch giữa hai mô',
    'thấy hai bộ đánh giá nhất quán trong lần kiểm tra bổ sung ngày 8/11; chênh lệch giữa hai mô')
replace('report/vi/chapters/05-results.tex','Các giá trị của đồ án đều thấp hơn một chút so với các giá trị của Cornac trong', 'Cả ba độ đo của đồ án đều thấp hơn Cornac trong')
replace('report/vi/chapters/04-experimental-setup.tex',
    'trộn ở mỗi epoch; các vector được lưu bằng kiểu float32. Phiên bản được\nđo dùng pu=P[u].copy(), nên cập nhật P và Q đều dựa trên các vector trước\nkhi cập nhật. Q[i] có thể được dùng qua tham chiếu vì hàng này chỉ được\nghi lại sau khi đã tính xong cập nhật P.',
    'trộn ở mỗi epoch; các vector được lưu bằng kiểu float32. Mã nguồn hiện tại\ndùng pu=P[u].copy() để cập nhật P và Q từ các vector trước bước SGD.\nTuy nhiên, hồ sơ ngày 4/11 không kèm bản chụp mã nguồn có mã băm cho từng tệp,\nnên không dùng mô tả phiên bản hiện tại để xác nhận chính xác mã đã đo lúc đó.')
replace('report/vi/chapters/04-experimental-setup.tex',
    'Thành phần & Cấu hình\\\\\\midrule',
    'Thành phần & Cấu hình\\\\\\midrule\nMF (hai hệ thống) & 10 nhân tố; 100 epoch; tốc độ học 0.01; điều chuẩn 0.02; dùng bias; seed=42\\\\')
replace('report/vi/chapters/04-experimental-setup.tex',
    'thời gian bắt đầu/kết thúc được ghi lại cùng kết quả.',
    'thông tin môi trường có trong bản lưu được trình bày cùng kết quả;\nhồ sơ cũ không ghi giờ bắt đầu/kết thúc hoặc cấu hình phần cứng đầy đủ.')
replace('report/vi/chapters/03-oop-decisions.tex',
    'Nhóm đã cài đặt testcase trong thư mục tests bao gồm 227 test và 50 subtest\n(tất cả đều đạt).',
    'Nhật ký kiểm thử ngày 4/11/2026 ghi nhận 227 test và 50 subtest trong\nthư mục tests đều đạt; có một cảnh báo từ thư viện phụ thuộc.')
replace('report/vi/chapters/03-oop-decisions.tex','Exceptions -- Chuyển lỗi của thư viện thành phản hồi HTTP', 'Xử lý ngoại lệ -- Chuyển lỗi của thư viện thành phản hồi HTTP')
replace('report/vi/chapters/02-class-design.tex',
    'để sử dụng khi gọi get\\_data().',
    'để sử dụng khi gọi get\\_data(); phương thức này đọc theo định dạng UIRT.')
replace('report/vi/chapters/02-class-design.tex',
    'Dataset.from\\_uir() để tạo đối tượng Dataset.',
    'Dataset.from\\_uir() để tạo đối tượng Dataset từ UIR. Với UIRT, dùng\nDataset.from\\_uirt() hoặc Dataset.build(fmt="UIRT") để giữ dấu thời gian.')
replace('report/vi/chapters/06-limitations.tex',
    'huấn luyện cao hơn Cornac trong lần benchmark, chi phí thời gian và bộ nhớ \nsẽ tăng khi số sản phẩm lớn hơn.',
    'huấn luyện cao hơn Cornac trong lần benchmark. Chi phí huấn luyện tăng\ntheo số epoch, số tương tác và số nhân tố; bộ nhớ tham số tăng theo số\nngười dùng và sản phẩm. Chi phí tính điểm, xếp hạng và đánh giá còn phụ\nthuộc số sản phẩm ứng viên.')
replace('report/vi/chapters/06-limitations.tex',
    'Benchmark xác nhận hai hệ thống dùng cùng dữ liệu, đồng thời cho kết\nquả nhất quán giữa hai bộ đánh giá khi giữ cố định điểm dự đoán.',
    'Hồ sơ benchmark cũ ghi nhận hai hệ thống dùng cùng dữ liệu.\nMột lần kiểm tra bổ sung ngày 8/11 xác nhận hai bộ đánh giá cho kết quả\nnhất quán khi giữ cố định điểm dự đoán và cách xếp hạng.')
path = root/'report/vi/chapters/06-limitations.tex'
content = path.read_text(encoding='utf-8').replace('mô hình. \\\n','mô hình.\n')
if 'Mở rộng kiểm chứng thực nghiệm.' not in content:
    content = content.replace('\\begin{itemize}\n', '\\begin{itemize}\n    \\item \\textbf{Mở rộng kiểm chứng thực nghiệm.}\nThử thêm bộ dữ liệu và seed chia tập, chọn siêu tham số trên tập xác thực,\nđo lặp và báo cáo độ phân tán. Các bảng hiện tại chỉ phản ánh một bộ dữ\nliệu, một seed chia tập và một lần chạy cho mỗi mô hình.\n',1)
path.write_text(content,encoding='utf-8')

appendix = r'''\chapter{Hồ sơ benchmark và cách tái lập}
\label{app:benchmark}

\section{Nguồn số liệu được sử dụng}
Các bảng và biểu đồ ở Chương~\ref{chap:results} sử dụng kết quả ngày
4/11/2026, được khôi phục từ bản lưu trong:
\par\smallskip\noindent\texttt{\BenchmarkRunPath}\par\smallskip
Tệp benchmark.json chứa đầy đủ sáu mô hình, độ đo và thời gian; benchmark.log
là nhật ký đã lưu. Bản sao dữ liệu được chọn cho báo cáo nằm tại
\texttt{report/evidence/benchmark-legacy.json}. Tệp
\texttt{report/evidence/benchmark.json} vẫn giữ lần benchmark mới hơn ngày 8/11;
hai lần chạy không được gộp số liệu với nhau.

\section{Dữ liệu và cấu hình của lần chạy cũ}
Benchmark dùng MovieLens 100K theo UIRT, chia train/test 80/20 với seed
123; không dùng tập xác thực. Tập huấn luyện có 80,000 tương tác,
943 người dùng và 1,656 phim. Tập kiểm thử còn 19,971 tương tác sau khi
lọc 29 tương tác có ID chưa biết. Các độ đo được lấy trung bình trên
918 người dùng có mẫu dương hợp lệ.

Điểm đánh giá 1--5 được giữ khi huấn luyện. Ngưỡng 4 xác định mẫu dương;
NDCG và Recall dùng K=10, AUC xét mọi cặp dương--âm đủ điều kiện và cho
cặp bằng điểm đóng góp 0. Không lấy mẫu âm. Cấu hình mô hình được trình
bày ở Bảng~\ref{tab:configuration}. JSON cũ ghi nhận dữ liệu giữa hai
thư viện đã được đối chiếu.

\begin{table}[H]\centering
\caption{Thông tin môi trường còn được lưu của lần chạy ngày 4/11/2026.}
\begin{tabularx}{\linewidth}{l >{\raggedright\arraybackslash}X}\toprule
Thành phần & Thông tin\\\midrule
Python & \BenchmarkPython{}\\
Hệ điều hành & \BenchmarkOS{}\\
Thư viện & NumPy \BenchmarkNumpy{}; SciPy \BenchmarkScipy{}; Cornac \BenchmarkCornac{}\\
CPU, RAM, số luồng & Không có thông tin đầy đủ trong JSON cũ\\
Giờ bắt đầu/kết thúc & Không được ghi nhận trong JSON cũ\\\bottomrule
\end{tabularx}
\end{table}

\noindent\textbf{SHA256 của tệp u.data}\par\nobreak
{\footnotesize\texttt{\BenchmarkDatasetSha}}\par
\medskip\noindent\textbf{SHA256 tập huấn luyện thô}\par\nobreak
{\footnotesize\texttt{\BenchmarkTrainSha}}\par
\medskip\noindent\textbf{SHA256 tập kiểm thử thô}\par\nobreak
{\footnotesize\texttt{\BenchmarkTestSha}}\par

\section{Giới hạn khi diễn giải và tái lập}
Mỗi mô hình có một bản ghi kết quả. Hồ sơ cũ không chứa thông tin phần
cứng, số luồng thực tế, bản chụp mã nguồn có mã băm từng tệp hoặc điểm
từng người dùng đầy đủ như lần chạy mới. Vì vậy, số liệu được trình bày
như kết quả lịch sử; không khẳng định chạy mã hiện tại sẽ tái lập đúng
các độ đo và thời gian này. Đặc biệt, không thể quy toàn bộ chênh lệch
MF cho một lựa chọn cài đặt riêng khi chưa kiểm tra có kiểm soát.

Hai cách cài đặt UserKNN khác phạm vi tính cosine, cách chọn láng giềng,
việc trừ trung bình và mẫu số chuẩn hóa, như Mục~\ref{sec:userknn-setup}.
Cùng k=10 không có nghĩa là hai mô hình thực hiện cùng công thức dự đoán.
MF còn khác bộ sinh số ngẫu nhiên, độ lệch chuẩn khởi tạo và thứ tự cập
nhật. Một bộ dữ liệu và một seed chưa đủ để kết luận mô hình nào tốt hơn
trong mọi điều kiện.

\section{Lần kiểm tra bổ sung ngày 8/11/2026}
Lần chạy mới được lưu riêng tại
\texttt{output/benchmarks/2026-11-08\_01-32-07/}, gồm môi trường,
điểm từng người dùng và bản chụp mã nguồn có SHA256. Trong lần này,
điểm dự đoán và cách xếp hạng của từng mô hình được giữ cố định rồi đưa
vào cả hai bộ đánh giá. Điểm trung bình và điểm từng người dùng khớp
trong ngưỡng sai số tuyệt đối $10^{-12}$ cho cả sáu mô hình.
Kiểm tra này hỗ trợ đối chiếu cách tính độ đo, nhưng không thay thế hồ sơ
đo trực tiếp của các mô hình được huấn luyện ngày 4/11.

Để chạy một benchmark mới từ thư mục gốc:
\begin{verbatim}
powershell -NoProfile -ExecutionPolicy Bypass `
  -File report/evidence/run_benchmark.ps1
\end{verbatim}
Lệnh trên tạo một thư mục kết quả mới và cập nhật JSON/log mới nhất.
Chỉ chạy chương trình sinh bảng dưới đây khi muốn thay bảng lịch sử
bằng kết quả mới:
\begin{verbatim}
.\.venv\Scripts\python.exe `
  report/evidence/update_benchmark_report.py
powershell -NoProfile -ExecutionPolicy Bypass `
  -File report/vi/build.ps1
\end{verbatim}
Khi thay số liệu cần cập nhật đồng thời ngày chạy, môi trường và phần
diễn giải; việc chạy chương trình sinh bảng không tự viết lại các đoạn văn.
'''
(root/'report/vi/appendices/benchmark.tex').write_text(appendix,encoding='utf-8')
readme = evidence/'README.md'
readme.write_text('# Số liệu đang được chọn trong báo cáo\n\nBảng và biểu đồ hiện dùng kết quả lịch sử ngày 04/11/2026 từ `benchmark-legacy.json`.\n`results.tex` và `benchmark-info.tex` đã khôi phục theo bản lưu này.\n`benchmark.json/log` vẫn là lần chạy mới nhất ngày 08/11/2026; không bị ghi đè.\nChạy `update_benchmark_report.py` sẽ thay số liệu đang chọn bằng lần chạy mới nhất;\ncần sửa phần diễn giải và phụ lục tương ứng trước khi phát hành.\n\n'+readme.read_text(encoding='utf-8'),encoding='utf-8')
(backup/'restoration.json').write_text(json.dumps({'selected_run':'2026-11-04','source':str(old.relative_to(root)),'latest_run_preserved':'2026-11-08','backup':str(backup.relative_to(root))},indent=2),encoding='utf-8')
print('Restored historical benchmark; backup:',backup)
