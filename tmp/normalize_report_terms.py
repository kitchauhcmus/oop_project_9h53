from pathlib import Path
from datetime import datetime
import shutil

root=Path(__file__).resolve().parents[1]
vi=root/'report/vi'
backup=root/'output/report-restoration'/('terminology-'+datetime.now().strftime('%Y-%m-%d_%H-%M-%S'))
changes=[]
common=[('Mapping ID','Ánh xạ ID'),('mapping ID','ánh xạ ID'),
        ('các mapping','các ánh xạ'),('sửa mapping','sửa ánh xạ'),
        ('với mapping','với ánh xạ'),('các vector','các véc-tơ'),
        ('của các vector','của các véc-tơ'),('latent vector','véc-tơ nhân tố tiềm ẩn'),
        ('tập training','tập huấn luyện'),('Tập training','Tập huấn luyện'),
        ('tập test/validation','tập kiểm thử/xác thực'),
        ('tập test','tập kiểm thử'),('tập validation','tập xác thực'),
        ('Tập test','Tập kiểm thử'),('Tập validation','Tập xác thực'),
        ('đánh giá validation','đánh giá trên tập xác thực'),
        ('Kết quả validation','Kết quả trên tập xác thực'),
        ('chia train/test','chia huấn luyện/kiểm thử'),
        ('định danh chưa biết','ID chưa biết'),
        ('độ đo Cosine','độ tương đồng cosine'),('$k = 10$; Cosine;','$k = 10$; cosine;'),
        ('ngưỡng đánh giá','ngưỡng xác định mẫu dương')]
specific={
'summary.tex': [('mã nguồn thành các module','mã nguồn thành các thành phần')],
'chapters/01-architecture.tex': [
    ('Model.fit &','BaseRecommender.fit &'),('Model.rank &','BaseRecommender.rank &'),
    ('Metric.compute &','RankingMetric.compute &'),
    ('Chính đối tượng là mô hình đã huấn luyện','Chính đối tượng mô hình sau khi huấn luyện'),
    ('Danh sách các thông tin UIR/UIRT định dạng tuple','Danh sách các bộ ba UIR hoặc bộ bốn UIRT'),
    ('Danh sách thông tin dưới định dạng UIR/UIRT','Danh sách tương tác UIR/UIRT'),
    ('ExperimentResult và hiển thị kết quả đánh giá dưới dạng bảng và được lưu bằng file JSON/TXT','ExperimentResult; hiển thị bảng và ghi tệp JSON/TXT')],
'chapters/02-class-design.tex': [
    ('trùng với mapping của mô hình','trùng với ánh xạ ID của mô hình'),
    ('Serving là module dùng FastAPI để chạy mô hình đã lưu dưới định dạng pickle, triển khai',
     'Serving là thành phần dịch vụ HTTP, dùng FastAPI để nạp mô hình đã lưu dưới định dạng pickle và cung cấp'),
    ('thiết kế của module này','thiết kế của thành phần này'),
    ('Module dịch vụ, cấu trúc yêu cầu','Thành phần Serving, cấu trúc yêu cầu'),
    ('Khi có lỗi, module sẽ phản hồi các mã tương ứng với lỗi như sau:',
     'Khi có lỗi, Serving trả về các mã HTTP như sau:'),
    ('ngưỡng xác định mẫu dương, tùy chọn','ngưỡng xác định mẫu dương, tùy chọn')],
'chapters/03-oop-decisions.tex': [
    ('Data, Models, Metrics, Evaluation và Serving','Data, Models, Metrics, Evaluation Method và Serving'),
    ('Eval\\_method và Metrics','Evaluation Method và Metrics')],
'chapters/04-experimental-setup.tex': [
    ('\\subsection{Matrix Factorization}','\\subsection{Phân rã ma trận (MF)}'),
    ('của các vector nhân tố','của các véc-tơ nhân tố'),
    ('Baselines &','Mô hình cơ sở &')],
'chapters/05-results.tex': [
    ('thời gian huấn luyện và đánh giá do từng hệ thống ghi nhận',
     'thời gian huấn luyện và kiểm thử do từng hệ thống ghi nhận'),
    ('Thời gian huấn luyện và đánh giá do từng hệ thống ghi nhận',
     'Thời gian huấn luyện và kiểm thử do từng hệ thống ghi nhận'),
    ('Các giá trị độ đo trong bảng','Các giá trị độ đo trong bảng'),
    ('Hai cách cài đặt phân rã ma trận','Hai cách cài đặt MF')]
}
for path in vi.rglob('*.tex'):
    original=path.read_text(encoding='utf-8')
    edited=original
    for before,after in common+specific.get(path.relative_to(vi).as_posix(),[]):
        edited=edited.replace(before,after)
    if path.name=='01-architecture.tex':
        anchor='ba mô hình gợi ý, ba độ đo xếp hạng và triển khai hệ thống qua FastAPI.\n'
        addition='''
Trong báo cáo, sản phẩm là đối tượng được gợi ý; với MovieLens, mỗi sản
phẩm tương ứng một phim. RecSys là tên hệ thống của đồ án trong các bảng
và biểu đồ. Popularity, UserKNN và MF lần lượt là tên gọi ngắn của các lớp
PopularityRecommender, UserKNNRecommender và MatrixFactorization.
Điểm đánh giá là giá trị người dùng cung cấp; điểm dự đoán do mô hình tính;
giá trị độ đo là kết quả đánh giá bằng AUC, NDCG hoặc Recall.
'''
        if 'RecSys là tên hệ thống' not in edited:
            assert anchor in edited
            edited=edited.replace(anchor,anchor+addition)
    if edited != original:
        target=backup/path.relative_to(root)
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(path,target)
        path.write_text(edited,encoding='utf-8')
        changes.append(path.relative_to(root).as_posix())
print('Updated '+str(len(changes))+' files; backup: '+str(backup))
print('\n'.join(changes))
