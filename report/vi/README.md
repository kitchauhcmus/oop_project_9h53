# Báo cáo tiếng Việt

Bản dịch đầy đủ của báo cáo tiếng Anh trong `report/`, giữ cấu trúc hai phần,
sáu chương, các công thức, bảng số liệu, tham chiếu và sáu sơ đồ PDF gốc.
Nội dung bên trong sơ đồ được giữ nguyên, gồm tên lớp và tên phương thức.
Các giá trị đo, môi trường chạy và nhận định lịch sử được dịch theo bản gốc;
không thay bằng kết quả chạy lại MF hoặc các chẩn đoán bổ sung trong cuộc trao đổi.

## Các tệp

- `../main-vi.tex`: tệp chính của bản tiếng Việt.
- `symbol_lists.tex`: danh mục từ viết tắt và ký hiệu.
- `summary.tex`: tóm tắt.
- `sample_chapter.tex`: ghép các phần và chương.
- `chapters/`: sáu chương tiếng Việt, tương ứng với tên tệp của bản gốc.
- `../evidence/results.tex`: nguồn số liệu dùng chung, không sửa hoặc sao chép lại.
- `biblio.bib`: tài liệu tham khảo, giữ tên tài liệu và URL gốc; dịch phần ghi chú.

## Biên dịch

Trong VS Code, mở thư mục gốc dự án hoặc thư mục `report`, mở `main-vi.tex`,
nhấn **Ctrl+Alt+B**, rồi **Ctrl+Alt+V** để xem. Cần bật tiện ích LaTeX Workshop.
PDF của cách biên dịch này nằm tại `report/build/main-vi.pdf`.
Cấu hình dùng đường dẫn MiKTeX trên máy Windows hiện tại; nếu chuyển sang máy
khác, sửa đường dẫn công cụ trong `.vscode/settings.json` tương ứng.

Yêu cầu pdfLaTeX và Biber (MiKTeX hoặc TeX Live), có phông T5 và gói vntex.
Chạy từ thư mục gốc dự án:

```powershell
powershell -ExecutionPolicy Bypass -File report/vi/build.ps1
```

Kết quả: `output/pdf/report-vi.pdf`. Các tệp trung gian và nhật ký nằm trong
`tmp/latex-vi/`. Báo cáo tiếng Anh không bị ghi đè.

Cũng có thể chạy thủ công từ thư mục `report/`:

```powershell
pdflatex -interaction=nonstopmode -halt-on-error -jobname=report-vi main-vi.tex
biber report-vi
pdflatex -interaction=nonstopmode -halt-on-error -jobname=report-vi main-vi.tex
pdflatex -interaction=nonstopmode -halt-on-error -jobname=report-vi main-vi.tex
```
