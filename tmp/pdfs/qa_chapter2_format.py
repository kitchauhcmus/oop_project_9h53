"""Render the revised class-design chapter for layout review."""
import json
import re
from pathlib import Path

import pymupdf
from PIL import Image, ImageDraw

root = Path(__file__).resolve().parents[2]
pdf = pymupdf.open(root / 'output/pdf/report-vi.pdf')
out = root / 'tmp/pdfs/chapter2-format'
out.mkdir(parents=True, exist_ok=True)
toc = (root / 'tmp/latex-vi/report-vi.toc').read_text(encoding='utf-8')
# The cover is unnumbered; printed page 1 is PDF page index 1.
start = int(re.search(r'\{(\d+)\}\{chapter\.2\}', toc).group(1))
end = int(re.search(r'\{(\d+)\}\{chapter\.3\}', toc).group(1))
issues = []
for i in range(start, end):
    page = pdf[i]
    assert '\ufffd' not in page.get_text()
    for word in page.get_text('words'):
        if word[0] < -1 or word[1] < -1 or word[2] > page.rect.width + 1 or word[3] > page.rect.height + 1:
            issues.append({'page': i + 1, 'word': word[4]})
    page.get_pixmap(matrix=pymupdf.Matrix(1, 1), alpha=False).save(out / f'page-{i + 1:02}.png')
for first in range(start, end, 8):
    sheet = Image.new('RGB', (1200, 840), 'white')
    draw = ImageDraw.Draw(sheet)
    for j in range(first, min(first + 8, end)):
        with Image.open(out / f'page-{j + 1:02}.png') as rendered:
            rendered.thumbnail((286, 385))
            x, y = ((j - first) % 4) * 300 + 7, ((j - first) // 4) * 420 + 25
            sheet.paste(rendered, (x, y))
            draw.text((x + 5, y - 18), f'Page {j + 1}', fill='black')
    sheet.save(out / f'contact-{(first - start) // 8 + 1}.png')
summary = {'total_pages': len(pdf), 'chapter2_pages': [start + 1, end], 'boundary_issues': issues}
(out / 'qa.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps(summary, ensure_ascii=False))
