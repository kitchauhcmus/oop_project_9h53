"""Render Chapter 3 and check its layout and preserved report facts."""
import json
import re
from pathlib import Path

import pymupdf
from PIL import Image, ImageDraw

root = Path(__file__).resolve().parents[2]
out = root / 'tmp/pdfs/chapter3-style'
out.mkdir(parents=True, exist_ok=True)
source = (root / 'report/vi/chapters/03-oop-decisions.tex').read_text(encoding='utf-8')
assert re.findall(r'\\oopDesignEntry\{D(\d+):', source) == [str(i) for i in range(1, 13)]
assert '\\begin{longtable}' not in source
toc = (root / 'tmp/latex-vi/report-vi.toc').read_text(encoding='utf-8')
start = int(re.search(r'\{(\d+)\}\{chapter\.3\}', toc).group(1))
end = min(int(re.search(r'\{(\d+)\}\{chapter\.4\}', toc).group(1)),
          int(re.search(r'\{(\d+)\}\{part\.2\}', toc).group(1)))
document = pymupdf.open(root / 'output/pdf/report-vi.pdf')
issues = []
texts = []
for i in range(start, end):
    page = document[i]
    texts.append(page.get_text())
    assert '\ufffd' not in texts[-1]
    for word in page.get_text('words'):
        if word[0] < -1 or word[1] < -1 or word[2] > page.rect.width + 1 or word[3] > page.rect.height + 1:
            issues.append({'page': i + 1, 'word': word[4]})
    page.get_pixmap(matrix=pymupdf.Matrix(1, 1), alpha=False).save(out / f'page-{i + 1:02}.png')
text = '\n'.join(texts)
for value in ['227', '50', '6.70', '2026']:
    assert value in text, value
(out / 'extracted.txt').write_text(text, encoding='utf-8')
for first in range(start, end, 8):
    sheet = Image.new('RGB', (1200, 840), 'white')
    draw = ImageDraw.Draw(sheet)
    for i in range(first, min(first + 8, end)):
        with Image.open(out / f'page-{i + 1:02}.png') as rendered:
            rendered.thumbnail((286, 385))
            x, y = ((i - first) % 4) * 300 + 7, ((i - first) // 4) * 420 + 25
            sheet.paste(rendered, (x, y))
            draw.text((x + 5, y - 18), f'Page {i + 1}', fill='black')
    sheet.save(out / f'contact-{(first - start) // 8 + 1}.png')
summary = {'total_pages': len(document), 'chapter3_pages': [start + 1, end],
           'decisions': 12, 'historical_test_results_preserved': True, 'boundary_issues': issues}
(out / 'qa.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps(summary, ensure_ascii=False))
