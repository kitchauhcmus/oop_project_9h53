"""Verify translated report structure and render every page for visual review."""
import json
import re
from pathlib import Path

import pymupdf
from PIL import Image, ImageDraw

root = Path(__file__).resolve().parents[2]
report = root / 'report'
out = root / 'tmp/pdfs/report-vi'
out.mkdir(parents=True, exist_ok=True)
checks = []
for english in sorted((report / 'chapters').glob('*.tex')):
    vietnamese = report / 'vi/chapters' / english.name
    left, right = english.read_text(encoding='utf-8'), vietnamese.read_text(encoding='utf-8')
    counts = {}
    for command in ('chapter', 'section', 'subsection', 'caption', 'label', 'includegraphics', 'cite'):
        pattern = rf'\\{command}(?:\[[^\]]*\])?\{{'
        a, b = len(re.findall(pattern, left)), len(re.findall(pattern, right))
        assert a == b, (english.name, command, a, b)
        counts[command] = a
    for command in ('label', 'cite'):
        pattern = rf'\\{command}\{{([^}}]+)\}}'
        assert re.findall(pattern, left) == re.findall(pattern, right), (english.name, command)
    figures = r'\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}'
    assert re.findall(figures, left) == re.findall(figures, right)
    equations = r'\\begin\{(equation|align)\}(.*?)\\end\{\1\}'
    normalize = lambda text: re.sub(r'\s+', '', text)
    assert [(kind, normalize(text)) for kind, text in re.findall(equations, left, re.S)] == [
        (kind, normalize(text)) for kind, text in re.findall(equations, right, re.S)]
    if english.name.startswith('03'):
        assert re.findall(r'\\textbf\{D(\d+):', left) == re.findall(r'\\textbf\{D(\d+):', right)
    checks.append({'file': english.name, 'structure_matches': True, 'equations_match': True, 'counts': counts})

pdf = pymupdf.open(root / 'output/pdf/report-vi.pdf')
texts = [page.get_text() for page in pdf]
(out / 'extracted.txt').write_text('\n\n'.join(texts), encoding='utf-8')
for needle in ('0.868115', '0.712841', '0.000509', '183.981933', '227', '918', '19971'):
    assert needle in '\n'.join(texts), needle
assert '\ufffd' not in '\n'.join(texts)
geometry_issues = []
for i, page in enumerate(pdf):
    for word in page.get_text('words'):
        if word[0] < -1 or word[1] < -1 or word[2] > page.rect.width + 1 or word[3] > page.rect.height + 1:
            geometry_issues.append({'page': i + 1, 'word': word[4], 'bounds': word[:4]})
    page.get_pixmap(matrix=pymupdf.Matrix(1, 1), alpha=False).save(out / f'page-{i + 1:02}.png')

for first in range(0, len(pdf), 12):
    sheet = Image.new('RGB', (1200, 1260), 'white')
    draw = ImageDraw.Draw(sheet)
    for j in range(first, min(first + 12, len(pdf))):
        with Image.open(out / f'page-{j + 1:02}.png') as page_image:
            page_image.thumbnail((286, 385))
            x, y = ((j - first) % 4) * 300 + 7, ((j - first) // 4) * 420 + 25
            sheet.paste(page_image, (x, y))
            draw.text((x + 5, y - 18), f'Page {j + 1}', fill='black')
    sheet.save(out / f'contact-{first // 12 + 1}.png')

summary = {'pages': len(pdf), 'chapter_checks': checks, 'page_boundary_issues': geometry_issues,
           'page_text_lengths': [len(text) for text in texts],
           'sections_by_page': [{'page': i + 1, 'text': text[:160]} for i, text in enumerate(texts)]}
(out / 'qa.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps({'pages': len(pdf), 'structure_checks': len(checks), 'boundary_issues': geometry_issues,
                  'contact_sheets': (len(pdf) + 11) // 12}, ensure_ascii=False))
