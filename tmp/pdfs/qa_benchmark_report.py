"""Validate the replacement benchmark tables and render affected PDF pages."""
import hashlib
import json
import re
import shutil
from pathlib import Path

import pymupdf
from PIL import Image, ImageDraw

root = Path(__file__).resolve().parents[2]
report = root / 'report'
data = json.loads((report / 'evidence/benchmark.json').read_text(encoding='utf-8'))
archive = root / data['artifact_directory']
assert data['checks']['all_models_same_score_evaluators_equal']
assert data['source_unchanged_during_run']
assert len(data['results']) == 6
for name, info in data['source_manifest'].items():
    snapshot = archive / info['snapshot']
    assert hashlib.sha256(snapshot.read_bytes()).hexdigest() == info['sha256'], name
    if name.startswith('recsys/'):
        assert hashlib.sha256((root / name).read_bytes()).hexdigest() == info['sha256'], name

rows = (report / 'evidence/results.tex').read_text(encoding='utf-8')
matches = re.findall(r'^(RecSys|Cornac) & ([^&]+) & ([0-9.]+) & ([0-9.]+) & ([0-9.]+)', rows, re.M)
assert len(matches) == 6
for row, record in zip(matches, data['results']):
    assert row[0] == record['system']
    for value, key in zip(row[2:], ('AUC', 'NDCG@10', 'Recall@10')):
        assert value == f"{record['metrics'][key]:.6f}", (row, key)
times = re.findall(r'^(RecSys|Cornac) & ([^&]+) & ([0-9.]+) & ([0-9.]+)\\\\', rows, re.M)
assert len(times) == 6
for row, record in zip(times, data['results']):
    for value, key in zip(row[2:], ('Train (s)', 'Test (s)')):
        assert value == f"{record['metrics'][key]:.6f}"
info_tex = (report / 'evidence/benchmark-info.tex').read_text(encoding='utf-8')
definitions = set(re.findall(r'\\newcommand\{\\([A-Za-z]+)\}', rows + info_tex))
for source in list((report / 'vi').rglob('*.tex')) + list((report / 'chapters').glob('*.tex')):
    used = set(re.findall(r'\\(Benchmark[A-Za-z]+)', source.read_text(encoding='utf-8')))
    assert used <= definitions, (source, used - definitions)

document = pymupdf.open(root / 'output/pdf/report-vi.pdf')
all_text = '\n'.join(page.get_text() for page in document)
for record in data['results']:
    for key in ('AUC', 'NDCG@10', 'Recall@10', 'Train (s)', 'Test (s)'):
        assert f"{record['metrics'][key]:.6f}" in all_text, (record['model'], key)
assert '\ufffd' not in all_text
toc = (root / 'tmp/latex-vi/report-vi.toc').read_text(encoding='utf-8')
start = int(re.search(r'\{(\d+)\}\{chapter\.4\}', toc).group(1))
out = root / 'tmp/pdfs/benchmark-report'
out.mkdir(parents=True, exist_ok=True)
(out / 'extracted.txt').write_text(all_text, encoding='utf-8')
issues = []
for i, page in enumerate(document):
    for word in page.get_text('words'):
        if word[0] < -1 or word[1] < -1 or word[2] > page.rect.width + 1 or word[3] > page.rect.height + 1:
            issues.append({'page': i + 1, 'word': word[4]})
    if i >= start:
        page.get_pixmap(matrix=pymupdf.Matrix(1, 1), alpha=False).save(out / f'page-{i + 1:02}.png')
for first in range(start, len(document), 8):
    sheet = Image.new('RGB', (1200, 840), 'white')
    draw = ImageDraw.Draw(sheet)
    for i in range(first, min(first + 8, len(document))):
        with Image.open(out / f'page-{i + 1:02}.png') as rendered:
            rendered.thumbnail((286, 385))
            x, y = ((i - first) % 4) * 300 + 7, ((i - first) // 4) * 420 + 25
            sheet.paste(rendered, (x, y))
            draw.text((x + 5, y - 18), f'Page {i + 1}', fill='black')
    sheet.save(out / f'contact-{(first - start) // 8 + 1}.png')
summary = {'pages': len(document), 'rendered_pages': [start + 1, len(document)],
           'metric_values_checked': 18, 'time_values_checked': 12,
           'source_snapshots_verified': len(data['source_manifest']), 'boundary_issues': issues}
(out / 'qa.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
assert not issues, issues
pdf_path = root / 'output/pdf/report-vi.pdf'
summary['pdf_sha256'] = hashlib.sha256(pdf_path.read_bytes()).hexdigest()
summary['benchmark_run_timestamp'] = data['run_timestamp']
(report / 'evidence/archive/report-review/benchmark-report-checks.json').write_text(
    json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
shutil.copy2(pdf_path, archive / 'report-vi.pdf')
shutil.copy2(report / 'evidence/archive/report-review/benchmark-report-checks.json', archive / 'report-generation/report-checks.json')
document_sources = [report / 'main-vi.tex', report / 'reportDoCS2025.cls',
                    report / 'evidence/results.tex', report / 'evidence/benchmark-info.tex']
document_sources += list((report / 'vi').rglob('*.tex')) + list((report / 'vi').glob('*.bib'))
document_sources += list((report / 'figures/diagrams').glob('*.pdf'))
document_sources += [p for p in (report / 'logos').glob('*') if p.is_file()]
document_manifest = {}
for path in document_sources:
    relative = path.relative_to(report)
    target = archive / 'report-generation/document-source' / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, target)
    document_manifest[relative.as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
(archive / 'report-generation/document-source-manifest.json').write_text(
    json.dumps(document_manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
for name in ('pdflatex-pass3.txt', 'report-vi.blg'):
    shutil.copy2(root / 'tmp/latex-vi' / name, archive / 'report-generation' / name)
manifest_path = report / 'evidence/manifest.json'
manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
manifest['current_vietnamese_pdf'] = {'path': 'output/pdf/report-vi.pdf', 'pages': len(document),
                                     'sha256': summary['pdf_sha256'], 'benchmark_run_timestamp': data['run_timestamp'],
                                     'appendix': 'report/vi/appendices/benchmark.tex'}
manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
print(json.dumps(summary, ensure_ascii=False))
