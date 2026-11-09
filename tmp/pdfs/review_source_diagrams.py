from pathlib import Path

import pymupdf

root = Path(__file__).resolve().parents[2]
out = root / 'tmp/pdfs/source-diagrams'
out.mkdir(parents=True, exist_ok=True)
for path in sorted((root / 'report/figures/diagrams').glob('*.pdf')):
    with pymupdf.open(path) as document:
        page = document[0]
        print(path.name)
        print(page.get_text())
        scale = min(1500 / page.rect.width, 1100 / page.rect.height)
        page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False).save(out / (path.stem + '.png'))
