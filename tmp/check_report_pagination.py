from pathlib import Path
import json
import pymupdf

root=Path(__file__).resolve().parents[1]
doc=pymupdf.open(root/'output/pdf/report-vi.pdf')
records=[]
out=root/'tmp/pdfs/pagination'
out.mkdir(parents=True,exist_ok=True)
for index,page in enumerate(doc):
    footer=[word for word in page.get_text('words')
            if word[1]>page.rect.height-65 and word[4].isdigit()]
    expected=[] if index==0 else [str(index)]
    assert [word[4] for word in footer]==expected,(index+1,footer,expected)
    if footer:
        center=(footer[0][0]+footer[0][2])/2
        assert abs(center-page.rect.width/2)<15,(index+1,center)
    records.append({'pdf_page':index+1,'printed_page':None if not footer else footer[0][4]})
    if index in (0,1,9,10,11,len(doc)-1):
        page.get_pixmap(matrix=pymupdf.Matrix(1,1)).save(out/f'page-{index+1}.png')
result={'pages':len(doc),'numbered_pages':len(doc)-1,'cover_unnumbered':True,
        'all_remaining_pages_numbered_sequentially':True,'pages_checked':records}
(root/'report/evidence/archive/report-review/pagination-checks.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print(f'Checked all {len(doc)} pages: cover unnumbered; pages 1–{len(doc)-1} sequential and centered.')
