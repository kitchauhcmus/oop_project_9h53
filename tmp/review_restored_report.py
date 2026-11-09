import hashlib
import json
import re
from pathlib import Path
import pymupdf
from PIL import Image, ImageDraw

root = Path(__file__).resolve().parents[1]
report = root/'report'
data = json.loads((report/'evidence/benchmark-legacy.json').read_text(encoding='utf-8'))
rows = (report/'evidence/results.tex').read_text(encoding='utf-8')
scores = re.findall(r'^(RecSys|Cornac) & ([^&]+) & ([0-9.]+) & ([0-9.]+) & ([0-9.]+)',rows,re.M)
times = re.findall(r'^(RecSys|Cornac) & ([^&]+) & ([0-9.]+) & ([0-9.]+)\\\\',rows,re.M)
assert len(scores)==len(times)==len(data['results'])==6
for index, record in enumerate(data['results']):
    for values,keys in [(scores[index][2:],('AUC','NDCG@10','Recall@10')),(times[index][2:],('Train (s)','Test (s)'))]:
        assert list(values)==[f"{record['metrics'][k]:.6f}" for k in keys]
info = (report/'evidence/benchmark-info.tex').read_text(encoding='utf-8')
comparison_block = rows.split('\\newcommand{\\BenchmarkModelComparisonRows}{%',1)[1].split('\n}',1)[0]
comparison_rows = [line.split(' & ')[1:] for line in comparison_block.strip().splitlines()]
for values, key in zip(comparison_rows, ('AUC','NDCG@10','Recall@10','Train (s)','Test (s)')):
    actual = [value.rstrip('\\') for value in values]
    expected = [f"{data['results'][index]['metrics'][key]:.6f}" for index in (1,4,2,5)]
    assert actual == expected, (key,actual,expected)
definitions=set(re.findall(r'\\newcommand\{\\([A-Za-z]+)\}',rows+info))
for index,name in [(1,'NativeKNN'),(4,'CornacKNN'),(2,'NativeMF'),(5,'CornacMF')]:
    for suffix,pairs in [('Metrics',[('AUC','AUC'),('NDCG','NDCG@10'),('Recall','Recall@10')]),
                         ('Time',[('Train','Train (s)'),('Test','Test (s)')])]:
        expected=' '.join(f"({label},{data['results'][index]['metrics'][key]:.9f})" for label,key in pairs)
        assert '\\newcommand{\\Comparison'+name+suffix+'}{'+expected+'}' in rows
for source in list((report/'vi').rglob('*.tex'))+list((report/'chapters').glob('*.tex')):
    used=set(re.findall(r'\\(Benchmark[A-Za-z]+)',source.read_text(encoding='utf-8')))
    assert used<=definitions,(str(source),used-definitions)
log = (root/'tmp/latex-vi/pdflatex-pass3.txt').read_text(encoding='utf-8',errors='replace')
assert not re.search(r'undefined|Overfull|Underfull|Missing character|^!',log,re.M)
pdfpath=root/'output/pdf/report-vi.pdf'
doc=pymupdf.open(pdfpath)
texts=[p.get_text() for p in doc]
text='\n'.join(texts)
assert '\ufffd' not in text
for record in data['results']:
    for key in ('AUC','NDCG@10','Recall@10','Train (s)','Test (s)'):
        assert f"{record['metrics'][key]:.6f}" in text, (record['model'],key)
for chapter in range(1,7):
    assert f'CHƯƠNG {chapter}' in text or f'Chương {chapter}' in text
qa=root/'tmp/pdfs/restored-report'
qa.mkdir(parents=True,exist_ok=True)
thumbs=[]
selected=[]
for number,page in enumerate(doc,1):
    pix=page.get_pixmap(matrix=pymupdf.Matrix(.4,.4),alpha=False)
    thumb=Image.frombytes('RGB',[pix.width,pix.height],pix.samples)
    thumbs.append((number,thumb))
    if all(v in texts[number-1] for v in ['183.981933','0.712841']):
        page.get_pixmap(matrix=pymupdf.Matrix(1.3,1.3)).save(qa/f'results-{number}.png')
        selected.append(number)
    if 'MF (hai hệ thống)' in texts[number-1]:
        page.get_pixmap(matrix=pymupdf.Matrix(1.3,1.3)).save(qa/f'configuration-{number}.png')
    if 'Tiêu chí' in texts[number-1] and '183.981933' in texts[number-1]:
        page.get_pixmap(matrix=pymupdf.Matrix(1.3,1.3)).save(qa/'comparison.png')
    if 'So sánh AUC' in texts[number-1] or 'Trục thời gian dùng' in texts[number-1]:
        page.get_pixmap(matrix=pymupdf.Matrix(1.3,1.3)).save(qa/f'chart-{number}.png')
    if 'BaseRecommender.fit' in texts[number-1]:
        page.get_pixmap(matrix=pymupdf.Matrix(1.3,1.3)).save(qa/'terminology-table.png')
for offset in range(0,len(thumbs),12):
    batch=thumbs[offset:offset+12]
    sheet=Image.new('RGB',(1000,4*370),'#dddddd')
    draw=ImageDraw.Draw(sheet)
    for index,(number,thumb) in enumerate(batch):
        x=(index%4)*250;y=(index//4)*370
        sheet.paste(thumb,(x,y+20));draw.text((x+8,y+3),str(number),fill='black')
    sheet.save(qa/f'contact-{offset//12+1}.png')
checks={'selected_benchmark':'2026-11-04','score_values_checked':18,'timing_values_checked':12,'pages':len(doc),'undefined_references':False,'layout_warnings':False,'benchmark_result_pages':selected,'pdf_sha256':hashlib.sha256(pdfpath.read_bytes()).hexdigest(),'latest_benchmark_preserved':'2026-11-08','appendix_in_pdf':False,'appendix_note':'The appendix is commented out in main-vi.tex; references now point to the accompanying source file.'}
main_source = '\n'.join(line.split('%',1)[0] for line in (report/'main-vi.tex').read_text(encoding='utf-8').splitlines())
checks['appendix_in_pdf'] = r'\input{vi/appendices/benchmark}' in main_source
checks['appendix_note'] = 'The appendix is disabled in main-vi.tex and retained as a separate source file.' if not checks['appendix_in_pdf'] else 'The benchmark appendix is included.'
checks['chart_values_checked']=20
checks['comparison_table_values_checked']=20
(report/'evidence/archive/report-review/restored-report-checks.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
manifest_path=report/'evidence/manifest.json'
manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
manifest['current_vietnamese_pdf']={'path':'output/pdf/report-vi.pdf',**checks}
manifest['report_selected_benchmark']={'date':'2026-11-04','json':'report/evidence/benchmark-legacy.json','latest_benchmark_not_overwritten':True}
manifest_path.write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps(checks,indent=2))
