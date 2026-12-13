"""After Word export and visual review, run with a Python environment containing PyMuPDF."""
from pathlib import Path
import hashlib,zipfile,sys,json,re
import pymupdf as pdf
from xml.etree import ElementTree as X
r=Path(sys.argv[1]); stats={}
for name,n in [('report',24),('brief',2)]:
    src=(r/(name+'.md')).read_text(encoding='utf-8-sig')
    titles=re.findall(r'^# (.*)$',src,re.M);assert len(titles)==n
    with zipfile.ZipFile(r/(name+'.docx')) as z:
        assert z.testzip() is None
        xml=X.fromstring(z.read('word/document.xml'))
        nfig=len(xml.findall('.//{*}drawing'))
        assert nfig==src.count('![')
        assert len(xml.findall('.//{*}footnoteReference'))==(5 if name=='report' else 0)
        tables=len(xml.findall('.//{*}tbl'))
    with pdf.open(r/(name+'.pdf')) as doc:
        assert n==len(doc)
        for i,page in enumerate(doc):
            s=page.get_text()
            assert len(s)>400 and all(c not in s for c in ['\ufffd','□']) and re.sub(r'\s','',titles[i]) in re.sub(r'\s','',s),(name,i,titles[i],s[:130])
            assert all(b[0]>0 and b[1]>0 and b[2]<page.rect.width and b[3]<page.rect.height for b in page.get_text('blocks'))
        stats[name]=dict(pages=n,figures=nfig,tables=tables,external_links=sum(len(p.get_links()) for p in doc))
for f in r.glob('scatter/*/*.pdf'):
    with pdf.open(f) as doc:
        assert len(doc)==(1 if 'labels' in f.name else 24)
        for p in doc:
            assert '43' in p.get_text().replace(' ','')
            p.get_pixmap(matrix=pdf.Matrix(.65,.65))
        stats[f.name]=len(doc)
(r/'render_check.json').write_text(json.dumps(stats,indent=2),encoding='utf8')
print(stats)
