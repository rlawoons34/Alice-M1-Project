"""Render the reviewed Korean Markdown sources with editable Word text/tables."""
from pathlib import Path
import sys,re,zipfile,io
from lxml import etree as ET
from docx import Document
from docx.shared import Pt,Inches,RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.opc.constants import RELATIONSHIP_TYPE as RT
base=Path(sys.argv[1])
def node(tag,**attrs):
    t=OxmlElement('w:'+tag)
    for k,v in attrs.items():t.set(qn('w:'+k),str(v))
    return t
def style(r,sz=11.5,bold=False,col='172F44'):
    r.font.name='Times New Roman';r.font.size=Pt(sz);r.font.bold=bold;r.font.color.rgb=RGBColor.from_string(col)
    fonts=r._element.get_or_add_rPr().rFonts;fonts.set(qn('w:eastAsia'),'맑은 고딕')
    return r
def link(p,url):
    a=OxmlElement('w:hyperlink');a.set(qn('r:id'),p.part.relate_to(url,RT.HYPERLINK,is_external=True))
    r=style(p.add_run(url),9,False,'006B71');a.append(r._r);p._p.append(a)
def native_notes(doc,out,notes):
    buf=io.BytesIO();doc.save(buf)
    with zipfile.ZipFile(buf) as z: contents={k:z.read(k) for k in z.namelist()}
    if notes:
        ns='http://schemas.openxmlformats.org/wordprocessingml/2006/main'
        fn=ET.Element(qn('w:footnotes'),nsmap={'w':ns})
        for n,k in [(-1,'separator'),(0,'continuationSeparator')]:
            e=node('footnote',id=n,type=k);p=node('p');r=node('r');r.append(node(k));p.append(r);e.append(p);fn.append(e)
        for i,txt in enumerate(notes,1):
            e=node('footnote',id=i);p=node('p');pr=node('pPr');pr.append(node('spacing',after=0,line=230,lineRule='auto'));p.append(pr)
            for j in (0,1):
                r=node('r');rp=node('rPr');rp.append(node('rFonts',ascii='Times New Roman',eastAsia='맑은 고딕'));rp.append(node('sz',val=18));r.append(rp)
                if j==0:r.append(node('footnoteRef'))
                else:
                    t=node('t');t.set('{http://www.w3.org/XML/1998/namespace}space','preserve');t.text='  '+txt;r.append(t)
                p.append(r)
            e.append(p);fn.append(e)
        rel=ET.fromstring(contents['word/_rels/document.xml.rels']);ct=ET.fromstring(contents['[Content_Types].xml'])
        ET.SubElement(rel,'{'+rel.nsmap[None]+'}Relationship',Id='rSimNotes',Type=RT.FOOTNOTES,Target='footnotes.xml')
        ET.SubElement(ct,'{'+ct.nsmap[None]+'}Override',PartName='/word/footnotes.xml',ContentType='application/vnd.openxmlformats-officedocument.wordprocessingml.footnotes+xml')
        for k,v in [('word/footnotes.xml',fn),('word/_rels/document.xml.rels',rel),('[Content_Types].xml',ct)]:
            contents[k]=ET.tostring(v,encoding='utf-8',xml_declaration=True,standalone=True)
    with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as z:
        for k,v in contents.items(): z.writestr(k,v)
def build(name):
    d=Document(); sec=d.sections[0]
    sec.page_width=Inches(8.5);sec.page_height=Inches(11.7)
    sec.left_margin=sec.right_margin=Inches(.88);sec.top_margin=Inches(.86);sec.bottom_margin=Inches(.86)
    sec.header_distance=sec.footer_distance=Inches(.44)
    h=sec.header.paragraphs[0]
    style(h.add_run('ALICE M1     /     SIMULATION                                      '+('TEAM BRIEF' if name=='brief' else 'RESEARCH     64')),9,True,'007579')
    foot=sec.footer.paragraphs[0];foot.alignment=1
    fld=node('fldSimple',instr='PAGE');foot._p.append(fld)
    for k in ['Normal','Title','Heading 1','Heading 2']:
        st=d.styles[k];st.font.name='Times New Roman'
        st._element.get_or_add_rPr().rFonts.set(qn('w:eastAsia'),'맑은 고딕')
        st.font.size=Pt(11.5);st.paragraph_format.space_after=Pt(6);st.paragraph_format.line_spacing=1.12
        for bdr in st.element.xpath('./w:pPr/w:pBdr/w:bottom'):bdr.set(qn('w:val'),'nil')
    refs=['P. Parpart, M. Jones, B. C. Love. Cognitive Psychology 102 (2018), §3. 계수의 방향과 크기를 구분했다.',
          'W. Duivesteijn, A. Feelders. ECML PKDD (2008), 301–316. 이 연구에서는 원래 라벨을 유지한다.',
          'A. Jain, K. Nandakumar, A. Ross. Pattern Recognition 38 (2005), 2270–2285. 사후 해석용 문헌이다.',
          'X. Tong, Y. Feng, J. J. Li. Science Advances 4 (2018), eaao1659. 독립 보정 표본 가정에 주의한다.',
          'G. C. Cawley, N. L. C. Talbot. JMLR 11 (2010), 2079–2107. 후보 선택 과정도 검증해야 한다.']
    lines=(base/(name+'.md')).read_text(encoding='utf8').splitlines()
    page=0;i=0;after_fig=False
    while i<len(lines):
        line=lines[i].strip();i+=1
        if not line:continue
        if line.startswith('# '):
            page+=1;p=d.add_paragraph(style='Heading 1')
            p.paragraph_format.page_break_before=page>1;p.paragraph_format.space_before=Pt(0);p.paragraph_format.space_after=Pt(13)
            style(p.add_run(line[2:]),18 if page==1 else 16,True);continue
        if line.startswith('## '):
            p=d.add_paragraph(style='Heading 2');p.paragraph_format.space_before=Pt(7)
            style(p.add_run(line[3:]),13,True,'006A6D');continue
        if line[0]=='|':
            rows=[line[1:-1].split('|')]
            while i<len(lines) and lines[i].startswith('|'):
                if not lines[i].startswith('|---'):rows.append(lines[i][1:-1].split('|'))
                i+=1
            nc=len(rows[0]);t=d.add_table(rows=0,cols=nc);t.autofit=False
            w={2:[.32,.68],3:[.31,.40,.29],4:[.34,.24,.24,.18],6:[.25,.15,.15,.15,.15,.15],5:[.27,.19,.19,.19,.16],7:[.16,.16,.14,.13,.13,.13,.15]}[nc]
            for col,wi in zip(t.columns,w):col.width=Inches(6.7*wi)
            for ir,row in enumerate(rows):
                tr=t.add_row();tr._tr.get_or_add_trPr().append(node('cantSplit'))
                if not ir:tr._tr.get_or_add_trPr().append(node('tblHeader'))
                for j,(txt,c) in enumerate(zip(row,tr.cells)):
                    c.width=Inches(6.7*w[j]);c._tc.get_or_add_tcPr().append(node('shd',fill='193D54' if not ir else ('EAF3F4' if ir%2 else 'F5F8FA')))
                    p=c.paragraphs[0];p.paragraph_format.space_after=Pt(3);p.paragraph_format.space_before=Pt(3);p.paragraph_format.line_spacing=1.04
                    p.alignment=0 if j==0 or nc==2 or (nc==3 and j==1) else 2
                    style(p.add_run(txt),9 if nc>=6 else 10.3,ir==0,'FFFFFF' if ir==0 else '163348')
            continue
        if line.startswith('!['):
            path=line.split('](')[1][:-1];p=d.add_paragraph();p.alignment=1
            p.paragraph_format.keep_with_next=True;p.paragraph_format.line_spacing=1;p.paragraph_format.space_after=Pt(3)
            p.add_run().add_picture(str(base/path),width=Inches(5.8 if path.endswith('early.png') else 6.56))
            after_fig=True;continue
        p=d.add_paragraph()
        if line.startswith('[') and ' https://' in line:
            title,url=line.split(' https://');style(p.add_run(title+' '),10);link(p,'https://'+url);continue
        meta=line.startswith('ALICE M1')
        for seg in re.split(r'(\[\d\])',line):
            if re.fullmatch(r'\[\d\]',seg):
                r=p.add_run();r.font.superscript=True;r._r.append(node('footnoteReference',id=seg[1]))
            elif seg:style(p.add_run(seg),10 if meta else 10.4 if after_fig else 11.5,meta,'436179' if after_fig or meta else '142F44')
        after_fig=False
    d.core_properties.title=lines[0][2:];d.core_properties.author='ALICE M1 simulation study'
    native_notes(d,base/(name+'.docx'),refs if name=='report' else [])
    print(name,page)
for name in ['report','brief']:build(name)
