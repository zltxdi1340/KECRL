"""Package and check a meeting copy and a manuscript-only TeX distribution."""
from pathlib import Path
import os
import re
import json
from collections import Counter
import shutil
from zipfile import ZipFile, ZIP_DEFLATED
from bs4 import BeautifulSoup

if not __debug__:
    raise RuntimeError('Checks must be enabled')
base = Path(__file__).resolve().parent
os.chdir(base)
proof = Path(os.environ['TMPDIR']) / 'paper-1227'
for name in ['main.tex','references.bib']:
    if (proof/name).read_bytes() != Path(name).read_bytes():
        raise ValueError(f'Stale typeset copy of {name}')
tex = Path('main.tex').read_text()
assert 'Anonymous Authors' in tex
assert all(t not in tex for t in ['/home/', '/data/', 'zl202621', 'QPlaceholder', '{{MOVEMENT}}', '{{START}}'])
assert tex.count(r'\begin{table}') == 7
assert tex.count(r'\begin{figure') == 7
figures = re.findall(r'\\includegraphics\[.*?\]\{(figures/[\w-]+\.pdf)\}', tex)
assert len(figures) == len(set(figures)) == 7
for name in figures+['main.pdf']:
    src=proof/name
    assert src.read_bytes().startswith(b'%PDF')
    shutil.copyfile(src,name)
log = (proof/'main.log').read_text()
assert not re.search(r'Overfull|Undefined control sequence|There were undefined|Missing character|multiply defined',log)
assert 'Warning--' not in (proof/'main.blg').read_text()
pages=(proof/'proof.txt').read_text().strip().split('\f')
assert len(pages)==16
assert 'Impact Statement' in pages[6] and 'AI Disclosure Statement' in pages[6]
assert 'A. Implementation' in pages[9]
assert set(re.findall(r'Figure (\d+)\.', ''.join(pages)))==set('1234567')
for key in ['manuscript', 'appendix']:
    a,b=[Path(f'{key}.{lang}.md').read_text().strip().split('\n\n') for lang in ['en','zh']]
    assert len(a)==len(b)
    for i,(x,y) in enumerate(zip(a,b)):
        # Table bodies, figure identities, decimal estimates and citations must agree.
        def signature(t):
            values=[re.findall(r'[−+\-]?\d+\.\d+',t),re.findall(r'references.md#r\d+',t),
                    re.findall(r'figures/[\w\-]+',t),re.findall(r'\$\$[\s\S]*?\$\$',t)]
            if t.startswith('|'):
                values.append(re.findall(r'[−+\-]?\d+(?:[.,]\d+)*', '\n'.join(t.splitlines()[2:])))
            return values
        assert signature(x)==signature(y),(key,i,signature(x),signature(y))
        expressions=lambda s:Counter(re.findall(r'\$\$[\s\S]+?\$\$|\$[^$\n]+?\$',s))
        assert expressions(x)==expressions(y), (key,i)
        assert '{{' not in x+y
slides=json.loads(Path('source/brief.json').read_text())
diagrams=[s['fig'] for s in slides if 'fig' in s]
assert set(diagrams)=={Path(f).stem for f in figures if not Path(f).name.startswith('05-')}
for name,qty in [('reader.html',14),('talk.html',len(diagrams))]:
    html=BeautifulSoup(Path(name).read_text(),'html.parser')
    assert len(html.select('img'))==qty
    assert all(t['src'].startswith('data:image/svg+xml;base64,') for t in html.select('img'))
    assert not html.select('script[src],link[href]')
    ids=[n['id'] for n in html.select('[id]')]
    assert len(ids)==len(set(ids))
    assert all(link['href'][1:] in ids for link in html.select('a[href^="#"]'))
    if name=='reader.html':
        assert len(html.select('table'))==14 and len(html.select('#references li'))==29
        print('Aligned blocks',len(html.select('.row')),'MathML expressions',len(html.select('math')))
    else:
        assert len(html.select('.slide'))==len(html.select('template'))==12
def pack(name,files,how):
    assert len(files)==len(set(files))
    with ZipFile(name,'w',compression=ZIP_DEFLATED,compresslevel=9) as z:
        for f in files: z.write(f)
        z.writestr('README.md',how)
    with ZipFile(name) as z:
        assert z.testzip() is None
        assert all(z.read(f)==Path(f).read_bytes() for f in files)
        print(name,'verified',len(z.namelist()),'members')
pack('learn-to-act-tex.zip',['main.tex','references.bib']+figures,
     """# Learn to Act, Act to Learn

This source bundle includes the English paper, appendix, bibliography and seven vector figures.
Use the [official ICML 2027 template](https://icml.cc/Conferences/2027/AuthorInstructions).
Unpack the files into the folder containing the official icml2027.sty, icml2027.bst and supporting style files.
Compile main.tex with latexmk -pdf main.tex or with pdfLaTeX, BibTeX and two more pdfLaTeX passes.
The style files and all experimental records are excluded from this bundle.
""")
docs=['talk.html','reader.html','advisor.zh.md','manuscript.en.md','manuscript.zh.md',
      'appendix.en.md','appendix.zh.md','references.md','references.bib','main.pdf']
graphics=[f.as_posix() for f in sorted(Path('figures').iterdir()) if f.suffix in ['.png','.svg']]
assert len(graphics)==28
for filename in docs:
    if not filename.endswith('.md'): continue
    for path in re.findall(r'\]\(([^)]+)\)',Path(filename).read_text()):
        if path.startswith('https://'):continue
        assert path.split('#')[0] in docs+graphics,(filename,path)
pack('learn-to-act-meeting.zip',docs+graphics,
    """# 学会行动，在行动中求知

解压后用浏览器打开 talk.html 投屏。左右键切换幻灯片，N 键显示或隐藏讲稿。
第 10 页展示自然观察与后续选择的关系。逐页讲稿、实验矩阵、画图说明和参考论文原图链接见 advisor.zh.md。
用 reader.html 离线对读中英文论文及附录，main.pdf 为英文双栏校样。文献原文需联网打开。
figures 文件夹包含中英两套图。正文用图 1 至图 4，附录用图 5 至图 7。
内部讨论稿，2026 年 12 月 27 日。
""")
