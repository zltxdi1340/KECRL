"""Build the two readers and an anonymous ICML source from paired Markdown."""
import base64
import json
import os
from pathlib import Path
import re
import subprocess
from bs4 import BeautifulSoup

BASE=Path(__file__).resolve().parent
os.chdir(BASE)
D=json.loads(Path('source/plots.json').read_text())
def run(cmd,text=None):
    p=subprocess.run(cmd,input=text,capture_output=True,text=True,check=True)
    if p.stderr: raise ValueError(p.stderr)
    return p.stdout.strip()
refs=json.loads(run(['pandoc','-f','bibtex','-t','csljson','references.bib']))
order={v['id']:i+1 for i,v in enumerate(refs)}
assert len(refs)==len(order)==29
reference=['# 参考文献 · References']
for k,v in enumerate(refs,1):
    people=', '.join((a.get('given','')+' '+a.get('family','')).strip() for a in v['author'])
    href=v.get('URL','https://doi.org/'+v.get('DOI',''))
    assert href.startswith('https://') and href!='https://doi.org/'
    year=v['issued']['date-parts'][0][0]
    venue=v.get('container-title','')
    reference.append(f'<a id="r{k}"></a>\n\n{k}. {people} ({year}). [{v["title"]}]({href}). *{venue}*.')
bibliography='\n\n'.join(reference)+'\n'
Path('references.md').write_text(bibliography)

def table(header,rows):
    def line(x):return '| '+' | '.join(x)+' |'
    return '\n'.join([line(header),line(['---']+['---:']*(len(header)-1)),*[line(r) for r in rows]])
def expand(raw,lang):
    z=lang=='zh'
    en=['Revised controller (v30)','Earlier controller (v29)','Earlier probe, basic actions','Counts, basic actions',
        'Counts, earlier skill rule','Local expected error reduction','Information mixture','One practice trial',
        'Local budget allocation','Learning progress','Counts, random practice','Practice whenever possible',
        'Revised probe only','Revised practice only','New probe, basic actions']
    mt=table(['对照','面积','改善与 95% 区间','Holm p','通过'] if z else ['Policy','Area','Difference and 95% interval','Holm p','Pass'],
       [[r[0] if z else en[i],r[1],r[2] if i else ('参照' if z else 'Reference'),r[5],r[6] if z else ['—','No','Yes'][['—','否','是'].index(r[6])]]
        for i,r in enumerate(D['movement'])])
    labels=['初始','一阶，一项来源','一阶，两项来源','一阶，三项来源','普通联合','手写方向'] if z else ['Initial','FO, one source','FO, two sources','FO, three sources','Pooled','Bearing rule']
    cells=[]
    for name,k in zip(labels,['sharedK','v1_common','v2_common','v3_common','pool_common','handK']):
        c,a,b,u,v=D['acq'][k]
        cells.append([name,f'{c:.2f}',str(u),str(v),f'{a:.2%}',f'{b:.2%}'])
    st=table(['初始化','截断步数','练前通过','至少一次','练前测试','末次测试'] if z else ['Initializer','Capped steps','Immediate','Ever','Initial test','Final test'],cells)
    return raw.replace('{{MOVEMENT}}',mt).replace('{{START}}',st)
def source(k,l):
    return expand(Path(f'source/{k}.{l}.md').read_text(),l)
def cite(m):
    keys=re.findall('@(\\w+)',m[0])
    return '['+', '.join(f'[{order[k]}](references.md#r{order[k]})' for k in keys)+']'
def normal(s):
    return re.sub(r'\[@[^\]]+\]',cite,s)
def md2html(s):
    return run(['pandoc','--from=markdown+tex_math_dollars-implicit_figures-citations',
                '--to=html5','--mathml','--wrap=none'],s)
def embed(s):
    html=BeautifulSoup(md2html(s),'html.parser')
    for a in html.find_all('a',href=True):
        a['href']=a['href'].replace('references.md#','#')
    for t in html.find_all(['h1','h2','h3']): t.attrs.pop('id',None)
    for img in html.find_all('img'):
        f=Path(img['src']).with_suffix('.svg')
        img['src']='data:image/svg+xml;base64,'+base64.b64encode(f.read_bytes()).decode()
        tag=img.parent
        cap=html.new_tag('figcaption')
        cap.string=img['alt']
        tag.name='figure'
        tag.append(cap)
    for tab in html.find_all('table'):
        tab.wrap(html.new_tag('div',attrs={'class':'scroll'}))
    return str(html)

def tex_table(s,number):
    rows=[r[1:-1].strip().split(' | ') for r in s.strip().splitlines()]
    del rows[1]
    captions=[
        'Selected policies in the frozen movement study. Areas are normalized over 4,200 steps.',
        'All movement comparisons. Differences are comparator minus revised area. The last three are ablations.',
        'Costs of exploration. Common histories are counted once per stream.',
        'The five family interventions on the same 40 streams. Coverage counts mineral and equipment conditions.',
        'Native action sets. Each entry lists calls off, all calls and material memory.',
        'Common target records on 48 sequences. Immediate and ever are counts out of 48.',
        'Advice from native exploration relative to no advice. Intervals resample both donors and recipients.']
    def esc(x):
        return x.replace('%',r'\%').replace('−','$-$').replace('—','---')
    f='table' if number==0 else 'table'
    out=[r'\begin{'+f+'}[!ht]',r'\centering\small',r'\caption{'+captions[number]+'}',
         r'\begin{tabular}{@{}l'+'r'*(len(rows[0])-1)+'@{}}',r'\toprule']
    for i,row in enumerate(rows):
        assert len(row)==len(rows[0]),row
        if i==13 and number==1:out.append(r'\midrule')
        out.append(' & '.join(esc(z) for z in row)+r'\\')
        if not i:out.append(r'\midrule')
    return '\n'.join(out+[r'\bottomrule',r'\end{tabular}',r'\end{'+f+'}'])
def texbody(md,appendix=False):
    chunks=[]
    replacements={}
    for t in md.strip().split('\n\n'):
        if t.startswith('|'):
            n=texbody.number
            texbody.number+=1
            replace=tex_table(t,n)
        elif t.startswith('!['):
            m=re.fullmatch(r'!\[Figure (\d+)\. (.+)\]\(figures/([\w\-]+)\.en\.png\)',t)
            num,cap,basename=m.groups()
            cap=cap.replace('%','\\%')
            env='figure' if appendix else 'figure*'
            width='0.91' if appendix else '1.0'
            replace='\n'.join([r'\begin{'+env+'}['+('!ht' if appendix else '!t')+']',r'\centering',
                r'\includegraphics[width='+width+r'\linewidth]{figures/'+basename+'.pdf}',
                r'\caption{'+cap+'}',r'\label{fig:'+num+'}',r'\end{'+env+'}'])
        elif t.startswith('##'):
            sect='subsection' if t.startswith('###') else 'section'
            t=re.sub('^#+ ','',t)
            name=re.sub(r'^(?:\d+|[A-E])(?:\.\d+)? ','',t)
            if name in ('AI Disclosure Statement','Impact Statement'):
                sect+='*'
            replace='\\'+sect+'{'+name+'}'
        else:
            chunks.append(t)
            continue
        key='QPlaceholder'+str(len(replacements))+'Z'
        replacements[key]=replace
        chunks.append(key)
    raw=run(['pandoc','-f','markdown+tex_math_dollars','-t','latex','--natbib','--wrap=none'],
            '\n\n'.join(chunks))
    for key,value in replacements.items():
        assert key in raw,key
        raw=raw.replace(key,value)
    return raw
texbody.number=0

def build_tex():
    main=source('main','en')
    title,_,abstract,body=main.split('\n\n',3)
    pre=r"""\documentclass{article}
\usepackage{microtype,graphicx,booktabs,hyperref}
\newcommand{\theHalgorithm}{\arabic{algorithm}}
\usepackage{icml2027}
\usepackage{amsmath,amssymb}
\DeclareUnicodeCharacter{2212}{\ensuremath{-}}
\providecommand{\tightlist}{\setlength{\itemsep}{0pt}\setlength{\parskip}{0pt}}
\icmltitlerunning{Learn to Act, Act to Learn}
\begin{document}
\twocolumn[
\icmltitle{TITLE}
\begin{icmlauthorlist}
\icmlauthor{Anonymous Authors}{anon}
\end{icmlauthorlist}
\icmlaffiliation{anon}{Anonymous Institution}
\icmlcorrespondingauthor{Anonymous Author}{anon.email@domain.com}
\icmlkeywords{skill learning, exploration, continual learning, knowledge transfer}
\vskip 0.3in
]
\printAffiliationsAndNotice{}
\begin{abstract}
ABSTRACT
\end{abstract}
""".replace('TITLE',title[2:].replace('Learn: Connecting',r'Learn:\texorpdfstring{\\}{ }Connecting')).replace('ABSTRACT',abstract)
    mid=r"""
\bibliography{references}
\bibliographystyle{icml2027}
\clearpage
\appendix
\onecolumn
"""
    # Place full-width floats slightly before the paragraph that discusses them.
    for num,before in [(2,"## 4 What"),(3,"### 5.2"),(4,"### 5.4")]:
        block=next(t for t in body.split("\n\n") if t.startswith(f"![Figure {num}."))
        body=body.replace(block+"\n\n","").replace(before,block+"\n\n"+before)
    article=texbody(body)
    tail=texbody(source('appendix','en').split('\n\n',1)[1],True)
    Path('main.tex').write_text(pre+article+mid+tail+'\n\\end{document}\n')
    assert texbody.number==7

def build_md():
    names={
        'zh':['移动实验的六项策略。误差面积按 4,200 步归一化。','移动实验全部比较。正值有利于修订版，末三行为消融。','探索交互数。每条流共同前段计费一次。','同一批 40 条流中的五种干预。覆盖按矿物与装备条件计算。','原生动作复核。依次为全关、全开和材料记忆。','48 条序列均有相同目标记录。两项通过人数以 48 为分母。','相对无建议的截断步数节省。同时重抽供体和接收者。'],
        'en':['Selected movement policies. Areas are normalized over 4,200 steps.','All movement comparisons. Positive differences favor the revision. The final three rows are ablations.','Exploration costs. Common histories are counted once per stream.','Five interventions on the same 40 streams. Coverage counts mineral and equipment conditions.','Native actions. Each entry lists calls off, all calls and material memory.','Common target records on 48 sequences. Immediate and ever are counts out of 48.','Savings relative to no advice. Intervals resample both donors and recipients.']}
    for lang in ['en','zh']:
        n=0
        for k,name in [('main','manuscript'),('appendix','appendix')]:
            text=[]
            for block in source(k,lang).split('\n\n'):
                if block.startswith('|'):
                    label=f'表 {n+1}　' if lang=='zh' else f'Table {n+1}. '
                    text.append('**'+label.strip()+'** '+names[lang][n])
                    n+=1
                text.append(block)
            Path(f'{name}.{lang}.md').write_text(normal('\n\n'.join(text)))
        assert n==7
    alltext=' '.join(source(k,'en') for k in ['main','appendix'])
    assert set(re.findall(r'@(\w+)',alltext))==set(order)
if __name__=='__main__':
    build_md()
    build_tex()
