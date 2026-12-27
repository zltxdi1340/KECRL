"""Standalone bilingual, math-enabled reader plus an offline presentation."""
import base64
from html import escape
import re
from pathlib import Path

from publish import embed, bibliography

style="""
:root{--ink:#122f44;--accent:#026c61;--paper:#fff;--muted:#4c6373;--line:#dce5e9}
*{box-sizing:border-box}
body{color:var(--ink);margin:0;font:17px/1.68 Georgia,"Noto Serif CJK SC",serif;background:#fcfdfd}
nav,button,h1,h2,h3,figcaption,table,.mark,aside,summary{font-family:system-ui,"Noto Sans CJK SC",sans-serif}
nav{position:sticky;top:0;z-index:3;background:#102e42;display:flex;align-items:center;flex-wrap:wrap;gap:13px;padding:12px 4%;font-size:14px}
nav a, nav b{color:#fff;text-decoration:none}
nav b{margin-right:auto;letter-spacing:.09em}nav a:hover{text-decoration:underline}
nav button{font-size:14px;cursor:pointer;border:1px solid #49768a;border-radius:5px;padding:.3em .7em;color:white;background:transparent}
nav button[aria-pressed=true]{background:#e8f5f2;color:var(--ink);font-weight:700}
main{margin:auto;max-width:1640px;padding:0 4% 3em}
h1{line-height:1.25;font-size:clamp(25px,2.1vw,37px);margin:1.1em 0 .7em;letter-spacing:-.02em}
h2{font-size:25px;border-top:2px solid var(--accent);padding-top:.65em;margin:1.4em 0 .5em}
h3{font-size:20px;margin:1em 0 .6em}p{margin:.55em 0 .9em}
a{color:var(--accent);text-decoration-thickness:1px;text-underline-offset:.12em}
figure{margin:1.1em 0}figure img{display:block;width:100%;background:white}
figcaption{font-size:14px;color:var(--muted);line-height:1.55;margin-top:12px}
.scroll{overflow-x:auto}
table{font-size:14px;line-height:1.4;border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
td,th{text-align:right;padding:7px;border-bottom:1px solid var(--line);white-space:nowrap}
td:first-child,th:first-child{text-align:left;white-space:normal}th{background:#e9f3f2}
math[display=block]{display:block;margin:18px 0;overflow-x:auto;overflow-y:hidden;padding:5px 0}
.row{display:grid;grid-template-columns:1fr 1fr;gap:4%}
.row>section{min-width:0}section.zh{font:16.5px/1.94 system-ui,"Noto Sans CJK SC",sans-serif}section.zh h2,section.zh h3{line-height:1.5}
section.en{line-height:1.73}
body[data-lang=zh] .en,body[data-lang=en] .zh{display:none}
body:not([data-lang=pair]) main{max-width:990px}
body:not([data-lang=pair]) .row{display:block}
#references{max-width:945px;margin:20px auto 5em;font:15px/1.6 system-ui;overflow-wrap:anywhere}
#references li::marker{color:var(--accent);font-weight:bold}
[id]{scroll-margin-top:98px}code{font-size:.87em;overflow-wrap:anywhere}
#references a[id]{display:block}
@media(max-width:1100px){.row{display:block}nav{font-size:12px;gap:7px}nav b{display:none}nav button{font-size:12px}}
@media print{nav{display:none}figure,table{break-inside:avoid}body{background:white}main{padding:0}}
"""
def reader():
    nav='<nav><b>KECRL</b><a href="#top">摘要</a><a href="#m3">方法</a><a href="#m5">结果</a><a href="#a">附录</a><a href="#references">文献</a>'
    for l,n in [('pair','对照'),('zh','中文'),('en','English')]:
        nav+=f'<button data-l="{l}" aria-pressed="{str(l=="pair").lower()}">{n}</button>'
    nav+='</nav>'
    out=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>KECRL · Learn to Act, Act to Learn</title><style>'+style+'</style><body data-lang="pair" id="top">'+nav+'<main>']
    for k in ['manuscript','appendix']:
        aligned=[]
        for lang in ['zh','en']:
            raw=Path(f'{k}.{lang}.md').read_text()
            aligned.append([p.strip() for p in raw.strip().split('\n\n')])
        x,y=aligned
        assert len(x)==len(y),(k,len(x),len(y))
        for i,(zh,en) in enumerate(zip(x,y)):
            assert re.findall(r'^##* |^\$\$|^\||^!',zh) == re.findall(r'^##* |^\$\$|^\||^!',en),(zh,en)
            pos=('m' if k=='manuscript' else 'a')+'-'+str(i)
            if m:=re.match(r'^## (\d+) ',en):pos='m'+m[1]
            if k=='appendix' and i==0:pos='a'
            out.append(f'<div class="row" id="{pos}"><section class="zh" lang="zh-CN">{embed(zh)}</section><section class="en" lang="en">{embed(en)}</section></div>')
    out.append('<section id="references">'+embed(bibliography)+'</section></main>')
    out.append("""<script>
const buttons=[...document.querySelectorAll('[data-l]')];
function setLang(mode){
 const y=[...document.querySelectorAll('.row')].find(el=>el.getBoundingClientRect().bottom>90);
 const offset=y?.getBoundingClientRect().top||0;
 document.body.dataset.lang=mode;
 buttons.forEach(b=>b.setAttribute('aria-pressed',b.dataset.l===mode));
 if(y)scrollBy(0,y.getBoundingClientRect().top-offset)
}
buttons.forEach(b=>b.onclick=()=>setLang(b.dataset.l));
if(['zh','en'].includes(location.search.slice(1)))setLang(location.search.slice(1));
</script></body></html>""")
    Path('reader.html').write_text(''.join(out))

if __name__=='__main__':
    reader()
