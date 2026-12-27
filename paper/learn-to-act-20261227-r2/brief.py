"""Build the short Mandarin talk and its standalone, keyboard-driven slide deck."""
from pathlib import Path
import os, json, base64
from html import escape

os.chdir(Path(__file__).resolve().parent)
read=lambda n:Path(n).read_text()
rows=json.loads(read('source/brief.json'))
css="""
*{box-sizing:border-box}
:root{--ink:#102e42;--accent:#00786d;--paper:#fafbf9;--rust:#ac4524}
body{margin:0;background:#142738;color:var(--ink);font:24px/1.45 "Noto Sans CJK SC","Microsoft Yahei",sans-serif}
#stage{width:1440px;height:810px;position:fixed;top:50%;left:50%;transform-origin:center;background:white}
.slide{width:1440px;height:810px;position:absolute;top:0;left:0;background:var(--paper);padding:41px 68px 51px;display:none}
.slide.on{display:block}
header,footer,button{display:flex;align-items:center;font-size:19px;letter-spacing:.03em;color:#4a6070}
header{border-bottom:1px solid #bbcdd3;padding-bottom:18px}
header span{color:var(--accent);font-weight:700;border-left:2px solid var(--accent);padding-left:20px;margin-left:19px}
header b{margin-left:auto;font-variant-numeric:tabular-nums;letter-spacing:.1em;font-size:18px}
h1{font-size:44px;letter-spacing:-.04em;line-height:1.3;margin:33px 0 19px}
.body{display:grid;grid-template-columns:910px 345px;column-gap:48px;height:490px;align-items:center}
img{width:910px;height:auto;max-height:464px;background:white;display:block;box-shadow:0 0 0 1px #dfe7e9}
h2{color:var(--accent);font-size:31px;margin:0 0 19px;letter-spacing:-.025em}
article p{font-size:24px;line-height:1.72;margin:0;color:#344e5e}
article:before{display:block;content:"";height:4px;width:52px;background:#d78554;margin-bottom:24px}
table{border-collapse:collapse;width:100%;font:24px/1.45 "Noto Sans CJK SC",sans-serif;font-variant-numeric:tabular-nums}
td,th{padding:17px 14px;text-align:left;border-bottom:1px solid #d7e3e7}
th{color:white;background:var(--ink);font-size:21px}
td:first-child{font-weight:600;color:var(--accent)}
td:last-child{font-weight:600}
footer{position:absolute;bottom:34px;left:68px;right:68px;border-top:1px solid #c4d2d6;padding-top:17px;font-size:18px}
#buttons{position:absolute;bottom:24px;right:65px;display:flex;gap:8px;z-index:5}
button{padding:8px 14px;cursor:pointer;border:1px solid #bbcdd3;border-radius:7px;background:white;color:var(--ink);font-weight:600;font-size:16px}
button:hover,button:focus{color:white;background:var(--accent)}
#bar{position:absolute;top:0;height:6px;left:0;background:#d78554;z-index:5}
#note{width:100%;background:#102e42f7;position:absolute;bottom:98px;color:white;padding:37px 75px;font-size:26px;line-height:1.8;z-index:5}
.open{background:#102e42;color:white}
.open h1{font:bold 75px/1.1 Georgia,serif;margin:80px 0 8px}
.open h3{font:36px/1.25 Georgia,serif;margin:12px 0 36px;color:#b3e5dc}
.open h2{color:#f2b68c;font-size:29px}
.open header,.open header span,.open footer{color:white;border-color:#607984}
.open .question{font-size:40px;font-weight:700;margin-bottom:18px}
.open .desc{color:#dfedf4;font-size:26px;width:1000px}
@media print{body{background:white}#stage{transform:none!important;position:static;width:auto;height:auto}.slide{display:block;position:relative;break-after:page}#note,#buttons,#bar{display:none}@page{size:1440px 810px;margin:0}}
"""
js="""
let pages=[...document.querySelectorAll('.slide')],notes=[...document.querySelectorAll('template')];
const note=document.getElementById('note'),box=document.getElementById('stage');
let i=0;
function change(j){
  i=Math.max(0,Math.min(pages.length-1,j));pages.forEach((s,k)=>s.classList.toggle('on',k===i));
  document.getElementById('bar').style.width=(100*(i+1)/pages.length)+'%';
  note.replaceChildren(notes[i].content.cloneNode(true));history.replaceState(null,'','#'+(i+1));
}
function fit(){box.style.transform='translate(-50%,-50%) scale('+Math.min(innerWidth/1440,innerHeight/810)+')'}
function talk(){note.hidden=!note.hidden}
addEventListener('resize',fit);fit();
addEventListener('keydown',e=>{
 if(['ArrowRight','PageDown',' '].includes(e.key)){e.preventDefault();change(i+1)}
 if(['ArrowLeft','PageUp'].includes(e.key)){e.preventDefault();change(i-1)}
 if(e.key==='Home')change(0); if(e.key==='End')change(pages.length-1);
 if(e.key.toLowerCase()==='n')talk(); if(e.key==='Escape')note.hidden=true;
});
let touch;
addEventListener('touchstart',e=>touch=e.touches[0].clientX);
addEventListener('touchend',e=>{let x=e.changedTouches[0].clientX-touch;if(Math.abs(x)>60)change(i+(x<0?1:-1))});
change((parseInt(location.hash.slice(1))||1)-1)
"""
mins=sum(int(x['time'].split(':')[0])*60+int(x['time'].split(':')[1]) for x in rows)
md=['# 学会行动，在行动中求知：连接智能体所知与所能',
    '**Learn to Act, Act to Learn: Connecting What Agents Know with What They Can Do**',
    f'2026 年 12 月 27 日 · [离线投屏版](talk.html) · 12 页，建议 {mins//60} 分 {mins%60} 秒。方向键翻页，N 显示或收起讲稿。若只有五分钟，讲第 1、2、3、6、10、12 页，每页压缩到 40 至 50 秒。',
    read('source/guide.zh.md').strip()]
html=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>学会行动，在行动中求知 · KECRL</title><style>'+css+'</style><body><main id="stage"><div id="bar"></div>']
for i,s in enumerate(rows,1):
    md+=['### '+str(i)+'　'+s['title']+'　'+s['time'],'**'+s['key']+'**　'+s['body']]
    html.append(f'<section class="slide {"open" if i==1 else ""}"><header>KECRL　/　ICML<span>{s["topic"]}</span><b>{i:02} / {len(rows)}</b></header>')
    if i==1:
        html.append(f'<h1>{s["head"]}</h1><h3>{s["lead"]}</h3><h2>{s["key"]}</h2><div class="question">{s["title"]}</div><div class="desc">{s["body"]}</div>')
    else:
        html.append(f'<h1>{s["title"]}</h1><div class="body">')
        if 'fig' in s:
            p=Path(f'figures/{s["fig"]}.zh.svg')
            url='data:image/svg+xml;base64,'+base64.b64encode(p.read_bytes()).decode()
            html.append(f'<img alt="{s["title"]}" src="{url}">')
            md.append(f'![{s["topic"]}]({p.with_suffix(".png")})')
        else:
            cells=s['table']
            html.append('<table>')
            for k,row in enumerate(cells):
                tag='th' if k==0 else 'td'
                html.append('<tr>'+''.join(f'<{tag}>{escape(x)}</{tag}>' for x in row)+'</tr>')
            html.append('</table>')
            t=['| '+' | '.join(r)+' |' for r in cells]
            t.insert(1,'|'+'---|'*len(cells[0]))
            md.append('\n'.join(t))
        html.append(f'<article><h2>{s["key"]}</h2><p>{s["body"]}</p></article></div>')
    html.append(f'<footer>{s["line"]}</footer></section><template>{s["notes"]}</template>')
    md+=['*'+s['line']+'*','> '+s['notes']]
html.append('<div id="buttons"><button onclick="change(i-1)">←</button><button onclick="talk()">讲稿 N</button><button onclick="change(i+1)">→</button></div><div hidden id="note"></div></main><script>'+js+'</script></body></html>')
Path('talk.html').write_text(''.join(html))
md.append(read('source/notes.zh.md').strip())
Path('advisor.zh.md').write_text('\n\n'.join(md)+'\n')
