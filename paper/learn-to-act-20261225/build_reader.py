"""From the two Markdown drafts, produce one self-contained bilingual reader."""

from pathlib import Path

from bs4 import BeautifulSoup
import base64, re, subprocess

root = Path(__file__).resolve().parent


def html(md):
    # pandoc's built-in TeX reader has no support for tag on this host.
    md = re.sub(r"\\tag\{(\d+)\}", r"\\qquad (\1)", md)
    md = re.sub(r"\[(\d+)\]\(https?://[^)]+\)", r"[[\1]](#r\1)", md)
    run = subprocess.run(
        [
            "pandoc",
            "--from=markdown+tex_math_dollars-implicit_figures-citations",
            "--to=html5",
            "--mathml",
            "--wrap=none",
        ],
        capture_output=True,
        text=True,
        input=md,
        check=True,
    )
    if run.stderr:
        raise RuntimeError(run.stderr)
    soup = BeautifulSoup(run.stdout, "html.parser")
    for img in soup.find_all("img"):
        data = (root / img["src"]).read_bytes()
        img["src"] = "data:image/svg+xml;base64," + base64.b64encode(data).decode()
    for a in soup.select("a[href]"):
        h = a["href"]
        if not h.startswith(("#", "https://")):
            a.unwrap()
    for h in soup.select("h1,h2,h3,h4"):
        h.attrs.pop("id", None)
    return soup


def sections(kind, lang):
    md = (root / (kind + "." + lang + ".md")).read_text().rsplit("\n---\n", 1)[0]
    soup = html(md)
    nodes = [n for n in soup.children if getattr(n, "name", None)]
    return nodes


style = """
*{box-sizing:border-box} body{margin:0;background:#fff;color:#172e3b;font-family:Georgia,'Noto Serif CJK SC',serif}
nav{position:sticky;top:0;background:#102e40;color:white;z-index:3;display:flex;align-items:center;gap:18px;flex-wrap:wrap;padding:14px 4%;font:14px system-ui}
nav a{color:white} nav b{letter-spacing:2px;margin-right:auto} a{color:#06645e;text-underline-offset:3px}
button{padding:5px 10px;border:1px solid #a0c5c9;border-radius:4px;color:#fff;background:transparent;cursor:pointer}button[aria-pressed=true]{background:#d2f4eb;color:#0b4143}
main{margin:auto;max-width:1590px;padding:20px 4% 90px}.pair{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:4%;border-bottom:1px solid #edf1f2;scroll-margin-top:120px}
.cell{font-size:17px;line-height:1.8;overflow-wrap:anywhere;min-width:0;overflow-x:auto}
.en{font-size:18px;line-height:1.67}h1,h2,h3{line-height:1.25;color:#123d4c;font-family:system-ui,sans-serif}
h1{font-size:clamp(25px,2.2vw,39px)}h2{font-size:26px;border-top:3px solid #126b67;padding-top:16px}
h3{font-size:21px}blockquote{margin:14px 0;padding:1px 18px;background:#edf7f4;border-left:4px solid #096e63}
img{width:100%;height:auto}table{border-collapse:collapse;width:100%;font:14px/1.55 system-ui,sans-serif;font-variant-numeric:tabular-nums;margin:18px 0}
td,th{text-align:right;white-space:nowrap;padding:6px;border-bottom:1px solid #ccd9de}
td:first-child,th:first-child{text-align:left;white-space:normal}th{background:#eff5f5}
tbody tr:nth-child(even){background:#f8fafb} math{font-size:1.05em;margin:1em auto}
code{font-size:0.87em}pre{overflow:auto;background:#f4f7f9;padding:12px}
#refs{max-width:1040px;margin:40px auto;font:16px/1.6 system-ui,sans-serif;overflow-wrap:anywhere}
#refs a[id]{scroll-margin-top:115px}#refs ol{margin:0 auto 10px}
body[data-mode=zh] .en,body[data-mode=en] .zh{display:none}
body:not([data-mode=both]) main{max-width:1020px}body:not([data-mode=both]) .pair{display:block}
@media(max-width:1150px){.pair{display:block}.pair .en{color:#385066}.cell{font-size:16px}nav{gap:9px;font-size:12px}}
@media print{nav{display:none}.pair{break-inside:avoid}body{color:black}.cell{overflow:visible}}
"""


def build():
    chunks = [
        """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Learn to Act, Act to Learn · KECRL</title><style>"""
        + style
        + """</style><body data-mode="both"><nav><b>KECRL · MARS</b><a href="#manuscript">正文 · Paper</a><a href="#sec6">结果 · Results</a><a href="#appendix">附录 · Appendix</a><a href="#refs">文献 · References</a><button data-m="both" aria-pressed="true">对照</button><button data-m="zh">中文</button><button data-m="en">English</button></nav><main>"""
    ]
    for k in ("manuscript", "appendix"):
        zh, en = sections(k, "zh"), sections(k, "en")
        if [n.name for n in zh] != [n.name for n in en]:
            raise ValueError(
                (
                    k,
                    len(zh),
                    len(en),
                    [
                        (i, x.name, y.name)
                        for i, (x, y) in enumerate(zip(zh, en))
                        if x.name != y.name
                    ][:5],
                )
            )
        for n, (l, r) in enumerate(zip(zh, en)):
            target = ""
            if n == 0:
                target = f' id="{k}"'
            if k == "manuscript" and r.name == "h2" and r.text.startswith("6"):
                target = ' id="sec6"'
            chunks.append(
                f'<div class="pair"{target}><div class="cell zh" lang="zh-CN">{l}</div><div class="cell en" lang="en">{r}</div></div>'
            )
    refs = html((root / "references.md").read_text().split('<a id="r1"></a>')[1])
    chunks.append(
        f'<section id="refs"><h2>参考文献 · References</h2><a id="r1"></a>{refs}</section>'
    )
    chunks.append(
        """</main><script>const buttons=document.querySelectorAll("button");for(const b of buttons)b.onclick=()=>{const old=[...document.querySelectorAll('.pair')].find(p=>p.getBoundingClientRect().bottom>95);document.body.dataset.mode=b.dataset.m;for(const z of buttons)z.setAttribute("aria-pressed",String(z===b));if(old)old.scrollIntoView()};</script></body></html>"""
    )
    doc = "\n".join(chunks)
    dom = BeautifulSoup(doc, "html.parser")
    ids = [tag["id"] for tag in dom.select("[id]")]
    assert len(ids) == len(set(ids))
    assert all(t["href"][1:] in ids for t in dom.select('a[href^="#"]'))
    assert all(f"r{j}" in ids for j in range(1, 34))
    assert len(dom.find_all("img")) == 4 and len(dom.find_all("math")) >= 14
    print(
        len(dom.select(".pair")),
        "aligned blocks",
        len(dom.find_all("math")),
        "formulas",
    )
    (root / "reader.html").write_text(doc)


if __name__ == "__main__":
    build()
