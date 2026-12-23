"""Render the internal reading list without network access."""
from pathlib import Path
import json, csv, re
from openpyxl import Workbook,load_workbook
from openpyxl.styles import Alignment,PatternFill,Font
from openpyxl.utils import get_column_letter

root=Path(__file__).resolve().parent
d=json.loads((root/'sources.json').read_text())
r,g=d['papers'],d['official']
assert len({x['url'] for x in r+g})==53 and all(x['url'].startswith("https://") for x in r+g)
assert len([x for x in r if x['venue'].startswith('ICML')])==16
assert len([x for x in r if x['level']=='正文'])==8
book=Workbook()
book.remove(book.active)
def sheet(title, titles, widths, rows, h, freeze="C2"):
    sh=book.create_sheet(title)
    sh.sheet_view.showGridLines=False
    sh.freeze_panes=freeze
    sh.sheet_view.zoomScale=85
    sh.sheet_properties.pageSetUpPr.fitToPage=True
    sh.page_setup.orientation='landscape'
    sh.page_setup.fitToWidth=1
    sh.page_setup.fitToHeight=0
    sh.print_title_rows='1:1'
    sh.sheet_properties.tabColor="08796D" if title!="ICML 2027" else "3555A4"
    for j,width in enumerate(widths,1):
        sh.column_dimensions[get_column_letter(j)].width=width
    for i, row in enumerate([titles,*rows],1):
        sh.row_dimensions[i].height=h if i!=1 else 31
        for j,val in enumerate(row,1):
            link=isinstance(val,tuple)
            c=sh.cell(i,j,val[0] if link else val)
            if link: c.hyperlink=val[1]
            c.fill=PatternFill("solid",fgColor=("142E44" if i==1 else ("E3F3EF" if j==1 else ("F2F6FA" if i%2==0 else "FFFFFF"))))
            c.font=Font(name="Microsoft YaHei",size=10 if i>1 else 11,bold=i==1 or j==1,
                        color="FFFFFF" if i==1 else ("155A95" if link else ("006860" if j==1 else "18344B")),
                        underline="single" if link else None)
            c.alignment=Alignment(wrap_text=True,vertical='center',horizontal='left',indent=1)
    sh.auto_filter.ref=sh.dimensions
    return sh

rows=[[x['id'],(x['key'],x['url']),x['claim'],x['impact'],x['level'],x['group'],x['venue'],x['year']] for x in r]
sheet('竞争矩阵',['编号','简称 · 点击原文','既有工作覆盖什么','对 KECRL 的约束或可做的对照','核对','研究方向','来源','年份'],[10,29,51,54,10,23,21,10],rows,84)
sheet('题录',['编号','原题 · 点击原文','首位作者','年份','来源口径','原始链接'],[10,75,28,11,23,58],
      [[x['id'],(x['title'],x['url']),x['author'],x['year'],x['venue'],(x['url'],x['url'])] for x in r],70)
guides=['技术可靠性、表达、重要性、原创性分开判断。既有技术的新组合可构成原创。','主贡献类型选一项。方法走 General。若主贡献是诊断基准，评估数据集、评测和基准类别。','摘要 2027-01-14，全文 01-22，均为 AoE。','两阶段评审、双盲、八页正文。核对互审资格、费用与豁免。','检查作者名单及匿名代码、影响声明、AI 披露位置。','披露实质性 AI 参与和核实方式。若构成研究方法，还要在正文说明。']
sheet('ICML 2027',['编号','官方条目 · 点击打开','与项目有关的内容','链接'],[11,36,66,64],
      [[x['id'],(x['key'],x['url']),t,(x['url'],x['url'])] for x,t in zip(g,guides)],58,'B2')
notes=[
 ['范围','截至 2026-12-20 的定向竞争审查。47 项工作和 6 个官方页面。非系统综述。未按录用与否估计成功概率。'],
 ['核对','正文指核对原文方法或局限段落，含作者 PDF。其余只记来源摘要或论文集说明，不由摘要缺失推断论文没有实现某功能。'],
 ['题录','arXiv 按初次上传年，表示本次引用版本，不断言未发表。ICML 共 16 项，含 R43 立场论文。年份不代表版本最后变更时间。'],
 ['优先级','R01 至 R10 是最影响题目或方法辨识度的工作。列表顺序为阅读建议。比较建议由本项目提出。'],
 ['原则','同接口迁移的基线只能称为受原作启发的对照。不同环境的分数无法直接排名。新方法和机制尚未实证。']]
sheet('读表',['口径','说明'],[19,110],notes,54,'B2')
xlsx=root/'competition.xlsx'
book.save(xlsx)
ws=load_workbook(xlsx)
assert sum(bool(c.hyperlink) for sh in ws for row in sh for c in row)==153
with (root/'competition.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(r[0]))
    w.writeheader()
    w.writerows(r)
out=['# KECRL 选择性演化文献索引','']
for k,v in notes: out.extend([f'**{k}**　{v}',''])
for a in r:
    if a['id']=='R01' or a['group']!=last:out.extend(['## '+a['group'],''])
    last=a['group']
    out.extend([f"**{a['id']}　[{a['title']}]({a['url']})**　{a['author']} · {a['year']} · {a['venue']} · {a['level']}核对",'',a['claim']+'　'+a['impact'],''])
out.extend(['## ICML 官方材料',''])
for a,n in zip(g,guides):out.extend([f"[{a['id']} {a['key']}]({a['url']})　{n}",''])
(root/'references.md').write_text('\n'.join(out))
print('Workbook links checked. Total',len(r),'research items,',len(g),'guidelines.')
