"""Bilingual paper graphics. All plotted estimates come from the locked summary."""
import tempfile
from fontTools.ttLib import TTFont
import json
import re
import os
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch, Circle
import numpy as np
from matplotlib import font_manager as fm

_fonts = tempfile.TemporaryDirectory()
for weight in ("Regular","Bold"):
    fontfile = Path(f"/usr/share/fonts/opentype/noto/NotoSansCJK-{weight}.ttc")
    if fontfile.is_file():
        dest = Path(_fonts.name)/f"sc-{weight}.otf"
        TTFont(fontfile,fontNumber=2).save(dest)
        fm.fontManager.addfont(dest)
fm.findfont("Noto Sans CJK SC", fallback_to_default=False)

BASE=Path(__file__).resolve().parent
D=json.loads((BASE/'source/plots.json').read_text())
F=BASE/'figures'
F.mkdir(exist_ok=True)
plt.rcParams.update({'svg.fonttype':'path','pdf.fonttype':42,'svg.hashsalt':'kecrl-dec27',
                     'axes.unicode_minus':False})
navy='#102E42'
gray='#476173'
lt='#DCE5E9'
teal='#00786D'
blue='#30569A'
rust='#B84D24'
light='#EDF6F4'
sand='#FFEEE4'
faint='#F3F6F9'
gold='#DE9253'
pale='#B4D8D4'
def tr(a,b): return a if lang=='en' else b
def start(h):
    global ax,fg,H,texts
    H=h
    fg=plt.figure(figsize=(7.2,h/100),facecolor='white')
    ax=fg.add_axes([0,0,1,1],xlim=(0,720),ylim=(h,0))
    ax.set_axis_off()
    texts=[]
def txt(x,y,s,sz=9.6,col=navy,b=False,ha='left',**kw):
    t=ax.text(x,y,s,fontsize=sz,ha=ha,va='center',weight='bold' if b else 'normal',
              family=tr('DejaVu Sans','Noto Sans CJK SC'),color=col,linespacing=1.23,**kw)
    texts.append(t)
def ln(x1,y1,x2,y2,c=lt,w=.8,ls='-'):
    ax.plot([x1,x2],[y1,y2],color=c,lw=w,ls=ls,solid_capstyle='round',zorder=1)
def rect(x,y,w,h,c,r=0):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle=f'round,pad=0,rounding_size={r}',fc=c,ec='none',zorder=0))
def arrow(x,y,u,v,c=gray,curve=0):
    ax.add_patch(FancyArrowPatch((x,y),(u,v),arrowstyle='-|>',lw=1.1,mutation_scale=10,
                                 color=c,connectionstyle=f'arc3,rad={curve}',shrinkA=0,shrinkB=1))
def dot(x,y,c=teal,r=4,marker='o'):
    ax.plot(x,y,marker,markersize=r*1.75,color=c,mec='white',mew=.85,zorder=3,clip_on=False)
def title(x,y,letter,t):
    txt(x,y,letter,10.5,teal,True)
    txt(x+24,y,t,10.5,navy,True)
def save(num):
    fg.canvas.draw()
    renderer=fg.canvas.get_renderer()
    boxes=[]
    for t in texts:
        bb=t.get_window_extent(renderer)
        if bb.xmin<0 or bb.ymin<0 or bb.xmax>fg.bbox.xmax or bb.ymax>fg.bbox.ymax:
            print('OUT',num,lang,t.get_text())
        for b,other in boxes:
            if bb.overlaps(b) and min(bb.xmax,b.xmax)-max(bb.xmin,b.xmin)>1.6 and min(bb.ymax,b.ymax)-max(bb.ymin,b.ymin)>1.6:
                print('OVERLAP',num,lang,t.get_text(),other)
        boxes.append((bb,t.get_text()))
    p=F/f'{num}.{lang}'
    fg.savefig(str(p)+'.png',dpi=250)
    fg.savefig(str(p)+'.svg',metadata={'Date':None})
    if lang=='en' and os.getenv('KECRL_TEX_FIGURES'):
        out=Path(os.environ['KECRL_TEX_FIGURES'])
        out.mkdir(parents=True,exist_ok=True)
        fg.savefig(out/f'{num}.pdf',metadata={'CreationDate':None})
    plt.close(fg)

def system():
    start(263)
    title(8,16,'A',tr('One transition, two records','同一次状态变化，两类记录'))
    title(385,16,'B',tr('Two decisions at different times','两次决策，两个时间尺度'))
    ln(366,5,366,213)
    rect(9,39,130,158,faint,5)
    txt(74,60,tr('Observation','实际观察'),10,navy,True,'center')
    # A small before/after inventory schematic.
    for j,(st,clr) in enumerate([(tr('Pickaxe in hand','持镐'),gray),(tr('Interact','执行采集'),blue),(tr('+1 stone','石料增加 1'),teal)]):
        y=93+40*j
        txt(74,y,st,9.6,clr,j==2,'center')
        if j<2: arrow(74,y+11,74,y+29,gray)
    for j,(y,c,bg,head,body,head2,body2) in enumerate([
        (39,teal,light,tr('What happened?','发生了什么？'),tr('Tool, material, outcome','工具、材料与结果'),tr('Practice a skill?','是否练习这项技能？'),tr('Across blocked sites, weigh new evidence\nagainst search and qualification costs.','综合多处受阻地点的取证机会，\n计入练习与独立验证的成本。')),
        (124,blue,'#ECF1FC',tr('Can I repeat it?','我能否重复做到？'),tr('Policy, checks, scope','程序、资格与适用范围'),tr('Use the skill here?','现在值得调用吗？'),tr('At this site, estimate what is still\nunknown per step of execution.','只评价眼前地点尚未解决的问题，\n并计入这次执行所需的步数。'))
    ]):
        rect(164,y,187,73,bg,5)
        txt(176,y+22,head,10,c,True)
        txt(176,y+49,body,9.1,navy)
        arrow(140,118,162,y+36,c)
        rect(388,y,326,73,bg,5)
        txt(402,y+17,head2,10,c,True)
        txt(402,y+47,body2,9.4,navy)
    arrow(356,118,383,118)
    rect(9,218,705,40,navy,4)
    txt(361,238,tr('Execute  →  observe the outcome  →  update each record  →  reconsider the next action',
                   '执行操作   →   观察状态变化   →   分别更新环境证据与技能经验   →   重新评价下一步'),9.5,'white',True,'center')
    save('01-framework')

def interaction():
    start(293)
    for j,(label,values) in enumerate(zip([tr('Original stream','原任务流'),tr('Fixed placement scenes','固定放置场景')],D['alf'])):
        x=8+365*j
        title(x,15,'AB'[j],label)
        txt(x+334,15,['0 pp','+40 pp'][j],11,rust,True,'right')
        a=x+104; b=x+258
        for k in [0,25,50,75,100]:
            y=220-1.70*k
            txt(x+36,y,str(k)+'%',8.6,gray,ha='right')
            ln(x+46,y,x+334,y)
        for i in (0,1):
            c=[gray,teal][i]
            z=[values[i],values[i+2]]
            yy=[220-1.70*v for v in z]
            ln(a,yy[0],b,yy[1],c,1.9,'-' if i else '--')
            for k,p in enumerate([a,b]):
                dot(p,yy[k],c,4.6,'o' if i else 's')
                txt(p+(11 if k else -10), yy[k]+(((-2 if i else 3) if j else 0) if k==0 else 0),
                    f'{z[k]:.2f}',9.1,c,True,'left' if k else "right",bbox=dict(fc="white",ec="none",pad=0.1))
        txt(a,239,tr('Prior fixed','固定技能先验'),9,gray,ha='center')
        txt(b,239,tr('Prior updated','更新技能先验'),9,gray,ha='center')
    ln(359,6,359,247)
    for k,(c,t) in enumerate([(gray,tr('Knowledge fixed','固定知识')),(teal,tr('Knowledge corrected','纠正知识'))]):
        xx=[147,368][k]
        ln(xx,273,xx+32,273,c,1.85,'-' if k else '--')
        dot(xx+16,273,c,4.6,'o' if k else 's')
        txt(xx+41,273,t,9.3,c,True)
    save('02-interaction')

def evidence():
    start(293)
    title(6,16,'A',tr('Do the observations predict outcomes?','观察能否改善预测？'))
    title(380,16,'B',tr('Which calls change the record?','哪类调用改变了取证？'))
    ln(366,4,366,288)
    txt(7,43,tr('Reduction in Brier loss   ·   40 streams','Brier 误差下降量   ·   40 条流'),9.4,gray)
    txt(380,43,tr('New mining contrasts   ·   32 streams','新增重复取矿对照   ·   32 条流'),9.4,gray)
    fx=lambda v:22+(v+.004)*13500
    for v in [0,.005,.01,.015]:
        x=fx(v)
        ln(x,58,x,235,gray if v==0 else lt,.95 if v==0 else .7,':' if not v else '-')
        txt(x,251,'0' if not v else f'{v:.3f}',8.8,gray,ha='center')
    for j,(lab,row) in enumerate(zip([tr('Tool recorded','保留工具条件'),tr('Tools pooled','忽略工具条件')],D['readouts'])):
        y=115+j*87
        c=[teal,blue][j]
        txt(12,y-39,lab,9.4,c,True,bbox=dict(fc="white",ec="none",pad=.2))
        txt(350,y-39,f'{row[0]:.4f} → {row[1]:.4f}',9.2,gray,False,'right',bbox=dict(fc='white',ec='none',pad=.2))
        lo,pt,hi=[fx(row[i]) for i in (3,2,4)]
        ln(lo,y,hi,y,c,1.75)
        dot(pt,y,c,4.8)
        txt(pt,y+19,f'+{row[2]:.4f}',9,c,True,'center')
    txt(180,277,tr('Calls off minus calls on    ·    95% CI','关闭减开放   ·   95% 区间'),9,gray,ha='center')
    names=['no_reuse','other','wood','full','memory']
    labels=tr(['Calls off','All except wood','Wood only','All calls','Material memory'],
              ['关闭全部','仅关闭取木','只开取木','开放全部','材料记忆'])
    for j,(a,lab) in enumerate(zip(names,labels)):
        x=510;y=76+j*36
        txt(380,y,lab,9,navy,a=='full')
        l,r=D['wood'][a][:2]
        rect(x,y-9,l*3.72,18,teal)
        rect(x+l*3.72,y-9,r*3.72,18,gold)
        txt(x+7+(l+r)*3.72,y,str(l+r),9.4,navy,True)
    for j,(name,c) in enumerate(zip([tr('Stone','石'),tr('Coal','煤')],[teal,gold])):
        x=508+87*j
        rect(x,252,13,13,c)
        txt(x+18,259,name,9,gray)
    save('03-access')

def advice():
    start(303)
    title(7,16,'A',tr('Where did advice arrive?','建议出现在哪里？'))
    title(380,16,'B',tr('Where did it save steps?','哪些目标更早达标？'))
    ln(364,5,364,296)
    txt(7,43,tr('Pairs with advice from open exploration','开放技术调用的历史提供建议的比例'),9.1,gray)
    txt(380,43,tr('Mean steps saved vs. no advice','相对无建议平均提前的步数'),9.1,gray)
    for i,((n,k,r),lab) in enumerate(zip(D['advice'],[tr('All four loadouts worked','四种装备均可'),tr('Only one worked','仅一种装备可行')])):
        y=80+109*i
        txt(8,y,lab,9.5,navy,True)
        txt(345,y,f'{k} / {n}',9.7,teal,True,'right')
        rect(9,y+18,336,22,lt)
        rect(9,y+18,336*k/n,22,teal)
        txt(9,y+60,tr(f'{k/n:.1%} advised',f'{k/n:.1%} 收到建议'),9.3,teal,True)
        txt(345,y+60,tr(f'{r} qualified earlier',f'{r} 组提前达标'),9.2,rust,True,'right')
    txt(9,285,tr('576 pairs sharing 48 donors and 48 recipients','576 个配对，共用 48 名供体和 48 名接收者'),9,gray)
    for i,(v,lab) in enumerate(zip(D['savings'],tr(['Coal','Iron','Diamond'],['煤','铁','钻石']))):
        y=97+i*62
        txt(380,y,lab,9.3,navy,True)
        for k,num in enumerate(v):
            x=462;yy=y-11+k*22
            c=[blue,teal][k]
            if num: rect(x,yy-7,10*num,14,c)
            else: dot(x,yy,c,3.5)
            txt(x+10*num+9,yy,f'{num:g}',9,c,True)
    for j,(lab,c) in enumerate(zip([tr('Dedicated testing','专门探查'),tr('Exploration','自然探索')],[blue,teal])):
        x=[380,569][j]
        rect(x,265,12,12,c)
        txt(x+18,271,lab,9,gray)
    save('04-advice')

def forest():
    start(497)
    title(6,13,'A',tr('Movement study   ·   difference in integrated Brier loss','移动实验   ·   Brier 误差面积之差'))
    txt(708,14,tr('48 paired streams','48 条配对流'),9,gray,False,'right')
    labs=tr(['Earlier controller','Earlier probe, basic actions','Counts, basic actions','Counts, earlier skill rule',
             'Expected error reduction','Information mixture','Single practice attempt','Local budget allocation',
             'Learning progress','Counts, random practice','Practice whenever possible','Probe revision only',
             'Practice revision only','New probe, basic actions'],
            ['原版控制器','原探查与基础动作','计数与基础动作','计数与原技能决策','局部预期误差下降',
             '信息混合','单次练习','局部预算分配','学习进度','计数与随机练习','有机会就练','只修订探查',
             '只修订练习','新探查与基础动作'])
    fx=lambda z: 374+(z+.006)*16000
    rect(2,344,712,90,faint)
    for v in [-.005,0,.005,.01]:
        x=fx(v)
        ln(x,39,x,435,gray if v==0 else rust if v==.005 else lt,1,'--' if v==.005 else '-')
        txt(x,450,'0' if not v else f'{v:.3f}',8.9,gray,ha='center')
    txt(9,44,tr('Comparator','对照'),9,gray,True)
    txt(301,44,tr('Area','面积'),9,gray,True,'right')
    for j,(lab,row) in enumerate(zip(labs,D['movement'][1:])):
        val,lo,hi=map(float,re.findall(r'[+-]?\d+\.\d+',row[2]))
        y=70+25*j+(16 if j>=11 else 0)
        c=teal if row[-1]=='是' else gray
        txt(8,y,lab,9,navy)
        txt(303,y,row[1],9,c,True,'right')
        ln(fx(lo),y,fx(hi),y,c,1.3)
        dot(fx(val),y,c,3.7,'o' if row[-1]=='是' else 's')
    dot(14,480,teal,4)
    txt(26,480,tr('Passed all criteria','满足全部判据'),8.8,teal,True)
    dot(199,480,gray,4,'s')
    txt(210,480,tr('Did not pass','未满足判据'),8.8,gray)
    txt(707,480,tr('Comparator minus v30     |     threshold +0.005','对照减 v30     |     最小幅度 +0.005'),8.8,rust,True,'right')
    save('05-movement')

def init():
    start(304)
    title(5,15,'A',tr('A stronger starting policy','控制器的学习起点'))
    title(383,15,'B',tr('Steps to first qualification','首次合格的截断步数'))
    ln(367,4,367,295)
    for j,lab in enumerate([tr('Test success by practice stage','独立测试成功率'),tr('Capped at 72, including failures','未通过也计 72 步')]):
        txt(6+377*j,41,lab,9,gray)
    for x in [0,50,100]:
        p=94+2.13*x
        ln(p,62,p,243)
        txt(p,256,str(x)+'%',8.5,gray,ha='center')
    for j,k in enumerate(['sharedK','v1_common','v2_common','v3_common','pool_common','handK']):
        y=78+30*j
        cost,old,new,imm,ever=D['acq'][k]
        lab=tr(['Initial','FO × 1','FO × 2','FO × 3','Pooled','Manual'],['初始','一项来源','两项来源','三项来源','联合训练','手写映射'])[j]
        txt(7,y,lab,8.8,navy)
        ln(94+213*old,y,94+213*new,y,gray,1.7)
        dot(94+213*old,y-2,blue,4)
        dot(94+213*new,y+2,teal,4,'s')
        txt(384,y,lab,8.8,navy)
        rect(466,y-7,cost*2.65,14,blue if j<4 else gray)
        txt(473+cost*2.65,y,f'{cost:.2f}',9,navy,True)
    for j,(name,c) in enumerate(zip([tr('Before practice','练习前'),tr('After 16 trials','练习 16 次后')],[blue,teal])):
        dot([20,181][j],284,c,4,'o' if j==0 else 's')
        txt([32,194][j],284,name,8.7,c,True)
    txt(384,280,tr('Common equipment record   ·   48 sequences','相同装备记录   ·   48 条序列'),8.9,gray)
    save('07-start')

def trace():
    start(254)
    title(5,15,'A',tr('First divergence at a tree','第一次行动分歧发生在树前'))
    txt(709,15,tr('Selected stream 3   ·   event order','事后选取第 3 号流   ·   按事件排列'),9,gray,False,'right')
    rect(6,36,708,35,faint,4)
    txt(360,53,tr('Identical actions and observations through step 1,305','前 1,305 步的原始动作和局部观察完全一致'),9.8,navy,True,'center')
    for j,(names,times,c) in enumerate([
            (tr(['Gather wood','Place table','Make pick','Get stone','Next life, stone'],['取木','放下工作台','制作木镐','取得石料','下一生再取石']),[1306,1309,1325,1465,1738],teal),
            (tr(['Try furnace','Gather wood','Get stone','Same life, stone'],['尝试放熔炉','取木','取得石料','同一生再取石']),[1306,1311,1390,1396],rust)]):
        y=118+j*86
        txt(7,y,tr(['All calls','No wood call'][j],['全开','关闭取木调用'][j]),9.1,c,True)
        arrow(121,y,705,y,c)
        for k,(s,v) in enumerate(zip(names,times)):
            x=164+k*(122 if not j else 159)
            dot(x,y,c,4.6)
            txt(x,y-21,s,8.7,navy,k==len(names)-1,'center')
            txt(x,y+20,f'{v:,}',8.8,c,True,'center')
    save('06-trace')
if __name__=='__main__':
    for lang in ['en','zh']:
        for f in (system,interaction,evidence,advice,forest,init,trace):
            f()
