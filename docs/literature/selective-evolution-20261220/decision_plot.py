"""Plot the finite toy model. No experimental data."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
plt.rcParams.update({"font.family":["DejaVu Sans","Droid Sans Fallback"],"font.size":11,"pdf.fonttype":42,
                     "axes.spines.top":False,"axes.spines.right":False,"axes.spines.left":False,
                     "axes.edgecolor":"#BDD0D8","text.color":"#143346","axes.labelcolor":"#143346",
                     "xtick.color":"#345067","ytick.color":"#345067","xtick.major.size":0,"ytick.major.size":0})
fig,(p,q)=plt.subplots(1,2,figsize=(10,3.27))
fig.subplots_adjust(left=.07,bottom=.21,right=.97,top=.77,wspace=.36)
x=np.linspace(0,1,201)
for ax in (p,q):
    ax.set_axisbelow(True)
    ax.grid(axis="y",color="#dce6ec")
    ax.axhline(0,color="#405b70",lw=1)
for s,co,ls,label in [(1,"#007665","-","两类信号均允许对应修复"),(.5,"#AC4722","--","只有一类信号允许对应修复")]:
    v=3*(1+.8*x*s)-4
    p.plot(x,v,color=co,lw=2.7,ls=ls,label=label)
    p.scatter([.8],[3*(1+.64*s)-4],color=co,zorder=4)
    t=np.arange(2,15)
    q.plot(t,((t-2)*(.64*s)-2)/2,color=co,lw=2.7,ls=ls)
p.set(xlabel="取得有效证据的概率 q",ylabel="预期净增成功次数",xlim=(0,1),ylim=(-1.12,1.55))
p.set_title("a    固定 8 个机会，改变可达性",loc="left",fontsize=12)
q.set(xlabel="剩余机会数 H",ylabel="预期净增成功次数",xlim=(2,14),xticks=[2,4,6,8,10,12,14])
q.set_title("b    固定 q = 0.8，改变剩余期限",loc="left",fontsize=12)
p.text(.78,.99,"+0.92",color="#007665",ha="right")
p.text(.8,-.31,"−0.04",color="#AC4722",ha="center")
fig.legend(*p.get_legend_handles_labels(),ncol=2,loc="upper center",frameon=False)
for ext in ['pdf','png']:fig.savefig(Path(__file__).with_name('decision.'+ext),dpi=210,metadata={'CreationDate':None} if ext=='pdf' else {})
