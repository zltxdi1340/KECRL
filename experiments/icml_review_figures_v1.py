"""Render the manuscript figures from its portable tables. Run from the bundle root."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t

INK, MUTED, GRID = "#162f45", "#475d72", "#d8e2ea"
TEAL, AMBER, BLUE = "#007769", "#b3431b", "#3657a0"
mpl.rcParams.update({
    "font.family": ["DejaVu Sans", "Droid Sans Fallback"], "font.size": 10,
    "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.edgecolor": GRID, "axes.axisbelow": True, "xtick.major.size": 0, "ytick.major.size": 0,
    "svg.hashsalt": "KECRL", "pdf.fonttype": 42, "ps.fonttype": 42, "axes.titleweight": "bold", "axes.titlepad": 13,
})


def require(value):
    if not value:
        raise ValueError("Inconsistent figure inputs")


def verify(folder, d):
    def rows(name, n):
        with (folder / f"{name}.csv").open() as f:
            r = list(csv.DictReader(f))
        require(len(r) == len(set(x["root"] for x in r)) == n)
        return r

    def interval(values, ref):
        x = np.asarray(values)
        ci = x.mean() + np.array([-1, 1])*t.ppf(.975, len(x)-1)*x.std(ddof=1)/np.sqrt(len(x))
        require(np.allclose([x.mean(), *ci], [ref["mean"], *ref["ci95"]], rtol=0, atol=1e-10))

    a, b = rows("A6", 40), rows("B4", 48)
    wins = {k: np.array([int(x[k+"_wins_of_8"]) for x in a]) for k in d["A"]["arms"]}
    for k, w in wins.items():
        gate = "evolved" if k in ("Full", "S-only") else "fixed"
        g = np.array([int(x[gate+"_target_registered"]) for x in a])
        require(np.array_equal(w, g*(8 if k in ("Full", "K-only") else 4)))
        require(w.sum() == d["A"]["arms"][k]["wins"] and g.sum() == d["A"]["arms"][k]["qualified"])
    interval((wins["Full"]-wins["K-only"]-wins["S-only"]+wins["Static"])/8, d["A"]["interaction"])
    for arm in "CD":
        for col, key in (("wins_of_24","wins"), ("steps","steps"), ("updates","updates")):
            require(sum(int(x[arm+"_"+col]) for x in b) == d["B"]["arms"][arm][key])
    interval([(int(x["D_wins_of_24"])-int(x["C_wins_of_24"]))/24 for x in b], d["B"]["success_D_C"])
    interval([int(x["C_steps"])-int(x["D_steps"]) for x in b], d["B"]["steps_C_D"])


def save(fig, folder, name):
    for ext in ("pdf", "png", "svg"):
        fig.savefig(folder/f"{name}.{ext}", dpi=240,
                    metadata={"CreationDate": None} if ext == "pdf" else {"Date": None} if ext == "svg" else {})
    plt.close(fig)


def interaction(d, folder):
    fig, ax = plt.subplots(1, 3, figsize=(10.8, 3.62), gridspec_kw={"width_ratios":[1, 1, 1.18]})
    fig.subplots_adjust(left=.06, right=.985, top=.79, bottom=.22, wspace=.38)
    a = d["A"]["arms"]
    for i, (title, rates) in enumerate((
        ("a   v5  ·  历史默认流", {k:v/6 for k,v in d["historical"]["v5"]["default"].items()}),
        ("b   A6  ·  固定八局", {k:v["rate"]*100 for k,v in a.items()}))):
        p = ax[i]
        p.set_title(title, loc="left")
        p.set(xlim=(-.27,1.27), ylim=(-5,109), xticks=[0,1],xticklabels=["S 关","S 开"])
        p.set_yticks([0,25,50,75,100], ["0","25","50","75","100%"])
        p.grid(axis="y", color=GRID)
        diffs = []
        for on, keys, color in ((True, ("K-only","Full"), TEAL), (False, ("Static","S-only"), AMBER)):
            y = [rates[k] for k in keys]
            p.plot([0,1], y, "o-" if on else "s--", color=color, lw=2.5, ms=7)
            diffs.append(y[1]-y[0])
            for x, r in enumerate(y):
                shift = 8 if on else -16
                p.annotate(f"{r:.2f}", (x,r), (0,shift), textcoords="offset points",
                           ha="center", color=color, weight="bold", fontsize=9.5)
        p.text(.5,-.29,f"交互  {diffs[0]-diffs[1]:+.2f} pp",ha="center",
               transform=p.transAxes,weight="bold")
    p = ax[2]
    p.set_title("c   A6  ·  各分支成功数",loc="left")
    p.axis("off")
    for j, (k, label) in enumerate(zip(("countertop","toilet"),("台面","马桶"))):
        p.text(.51+j*.325,.96,label,ha="center",va="center")
        for i, name in enumerate(["Static","K-only","S-only","Full"]):
            y, x = .785-.219*i, .51+j*.325
            v = a[name][k]
            p.add_patch(plt.Rectangle((x-.154,y-.098),.308,.196,color=mpl.colormaps["Blues"](.055+.83*v/160)))
            p.text(x,y,str(v),ha="center",va="center",weight="bold",color="white" if v>80 else INK)
            if j == 0:
                p.text(.31,y,name,ha="right",va="center")
    p.text(.6,-.16,"每格 160 局",ha="center",color=MUTED)
    fig.legend(ax[0].lines, ["K 开","K 关"], loc="upper center", ncol=2,
               frameon=False, bbox_to_anchor=(.355,1.02))
    save(fig,folder,"01-interaction")


def diagnostic(d, folder):
    fig, (p,q) = plt.subplots(1,2,figsize=(10.8,3.26),gridspec_kw={"width_ratios":[1,1.35]})
    fig.subplots_adjust(left=.07,right=.923,top=.81,bottom=.19,wspace=.55)
    p.set_title("a   A6  ·  零目标更新资格", loc="left")
    x = np.arange(3)
    for i, (g,c) in enumerate(zip(d["gate"]["by_floor"],(BLUE,TEAL))):
        b = p.bar(x+.185*(2*i-1),list(g.values()),.34,color=c,label=["固定先验","更新先验"][i])
        p.bar_label(b, padding=2, color=c)
    p.set(xticks=x,xticklabels=[f"楼层 {f}" for f in g],ylim=(0,49),yticks=[0,10,20,30,40])
    p.set_ylabel("通过根数（共 40 根）")
    p.grid(axis="y",color=GRID)
    p.legend(ncol=2,loc="upper center",bbox_to_anchor=(.5,-.10),frameon=False,fontsize=9)
    q.set_title("b   事后诊断  ·  18 个新楼层的终局表现",loc="left")
    keys = ["cold","prior","cold1","prior1","binding"]
    labels = ["固定先验","更新先验","固定 + 目标一步","更新 + 目标一步","公开请求规则"]
    a = d["transfer"]["arms"]
    v = [a[k]["wins"] for k in keys]
    b = q.barh(range(5),np.array(v)/7.2,height=.58,color=[BLUE,TEAL,BLUE,TEAL,AMBER])
    q.bar_label(b,labels=[f"{z}/720" for z in v],padding=5,fontsize=9.5)
    q.set(yticks=range(5),yticklabels=labels,xlim=(0,102),xticks=[0,25,50,75,100],
          xticklabels=["0","25","50","75","100%"])
    q.invert_yaxis()
    q.grid(axis="x",color=GRID)
    q.set_xlabel("每臂 40 根 × 18 个游戏，共享相同动作轨迹", fontsize=9)
    save(fig,folder,"02-transfer")


def costs(d, folder):
    fig,(p,q) = plt.subplots(1,2,figsize=(10.8,3.14),gridspec_kw={"width_ratios":[1,1.14]})
    fig.subplots_adjust(left=.044,right=.954,top=.8,bottom=.235,wspace=.46)
    b = d["B"]
    p.set_title("a   成功率差  D − C（pp）",loc="left")
    lo,hi = np.array(b["success_D_C"]["ci95"])*100
    mid = b["success_D_C"]["mean"]*100
    margin = -b["delta"]*100
    p.axvspan(-5,margin,color="#fae6dc")
    p.axvline(margin,ls="--",color=AMBER)
    p.axvline(0,color=MUTED,lw=1)
    p.plot([lo,hi],[.5,.5],lw=3,color=TEAL,marker="|",ms=12)
    p.scatter(mid,.5,s=80,color=TEAL,zorder=5)
    p.text(margin+.16,.86,f"非劣界 {margin:.2f}",color=AMBER)
    for v,y in [(lo,.31),(mid,.65),(hi,.31)]:
        p.text(v,y,f"{v:+.2f}",ha="center",weight="bold",color=TEAL)
    p.set(ylim=(0,1),xlim=(-5,4),yticks=[],xticks=[-4,-2,0,2,4])
    p.set_xlabel("48 对根流的均差与 95% 区间")
    q.set_title("b   全流程环境步增量  D − C",loc="left")
    c,r = d["slot"]["C"],d["slot"]["D"]
    k = "independent_qualification/"
    values = [r["reuse"]-c[k+"wood_refill"],r[k+"forge_stone"]-c[k+"forge_stone"],
              b["arms"]["D"]["channels"]["composition"]-b["arms"]["C"]["channels"]["composition"]]
    require(sum(values)==-b["total_steps_C_D"])
    bars=q.barh(range(4),values+[sum(values)],height=.53,color=[AMBER,TEAL,TEAL,INK])
    q.bar_label(bars,labels=[f"{v:+,}" for v in values+[sum(values)]],padding=4,fontsize=10)
    q.axvline(0,color=MUTED,lw=1)
    q.set(yticks=range(4),yticklabels=["补木验证差额","石镐资格","终局","合计"],
          xlim=(-1610,4230),xticks=[-1000,0,1000,2000,3000,4000])
    q.grid(axis="x",color=GRID)
    q.invert_yaxis()
    q.set_xlabel("正值表示复用多花环境步")
    save(fig,folder,"03-reuse")


def clocks(d,folder):
    fig,axes=plt.subplots(1,2,figsize=(10.8,3.02),sharey=True)
    fig.subplots_adjust(left=.065,right=.974,top=.78,bottom=.15,wspace=.15)
    for p,mode,title in zip(axes,["original","physical"],["a   原任务时钟","b   统一 24 物理步"]):
        p.set_title(title,loc="left")
        for i,(arm,c) in enumerate(zip("CD",(BLUE,TEAL))):
            a=d["clock"][arm+"-"+mode]
            v=[a[k] for k in ("same","mirror","shift")]
            require(sum(v)==a["wins"] and a["n"]==1152)
            bars=p.bar(np.arange(3)+.19*(2*i-1),np.array(v)/3.84,.35,color=c,
                       label=["C  独立适应","D  冻结复用"][i])
            p.bar_label(bars,labels=[str(z) for z in v],padding=2,color=c,weight="bold")
        p.set(xticks=range(3),xticklabels=["原相对位置","镜像","移动一棵树"],ylim=(0,116))
        p.set_yticks([0,25,50,75,100],["0","25","50","75","100%"])
        p.grid(axis="y",color=GRID)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="upper center",ncol=2,frameon=False)
    save(fig,folder,"04-clock")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("paper",type=Path,nargs="?",default=Path("paper/icml-cn-20261220"))
    paper=parser.parse_args().paper
    folder=paper/"figures"
    folder.mkdir(exist_ok=True)
    data=json.loads((paper/"data/tables.json").read_bytes())
    verify(paper/"data",data)
    for draw in (interaction,diagnostic,costs,clocks):
        draw(data,folder)
