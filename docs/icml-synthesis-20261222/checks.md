# 可复核记录

2026-12-22 · [整合结论](README.md) · [证据表](evidence.md)

只读汇总，未加载封存终局、重跑环境、训练、改动旧记录或签发许可。所用归档分在两处。数据盘的历史提纲主要反映 12 月 8 日前进度，12 月 20 日中文稿及 A6、B4 配对表以用户工作区为准。下列命令在同一台服务器的数据盘目录运行，默认用 /opt/anaconda3/bin/python 的 SciPy。两处已有目录均保持原样。

## 计算范围

- 中文稿清单 37 行，Mars 13 份回执合计 649 行，按行核对 SHA256，允许同一文件有多次引用。同时检查 Mars v9 至 v12 的各阶段绑定。文件一致性不能证明实验设计没有偏差。
- A6、B4 用每根实际成功数和步数重算原配对 t 区间。桥接 v2 读取独立审计对照中文稿数字。其他旧实验使用已有报告和审计表，未重建所有历史原生轨迹。
- 读入 Mars v11 和 v12 已公开决策、候选菜单及汇总。对 v12 先按根算各方法均值，再对 12 个根的配对差报告描述性 t 区间。另将相同选择的能力项去掉，仅重算收益分解，不重选行动。另将每个方案的信息量之和替换为问题数乘以固定的二元熵 H₂(1/3)，沿用原 q、d、开销、预算及破平规则，比较所选目标或暂停是否完全一致。上述计算均是本次事后检查，不构成预注册检验、独立重复或新结果门槛。数值仅覆盖固定问题菜单和布局族。
- 编码分母时，一轮检查属于同一练习轨迹。不同方法共享潜在结果。Brier 的独立分组是根，432 条资格结果各计一次，不能按 12 次检查扩大分母。1,152 是决策评分情境数。

## 复算命令

```bash
cd /data/zl202621/KECRL
set -eo pipefail
source scripts/storage_env.sh
export W=/home/zl202621/kecrl_ssd/KECRL
sha256sum --quiet -c logs/mars-{adaptive,schema,decision,sharing}-20261222/*.sha256
/opt/anaconda3/bin/python -B - <<'PY'
import csv, hashlib, json, math, os, statistics as st
from pathlib import Path
from scipy.stats import t

W = Path(os.environ["W"])
P = W/"paper/icml-cn-20261220"
def read(p):
    return json.loads(Path(p).read_bytes())
def verify(index, directory):
    lines = index.read_text().splitlines()
    for row in lines:
        h, f = row.split(maxsplit=1)
        with (directory/f).open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == h, f
    return len(lines)
def ci(label, xs):
    n = len(xs)
    m = st.mean(xs)
    err = t.ppf(.975, n-1)*st.stdev(xs)/math.sqrt(n)
    print(label, n, *(round(float(x),6) for x in (m, m-err, m+err)))
def table(key, n):
    with (P/"data"/(key+".csv")).open() as f:
        rows = [{k:float(v) for k,v in r.items()} for r in csv.DictReader(f)]
    assert len(set(r["root"] for r in rows)) == len(rows) == n
    return rows

print("paper", verify(P/"SHA256SUMS",W))
print("Mars",sum(verify(p,Path.cwd()) for p in Path("logs").glob("mars-*/receipts.sha256")))
a,b = table("A6",40),table("B4",48)
for k in ("Static","K-only","S-only","Full"):
    print(k,sum(r[k+"_wins_of_8"] for r in a))
ia=[100*(r["Full_wins_of_8"]-r["K-only_wins_of_8"]-r["S-only_wins_of_8"]+r["Static_wins_of_8"])/8 for r in a]
assert all(i==r["interaction_pp"]==50*(r["evolved_target_registered"]-r["fixed_target_registered"]) for r,i in zip(a,ia))
ci("A6 pp",ia)
ci("B4 D-C pp",[100*(r["D_wins_of_24"]-r["C_wins_of_24"])/24 for r in b])
ci("B4 C-D steps",[r["C_steps"]-r["D_steps"] for r in b])
for k in ("C_wins_of_24","D_wins_of_24","C_steps","D_steps","C_updates","D_updates","D_fallback"):
    print(k,sum(r[k] for r in b))
assert all(r["C_steps"]<r["D_steps"] for r in b)
data=read(P/"data/tables.json")
z=read(W/"logs/crafter-knowledge-skill-bridge-v2/formal-dev4-native-v2/independent-audits-v3/000001/audit.json")
assert {k:v["wins"] for k,v in z["arm"].items()}==data["historical"]["bridge2"]
for key in ("C-B","D-C"):
    print("bridge2",key,z["paired"][key]["mean_rate_difference"],z["paired"][key]["sign_test"]["holm_p_value"])
v=Path("results/mars-decision-20261222")
s=Path("results/mars-sharing-20261222")
choice=read(v/"choice/records.json")
assert hashlib.sha256((v/"choice/records.json").read_bytes()).hexdigest()==read(s/"history/records.json")["previous"]
h=math.log2(3)-2/3
menus=[o for root in choice["roots"] for row in root["rows"] for o in row["options"].values()]
bits=[x for o in menus for _,x in o["questions"]]
print("menus, pending instances, max bit discrepancy",len(menus),len(bits),max(abs(x-h) for x in bits))
assert all(math.isclose(x,h,abs_tol=1e-12,rel_tol=0) for x in bits)
def count_only(bids,menu,old,model):
    positive=[]
    for key,bid in bids.items():
        n=len(menu[key]["questions"])
        if model is None:
            q,delta,cost,identity=bid["q"],bid["delta"],bid["expected_steps"],bid["spi"]
        else:
            cost,identity=bid["cost"],bid["key"]
            q,delta=(1.,0.) if key==old else (model[identity]["q"],model[identity]["delta"])
        net=q*(n*h)+.4*delta-.045*cost
        if net>0 and bid["cap"]<=36:
            positive.append((-net,cost,identity,key))
    return min(positive)[3] if positive else None

locked=read(s/"history/records.json")
assert len(locked["roots"])==len(choice["roots"])==12
for name in ("v11","independent","pooled","adaptive","binary"):
    total,agree=0,0
    for a,b in zip(choice["roots"],locked["roots"]):
        for j,row in enumerate(a["rows"]):
            if name=="v11":
                options,model=row["choices"],None
            else:
                options=[x[j][name] for x in b["choices"]]
                model=b["predictions"][name]
            for opt in options:
                target=count_only(opt["bids"],row["options"],a["roles"][0],model)
                agree+=int(target==opt["target" if model is None else "selected"])
                total+=1
    assert total==(192 if name=="v11" else 288)
    print("count-only matches",name,agree,total)
d=read(s/"analysis.json")
assert len(d["roots"])==12
for m,rows in d["decisions"].items():
    assert len(rows)==1152
    for i,root in enumerate(d["roots"]):
        part=[r for r in rows if r["root"]==i]
        assert len(part)==96
        for r in part:
            assert math.isclose(r["value"],r["pairs"]*h+.4*r["delta"]-.045*r["steps"],abs_tol=1e-9)
        assert math.isclose(st.mean(x["value"] for x in part),root[m]["mean_value"],abs_tol=1e-10)
    print(m,"mean excluding competence",round(st.mean(r["pairs"]*h-.045*r["steps"] for r in rows),6))
for other in ("independent","pooled","binary"):
    for metric in ("brier","mean_value"):
        diff=[r["adaptive"][metric]-r[other][metric] for r in d["roots"]]
        ci("adaptive minus "+other+" "+metric,diff)
    x,y=d["totals"]["adaptive"],d["totals"][other]
    print("decomposition",other,*(round(z,6) for z in (
        h*(x["pairs"]-y["pairs"])/1152,.4*(x["mean_delta"]-y["mean_delta"]),
        -.045*(x["steps"]-y["steps"])/1152)))
PY
```

## 本机输出

```text
paper 37
Mars 649
Static 28.0
K-only 56.0
S-only 156.0
Full 312.0
A6 pp 40 40.0 33.522205 46.477795
B4 D-C pp 48 0.868056 -0.895991 2.632103
B4 C-D steps 48 -54.145833 -59.020863 -49.270804
C_wins_of_24 1076.0
D_wins_of_24 1086.0
C_steps 172839.0
D_steps 175438.0
C_updates 13824.0
D_updates 11520.0
D_fallback 0.0
bridge2 C-B 0.3368055555555556 0.0009765625
bridge2 D-C 0.034722222222222224 0.375
menus, pending instances, max bit discrepancy 240 468 1.1102230246251565e-16
count-only matches v11 192 192
count-only matches independent 288 288
count-only matches pooled 288 288
count-only matches adaptive 288 288
count-only matches binary 288 288
adaptive mean excluding competence 1.222388
binary mean excluding competence 1.176049
independent mean excluding competence 1.210609
pooled mean excluding competence 1.090713
adaptive minus independent brier 12 0.007495 -0.003198 0.018187
adaptive minus independent mean_value 12 0.014383 -0.021079 0.049845
decomposition independent 0.01674 0.002604 -0.004961
adaptive minus pooled brier 12 -0.072828 -0.090325 -0.055331
adaptive minus pooled mean_value 12 0.1234 0.059061 0.18774
decomposition pooled 0.060582 -0.008275 0.071094
adaptive minus binary brier 12 -0.003912 -0.012643 0.004819
adaptive minus binary mean_value 12 0.039742 0.011764 0.06772
decomposition binary 0.010363 -0.006597 0.035977
```
