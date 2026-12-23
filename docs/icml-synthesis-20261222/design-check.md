# 成对历史设计的只读检查

[实验设计](design.md) · 2026-12-22 · 数据探索与手算例子，不计入正式样本

## 现有历史的分辨力

将 v9 首轮菜单中可见的三种邻近条件，按对应的六个产物汇总。将 12 组历史、v12 的 12 套独立估计、三种操作范围、三种旧技能身份做笛卡尔积。只比较在同一套预测与成本下，两种计算会选哪项。没有按结果挑选组合。使用 v12 的四步练习、十二步资格、每对三步上限和 36 步预算。比较原信息和、固定单位信息量计数、各历史内平均单位信息量计数。平局依次按成本、候选标识打破。

v9 采用单步布置，v12 通过实际移动改变邻近条件，作用范围不同。交叉代入只检查决策公式能否产生分歧，不向知识库导入跨范围证据。1,296 个组合均由有限历史重复构成，不能当作独立样本或有效性检验。未读 v9 评分答案或 v12 未来练习结果。

## 构造例的约束

下面的枚举不调用模拟器。假定两个待查产物都有全条件制作成功、单独不邻近树仍成功，以及六条联合缺失的制作失败记录。其余无关项可边缘化。假设族为 v9 的确定性合取前提，各候选父边先验 1/3，组内无已确认父边。令 A、B 为工作台和熔炉，a、b、c、d 为四种不同物品。六条失败的缺失集合是 {A,a}、{A,b}、{A,c}、{B,d}、{B,d}、{B,d}。重复上下文在确定性假设下只排除一次不相容解释。另一份历史对调 A、B。两项技能对应的未决问题数均为 2。用同样的示例预测 q=5/6、d=0.75，旧技能固定为 A，计算两种历史的决策。q 和 d 是演算输入，真实执行必须使用独立历史估计。脚本还检查结论是否能由按不同缺失组合数量排序的简单策略复现，例中该策略选择组合较少的一侧。

## 更严格的构造

为控制不同历史组合数，追加一组仅用于推导的例子。先观测单独缺木材时失败和单独不邻近树时成功，合取假设下木材必要、树非必要。三个不同干扰物分别记为 x、y、z。A 每次与树及一个干扰物共同缺失，B 每次与木材及同一个干扰物共同缺失，六次均观察到失败。两边各有三种不同上下文，缺失条件数量、目标缺失次数、制作失败次数相同。因 B 一侧的失败已能由缺木材解释，这些失败不再约束 B。交换 A、B 重新演算。更简单的已知必要条件过滤规则也可能利用这一结构，因此仍要与简单规则比较。

## 可重算命令

```bash
cd /data/zl202621/KECRL
set -eo pipefail
source scripts/storage_env.sh
sha256sum --quiet -c logs/mars-adaptive-20261222/learn.sha256 logs/mars-sharing-20261222/locked.sha256
python -B - <<'PY'
from collections import Counter,defaultdict
from itertools import product
from math import log2,fsum
from pathlib import Path
import json

def read(name):
    return json.loads(Path(name).read_bytes())
v9=read('results/mars-adaptive-20261222/dev/decisions.json')
v12=read('results/mars-sharing-20261222/history/records.json')
obs=defaultdict(lambda:defaultdict(list))
for event in v9:
    for q in event['arms']['scan']['path'][0]['options']:
        if q['remove'].startswith('near.'):
            obs[event['group']][q['remove'][5:]].append(q['bits'])
names=('table','tree','furnace')
assert len(obs)==len(v12['roots'])==12 and len(v9)==72
counts=Counter()
for r,root,k,old in product(range(12),v12['roots'],(1,2,3),names):
    plans=[[],[],[]]
    unit=fsum(x for z in obs[r].values() for x in z)/sum(len(z) for z in obs[r].values())
    for item in v12['bindings']:
        if item['k']!=k:
            continue
        t=item['t']
        key=item['spi']['spi_id']
        bits=obs[r][t]
        n=len(bits)
        if not n:
            continue
        pred=root['predictions']['independent'][key]
        q,d,f=(1,0,0) if old==t else (pred['q'],pred['delta'],16)
        if f+3*n>36:
            continue
        cost=f+q*3*n
        for group,amount in zip(plans,(fsum(bits),n*(log2(3)-2/3),n*unit)):
            value=q*amount+.4*d-.045*cost
            if value>0:
                group.append((-value,cost,key,t))
    chosen=[min(x)[-1] if x else None for x in plans]
    modes=['pause' if x is None else 'reuse' if x==old else 'develop' for x in chosen]
    counts['total']+=1
    for i in (1,2):
        counts['target_'+str(i)]+=chosen[i]!=chosen[0]
        counts['mode_'+str(i)]+=modes[i]!=modes[0]
    counts[modes[0]]+=1
print(dict(counts))
for swap in (False,True):
    a,b=(1,0) if swap else (0,1)
    missing=[(a,2),(a,3),(a,4),(b,5),(b,5),(b,5)]
    valid=[(z,2**(-sum(z))) for z in product([0,1],repeat=6)
           if all(z[u] or z[v] for u,v in missing)]
    vals=[]
    for i in range(2):
        p=sum(z[i]*w for z,w in valid)/sum(w for z,w in valid)
        h=-p*log2(p)-(1-p)*log2(1-p)
        val=2*h-.045*6 if i==0 else 5/6*2*h+.4*.75-.045*(16+5)
        vals.append(val)
        print('swap',swap,'AB'[i],*(round(x,6) for x in (p,h,val)))
    winner=max(range(2),key=lambda i:vals[i])
    simple=min(range(2),key=lambda i:len({v for u,v in missing if u==i}))
    print('chosen','AB'[winner],'fewest distinct omissions','AB'[simple])
# Stronger matched histories. Bits 2,3,4 are distractors, 5 is wood, 6 is tree.
for swap in (False,True):
    a,b=(1,0) if swap else (0,1)
    misses=[(a,6,j) for j in (2,3,4)]+[(b,5,j) for j in (2,3,4)]
    assert [len({x[1:] for x in misses if x[0]==i}) for i in (0,1)]==[3,3]
    rows=[(z,2**(-sum(z))) for z in product([0,1],repeat=7)
          if z[5] and not z[6] and all(any(z[i] for i in m) for m in misses)]
    for i in (0,1):
        p=sum(z[i]*w for z,w in rows)/sum(w for z,w in rows)
        h=-p*log2(p)-(1-p)*log2(1-p)
        val=2*h-.045*6 if i==0 else 5/6*2*h+.4*.75-.045*(16+5)
        print('matched',swap,'AB'[i],*(round(x,6) for x in (p,h,val)))
PY
```

## 本机输出

```text
{'total': 1296, 'target_1': 22, 'mode_1': 0, 'target_2': 22, 'mode_2': 0, 'reuse': 1092, 'develop': 204}
swap False A 0.931034 0.362051 0.454103
swap False B 0.6 0.970951 0.973251
chosen B fewest distinct omissions B
swap True A 0.6 0.970951 1.671901
swap True B 0.931034 0.362051 -0.041581
chosen A fewest distinct omissions A
matched False A 0.931034 0.362051 0.454103
matched False B 0.333333 0.918296 0.885493
matched True A 0.333333 0.918296 1.566592
matched True B 0.931034 0.362051 -0.041581
```
