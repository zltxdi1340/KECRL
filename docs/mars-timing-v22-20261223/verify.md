# v22 对照与复算

在 `/data/zl202621/KECRL` 执行，CPU、Python 3.10.22、NumPy 2.2.6、Mars d705e19f299a2303ff962121bf927949a58776c6。使用原匿名观察接口，固定世界和行为代码。在该目录保留 run 的每生匿名轨迹、逐根审计、重放解码表以及日志。执行器与开发协议绑定在运行前，评分实现另行绑定。审计须保留 Python 断言。控制器不接收解码表。

## 已有结果的只读复算

```bash
set -eo pipefail
source scripts/storage_env.sh
T=$PWD/third_party/kecrl-env-20261221
MP=$T/mpy/bin/python
G=$PWD/results/mars-timing-v22-20261223
L=$PWD/logs/mars-timing-v22-20261223
export PYTHONPATH=$T/Mars:$T/warp:$PWD PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy PYGAME_HIDE_SUPPORT_PROMPT=1
for k in before scoring traces alignment scoring-aligned after; do sha256sum -c "$L/$k.sha256" --quiet; done
"$MP" - "$G" "$L" <<'PY'
import sys,json
from pathlib import Path
from statistics import mean
from collections import Counter
g,l=map(Path,sys.argv[1:])
s=json.loads((g/"summary-aligned.json").read_text())
docs=[json.loads((g/"audit-aligned"/f"{i}.json").read_text()) for i in range(16)]
for arm,r in s["means"].items():
    print(arm,{k:round(v,4) for k,v in r.items()})
    print('counts', {k:sum(x[k] for d in docs for x in d['rows'][arm]) for k in ('calls','ok','offers','incorrect_h','no_support')})
for arm,d in s['contrasts'].items():
    print(arm,d['alive'])
print('steps',s['steps'],sum(s['steps'].values()))
for now in [True,False]:
    ys=[g['result'] for d in docs for g in d['train'] if g['now']==now]
    print('training',now,len(ys),{k:round(mean(y[k] for y in ys),4) for k in ys[0]})
pairs=[p['arms'] for d in docs for p in d['forks']]
print('first',len(pairs),Counter((p['context']['now'],p['pooled']['now']) for p in pairs))
print('effects',s['effects'])
for a,r in s['local'].items():
    print(a,{k:round(v,5) for k,v in r.items()})
print('within-root variation',sum(0<d['means']['context']['calls']<d['means']['context']['offers'] for d in docs))
print('context > or < pooled on first fork',Counter((p['context']['utility']>p['pooled']['utility'])-(p['context']['utility']<p['pooled']['utility']) for p in pairs))
for k in ["run","replay","aligned","repeat"]:
    t=lambda part:float((l/(k+'-'+part)).read_text())
    cpu=sum(float(r.split()[2]) for r in (l/(k+'.log')).read_text().splitlines() if r.startswith('COST '))
    print(k,'wall, worker CPU',t('finish')-t('start'),cpu)
print('elapsed',float((l/'replay-finish').read_text())-float((l/'run-start').read_text()))
PY
"$MP" -m experiments.readout_mars_timing_v22 "$G"
```

## 全新重建

仅在需要重新付出物理交互成本时运行以下命令。首轮生成与重放在独立进程中重叠执行，重建也可串行。两次使用同一控制器实现，验证确定性，离线评分另行计算收益与选择。日志中的耗时可不同。

```bash
NEW=$(mktemp -d "$PWD/results/mars-timing-v22-recheck.XXXXXXXX")
mkdir "$NEW"/{run,replay,audit-aligned,aligned,repeat,logs}
for k in run replay; do
    seq 0 15 | xargs -P16 -n1 "$MP" -m experiments.mars_timing_v22 "$NEW" "$k" > "$NEW/logs/$k.log" 2>&1
done
for k in aligned repeat; do
    seq 0 15 | xargs -P16 -n1 "$MP" -m experiments.mars_timing_v22_aligned "$NEW" "$k" > "$NEW/logs/$k.log" 2>&1
done
"$MP" -m experiments.audit_mars_timing_v22_aligned "$NEW" "$NEW/logs"
cmp "$NEW/summary-aligned.json" "$G/summary-aligned.json"
"$MP" -m pytest -q tests/test_mars_timing_v22*.py tests/test_audit_mars_timing_v22.py
```

## 审计记录

v22 的原始评分命令为 `"$MP" -m experiments.audit_mars_timing_v22 "$G" "$L"`，在原 off 首机会分支一致性断言处停止，未写入汇总。v22.1 分析使用 [补充协议](alignment.md) 和新入口。summary-aligned.json 的 contrasts 保留原 off，effects 使用同步 aligned。aligned 使用空的比较表强制暂缓，因而不计为学习器样本不足。汇总后只读诊断按每张图第一次情境组执行而同步组暂缓的时刻比较。对使用时机不作独立确认性推断。

早期单元测试中，曾把出生读数写入前后的记忆混作同一状态，另一个随机门测试曾让两个读数同时下降，导致无法确定终止通道。修正测试构造后通过。旧失败记录保留。完整回归命令如下。

```bash
"$MP" -m pytest -q tests/test_skill_learnability_v16.py tests/test_library_capacity_v15b.py tests/test_mars*.py tests/test_audit_mars_timing_v22.py tests/test_knowledge_core_v2.py tests/test_knowledge_statistics_v2.py tests/test_skill_evolution.py
```
