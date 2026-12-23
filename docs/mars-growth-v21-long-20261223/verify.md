# v21 百生续跑复核

在 `/data/zl202621/KECRL` 使用原 CPU 环境，Python 3.10.22、NumPy 2.2.6、Mars d705e19f299a2303ff962121bf927949a58776c6。禁止用 -O 跳过断言。运行前绑定协议、执行器及旧批清单，重放和评分另有时间戳与绑定。评分实现和单次选择诊断后置，详见 [协议](protocol.md)。每个新 trace 的哈希和步数在重放日志与逐根评分中交叉验证。下列只读命令重新核对成本、资格和复用，含旧批接口预检与追加分支，不会开始新训练。

```bash
set -eo pipefail
source scripts/storage_env.sh
T=$PWD/third_party/kecrl-env-20261221
MP=$T/mpy/bin/python
PG=$PWD/results/mars-growth-v21-20261223
PL=$PWD/logs/mars-growth-v21-20261223
G=$PWD/results/mars-growth-v21-long-20261223
L=$PWD/logs/mars-growth-v21-long-20261223
export PYTHONPATH=$T/Mars:$T/warp:$PWD PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy PYGAME_HIDE_SUPPORT_PROMPT=1
for k in before traces audit busy after rechecked; do sha256sum -c "$PL/$k.sha256" --quiet; done
for k in before replay scoring after; do sha256sum -c "$L/$k.sha256" --quiet; done
"$MP" - "$PG" "$G" "$L" <<'PY'
import hashlib, json, sys
from pathlib import Path
from collections import Counter, defaultdict
p,g,l=map(Path,sys.argv[1:])
def read(f):
    return json.loads(f.read_bytes())
old={}
for task in ('check','burst','run','without'):
    files=list((p/task).rglob('trace.json'))
    old[task]=sum(read(f)['steps'] for f in files)
    print(task,len(files),old[task])
matched={}
for line in (l/'replay.log').read_text().splitlines():
    if line.startswith('MATCH '):
        _,i,j,a,n,digest=line.split()
        idx=f'{i}/{j}/{a}'
        assert idx not in matched
        matched[idx]=(int(n),digest)
assert len(matched)==4224
total=Counter()
sleep=Counter()
foods=defaultdict(Counter)
plants=Counter()
maps=set()
for i in range(16):
    audit=read(g/'audit'/f'{i}.json')
    maps.update(audit['maps'])
    key=read(p/'replay'/str(i)/'key.json')
    channel=key['channels'].index('food')
    names={v:k for k,v in key['tiles'].items()}
    for arm,rs in audit['rows'].items():
        assert len(rs)==100
        for j,r in enumerate(rs):
            file=(p if j<12 else g)/'run'/str(i)/f'{j}-{arm}/trace.json'
            if j>=12:
                idx=f'{i}/{j}/{arm}'
                digest=hashlib.sha256(file.read_bytes()).hexdigest()
                assert digest==audit['traces'][idx]
                assert matched.pop(idx)==(r['steps'],digest)
            total[arm]+=r['steps']
            if arm!='continual':
                continue
            if j>=80:
                sleep.update({k:v for k,v in r.items() if k.startswith('sleep_')})
            doc=read(file)
            born=foods[i,'ripe-plant']['registered_life']
            obs=doc['initial']
            plants['later_lives']+=int(0<born<=j)
            for row in doc['records']:
                if 0<born<=j:
                    plants['decisions']+=1
                    plants['adjacent']+=int(key['tiles']['ripe-plant'] in obs['adjacent'])
                obs=row['events'][-1]
                d=row['d']
                if d['mode'] not in ('reuse','check') or d['k']!=channel:
                    continue
                counts=foods[i,names[d['token']]]
                if row['result'].get('registered'):
                    counts['registered_life']=j+1
                if d['mode']=='reuse':
                    counts['calls']+=1
                    counts['success']+=row['result']['ok']
assert not matched and len(maps)==1600
print(total,sleep,plants)
for k,c in sorted(foods.items()):
    if c['registered_life']:
        print(k,dict(c))
main=sum(total.values())
print('main',main,'new',main-old['run'],'including repeats',2*(main+old['without'])+old['check']+old['burst'])
def stamp(k):
    return float((l/k).read_text())
for task in ('run','replay','audit'):
    sec=stamp(task+'-finish')-stamp(task+'-start')
    costs=[float(s.split()[2]) for s in (l/(task+'.log')).read_text().splitlines() if s.startswith('COST ')]
    print(task,'wall s',sec,'worker CPU s',sum(costs) if costs else None)
print('overlap accounted wall s',stamp('replay-finish')-stamp('run-start'))
PY
cat "$L/summary.log"
du -sm "$PG" "$G"
```

需要重新执行时，先通过以上检查，再在同一 shell 使用全新目录。上一次实际生成与重放重叠，以下串行便于复查。时间字段不会逐字节复现，统计终点不依赖它们。旧前缀仅重算控制器，不重复付环境步。

```bash
NEW=$(mktemp -d "$PWD/results/mars-growth-v21-long-recheck.XXXXXXXX")
mkdir "$NEW"/{run,replay,audit}
seq 0 15 | xargs -n1 -P16 "$MP" -m experiments.mars_growth_v21_long "$PG" "$NEW" > "$NEW/run.log" 2>&1
seq 0 15 | xargs -n1 -P16 "$MP" -m experiments.replay_mars_growth_v21_long "$PG" "$NEW" > "$NEW/replay.log" 2>&1
seq 0 15 | xargs -n1 -P16 "$MP" -m experiments.audit_mars_growth_v21_long "$PG" "$NEW" > "$NEW/audit.log" 2>&1
"$MP" -m experiments.audit_mars_growth_v21_long summary "$NEW" "$NEW" > "$NEW/summary.log"
diff -u "$L/summary.log" "$NEW/summary.log"
```

回归检查使用 `"$MP" -m pytest -q tests/test_mars_growth*v21*.py tests/test_mars_blind_v20.py`，扩展检查使用 `"$MP" -m pytest -q tests/test_skill_learnability_v16.py tests/test_library_capacity_v15b.py tests/test_mars*.py tests/test_knowledge_core_v2.py tests/test_knowledge_statistics_v2.py tests/test_skill_evolution.py`。两者有重叠。
