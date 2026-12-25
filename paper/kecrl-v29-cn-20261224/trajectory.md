# 从划水到取证的轨迹复算

[返回中文短稿](manuscript.md) · [冻结实验全表](../../docs/kecrl-icml-final-v29-20261224/matrix.md)

本文只读回放已经发布的 v29 正式实验。编号为 0 的空库受体用于展示具体决策。以下位置、材料和相邻决策统计为撰稿时的事后描述，不进入事前检验。统计对象为全部 64 条 cold_full 轨迹，包含没有成功调用的根。

|事件|次数|至少发生一次的根数|
|---|---:|---:|
|调用已登记的技能|682|62|
|调用成功|679|61|
|到达后至少有一个此前未见的位置进入视野|530|57|
|上述位置中出现本任务流此前未见的材料种类|13|11|
|紧接着的一次决策从上述新位置获得评测相关样本|107|49|

位置按同一生命的局部坐标去重。此前观测包括每个原子动作前的所在格与可辨认材料的邻格，边界和被遮挡的邻格不计入。新位置以成功调用结束时可见的邻格为准。材料种类的历史跨生命累积。最后两行分别描述位置带来的新材料和下一次行动取得的有效样本，可以重叠。107 次中可以有对已有问题的重复取样，这个数字只覆盖下一次决策，并不代表新增规律数量或相对于其他路线的净增益。

第 0 根首次尝试直接进入水格失败。在第 27、29、34 步，三个不同水格的普通移动均未成功，知识库对直接移动成功概率的估计由 1/2 依次降到 1/3、1/4 和 1/5。第 44 步首次划水成功。划水和普通移动是不同的动作，前者的成功不会冲销后者的失败记录。第 58 步刚看到的草地坐标为 (15, 0)，第 59 步形成了该位置的通行证据。

## 复算方法

在规范目录 `/data/zl202621/KECRL` 中用 Python 3.10 运行下方代码。只用标准库，读取的每份文件都与正式回执校验。脚本打印第 0 根的片段，以及全量事件数和涉及根数。未调用模拟器或修改实验档案。

```python
import gzip
import json
from pathlib import Path
from hashlib import sha256
from collections import Counter

root = Path("results/kecrl-icml-final-v29-20261224")
receipt = (root / "receipt.json").read_bytes()
assert sha256(receipt).hexdigest() == "3f6cd6334b0d77df0ba40634d1cc8c47247d7d3768b719e8af8c42781a130067"
hashes = json.loads(receipt)["files"]

def read(name):
    data = (root / name).read_bytes()
    assert sha256(data).hexdigest() == hashes[name]
    return json.loads(gzip.decompress(data))

directions = dict(right=(1, 0), down=(0, 1), left=(-1, 0), up=(0, -1))

def visible(obs):
    x, y = obs["pos"]
    return {(x+dx, y+dy): obs["near"][d] for d, (dx, dy) in directions.items()
            if obs["near"][d] not in ("occupied", "edge")}

totals, streams = Counter(), Counter()
for i in range(64):
    questions = {(p["kind"], p["tile"], p["field"]) for p in read(f"panel/{i}-panel-held.gz")}
    assert len(questions) == 20
    counts = Counter()
    materials = set()
    for life in read(f"target/{i}-cold-full.gz"):
        seen = set()
        t = life["offset"]
        obs = life["initial"]
        samples = {step: (tuple(pos[1:]), z) for step, a, z, f, y, source, pos in life["evidence"]
                   if (a, z, f) in questions}
        records = life["records"]
        for j, r in enumerate(records):
            d = r["d"]
            first = t + 1
            for e in r["events"]:
                previous = visible(obs)
                seen.update(previous)
                seen.add(tuple(obs["pos"]))
                materials.update(previous.values())
                materials.add(obs["here"])
                obs = e["after"]
                t += 1
            if i == 0 and t in (50, 53, 56):
                assert d["kind"] == "probe" and d["tile"] == "water"
                assert obs["inventory"]["drink"] == 9 and t not in samples
            if i == 0 and 26 <= t <= 61:
                print(first, t, d["kind"], d.get("tile"), obs["pos"],
                      obs["inventory"]["drink"], r["result"], samples.get(t))
            if d["kind"] != "reuse":
                continue
            counts["calls"] += 1
            if not r["result"]["success"]:
                continue
            counts["success"] += 1
            now = visible(obs)
            new = {(p, z) for p, z in now.items() if p not in seen}
            if i == 0 and t == 58:
                assert ((15, 0), "grass") in new
                assert samples[59] == ((15, 0), "grass")
            if new:
                counts["position"] += 1
                counts["material"] += int(any(z not in materials for p, z in new))
                if j+1 < len(records):
                    stop = t + len(records[j+1]["events"])
                    counts["sample"] += int(any(samples.get(k) in new for k in range(t+1, stop+1)))
        assert t == life["offset"] + life["steps"]
    assert t == 4200
    totals.update(counts)
    streams.update(k for k, n in counts.items() if n)
assert totals["calls"] == 682 and totals["success"] == 679
print(totals, streams)
```
