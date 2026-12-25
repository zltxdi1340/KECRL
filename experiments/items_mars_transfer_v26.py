"""Post-hoc, unselected per-item decomposition of the passive-readout contrast."""

from collections import Counter, defaultdict
from statistics import mean
from experiments.mars_transfer_v26 import ROOT, STAGES, artifacts, base, load
from experiments.audit_mars_return_v18 import KEY


def items(i, arm):
    bank = load(base("donor", i, "cold").with_suffix(".json"))["bank"]
    ys = defaultdict(list)
    for row in artifacts("panel", i, "panel"):
        ys[row["kind"], row["tile"], row["field"]].append(row["y"])
    history = [e for d in artifacts("target", i, arm) for e in d["evidence"]]
    new = Counter()
    wins = Counter()
    weights = (1, 2, 2, 2, 1)
    loss = Counter()
    priors = {(a, z, f): (n, h) for a, z, f, n, h in bank["K"]["rows"]}
    j = 0
    for idx, w in enumerate(weights):
        while j < len(history) and history[j][0] <= 1050 * idx:
            t, op, z, f, h, _, _ = history[j]
            new[op, z, f] += 1
            wins[op, z, f] += h
            j += 1
        for k, v in ys.items():
            n, h = priors.get(k, (0, 0))
            p = (1 + h + wins[k]) / (2 + n + new[k])
            loss[k] += w * mean((p - y) ** 2 for y in v) / 8
    actual = load(ROOT / "target" / f"score-{i}.json")["metrics"][arm]["passive"]
    assert abs(mean(loss.values()) - actual) < 1e-12
    return {k: (loss[k], new[k]) for k in ys}


def report():
    rows = [
        {a: items(i, a) for a in ("cold", "K", "S", "KS")}
        for i in range(STAGES["target"])
    ]
    print("# 事后逐题分解\n")
    print(
        "以下分析在查看汇总后追加，全部问题等权列出，不作逐题显著性推断。给四条轨迹离线加入同一供体计数，表中差值为有知识指导的轨迹误差面积减去另一条轨迹的面积，再除以 20。正数表示该题贡献了在线指导组的额外误差。新证据数是每根受体的去重均值，包含生存动作产生的样本。\n"
    )
    print(
        "|操作、材料、字段|空库新证据|K 新证据|S 新证据|KS 新证据|K 减空库的贡献|KS 减 S 的贡献|"
    )
    print("|---|---|---|---|---|---|---|")
    for k in sorted(rows[0]["K"]):
        assert k[0] == "move" or KEY[k[1]][0] == k[2]
        counts = [mean(r[a][k][1] for r in rows) for a in ("cold", "K", "S", "KS")]
        diffs = [
            mean((r[a][k][0] - r[b][k][0]) / 20 for r in rows)
            for a, b in [("K", "cold"), ("KS", "S")]
        ]
        print(
            "|"
            + "/".join(k)
            + "|"
            + "|".join(f"{v:.2f}" for v in counts)
            + "|"
            + "|".join(f"{x:+.7f}" for x in diffs)
            + "|"
        )


if __name__ == "__main__":
    report()
