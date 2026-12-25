"""Compact paired, root-level tables for the v23 and v23.1 development runs."""

from pathlib import Path
from statistics import mean
import csv, io, sys
from experiments.audit_mars_ab_v23 import load, contrast
from experiments.mars_ab_v23 import B_ARMS, A_ARMS, GROUPS


def store(path, raw):
    if path.exists():
        assert path.read_bytes() == raw
    else:
        with path.open("xb") as f:
            f.write(raw)


def run(root, stage):
    base = root / stage
    newer = root / "probe-v231" / stage
    old = load(base / "summary.json")
    new = load(newer / "summary.json")
    n = GROUPS[stage][0]
    original = [load(base / f"audit-{i}.json") for i in range(n)]
    probe = [load(newer / f"audit-{i}.json") for i in range(n)]
    for arm in B_ARMS:
        for i in range(n):
            saved = load(newer / f"{i}-{arm}" / "run.json")
            assert sum(x[2] for x in saved["rows"]) == GROUPS[stage][2]
            assert load(newer / f"{i}-{arm}" / "repeat.json")["rows"] == saved["rows"]
    table = io.StringIO()
    writer = csv.writer(table, lineterminator="\n")
    writer.writerow(
        [
            "version",
            "root",
            "group",
            "arm",
            "steps",
            "mean_alive_per_life",
            "stocked",
            "visited",
            "coverage_A",
            "error_auc",
            "t0",
            "t25",
            "t50",
            "t75",
            "t100",
            "forgetting",
            "backward_change",
            "early",
            "kept",
            "retention",
            "deaths_B",
            "probes_issued_v231",
            "probes_aborted_v231",
        ]
    )
    for g, arms, docs, version in [
        ("A", A_ARMS, original, "v23"),
        ("B", B_ARMS, original, "v23"),
        ("B", B_ARMS, probe, "v23.1"),
    ]:
        for i, doc in enumerate(docs):
            for arm in arms:
                r = doc[g][arm] if version == "v23" else doc[arm]
                writer.writerow(
                    [
                        version,
                        i,
                        g,
                        arm,
                        r["steps"],
                        r["alive"],
                        r["stocked"],
                        r["visited"],
                        r.get("coverage"),
                        r["auc"],
                        *r["curve"],
                        r["forget"],
                        r["backward"],
                        r["early"],
                        r["kept"],
                        r["retention"],
                        r.get("deaths"),
                        r.get("issued"),
                        r.get("aborted"),
                    ]
                )
    store(newer / "roots.csv", table.getvalue().encode())
    output = []
    w = output.append
    w("# 目标位置核对后的 B 组复跑")
    w("\n[修正范围](probe.md) · [原批结果](report.md) · [逐根表](roots.csv)")
    w(
        "\n沿用原地图、固定评分问题与预算。复跑属于观察结果后的敏感性检验，不作为第二批独立样本。探针发出前再次确认位置和材料，离线逐次核对。均值按根等权，原面积和复跑面积越低越好，配对差为复跑中对照减主方法。"
    )
    w(
        "\n|臂|原面积|复跑面积|复跑差 [95% 区间]|逐步面积|发出探针|取消探针|死亡|累计到访|成功复用 SPI|\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    )
    for a in B_ARMS:
        x = new[a]
        d = x["diff"]
        delta = (
            "参照"
            if a == "kecrl"
            else f"{d['mean']:+.5f} [{d['lo']:.5f}, {d['hi']:.5f}]"
        )
        w(
            f"|{a}|{old['B'][a]['auc']:.6f}|{x['auc']:.6f}|{delta}|{x['exact_auc']:.6f}|{x['issued']:.2f}|{x['aborted']:.2f}|{x['deaths']:.2f}|{x['visited']:.2f}|{x['reused']:.2f}|"
        )
    w("\n## 持续学习与成本")
    w(
        "\n|臂|0%|25%|50%|75%|100%|旧题遗忘|回顾改善|早期 SPI 数|末期再成功|有效根|保持率|练习步|资格步|复用步|\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    )
    for a in B_ARMS:
        rows = [r[a] for r in probe]
        curve = "|".join(f"{mean(v):.5f}" for v in zip(*(r["curve"] for r in rows)))
        retention = [x["retention"] for x in rows if x["retention"] is not None]
        keep = f"{mean(retention):.1%}" if retention else "—"
        costs = "|".join(
            f"{mean(x['costs'].get(k,0) for x in rows):.2f}"
            for k in ("practice", "check", "reuse")
        )
        w(
            f"|{a}|{curve}|{mean(x['forget'] for x in rows):.5f}|{mean(x['backward'] for x in rows):.5f}|{sum(x['early'] for x in rows)}|{sum(x['kept'] for x in rows)}|{len(retention)}|{keep}|{costs}|"
        )
    w(
        "\n早期 SPI 与末期再次成功按全部根计数，保持率按有早期技能的根等权。行为保持受后续调用机会影响，不能替代冻结控制器再测试。"
    )
    if stage == "batch":
        w("\n## 主批其他诊断")
        w("\n以下为原 v23 的事后描述性根差与 95% 区间。未作多重检验，不新增主张。")
        w("\n|比较|读数|差值|区间|\n|---|---|---:|---:|")
        for g, a, b, keys in [
            ("A", "context", "reset", ("alive", "growth", "visited")),
            ("A", "context", "original", ("alive", "auc")),
            ("A", "context", "random_lib", ("alive", "auc")),
            ("B", "kecrl", "reuse", ("deaths", "visited", "stocked", "autonomous_auc")),
            ("B", "kecrl", "eer", ("deaths", "visited", "stocked", "autonomous_auc")),
        ]:
            for k in keys:
                x = contrast([d[g][a][k] - d[g][b][k] for d in original])
                w(
                    f"|{g} {a} − {b}|{k}|{x['mean']:+.5f}|[{x['lo']:.5f}, {x['hi']:.5f}]|"
                )
    store(newer / "probe-results.md", ("\n".join(output) + "\n").encode())


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2])
