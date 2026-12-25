"""Read-only aggregation with separately recorded diagnostics and an exclusive report."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean, median
from hashlib import sha256
import sys, os, json
from experiments.audit_mars_ab_v23 import load, publish, GROUPS, contrast
from experiments.diagnose_mars_ab_v23 import diagnose


def fmt(v, n=4):
    return "—" if v is None else f"{v:.{n}f}"


def diagnose_one(args):
    root, stage, i = args
    row = diagnose(root, stage, i)
    publish(root / stage / f"diagnostic-{i}.json", row)
    return row


def text_report(root, stage, diag):
    base = root / stage
    report = load(base / "summary.json")
    n = report["n"]
    rows = [load(base / f"audit-{i}.json") for i in range(n)]
    b = report["B"]
    a = report["A"]
    cost = report["cost"]
    lines = []
    write = lines.append
    write("# KECRL · Mars v23 夜间验收")
    write(
        f"\n开发批 {stage}，每组 {n} 个配对根。[协议](protocol.md) · [预检](pilot.md) · [补充诊断](diagnostics.md) · [复核说明](readme.md)"
    )
    if stage == "batch":
        comparisons = report["contrasts"]
        passing = all(
            comparisons[q]["holm"] <= 0.05 and comparisons[q]["mean"] >= 0.005
            for q in ("reuse", "eer")
        )
        write(
            "\n**"
            + (
                "双对照开发门通过，需独立确认。"
                if passing
                else "双对照开发门未通过。现阶段不能主张选择性技能发展带来额外认知优势。"
            )
            + "**"
        )
        write(
            "\nB 主终点为五个等距实付步数点的平均 Brier 误差曲线面积，低为好。下表以对照减 KECRL 为正向。根差 95% 百分位区间、精确符号翻转单侧检验及两项 Holm 调整。"
        )
        write(
            "\n|主对照|对照面积|KECRL 面积|根差 [95% 区间]|胜/平/负|调整 p|\n|---|---:|---:|---:|---:|---:|"
        )
        for k in ("reuse", "eer"):
            x = comparisons[k]
            write(
                f"|{k}|{b[k]['auc']:.6f}|{b['kecrl']['auc']:.6f}|{x['mean']:+.6f} [{x['lo']:.6f}, {x['hi']:.6f}]|{x['wins']}/{x['ties']}/{n-x['wins']-x['ties']}|{x['holm']:.6f}|"
            )
    write("\n## A · 从空经验获得和保留技能")
    write(
        "\n三类目标按取食、饮水、精力排列。资格后须在后续生命至少成功复用一次。纯随机、每生重置无法按设计取得跨生资格，应和两个同库探索对照区分。"
    )
    write(
        "\n|方法|覆盖率|各类成功复用根数|平均存活步|首末窗变化|到访数|食水均正步|每根实付步|\n|---|---:|---:|---:|---:|---:|---:|---:|"
    )
    for k, x in a.items():
        counts = " / ".join(
            str(x["first_count"][z]) for z in ("food", "drink", "energy")
        )
        write(
            f"|{k}|{x['coverage']:.2%}|{counts}|{x['alive']:.2f}|{x['growth']:+.2f}|{x['visited']:.2f}|{x['stocked']:.2f}|{x['steps']:.1f}|"
        )
    if stage == "batch":
        write("\n情境组减同库对照的覆盖率配对差，单位为百分点，仅作描述。")
        for k in ("random_lib", "curious_lib", "original"):
            c = report["acquisition"][k]
            write(
                f"\n- {k} 为 {100*c['mean']:+.2f} [{100*c['lo']:.2f}, {100*c['hi']:.2f}]。"
            )
    write("\n### 独立风险干预")
    write(
        "\n下表为 24 步内掉血预测的末期 Brier，低为好。后三种读出共用已见轨迹。清空和纯随机在跨生命边界给出未知预测。独立设置的初态不参加在线学习。"
    )
    write(
        "\n|方法|频率|时间位置|动作和邻域读出|健康对照|缺食|缺水|缺精力|邻近危险|\n|---|---:|---:|---:|---:|---:|---:|---:|---:|"
    )
    for k, x in a.items():
        vals = [x["a2"][z] for z in ("frequency", "age", "local")]
        vals += [
            mean(x["a2_cases"][z + "/" + op] for op in ("sleep", "noop"))
            for z in ("control", "food", "drink", "energy", "danger")
        ]
        write("|" + k + "|" + "|".join(map(fmt, vals)) + "|")
    write("\n## B · 相同基础生存库和交互预算")
    write(
        "\n脚本拥有额外语义信息。去公共证据仅移除库直接贡献的观测，保留间接轨迹影响。逐步面积和两类响应终点是补充诊断。"
    )
    write(
        "\n|方法|主面积|逐步面积|去公共证据面积|资源误差|移动误差|覆盖题/20|三点一致题/20|注册|成功复用 SPI|\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    )
    for k, x in b.items():
        vals = [mean(r["B"][k][z] for r in diag) for z in ("exact_auc", "do", "move")]
        write(
            f"|{k}|{x['auc']:.6f}|{vals[0]:.6f}|{x['autonomous_auc']:.6f}|{vals[1]:.6f}|{vals[2]:.6f}|{x['covered']:.2f}|{x['correct_supported']:.2f}|{x['registrations']:.2f}|{x['reused']:.2f}|"
        )
    write(
        "\n三点一致要求至少三个不同位置，并且评分样本响应一致、预测误差绝对值不超过 0.2。它不等同于发现确定性规律。"
    )
    write(
        "\n|方法|公共库步|练习步|资格步|复用步|死亡次数|食水均正步|跨图累计到访|\n|---|---:|---:|---:|---:|---:|---:|---:|"
    )
    for k, x in b.items():
        write(
            f"|{k}|{x['shared']:.1f}|{x['practice']:.1f}|{x['costs'].get('check',0):.1f}|{x['costs'].get('reuse',0):.1f}|{x['deaths']:.2f}|{x['stocked']:.1f}|{x['visited']:.1f}|"
        )
    if stage == "batch":
        write("\n其他对照及消融均为配对差的描述性区间，不追加显著性主张。")
        write(
            "\n|对照减主方法|五点面积差|95% 区间|主方法胜/平/负|\n|---|---:|---:|---:|"
        )
        for k, c in comparisons.items():
            if k not in ("reuse", "eer"):
                write(
                    f"|{k}|{c['mean']:+.6f}|[{c['lo']:.6f}, {c['hi']:.6f}]|{c['wins']}/{c['ties']}/{n-c['wins']-c['ties']}|"
                )
    t, u, v = [
        sum(r["B"]["kecrl"].get(k, 0) for r in diag)
        for k in ("sample", "different", "flip")
    ]
    write(
        f"\n同状态清空响应计数，在 {t} 个抽查点改变了 {u} 次计划，其中是否练习翻转 {v} 次。仅说明行动敏感性。"
    )
    write("\n## 持续学习")
    write(
        "\n固定面板的误差曲线。遗忘为末期减旧题历史最低误差，越小越好。回顾改善为首四分之一减末期误差，正值较好。各臂旧题集合可能不同。保持率只平均早期已有可复用能力的根。末三列为重复使用、未调用及调用但未成功的早期类别或 SPI 总数。"
    )
    write(
        "\n|组/方法|0%|25%|50%|75%|100%|遗忘|回顾改善|旧题根数|保持率|有效根|再成功|未调用|调用未成|\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    )
    for group in ("A", "B"):
        for k, x in report[group].items():
            more = [
                sum(r[group][k][j] for r in diag)
                for j in ("retained", "not_called", "unsuccessful")
            ]
            values = "|".join(map(fmt, x["curve"]))
            write(
                f"|{group}/{k}|{values}|{fmt(x.get('forget'))}|{fmt(x.get('backward'))}|{x['old_roots']}|{fmt(x.get('retention'))}|{x['eligible_roots']}|{more[0]}|{more[1]}|{more[2]}|"
            )
    write(
        "\n首次成功复用的实付步中位数只在达到的根内计算，括号为达到根数。A 按目标类别，B 按任一新 SPI。"
    )
    for group in ("A", "B"):
        for k in report[group]:
            seq = [r[group][k]["first"] for r in rows]
            med = []
            for name in ("food", "drink", "energy") if group == "A" else ("any",):
                times = [
                    z
                    for r in seq
                    if (
                        z := (
                            min(r.values(), default=None)
                            if name == "any"
                            else r.get(name)
                        )
                    )
                    is not None
                ]
                med.append(
                    f"{name} {median(times):g} ({len(times)}/{n})"
                    if times
                    else f"{name} — (0/{n})"
                )
            write(f"\n- {group}/{k}　" + "，".join(med))
    write("\n## 运行成本与限制")
    ac, bc = [
        sum(r[group][k]["steps"] for r in rows for k in r[group])
        for group in ("A", "B")
    ]
    paid = cost["run"]["steps"]
    assert cost["repeat"]["steps"] == paid and paid >= ac + bc
    write(
        f"\nA 在线 {ac:,} 步，B 在线 {bc:,} 步，评分干预 {paid-ac-bc:,} 步，主批总计 {paid:,} 步，另付等量独立进程重放。累计工作进程 CPU {sum(z['cpu'] for z in cost.values())/3600:.2f} 核时，首个任务至末个重放结束 {(cost['repeat']['finish']-cost['run']['start'])/60:.1f} 分钟。无 GPU 训练。"
    )
    write(
        "\nA 的风险读出是对现有经历的离线测量。B 使用公开语义及人工共享规则，接触和推进为预设 SPT，任务域固定，不检验自动创造 SPT。两个组的成绩不可横向合并。重复使用同一实现只能核对确定性。所有条件和后续主张均限开发范围。"
    )
    return "\n".join(lines) + "\n"


def run(root, stage):
    with ProcessPoolExecutor(max_workers=8) as pool:
        diag = list(
            pool.map(diagnose_one, [(root, stage, i) for i in range(GROUPS[stage][0])])
        )
    raw = text_report(root, stage, diag).encode()
    target = root / stage / "report.md"
    if target.exists():
        assert target.read_bytes() == raw
    else:
        with target.open("xb") as f:
            f.write(raw)
    print("REPORT", target, sha256(raw).hexdigest(), flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else "batch")
