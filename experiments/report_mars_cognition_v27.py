"""Markdown tables, including a descriptive split of initial evidence density."""

from statistics import mean
from collections import Counter
from experiments.mars_cognition_v27 import (
    OUT,
    ROOT,
    ARMS,
    KEYS,
    STAGES,
    base,
    digest,
    load,
    validate_inputs,
    verify,
    build_panel,
    prior_state,
    direction,
    decision_log,
    replay,
    errors,
    Path,
)
from experiments.stats_mars_icml_v25 import contrast


def table(title, header, rows):
    print("### " + title + "\n")
    print("|" + header + "|")
    print("|" + "---|" * (1 + header.count("|")))
    for row in rows:
        print("|" + "|".join(row) + "|")
    print()


def averages(stage, view, columns):
    data = load(OUT / "summary.json")[stage]
    for arm in ARMS[stage]:
        row = [arm]
        for k in columns.split():
            d = data[arm][view][k]
            if not d["roots"]:
                row.append("—")
                continue
            digits = 6 if k.endswith(("auc", "end")) else 3
            s = f"{d['mean']:.{digits}f}"
            if d["roots"] != STAGES[stage]:
                s += f" ({d['roots']})"
            row.append(s)
        yield row


def by_density(state):
    out = {
        "未观测": [],
        "仅 1 至 2 次": [],
        "至少 3 次但方向未定": [],
        "方向已有判断": [],
    }
    for k, (n, h) in state.items():
        name = (
            "未观测"
            if not n
            else (
                "仅 1 至 2 次"
                if n < 3
                else (
                    "至少 3 次但方向未定" if direction(n, h) is None else "方向已有判断"
                )
            )
        )
        out[name].append(k)
    return out


def density():
    data = load(OUT / "roots.json")["target"]
    groups = {}
    types = Counter()
    arms = ("cold", "K", "S", "KS")
    for i in range(STAGES["target"]):
        state = prior_state(
            load(base("donor", i, "cold").with_suffix(".json"))["bank"]["K"]["rows"]
        )
        panel = build_panel(verify("panel", i, "panel")[1])
        parts = by_density(state)
        types.update("/".join(k) for k in KEYS if direction(*state[k]) is None)
        records = {k: dict(size=len(v)) for k, v in parts.items()}
        for a in arms:
            probes, samples, _ = decision_log(verify("target", i, a)[1])
            shots, _ = replay(state, probes, samples)
            for k, v in parts.items():
                records[k][a] = errors(shots, panel, v)["auc"]
            avg = sum(r["size"] * r[a] for r in records.values() if r["size"]) / len(
                KEYS
            )
            assert abs(avg - data[i][a]["common"]["auc"]) < 1e-12
        for k, r in records.items():
            if r["size"]:
                groups.setdefault(k, []).append(r)
    print("## 按起点观测次数再拆分\n")
    print(
        "这部分在第一轮回放后追加。对同一供体的固定题群重新计算全程误差，分组只读供体计数。同一根内题目等权，有该类题的根等权。不同组的有效根数不同。\n"
    )

    def rows():
        for k, rs in groups.items():
            yield [
                k,
                str(len(rs)),
                str(sum(r["size"] for r in rs)),
                *[f"{mean(r[a] for r in rs):.6f}" for a in arms],
            ]

    table("统一起点分组", "供体状态|有效根|根题组合|空库轨迹|K|S 轨迹|KS", rows())
    table(
        "初始方向未定题构成",
        "操作、材料、字段|根数",
        ([k, str(n)] for k, n in sorted(types.items())),
    )
    for a, b in [("K", "cold"), ("KS", "S")]:
        table(
            f"{a} 减 {b} 的组内面积差",
            "供体状态|差值|描述性 95% 区间",
            (
                [k, f"{s['mean']:+.6f}", f"[{s['lo']:+.6f}, {s['hi']:+.6f}]"]
                for k, rs in groups.items()
                for s in [contrast([r[a] - r[b] for r in rs])]
            ),
        )


def main():
    validate_inputs()
    assert all(
        digest(Path(f)) == h for f, h in load(OUT / "receipt.json")["files"].items()
    )
    print("# v27 全部探索性读数\n")
    print("[分析结论](results.md) · [指标定义与边界](framework.md)\n")
    print(
        "每行取配对根均值。误差越低越好。通过指有方向判断且与 4 次一致的外部结果相符。混合指外部结果有分歧。未判只计外部结果一致而内部未达到方向门槛的题。表内括号为有效根数，空缺表示无可评价题目。\n"
    )
    for stage, view, title in [
        ("target", "live", "Mars 实际持有，48 根"),
        ("target", "common", "Mars 统一供体起点，48 根"),
        ("craft", "live", "Crafter 空起点，24 根"),
    ]:
        print("## " + title + "\n")
        table(
            "全题与固定子集",
            "臂|全程误差|终点误差|初始薄弱题数|薄弱题全程误差|薄弱题终点误差|强证据题终点误差|新覆盖题数",
            averages(
                stage, view, "auc end weak_size weak_auc weak_end strong_end newly_seen"
            ),
        )
        table(
            "方向验证与保持",
            "臂|初始通过|新增|保留|丢失|终点通过|相反|未判|混合|每千步净增",
            averages(
                stage,
                view,
                "c80_initial_pass c80_gained c80_kept c80_lost c80_end_pass c80_end_wrong c80_end_undecided c80_end_mixed c80_net_per_1000",
            ),
        )
        table(
            "主动探针成本与全部动作取证",
            "臂|探针步|未观察|已观察未判|已有判断|题外|前两类占比|全部动作补证步¹|全部动作已有判断取证步",
            averages(
                stage,
                view,
                "steps_probe probe_zero probe_weak probe_strong probe_other probe_share sample_thin sample_strong",
            ),
        )
        print(
            "¹ 按取证前状态计入未观察与已观察未判。与探针成本重叠，不能相加。占比取各根比例的均值。\n"
        )
        table(
            "终点方向通过数对阈值的敏感性",
            "臂|0.75|0.80|0.90",
            averages(stage, view, "c75_end_pass c80_end_pass c90_end_pass"),
        )
    print("## 在线减离线，统一供体起点\n")
    print(
        "使用 20000 次配对根重采样。区间未校正，未进行确认性显著性检验。差值方向为前者减后者，正的误差差值表示前者较差。\n"
    )
    for pair, d in load(OUT / "summary.json")["paired"].items():
        table(
            pair,
            "字段|有效根|差值|描述性 95% 区间",
            (
                [
                    k,
                    str(v["roots"]),
                    f"{v['mean']:+.6f}",
                    f"[{v['lo']:+.6f}, {v['hi']:+.6f}]",
                ]
                for k, v in d.items()
                if v["roots"]
            ),
        )
    density()


if __name__ == "__main__":
    main()
