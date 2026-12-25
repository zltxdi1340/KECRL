"""Render the full frozen matrix as Markdown after archive validation."""

from experiments.mars_transfer_v26 import ROOT, STAGES, load, digest


def table(header, rows):
    print("|" + header + "|")
    print("|" + "---|" * (header.count("|") + 1))
    for row in rows:
        print("|" + "|".join(map(str, row)) + "|")
    print()


def render():
    receipt = load(ROOT / "receipt.json")
    assert digest(ROOT / "inventory.json") == receipt["inventory"]
    assert (
        digest(ROOT / "summary.json") == load(ROOT / "inventory.json")["summary.json"]
    )
    summary = load(ROOT / "summary.json")
    print("# v26 全部单元汇总\n")
    print("[冻结协议](protocol.md) · [实验结论](results.md)\n")
    print(
        "每行取配对根等权均值。零步至终点为相同干预面板的 Brier 误差，面积为五点归一化梯形积分，越低越好。只读新证据时，每个受体从相同 Beta(1,1) 起算。叠加供体时，离线向各臂的真实轨迹加入同一份供体计数。\n"
    )
    for st, name in [("target", "Mars"), ("craft", "Crafter")]:
        print(f"## {name} 的 {STAGES[st]} 个配对根\n")
        means = summary[st]["means"]
        table(
            "策略|零步|1050|2100|3150|4200|面积|仅新证据面积|新证据覆盖题数",
            (
                [
                    arm,
                    *[
                        f"{d[k]:.6f}"
                        for k in (
                            "initial",
                            "early",
                            "mid",
                            "late",
                            "end",
                            "auc",
                            "fresh",
                        )
                    ],
                    f"{d['covered']:.2f}",
                ]
                for arm, d in means.items()
            ),
        )
        print(
            "练习、资格、调用、探针、生存照料、行走和等待均为环境步，含未完成动作。位置在每生内去重后累加，受死亡和换图次数影响。\n"
        )
        table(
            "策略|练习|资格|调用|探针|照料|行走|等待|位置|死亡次数|存活且食水均正的步数",
            (
                [
                    arm,
                    *[
                        f"{d[k]:.2f}"
                        for k in (
                            "practice",
                            "check",
                            "reuse",
                            "probe",
                            "care",
                            "walk",
                            "wait",
                            "visited",
                            "deaths",
                            "stocked",
                        )
                    ],
                ]
                for arm, d in means.items()
            ),
        )
        if st == "target":
            print("### 移植细分\n")
            docs = [
                load(ROOT / st / f"score-{i}.json")["metrics"]
                for i in range(STAGES[st])
            ]
            print(
                "首用步为任意合格技能首次成功调用的时刻，未成功记 4201。末三列是跨根总量。\n"
            )
            table(
                "臂|叠加供体面积|仅新证据终点|带入模块|新登记|首用步|使用带入模块成功的根数|带入调用次数|带入成功次数",
                (
                    [
                        a,
                        f"{means[a]['passive']:.6f}",
                        f"{means[a]['fresh_end']:.6f}",
                        *[
                            f"{means[a][k]:.2f}"
                            for k in ("imported", "new", "first_use")
                        ],
                        sum(d[a]["import_success"] > 0 for d in docs),
                        sum(d[a]["import_calls"] for d in docs),
                        sum(d[a]["import_success"] for d in docs),
                    ]
                    for a in ("cold", "K", "S", "KS", "P", "KP")
                ),
            )
    print("## 冻结比较\n")
    print(
        "正数有利于目标臂。发展成本以练习加资格步表示，其余比较用误差面积。区间未做多重校正。胜、平按根计。通过判据包括均值门槛、正区间下界和族内 Holm。频率匹配另行核对。\n"
    )
    labels = {
        "K": "K 对空库",
        "S": "S 对空库",
        "K_given_S": "KS 对 S",
        "S_given_K": "KS 对 K",
        "active_K": "K 对离线加知识的空库",
        "active_K_given_S": "KS 对离线加知识的 S",
        "S_development": "S 对空库的发展成本",
        "S_development_given_K": "KS 对 K 的发展成本",
        "cap": "dyn24 对 first24",
    }
    for family, title in [
        ("transfer", "移植"),
        ("frequency", "Mars 调用策略"),
        ("replication", "Crafter 同源复现"),
    ]:
        print("### " + title + "\n")
        table(
            "比较|改善|95% 区间|胜|平|原始 p|Holm p|过门",
            (
                [
                    labels.get(k, "cold 对 " + k),
                    f"{d['mean']:.6f}",
                    f"[{d['lo']:.6f}, {d['hi']:.6f}]",
                    d["wins"],
                    d["ties"],
                    f"{d['p']:.6f}",
                    f"{d['holm']:.6f}",
                    "是" if d["passed"] else "否",
                ]
                for k, d in summary[family].items()
            ),
        )
    print("## 归档\n")
    print(
        f"规范目录为 `/data/zl202621/KECRL/{ROOT}`。原始清单含 {receipt['files']} 个文件，SHA-256 为 `{receipt['inventory']}`。以 `freeze.json` 和 `receipt.json` 追溯身份与成本。\n"
    )


if __name__ == "__main__":
    render()
