"""Render only the already released, precommitted results and verify totals."""

from statistics import mean
from experiments.icml_final_v29 import ROOT, ARMS, check_lock, load, digest, N, BUDGET
from experiments.stats_icml_final_v29 import infer


def table(header, rows):
    print("|" + header + "|")
    print("|" + "---|" * (header.count("|") + 1))
    for row in rows:
        print("|" + "|".join(map(str, row)) + "|")
    print()


def check():
    check_lock()
    receipt = load(ROOT / "receipt.json")
    assert all(digest(ROOT / f) == h for f, h in receipt["files"].items())
    gate = load(ROOT / "online-audit.json")
    assert digest(ROOT / "target.json") == gate["target"]
    for stage, n in [("donor", N), ("target", N * len(ARMS)), ("panel", N)]:
        binding = load(ROOT / (stage + ".json"))
        assert len(binding["hashes"]) == n
        assert all(
            digest(ROOT / stage / (p.split("/")[-1] + ".json")) == h
            for p, h in binding["hashes"].items()
        )
    summary = load(ROOT / "summary.json")
    rows = load(ROOT / "roots.json")["rows"]
    assert len(rows) == N
    assert infer(rows) == summary["tests"]
    assert summary["overall"] == all(
        v["passed"] for v in summary["tests"]["competitors"].values()
    )
    for a, d in summary["means"].items():
        for k, v in d.items():
            vals = [r[a][k] for r in rows if r[a][k] is not None]
            assert (mean(vals) if vals else None) == v
        assert all(
            sum(
                r[a][k]
                for k in ["practice", "check", "reuse", "care", "probe", "walk", "wait"]
            )
            == BUDGET
            for r in rows
        )
    return summary, rows, receipt, gate["tally"]


def render():
    s, rows, receipt, tally = check()
    print("# v29 正式全表 · Mars 局部观测扩展\n")
    print(
        "[结论](results.md) · [协议](protocol.md) · [算法边界](algorithm.md) · [学术竞争](novelty.md)\n"
    )
    print(
        f"共 {len(rows)} 根，{len(ARMS)} 个受体条件。以下为根等权均值。稀疏题有效根 {sum(r['cold_full']['sparse'] is not None for r in rows)}，弱题有效根 {sum(r['cold_full']['weak'] is not None for r in rows)}。破折号表示没有有效根。受体的 2×2 主臂为 cold_full、K_full、S_full、KS_full。legacy 保留相同的 v29 库输入，关闭普通移动重排及补证。\n"
    )

    def matrix(title, header, keys, places):
        print("## " + title + "\n")

        def fmt(x):
            return "—" if x is None else f"{x:.{places}f}"

        table(
            "组|" + header,
            ([a, *[fmt(d[k]) for k in keys.split()]] for a, d in s["means"].items()),
        )

    matrix(
        "预测误差，越低越好",
        "实际面积|实际零步|实际终点|仅新证据面积|统一起点面积|统一弱题|统一稀疏题|统一强证据题",
        "live initial end fresh common weak sparse strong",
        6,
    )
    matrix(
        "统一起点的方向验证与主动探针",
        "新增通过|保留通过|丢失通过|新增覆盖|未定方向探针步|已有方向探针步",
        "c80_gained retained lost new_coverage probe_thin probe_strong",
        3,
    )
    matrix(
        "实付动作账，每根合计 4200 步",
        "练习|资格|调用|照料|探针|行走含补证|等待|练习加资格",
        "practice check reuse care probe walk wait development",
        2,
    )
    matrix(
        "资格及真实调用",
        "带入模块|新登记|接触合格|推进合格|调用次数|成功次数|至少成功一次的根比例|带入调用|带入成功",
        "imported new qualified_contact qualified_propulsion calls success any_use import_calls import_success",
        3,
    )
    matrix(
        "生存与代价",
        "死亡|同类重复普通移动死亡|所有同类重复死亡|岩浆移动当步死亡|补证|补证受阻|补证死亡|存活食水均正步|到访位置",
        "deaths repeat_walk_died repeat_any_died lava_deaths checks check_blocked check_dead stocked visited",
        3,
    )
    print(
        "到访位置按生命内去重后累加，会随死亡换图变化。重复死亡只计受体先前曾移向同类材料且当步死亡的情形。不能从同时发生推断具体死亡原因。带入和新登记分开计算。\n"
    )
    print("## 事前指定的检验\n")
    print(
        "正差为预设方向，使用对照减目标。区间为配对根重采样的双侧 95% 百分位区间，未做同时校正。p 为单侧，Holm 在族内计算。验证标准见协议。\n"
    )
    names = dict(
        knowledge="K 的实际预测收益",
        skill="S 的实际预测收益",
        practice="S 节约的发展步",
        online="K 的在线指导收益",
        weak="K 的在线指导收益，弱题",
        use="S 相对 KS 多用的调用步",
        risk="关闭移动重排与仅保留风险的重复普通移动死亡差",
        recheck="补证的稀疏题收益",
        total_deaths="完整移动修复减少的死亡",
        total_error="完整移动修复的全题收益",
        count_skill="计数探针下的技能收益",
    )
    for f, title in [
        ("competitors", "竞争组减 cold_full"),
        ("transfer", "移植"),
        ("mechanism", "机制及消融"),
    ]:
        print("### " + title + "\n")

        def tab():
            for k, d in s["tests"][f].items():
                if d["n"]:
                    yield (
                        names.get(k, k),
                        d["n"],
                        f"{d['mean']:+.6f}",
                        f"[{d['lo']:+.6f}, {d['hi']:+.6f}]",
                        d["wins"],
                        d["ties"],
                        f"{d['p']:.6f}",
                        f"{d['holm']:.6f}",
                        "是" if d["passed"] else "否",
                    )
                else:
                    yield (names.get(k, k), 0, "—", "—", "—", "—", "—", "1", "否")

        table("比较|根|差值|95% 区间|胜|平|p|Holm p|通过", tab())
    print("## 完整性\n")
    print(
        f"新地图 {receipt['maps']} 张，单次实付 {receipt['steps']} 步。独立重算 {tally['menus']} 个菜单中的 {tally['walk_offers']} 个移动候选。全部受体合计 {tally['verify']} 次补证，其中 {tally['sparse']} 次发生在只有 1 至 2 个样本时。budget 在 {sum(r['cold_budget']['multi_project']>0 for r in rows)} 根遇到多个可选项目。原始回执包含 {len(receipt['files'])} 个文件的校验值。"
    )


if __name__ == "__main__":
    render()
