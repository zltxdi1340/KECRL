"""Independent arithmetic audit of the v29 walk menu, plus Markdown readout."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from math import isclose
from experiments.stats_mars_recheck_v29 import (
    ROOT,
    read,
    load,
    digest,
    N,
    ARMS,
    check_lock,
)
from src.algorithms.mars_ab_v23 import shift


def verify_menu(task):
    i, arm, mode = task
    donor, _ = read("donor", i, "cold", "old")
    meta, ds = read("target", i, arm, mode)
    counts, hits, attempts, loss = Counter(), Counter(), Counter(), Counter()
    walk = {}
    if "K" in arm:
        for op, z, f, n, h in donor["bank"]["K"]["rows"]:
            if op == "move":
                counts[z], hits[z] = n, h
        walk.update(donor["bank"]["K"]["walk"])
        for z, stats in donor["motion"].items():
            attempts[z], loss[z] = stats["attempts"], stats["loss"]
    tally = Counter()
    for doc in ds:
        o = doc["initial"]
        visits = Counter()
        spent = set()
        for r in doc["records"]:
            visits[tuple(o["pos"])] += 1
            dec = r["d"]
            expected = {}
            if dec["kind"] != "care":
                for dr, z in o["near"].items():
                    if z in ("edge", "occupied"):
                        continue
                    dest = shift(tuple(o["pos"]), dr)
                    n = counts[z]
                    harm = loss[z] / attempts[z] if attempts[z] else 0
                    if walk.get(z, True):
                        if mode == "old" or not n:
                            s = 0.30 if z not in walk else 0.07 / (1 + visits[dest])
                        else:
                            s = 0.07 * hits[z] / n / (1 + visits[dest]) - 0.32 * harm
                        expected[dr] = s
                    elif mode == "full" and (dest, z) not in spent:
                        # Expected squared change of posterior mean, from both outcomes.
                        p = (1 + hits[z]) / (n + 2)
                        delta = (
                            p * ((2 + hits[z]) / (n + 3) - p) ** 2
                            + (1 - p) * ((1 + hits[z]) / (n + 3) - p) ** 2
                        )
                        s = 0.32 * (36 * delta - harm) - 0.045
                        if s > 0:
                            expected[dr] = s
            actual = [(d, s) for k, d, _, s in r["menu"]["hard"] if k == "walk"]
            assert len(actual) == len(expected) and set(dict(actual)) == set(expected)
            assert all(isclose(s, expected[d], abs_tol=1e-12) for d, s in actual)
            tally["menus"] += 1
            tally["walk_offers"] += len(actual)
            if dec["kind"] == "walk":
                assert dec["score"] > 0 and isclose(
                    expected[dec["direction"]], dec["score"], abs_tol=1e-12
                )
                z = dec["tile"]
                assert (dec.get("purpose") == "verify") == (walk.get(z) is False)
                if dec.get("purpose") == "verify":
                    tally["verify"] += 1
                    tally["sparse"] += int(counts[z] in (1, 2))
                    tally["failed"] += int(
                        not r["events"][0]["after"]["dead"]
                        and o["pos"] == r["events"][0]["after"]["pos"]
                    )
            for e in r["events"]:
                after = e["after"]
                if e["request"].startswith("move_"):
                    dr = e["request"][5:]
                    z = o["near"][dr]
                    if z not in ("edge", "occupied"):
                        pos = shift(tuple(o["pos"]), dr)
                        alive = not after["dead"]
                        moved = o["pos"] != after["pos"]
                        if (pos, z) not in spent:
                            counts[z] += 1
                            hits[z] += int(alive and moved)
                            spent.add((pos, z))
                        if alive:
                            walk[z] = moved
                        attempts[z] += 1
                        hp = o["inventory"]["health"]
                        loss[z] += (
                            1
                            if not alive
                            else max(0, hp - after["inventory"]["health"]) / max(hp, 1)
                        )
                o = after
    assert tally["verify"] == meta["metrics"].get("checks", 0)
    assert tally["failed"] == meta["metrics"].get("check_blocked", 0)
    return tally


def table(header, rows):
    print("|" + header + "|")
    print("|" + "---|" * (header.count("|") + 1))
    for row in rows:
        print("|" + "|".join(row) + "|")
    print()


def report():
    check_lock()
    receipt = load(ROOT / "receipt.json")
    assert all(digest(ROOT / p) == h for p, h in receipt["files"].items())
    with ProcessPoolExecutor(max_workers=10) as pool:
        tally = sum(
            pool.map(verify_menu, [(i, a, m) for i in range(N) for a, m in ARMS]),
            Counter(),
        )
    s = load(ROOT / "summary.json")
    print("# v29 开发数据全表\n\n[设计](protocol.md) · [结论](results.md)\n")
    print(
        "cold 为空库，K 为知识，S 为技能，KS 为两库。old 沿用旧排序，risk 修复普通移动，full 还允许显式补证。各列给出配对根等权均值。误差越低越好。补证步已计入普通移动。\n"
    )
    roots = load(ROOT / "roots.json")["rows"]
    print(
        f"供体仅有一两次观测的问题覆盖 {sum(r['K_old']['sparse_n']>0 for r in roots)} 根，共 {sum(r['K_old']['sparse_n'] for r in roots)} 个根题组合。其中固体通行占 {sum(r['K_old']['solid_n'] for r in roots)} 个组合，涉及 {sum(r['K_old']['solid_n']>0 for r in roots)} 根。分组误差剔除空题根。\n"
    )

    def render(head, cols, digits=2):
        def fmt(x):
            return "—" if x is None else f"{x:.{digits}f}"

        table(
            "组|" + head,
            ([a, *[fmt(d[k]) for k in cols.split()]] for a, d in s["means"].items()),
        )

    print(
        "## 预测和方向验证\n\n实际列按各臂实际持有的证据读取，其余列按相同的供体起点读取。薄弱和强证据题沿用 v27 的方向口径。\n"
    )
    render(
        "实际面积|统一起点|1 至 2 次|其中固体|薄弱题|强证据题|新增通过题",
        "live common sparse solid weak strong c80_gained",
        6,
    )
    print(
        "## 移动、死亡与补给\n\n未知误判指已有移动证据后仍按 0.30 选中普通移动。重复死亡指受体在移向同种材料当步死亡后，再次移向它时当步又死亡，包括转向。岩浆列只用于离线审计。\n"
    )
    render(
        "未知误判|全因死亡|重复死亡|其中普通移动|岩浆移动|岩浆当步死亡|岩浆重复死亡|存活且有食水步|到访位置|等待步",
        "seen_as_new deaths repeat_any_died repeat_walk_died lava_moves lava_deaths lava_repeat_deaths stocked visited wait",
    )
    print(
        "## 补证与技能成本\n\n普通受阻指普通移动尝试后仍在原地且存活，含补证。再次受阻按受体先前的本地通行记录统计所有动作，含转向。技能合格数包括带入的 Module，新登记另列。\n"
    )
    render(
        "补证|补证受阻|补证死亡|普通受阻|再次受阻|探针|练习|资格|调用|新登记|接触合格|推进合格|调用成功次数",
        "checks check_blocked check_dead blocked_walk repeat_blocked probe practice check reuse new qualified_contact qualified_propulsion success",
    )
    print(
        "## 配对差值\n\n行名为前者减后者，括号内为按根重采样 20000 次的描述性 95% 区间，未作多重校正。所有比较均保存在 summary.json。\n"
    )

    def ci(v):
        return (
            f"{v['mean']:+.5f} [{v['lo']:+.5f}, {v['hi']:+.5f}]" if v["roots"] else "—"
        )

    table(
        "组|1 至 2 次|统一起点全题|重复死亡|全因死亡|普通受阻",
        (
            [
                pair,
                *[
                    ci(ds[k])
                    for k in (
                        "sparse",
                        "common",
                        "repeat_any_died",
                        "deaths",
                        "blocked_walk",
                    )
                ],
            ]
            for pair, ds in s["comparisons"].items()
        ),
    )
    print(
        f"独立重建了 {tally['menus']} 次决策中的 {tally['walk_offers']} 个移动候选。{tally['verify']} 个补证动作中，{tally['sparse']} 个发生在当前只有一两次样本时，{tally['failed']} 个动作结束后仍留在原地且存活。"
    )


if __name__ == "__main__":
    report()
