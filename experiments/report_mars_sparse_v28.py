"""Path counts and decomposition for the v28 observational replay."""

from collections import Counter
from statistics import mean
from experiments.mars_sparse_v28 import (
    ARMS,
    MODES,
    OUT,
    load,
    Path,
    digest,
    verify,
    contrast,
    validate_inputs,
)

GROUPS = ("solid_move", "move_lava", "do_iron", "do_lava")
NAMES = dict(zip(GROUPS, ("固体通行", "岩浆通行", "铁矿操作", "岩浆操作")))


def decompose(roots, a, b):
    parts = []
    for root in roots:
        if not root["size"]:
            continue
        row = Counter()
        for x, y in zip(root["arms"][a], root["arms"][b], strict=True):
            assert x["key"] == y["key"] and x["group"] == y["group"]
            row[x["group"]] += (x["auc"] - y["auc"]) / root["size"]
        parts.append(row)
    diffs = {k: contrast([r[k] for r in parts]) for k in GROUPS}
    diffs["total"] = contrast([sum(r.values()) for r in parts])
    assert abs(sum(diffs[k]["mean"] for k in GROUPS) - diffs["total"]["mean"]) < 1e-12
    return diffs


def outcomes(roots, a):
    # Additional diagnostic. Join to the real action and death flag only.
    overall = Counter()
    subset = Counter()
    for root in roots:
        events = {}
        death_times = set()
        repeated = False
        for_docs = verify("target", root["i"], a)[1]
        death_times = {
            t - 1
            for doc in for_docs
            for t, op, z, f, hit, src, _ in doc["evidence"]
            if (op, z, f) == ("move", "lava", "reach") and not hit
        }
        had_recorded_death = False
        for d in for_docs:
            o = d["initial"]
            t = d["offset"]
            for r in d["records"]:
                for event in r["events"]:
                    req = event["request"]
                    z = event["after"]
                    if req.startswith("move_") and o["near"][req[5:]] == "lava":
                        overall["attempts"] += 1
                        overall["death"] += int(z["dead"])
                        overall["moved_alive"] += int(
                            o["pos"] != z["pos"] and not z["dead"]
                        )
                        events[t] = int(z["dead"])
                        if (
                            had_recorded_death
                            and r["d"]["kind"] == "walk"
                            and r["d"]["score"] == 0.30
                        ):
                            overall["again"] += 1
                            overall["again_death"] += int(z["dead"])
                            repeated = True
                        if z["dead"] and t in death_times:
                            had_recorded_death = True
                    t += 1
                    o = z
        overall["repeat_roots"] += int(repeated)
        for row in root["arms"][a]:
            h = row["shadows"]
            if not h or row["group"] != "do_lava":
                continue
            d = h["live"]
            if not d["offered"] or d["selected"]:
                continue
            subset["missed"] += 1
            if row["point"] in events:
                subset["toward"] += 1
                subset["death"] += events[row["point"]]
            subset["flip"] += int(h["no_do"]["selected"])
            subset["pattern"] += int(
                row["n"] == 1
                and row["walk"] is None
                and abs(d["top"] - 0.32 * 4 / 9) < 1e-10
                and d["other"] == 0.30
            )
    return overall, subset


def table(header, rows):
    print("|" + header + "|")
    print("|" + "---|" * (header.count("|") + 1))
    for row in rows:
        print("|" + "|".join(map(str, row)) + "|")
    print()


def report():
    validate_inputs()
    assert all(
        digest(Path(p)) == v for p, v in load(OUT / "receipt.json")["files"].items()
    )
    roots = load(OUT / "roots.json")["roots"]
    print("# v28 归因明细\n\n[诊断结果](results.md) · [事后分析方案](protocol.md)\n")
    print("## 各组对低样本误差差值的贡献\n")
    print(
        "在线减离线。每根在本根所有低样本题上平均，再将各题贡献按组累加，最后对有题的 46 根等权。各行有符号贡献相加为 v27 对应差值。区间为配对根重采样 20000 次的描述性区间。\n"
    )
    for a, b in [("K", "cold"), ("KS", "S")]:
        diff = decompose(roots, a, b)
        table(
            f"{a} 减 {b}|面积差贡献|95% 区间",
            (
                [
                    NAMES.get(k, "合计"),
                    f"{d['mean']:+.6f}",
                    f"[{d['lo']:+.6f}, {d['hi']:+.6f}]",
                ]
                for k, d in diff.items()
            ),
        )
    print("## 真实轨迹中的取证路径\n")
    print(
        "题数按根与题的组合计，前七列为至少发生一次。移动仅统计普通 walk，操作仅统计主动 probe。动作提供的其他证据按真实记录另计，因此各列不一定单调。满三样本含供体，方向通过按 v27 对四张一致地图验证。\n"
    )
    for g in GROUPS:
        print("### " + NAMES[g] + "\n")
        rows = []
        actions = []
        shadows = []
        for arm in ARMS:
            rs = [x for r in roots for x in r["arms"][arm] if x["group"] == g]
            rows.append(
                [
                    arm,
                    len(rs),
                    *[
                        sum(bool(x[k]) for x in rs)
                        for k in ("visible", "free", "offered", "chosen", "new")
                    ],
                    sum(x["new"] + x["n"] >= 3 for x in rs),
                    sum(x["passed"] for x in rs),
                ]
            )
            src = sum((Counter(x["sources"]) for x in rs), Counter())
            assert set(src) <= set(["walk", "practice", "probe"])
            actions.append(
                [arm, src["walk"], src["practice"], src["probe"], sum(src.values())]
            )
            hs = [x["shadows"] for x in rs if x["shadows"]]
            if not hs:
                continue
            for m in ("live", *MODES):
                shadows.append(
                    [
                        arm,
                        m,
                        len(hs),
                        *[
                            sum(h[m][k] for h in hs)
                            for k in ("offered", "selected", "toward")
                        ],
                        sum(h[m]["first"] != h["live"]["first"] for h in hs),
                    ]
                )
        table("臂|题数|可见|非照料时可见|有候选|选过|新增取证|满三样本|方向通过", rows)
        table("臂|行走提供|练习提供|探针提供|新增样本合计", actions)
        table(
            "臂|现场变动|有效现场|有候选|选中对应候选|首步移向该材料|首步改变", shadows
        )
    print(
        "live 保留原决策。no_move、no_do、no_counts 分别只去掉该材料的移动、操作、两类供体计数。no_walk 只去掉尚未被本地更新的供体通行记录。all 同时去掉三项。首步以原始请求比较，包括为操作或练习而转向。不同题的现场可能重合。\n"
    )
    print(
        "## 岩浆原始动作复查\n\n此项在首次回放后追加。按四邻域日志统计请求移向岩浆的动作，以及同一步死亡。不推断死亡的唯一原因。末四列限定岩浆操作题首次可见且没有照料抢占、尚未补到样本、操作探针进入候选却落选的现场。\n"
    )
    rows = []
    repeat = []
    for a in ARMS:
        x, h = outcomes(roots, a)
        repeat.append([a, x["repeat_roots"], x["again"], x["again_death"]])
        rows.append(
            [
                a,
                x["attempts"],
                x["death"],
                x["moved_alive"],
                *(
                    [h["missed"], h["toward"], h["death"], h["flip"]]
                    if "K" in a
                    else ["—"] * 4
                ),
            ]
        )
        assert h["missed"] == h["pattern"]
    table(
        "臂|全轨迹移向岩浆|当步死亡|移动且存活|探针落选|移向岩浆|当步死亡|去操作计数后选探针",
        rows,
    )

    print(
        "只计受体在本轮先前已记录过移向岩浆且当步死亡的失败证据，之后再次为移向岩浆选择 0.30 分普通移动的情形。根内跨生命连续，未纳入供体的死亡记录。下表为上表子集。"
    )
    table("臂|发生重复的根数|重复动作数|当步再次死亡", repeat)


if __name__ == "__main__":
    report()
