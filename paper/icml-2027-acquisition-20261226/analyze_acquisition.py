"""Reconstruct new-goal outcomes and cross paired donor and recipient samples."""

import csv
from hashlib import sha256
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WORLDS = ("default", "world_npc_ach", "world_terr_ach", "world_terr_npc_ach")
GOALS = ("coal", "iron", "diamond")
TOOLS = ("none", "wood_pickaxe", "stone_pickaxe", "iron_pickaxe")
BRANCHES = ("full", "wood", "other", "no_reuse", "memory")
ARMS = (
    "fixed0",
    "fixedK",
    "fo0",
    "foK",
    "poolK",
    "mask",
    "one",
    "swap",
    "donate",
    "shared0",
    "sharedK",
    "hand0",
    "handK",
    "fo0_common",
    "pool_common",
    "v1_common",
    "v2_common",
    "v3_common",
    "tool0",
    "tool1",
    "tool2",
    "tool3",
)


def read(name):
    with (HERE / name).open(newline="") as f:
        return list(csv.DictReader(f))


def recipients():
    records = read("acquisition.csv")
    assert len(records) == 48 * len(ARMS)
    rows = [dict() for _ in range(48)]
    for r in records:
        i, arm = int(r["root"]), r["arm"]
        assert i in range(48) and arm in ARMS and arm not in rows[i]
        assert r["world"] == WORLDS[i % 4] and r["goal"] == GOALS[i // 4 % 3]
        assert sorted(r["source_order"].split("-") + [r["goal"]]) == sorted(
            ["stone", *GOALS]
        )
        assert sorted(r["tool_order"]) == list("0123")
        hits, score, tools = (
            list(map(int, r[a])) for a in ("qualification", "test", "chosen_tools")
        )
        assert (
            len(hits) == len(tools) == len(score) == 5
            and max(score + hits) <= 4
            and max(tools) < 4
        )
        if arm.startswith("tool"):
            assert tools == [int(arm[-1])] * 5
        first = next((j for j, h in enumerate(hits) if h == 4), 5)
        rows[i][arm] = dict(
            cost=8 + 16 * min(first, 4),
            passed=int(first < 5),
            immediate=int(first == 0),
            initial=score[0] / 4,
            terminal=score[-1] / 4,
            known=int(r["conditions"]),
            order=r["tool_order"],
            changed=int(r["source_tools_changed"]),
            weights=int(r["weights_changed"]),
            tools=tools,
        )
    for row in rows:
        assert set(row) == set(ARMS)
        for key in ("order", "changed", "weights"):
            assert len({b[key] for b in row.values()}) == 1
        assert row["one"] == row["foK"]
    return rows


def ci(x, draws):
    return np.array([x.mean(), *np.quantile(draws, [0.025, 0.975])])


def controlled(rows):
    def vec(arm, key="cost"):
        return np.array([row[arm][key] for row in rows])

    for a in ARMS[:-4]:
        print(
            a,
            "steps, immediate, ever, initial, terminal, conditions",
            vec(a).mean(),
            vec(a, "immediate").sum(),
            vec(a, "passed").sum(),
            vec(a, "initial").mean(),
            vec(a, "terminal").mean(),
            vec(a, "known").mean(),
        )
    stages = ("sharedK", "v1_common", "v2_common", "v3_common")
    s = np.array([vec(k) for k in stages])
    print(
        "strictly decreasing roots",
        (np.diff(s, axis=0) < 0).all(0).sum(),
        "non-increasing roots",
        (np.diff(s, axis=0) <= 0).all(0).sum(),
    )
    print(
        "different source tools, template weights",
        vec("foK", "changed").sum(),
        vec("foK", "weights").sum(),
    )
    print(
        "probe yielded a record",
        [(vec(a, "known") > 0).sum() for a in ("fixedK", "foK")],
    )
    init = vec("v3_common", "initial") - vec("sharedK", "initial")
    terminal = vec("v3_common", "terminal") - vec("sharedK", "terminal")
    effect = dict(
        knowledge_same_template=vec("mask") - vec("foK"),
        replicated_vs_one=vec("one") - vec("foK"),
        spt_given_common=s[0] - s[3],
        spt_1=s[0] - s[1],
        spt_2=s[1] - s[2],
        spt_3=s[2] - s[3],
        fo_vs_pool=vec("pool_common") - s[3],
        source_knowledge_to_spt=vec("fo0_common") - s[3],
        spt_to_knowledge=vec("foK", "known") - vec("fixedK", "known"),
        via_donor=vec("swap") - vec("foK"),
        interaction=vec("fixedK") + vec("fo0") - vec("fixed0") - vec("foK"),
        initial_gain=init,
        adaptation_gain=terminal - init,
        terminal_gain=terminal,
    )
    ref = np.arange(48).reshape(4, 12).T
    rng = np.random.default_rng(390312)
    draws = ref[
        np.arange(12)[None, :, None], rng.integers(4, size=(20000, 12, 4))
    ].reshape(20000, 48)
    out = {}
    for name, x in effect.items():
        out[name] = ci(x, x[draws].mean(1))
        print(
            name,
            out[name],
            "positive/tied/negative",
            int((x > 0).sum()),
            int((x == 0).sum()),
            int((x < 0).sum()),
        )
    x = effect["knowledge_same_template"]
    zero = vec("foK", "immediate") - vec("mask", "immediate")
    print(
        "immediate gains",
        int((zero > 0).sum()),
        "fraction of savings on those roots",
        x[zero > 0].sum() / x.sum(),
    )
    print(
        "analytic savings charging only the informed agent 32 steps",
        x.mean() - 32,
        np.unique(x - 32, return_counts=True),
    )
    return out


def transfer(rows):
    # Only counts from play enter the advice. No test outcomes enter this lookup.
    counts = {}
    for d in read("native_cells.csv"):
        if d["world"] not in WORLDS:
            continue
        key = (
            WORLDS.index(d["world"]),
            int(d["stream"]),
            d["arm"],
            d["mineral"],
            TOOLS.index(d["tool"]),
        )
        assert key not in counts and 0 <= int(d["h"]) <= int(d["n"])
        counts[key] = (int(d["h"]), int(d["n"]))
    assert len(counts) == 4 * 12 * 5 * 16
    rng = np.random.default_rng(400317)
    dr = rng.integers(12, size=(20000, 4, 12))
    rr = (rng.integers(4, size=(20000, 4, 4, 3)) * 3 + np.arange(3)).reshape(
        20000, 4, 12
    )

    def two_way(a):
        result = np.zeros(len(dr))
        for w in range(4):
            result += a[w][rr[:, w, :, None], dr[:, w, None, :]].mean((1, 2)) / 4
        return ci(a, result)

    tables = {}
    for a in BRANCHES:
        for repeat in (True, False):
            name = a + ("_repeat" if repeat else "_one")
            mat = np.zeros((4, 12, 12, 3), int)
            for i, row in enumerate(rows):
                w, j = i % 4, i // 4
                base = row["mask"]
                for d in range(12):
                    for char in base["order"]:
                        t = int(char)
                        h, n = counts[w, d, a, GOALS[j % 3], t]
                        if (h >= 2 and h == n) if repeat else (h >= 1):
                            target = row[f"tool{t}"]
                            mat[w, j, d] = [
                                1 + t,
                                base["cost"] - target["cost"],
                                target["passed"] - base["passed"],
                            ]
                            break
            tables[name] = mat
            print(
                name,
                "count",
                (mat[..., 0] > 0).sum(),
                "coverage",
                two_way(mat[..., 0] > 0),
                "steps",
                two_way(mat[..., 1]),
                "passes",
                two_way(mat[..., 2]),
            )
    a = tables["full_repeat"]
    for b in ("no_reuse", "memory", "wood", "other"):
        print(
            "full vs",
            b,
            "exploratory extra steps saved",
            two_way(a[..., 1] - tables[b + "_repeat"][..., 1]),
        )
    for label, data in [(w, a[k]) for k, w in enumerate(WORLDS)] + [
        (g, a[:, k::3]) for k, g in enumerate(GOALS)
    ]:
        print(
            label,
            (data[..., 0] > 0).sum(),
            data[..., 1].mean(),
            (data[..., 1] > 0).sum(),
            data[..., 2].sum(),
        )
    # The direct survey tells us which targets discriminate between tools.
    # This split is descriptive and is applied only after all choices are fixed.
    conditions = np.array([r["sharedK"]["known"] for r in rows]).reshape(12, 4).T
    assert set(conditions.ravel()) == {1, 4}
    for n in (1, 4):
        b = a[conditions == n]
        print(
            n,
            "working loadouts",
            (b[..., 0] > 0).sum(),
            "/",
            b[..., 0].size,
            "suggestions",
            (b[..., 1] > 0).sum(),
            "faster",
            b[..., 2].sum(),
            "extra passes",
        )
    return tables


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions")
    for line in (HERE / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split()
        assert sha256((HERE / name).read_bytes()).hexdigest() == digest
    np.set_printoptions(precision=6, suppress=True)
    rows = recipients()
    return rows, controlled(rows), transfer(rows)


if __name__ == "__main__":
    main()
