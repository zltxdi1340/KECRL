"""Second calculation using raw observation differences, versioned checks and action sources."""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from hashlib import sha256
from statistics import mean
import gzip, json

ROOT = Path("results/mars-feedback-v34-20261225/open")
DIRECTIONS = {"up": (0, -1), "down": (0, 1), "right": (1, 0), "left": (-1, 0)}
ARMS = ("full", "no_context", "reset", "no_reuse")
MINERALS = ("stone", "coal", "iron", "diamond")


def read(path, sha):
    raw = (ROOT / path).read_bytes()
    assert sha256(raw).hexdigest() == sha
    return json.loads(gzip.decompress(raw) if path.endswith(".gz") else raw)


def trace(task):
    row, checks = task
    i = row["i"]
    prefix = read(f"{i}-prefix.gz", checks["prefix"])
    known = {e["key"] for e in prefix["events"] if e["kind"] == "freeze"}
    pool = {
        "manufacture/" + tier + "_" + t
        for tier in ("wood", "stone", "iron")
        for t in ("pickaxe", "sword")
    } | {"place/" + z for z in ("stone", "furnace", "table")}
    eligible = pool - known
    assert sorted(eligible) == row["unknown"]
    result = {}
    for arm in ARMS:
        s = row["scores"][arm]
        raw = read(f"{i}-{arm}.gz", checks[arm])
        freeze = {}
        passed = defaultdict(list)
        finish = {}
        for e in raw["events"]:
            k = e["key"]
            if k not in eligible:
                continue
            ref = k, e["version"], e["ref"]
            if e["kind"] == "freeze":
                freeze[ref] = e["j"]
            if e["kind"] == "check" and e["ok"]:
                assert e["j"] > freeze[ref] and e["j"] not in passed[ref]
                passed[ref].append(e["j"])
                if len(passed[ref]) == 2:
                    assert k not in finish
                    finish[k] = e["t"] - 1260
        times = [finish.get(k, 3360) for k in eligible] or [3360]
        assert abs(mean(times) - s["metrics"]["registration"]) < 1e-9
        assert finish == {k: t for k, t in s["final"].items() if k in eligible}
        observed = set()
        evidence = defaultdict(dict)
        disjoint = defaultdict(dict)
        invalid = attempts = 0
        feasible = iter(raw["feasible"])
        for j, l in enumerate(prefix["lives"] + raw["lives"]):
            post = j >= len(prefix["lives"])
            o = l["initial"]
            sources = {}
            placed = set()
            for rec in l["records"]:
                kind = rec["d"]["kind"]
                for event in rec["events"]:
                    act = event["request"]
                    b = event["after"]
                    d = o["facing"]
                    z = o["near"][d]
                    target = tuple(p + q for p, q in zip(o["pos"], DIRECTIONS[d]))
                    if (
                        act == "place_stone"
                        and z != "stone"
                        and b["near"][d] == "stone"
                    ):
                        placed.add(target)
                    if post and act.startswith(("make_", "place_")):
                        action, ok = next(feasible)
                        assert act == action
                        if kind == "tech_try":
                            attempts += 1
                            invalid += int(not ok)
                    a_inv = o["inventory"]
                    b_inv = b["inventory"]
                    if (
                        act.startswith("make_")
                        and act.endswith("_pickaxe")
                        and b_inv[act[5:]] > a_inv[act[5:]]
                    ):
                        sources[act[5:]] = kind
                    if (
                        act == "do"
                        and z in MINERALS
                        and target not in placed
                        and a_inv[z] < 9
                        and not (b["dead"] or o["dead"] or o["sleeping"])
                        and o["pos"] == b["pos"]
                        and d == b["facing"]
                    ):
                        tools = [
                            k for k, x in a_inv.items() if x and k.endswith("_pickaxe")
                        ]
                        if not tools and b_inv[z] == a_inv[z]:
                            observed.add(z)
                        if (
                            len(tools) == 1
                            and z in observed
                            and b_inv[z] == a_inv[z] + 1
                        ):
                            key = z, tools[0]
                            source = sources[tools[0]]
                            evidence[key].setdefault(j, (source, kind))
                            if post:
                                disjoint[key].setdefault(j, (source, kind))
                    o = b
        assert next(feasible, None) is None
        assert (
            attempts == s["metrics"]["tech_try"] and invalid == s["metrics"]["invalid"]
        )
        second = {
            k[0]: list(entries.values())[1]
            for k, entries in evidence.items()
            if len(entries) >= 2 and k[0] not in row["prior"]
        }
        assert sorted(second) == s["new"]
        both = {
            k[0]
            for k, entries in disjoint.items()
            if len(entries) >= 2 and k[0] in second
        }
        result[arm] = dict(second=second, both=sorted(both), finish=finish)
    return result


def main():
    assert __debug__
    audit = read(
        "audit.json", "712adae735536f109e10597ebabd4b4a43e30bef76e824cb852c5497a89e9fc7"
    )
    gate = read("gate.json", audit["gate"])
    hashes = defaultdict(dict)
    for r in gate["rows"]:
        hashes[r["i"]][r["arm"]] = r["sha"]
    tasks = [(r, hashes[r["i"]]) for r in audit["rows"]]
    assert len(tasks) == 24
    with ProcessPoolExecutor(12) as pool:
        traces = list(pool.map(trace, tasks))
    for m in ARMS:
        group = [r[m] for r in traces]
        print(
            m,
            "new evidence",
            sum(len(r["second"]) for r in group),
            "roots",
            sum(bool(r["second"]) for r in group),
            "both after split",
            sum(len(r["both"]) for r in group),
            "tool origin",
            Counter(v[0] for r in group for v in r["second"].values()),
            "mine origin",
            Counter(v[1] for r in group for v in r["second"].values()),
            "pass",
            Counter(k for r in group for k in r["finish"]),
        )
    print("OK raw", len(tasks))


if __name__ == "__main__":
    main()
