"""Score only after all online histories are independently replayed and audited."""

from collections import Counter
from hashlib import sha256
from pathlib import Path
from statistics import mean
import math, sys

from experiments.mars_icml_v25 import arms, traces, GROUPS, load, publish, binding
from experiments.mars_ab_v23 import PANELS
from experiments.audit_mars_return_v18 import KEY
from experiments.mars_value_v24 import cycles
from experiments.audit_mars_ab_v23 import exploration
from experiments.audit_mars_value_v24 import follow, recompute
from experiments.diagnose_mars_ab_v23 import exact
from experiments.stats_mars_icml_v25 import holm, contrast, MINIMUM, ALPHA
from src.algorithms.mars_icml_v25 import PRIMARY
from src.algorithms.mars_ab_v23 import Evidence


def panel(root, stage, i):
    rows = list(traces(root, stage, i, "panel"))
    assert len(rows) == GROUPS[stage][2] * 2 * len(PANELS["B"]) > 0
    for n, x in enumerate(rows):
        rep, k = divmod(n, 20)
        tile = PANELS["B"][k // 2]
        field = KEY[tile][0] if k % 2 else "reach"
        assert x["steps"] == len(x["events"]) == 1 and x["rep"] == rep
        assert x["kind"] == ("move", "do")[k % 2] and x["field"] == field
        o, z = x["initial"], x["events"][0]
        assert tile == x["tile"] == o["near"][o["facing"]]
        assert not any(v for k, v in o["inventory"].items() if k.endswith("_pickaxe"))
        assert x["y"] == int(
            z["inventory"][field] > o["inventory"][field]
            if k % 2
            else z["pos"] != o["pos"] and not z["dead"]
        )
    return rows


def receipts(seq, held):
    """Match both site and intended operation, then compute local change on panel items."""
    hits = follow(seq)
    matched = []
    items = {}
    for q in held:
        items.setdefault((q["kind"], q["tile"], q["field"]), []).append(q["y"])
    evidence = Evidence()
    events = [e for life in seq for e in life["evidence"]]
    cursor = 0
    for h in hits:
        pos = tuple(h["site"])
        tile = h["tile"]
        while cursor < len(events) and events[cursor][0] <= h["resume"]:
            _, op, z, f, y, _, loc = events[cursor]
            evidence.seen.add((op, tuple(loc), z))
            evidence.count[op, z, f] += 1
            evidence.hits[op, z, f] += y
            cursor += 1
        options = {
            k: evidence.uncertainty(k, tile)[1]
            for k in ("do", "move")
            if (k, pos, tile) not in evidence.seen
        }
        ops = [k for k, v in options.items() if math.isclose(v, max(options.values()))]
        life = seq[pos[0]]
        t = life["offset"]
        for r in life["records"]:
            if t == h["resume"]:
                break
            t += len(r["events"])
        assert t == h["resume"] and r["d"]["kind"] == "reuse" and options
        end = t + len(r["events"])
        rows = [
            e
            for e in life["evidence"]
            if e[0] > end and e[1] in ops and tuple(e[-1]) == pos and e[2] == tile
        ]
        h.update(operations=ops, matched=bool(rows), changes=[])
        for step, kind, z, f, y, _, _ in rows:
            key = (kind, z, f)
            if key in items:
                ys = [e[4] for e in events if tuple(e[1:4]) == key and e[0] < step]
                p = (1 + sum(ys)) / (2 + len(ys))
                after = (1 + sum(ys) + y) / (3 + len(ys))
                delta = mean((p - a) ** 2 - (after - a) ** 2 for a in items[key])
                h["changes"].append([step, kind, z, f, delta])
        if rows:
            matched.append(h)
    return dict(
        strict=len(hits),
        site_hits=sum(bool(h["receipt"]) for h in hits),
        operation_hits=len(matched),
        details=hits,
    )


def score(root, stage, i):
    base = root / stage
    gate = load(base / "online.json")
    bound = binding(root, stage)[1]
    path = base / f"online-{i}.json"
    assert (
        gate["binding"] == bound
        and sha256(path.read_bytes()).hexdigest() == gate["hashes"][i]
    )
    prior = load(path)["rows"]
    held = panel(root, stage, i)
    budget = GROUPS[stage][1]
    out = {}
    for arm in arms(stage):
        seq = list(traces(root, stage, i, arm))
        row = exploration(seq, held, budget)
        for k in ("steps", "deaths", "costs", "first"):
            assert row[k] == prior[arm]["used" if k == "first" else k]
        assert row["qualified"] == {
            k: v[0] for k, v in prior[arm]["registered"].items()
        }
        assert math.isclose(
            recompute(seq, held, budget), row["auc"], abs_tol=1e-12, rel_tol=0
        )
        extra = prior[arm]
        counts = extra["counts"]
        calls = row["counts"].get("reuse", 0)
        assert counts.get("calls", 0) == calls <= counts["eligible"]
        row.update(
            exact(seq, held, budget),
            prefix=extra["prefix_positions"],
            alive100=extra["alive100"],
            eligible=counts["eligible"],
            calls=calls,
            multi_project=counts["multi_project"],
            cold=counts["cold"],
            practice_first=extra["started"],
            call_rate=(calls / counts["eligible"] if counts["eligible"] else None),
        )
        if arm == "joint":
            row["cycles"] = cycles(seq)
            row["receipts"] = receipts(seq, held)
            assert row["receipts"]["strict"] <= row["cycles"]["counts"].get(
                "new_question", 0
            )
        out[arm] = row
    publish(
        base / f"scores-{i}.json",
        dict(root=i, binding=bound, rows=out, maps=[x["map_sha"] for x in held]),
    )


def summary(root, stage):
    base = root / stage
    rate, bound = binding(root, stage)
    prior = set()
    for s in list(GROUPS)[: list(GROUPS).index(stage) + 1]:
        prior.update(load(root / s / "online.json")["maps"])
        if s != "cal" and s != stage:
            prior.update(load(root / s / "panels.json")["maps"])
    maps = set()
    rows = []
    for i in range(GROUPS[stage][0]):
        doc = load(base / f"scores-{i}.json")
        assert (
            doc["root"] == i
            and doc["binding"] == bound
            and tuple(doc["rows"]) == arms(stage)
        )
        assert len(set(doc["maps"])) == len(doc["maps"]) == 20 * GROUPS[stage][2]
        assert maps.isdisjoint(doc["maps"]) and prior.isdisjoint(doc["maps"])
        maps.update(doc["maps"])
        rows.append(doc["rows"])
    publish(base / "panels.json", dict(maps=sorted(maps), binding=bound))
    result = {}
    for arm in arms(stage):
        data = [r[arm] for r in rows]
        q = result[arm] = {
            k: mean(d[k] for d in data)
            for k in (
                "auc",
                "exact_auc",
                "autonomous_auc",
                "covered",
                "correct_supported",
                "alive",
                "deaths",
                "stocked",
                "visited",
                "prefix",
                "alive100",
                "reused",
                "registrations",
                "eligible",
                "calls",
                "multi_project",
                "cold",
            )
        }
        q["curve"] = [mean(xs) for xs in zip(*(d["curve"] for d in data))]
        q["costs"] = {
            k: mean(d["costs"].get(k, 0) for d in data)
            for k in (
                "care",
                "walk",
                "probe",
                "practice",
                "check",
                "reuse",
                "wait",
                "script",
            )
        }
        assert math.isclose(sum(q["costs"].values()), GROUPS[stage][1])
        for key in ("retention", "backward", "forget", "call_rate"):
            sample = [d[key] for d in data if d[key] is not None]
            q[key] = dict(n=len(sample), mean=mean(sample) if sample else None)
        q["vs_joint"] = contrast(
            [r[arm]["auc"] - r["joint"]["auc"] for r in rows], arm in PRIMARY
        )
    diagnostics = {}
    for k in ("strict", "site_hits", "operation_hits"):
        v = [r["joint"]["receipts"][k] for r in rows]
        diagnostics[k] = dict(n=sum(v), roots=sum(x > 0 for x in v))
    diagnostics["interaction"] = contrast(
        [
            r["joint"]["auc"]
            - r["use"]["auc"]
            - r["develop"]["auc"]
            + r["fixed"]["auc"]
            for r in rows
        ]
    )
    diagnostics["count_probe_skill"] = contrast(
        [r["count_base"]["auc"] - r["count_joint"]["auc"] for r in rows]
    )
    diagnostics["probe_only"] = contrast(
        [r["reuse"]["auc"] - r["count_base"]["auc"] for r in rows]
    )
    target = result["joint"]["costs"]["reuse"]
    diagnostics["matched"] = abs(result["rate"]["costs"]["reuse"] - target) <= max(
        5, 0.25 * target
    )
    test = None
    if stage == "batch":
        adjusted = holm({a: result[a]["vs_joint"]["p"] for a in PRIMARY})
        test = dict(
            holm=adjusted,
            passed=all(
                adjusted[a] <= ALPHA and result[a]["vs_joint"]["mean"] >= MINIMUM
                for a in PRIMARY
            ),
        )
    publish(
        base / "summary.json",
        dict(
            binding=bound, rate=rate, results=result, diagnostics=diagnostics, gate=test
        ),
    )
    print("verified", stage, len(rows), len(result), len(maps))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    root, stage = Path(sys.argv[1]), sys.argv[2]
    if sys.argv[3] == "summary":
        summary(root, stage)
    else:
        score(root, stage, int(sys.argv[3]))
