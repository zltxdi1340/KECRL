"""Secondary readback. No simulator calls, no feedback to the experiment."""

import gzip
import json
import sys
from collections import Counter
from copy import deepcopy
from hashlib import sha256
from math import isclose
from pathlib import Path
from statistics import mean

from experiments.mars_value_v24 import (
    ARMS,
    GROUPS,
    LIMIT,
    load,
    publish,
    controller,
    shift,
)


def read(base, i, arm):
    path = base / f"{i}-{arm}"
    r = load(path / "run.json")
    assert r["rows"] == load(path / "repeat.json")["rows"]
    for f, digest, steps in r["rows"]:
        raw = gzip.decompress((path / r["directory"] / f).read_bytes())
        assert sha256(raw).hexdigest() == digest
        x = json.loads(raw)
        assert (x["arm"], x["root"], x["stage"], x["steps"]) == (
            arm,
            i,
            base.name,
            steps,
        )
        yield x


def recompute(seq, held, budget):
    """Rebuild all five scoring snapshots from scratch, weighting each raw replicate."""
    curve = []
    for boundary in range(5):
        n, y = Counter(), Counter()
        for x in seq:
            for step, kind, tile, field, outcome, *_ in x["evidence"]:
                if step * 4 <= budget * boundary:
                    key = kind, tile, field
                    n[key] += 1
                    y[key] += outcome
        losses = []
        for item in held:
            key = item["kind"], item["tile"], item["field"]
            losses.append(((1 + y[key]) / (2 + n[key]) - item["y"]) ** 2)
        curve.append(mean(losses))
    return (curve[0] + 2 * sum(curve[1:4]) + curve[4]) / 8


def shadow(seq, budget):
    """Mask ONLY residual evidence in new prices. Exclude any executable Module
    option for the practice comparison. Identical physical state and tie breaker."""
    agent = controller(seq[0]["seeds"][1], "joint")
    c = Counter()
    for x in seq:
        agent.reset(x["j"])
        agent.rng.seed(x["seeds"][2])
        o = x["initial"]
        for r in x["records"]:
            d = r["d"]
            left = min(LIMIT - agent.steps + x["offset"], budget - agent.steps)
            if (
                d["kind"] != "care"
                and not d.get("values")
                and left >= 9
                and any(agent.walk.get(z) is False for z in o["near"].values())
            ):
                # choose() reads but never writes the evidence ledger.
                other = deepcopy(agent, {id(agent.evidence): agent.evidence})
                other.mask = True
                alt = other.choose(o, left)
                assert not alt.get("values")
                c["compared"] += 1
                c["actual"] += int(d["kind"] == "practice")
                c["masked"] += int(alt["kind"] == "practice")
                c["suppressed"] += int(
                    d["kind"] != "practice" and alt["kind"] == "practice"
                )
                c["promoted"] += int(
                    d["kind"] == "practice" and alt["kind"] != "practice"
                )
            actual = agent.choose(o, left)
            assert actual == {k: v for k, v in d.items() if k != "aborted"}
            assert agent.update(o, actual, r["events"]) == r["result"]
            o = r["events"][-1]["after"]
        assert agent.evidence.history == x["evidence"]
        agent.evidence.history = []
    assert agent.steps == budget
    return dict(c)


def follow(seq):
    """For a strict resumption, did a new reading at that site actually follow?
    Check first sightings in all intermediate observations as a stricter sensitivity."""
    pending, used, encounters = {}, set(), []
    first_type = {}
    for x in seq:
        t = x["offset"]
        first = {}

        def notice(o, t):
            for d, z in o["near"].items():
                first.setdefault((shift(tuple(o["pos"]), d), z), t)
                first_type.setdefault(z, t)

        notice(x["initial"], t)
        for r in x["records"]:
            d = r["d"]
            opts = d.get("values", [])
            if opts and d["kind"] != "reuse":
                if all(v["score"] < d["outside"] for v in opts):
                    for v in opts:
                        if (
                            v["pair"] in used
                            and v["need"]
                            and v["ceiling"] > d["outside"]
                        ):
                            pending.setdefault(v["pair"], t)
            if d["kind"] == "reuse" and r["result"]["success"]:
                pair = d["family"] + "/" + d["tile"]
                used.add(pair)
                (v,) = [
                    w
                    for w in opts
                    if w["pair"] == pair and w["direction"] == d["direction"]
                ]
                stop = pending.pop(pair, None)
                if (
                    stop is not None
                    and v["location"]
                    and v["score"] > d["outside"]
                    and all(
                        not w["hidden"] or w["frontier"] * w["ceiling"] < d["outside"]
                        for w in opts
                    )
                ):
                    pos, tile = v["location"], v["question"]
                    if first[tuple(pos), tile] > stop:
                        end = t + len(r["events"])
                        readings = [
                            e
                            for e in x["evidence"]
                            if e[0] > end and e[2] == tile and e[-1] == [x["j"], *pos]
                        ]
                        encounters.append(
                            dict(
                                pair=pair,
                                stop=stop,
                                resume=t,
                                tile=tile,
                                site=[x["j"], *pos],
                                new_material=first_type[tile] > stop,
                                receipt=readings[0][:6] if readings else None,
                            )
                        )
            for e in r["events"]:
                t += 1
                notice(e["after"], t)
    return encounters


def check(base, i):
    assert (base / "summary.json").is_file()
    rows = load(base / f"audit-{i}.json")
    panel = list(read(base, i, "panel"))
    budget = GROUPS[base.name][1]
    result = {}
    worlds = {}
    for x in panel:
        assert x["seed"] not in worlds
        worlds[x["seed"]] = x["map_sha"]
    for arm in ARMS:
        seq = list(read(base, i, arm))
        for x in seq:
            assert x["map_sha"] == worlds.setdefault(x["seeds"][0], x["map_sha"])
        assert isclose(
            rows[arm]["auc"], recompute(seq, panel, budget), abs_tol=1e-12, rel_tol=0
        )
        if arm == "joint":
            result["shadow"] = shadow(seq, budget)
            result["follow"] = follow(seq)
            assert len(result["follow"]) <= rows[arm]["dynamics"]["counts"].get(
                "new_question", 0
            )
    result["worlds"] = {str(k): v for k, v in worlds.items()}
    publish(base / f"secondary-{i}.json", result)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    check(Path(sys.argv[1]), int(sys.argv[2]))
