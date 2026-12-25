"""Verify v31 discovery, primitive outcomes, contracts and open trajectory receipts."""

import gzip, json, sys
from dataclasses import asdict
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from pathlib import Path
from experiments import (
    mars_tech_v31 as lab,
    mars_tech_stream_v31 as stream,
    mars_edge_v31 as edge,
)
from experiments.mars_tech_v31 import OUT, load, digest
from src.skills.mars_tech_v31 import RESOURCES, TOOLS
from src.skills.mars_edge_v31 import certify
from src.environments.mars_life_v19 import effective


def same(path, data):
    # Compare the exact on-disk JSON representation, including tuple -> array.
    expected = json.dumps(data, allow_nan=False, ensure_ascii=False, indent=1).encode()
    if path.read_bytes() != expected:
        raise ValueError(f"mismatch: {path}")


def check_lab(replay):
    lock = load(OUT / "design.json")
    assert (
        lock["files"] == lab.control()
        and lock["exe"] == sys.executable
        and lock["version"] == sys.version
    )
    ms = load(OUT / "lab.json")
    assert all(digest(OUT / k) == v for k, v in ms["files"].items())
    known = lab.excluded()
    s = None
    with ProcessPoolExecutor(lab.WORKERS) as pool:
        for role in ("discover", "qualify", "transfer"):
            specs = lab.discovery() if s is None else lab.cases(s, role)
            tasks = [(lab.identify(role, j, spec), s) for j, spec in enumerate(specs)]
            path = OUT / (role + ".json")
            rows = load(path)["rows"]
            assert len(rows) == len(tasks)
            for r, (task, _) in zip(rows, tasks):
                assert all(r[k] == val for k, val in task.items())
            if replay:
                same(path, dict(rows=list(pool.map(lab.trial, tasks))))
            assert sum(r["steps"] for r in rows) == ms["steps"][role]
            lab.audit_maps(rows, known)
            if role == "discover":
                s, bank = lab.fit(rows)
                same(
                    OUT / "frozen.json",
                    dict(
                        rules=lab.inventory(s),
                        discovery=digest(path),
                        evidence=[asdict(x) for x in bank.rows],
                    ),
                )
            elif role == "qualify":
                modules = lab.register(s, rows)
                same(
                    OUT / "modules.json",
                    dict(
                        modules=modules,
                        frozen=digest(OUT / "frozen.json"),
                        qualification=digest(path),
                    ),
                )
            else:
                assert ms["stats"] == lab.stats(s, rows)
    print("OK lab", ms["steps"], flush=True)
    return known, s


def audit(task):
    version, i, row = task
    runner = stream if version == "stream" else edge
    p = runner.OUT / f"{i}.gz"
    assert digest(p) == row["sha"]
    ds = json.loads(gzip.decompress(p.read_bytes()))
    assert row["maps"] == [l["map_sha"] for l in ds]
    s = runner.restored()
    stats = runner.check_stream(ds, s, i)
    assert all(row[k] == value for k, value in stats.items())
    actor = stream.OpenMenu(runner.seeds("open", i, 0)[1], s)
    failures = Counter()
    for j, l in enumerate(ds):
        actor.reset(j)
        actor.rng.seed(l["seeds"][2])
        o = l["initial"]
        assert not any(o["inventory"][k] for k in (*RESOURCES, *TOOLS))
        for record in l["records"]:
            left = min(
                lab.v.original.LIMIT - actor.steps + l["offset"],
                stream.BUDGET - actor.steps,
            )
            d = actor.choose(o, left)
            events = record["events"]
            before = o
            for idx, event in enumerate(events):
                a = "noop" if o["sleeping"] else d["actions"][idx]
                assert event["request"] == a and event["action"] == effective(o, a)
                o = event["after"]
            if record["d"].get("aborted"):
                assert (
                    d["kind"] == "probe"
                    and d["actions"][len(events)] == "do"
                    and not lab.v.original.aligned(j, o, d)
                )
                d["aborted"] = True
            assert d == record["d"] and actor.menu == record["menu"]
            if d["kind"] == "tech":
                rule = s.rules[d["tech"]]
                if not rule.passes(before, o):
                    failures[
                        (
                            "death"
                            if o["dead"]
                            else (
                                "edge" if "edge" in before["near"].values() else "other"
                            )
                        )
                    ] += 1
                if version == "scoped" and rule.stations:
                    assert not any(
                        before["near"][dr] == "edge" for dr in ("left", "up")
                    )
            assert actor.update(before, d, events) == record["result"]
        assert actor.evidence.history == l["evidence"]
        actor.evidence.history = []
        assert o["dead"] or l["steps"] == 420 or actor.steps == stream.BUDGET
    assert (
        actor.steps == stream.BUDGET and len(actor.responses.rows) == row["responses"]
    )
    return failures


def check(replay=False):
    known, s = check_lab(replay)
    for version, runner in (("stream", stream), ("scoped", edge)):
        p = runner.OUT
        pack = load(p / "rows.json")
        assert len(pack["rows"]) == stream.N and pack["design"] == digest(
            p / "design.json"
        )
        assert load(p / "design.json")["files"] == runner.bindings()
        if version == "scoped":
            assert pack["pairs"] == digest(p / "pairs.json")
            data = load(p / "pairs.json")
            assert len(data["rows"]) == len(edge.tasks(s))
            lab.audit_maps(data["rows"], known)
            assert data["valid"] == sorted(
                [k, d[0]] for k, d in certify(s, data["rows"])
            )
            assert [
                (r["seed"], r["key"], r["side"], r["rep"]) for r in data["rows"]
            ] == edge.tasks(s)
        for row in pack["rows"]:
            assert (
                known.isdisjoint(row["maps"]) and len(set(row["maps"])) == row["lives"]
            )
            known.update(row["maps"])
        with ProcessPoolExecutor(stream.N) as pool:
            failures = sum(
                pool.map(audit, [(version, i, r) for i, r in enumerate(pack["rows"])]),
                Counter(),
            )
        print(
            "OK",
            version,
            sum(r["steps"] for r in pack["rows"]),
            dict(failures),
            flush=True,
        )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    if sys.argv[1:] not in ([], ["--replay-lab"]):
        raise ValueError("unknown option")
    check(bool(sys.argv[1:]))
