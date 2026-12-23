"""Post-run evaluation only. Verify physical reruns, gate payoffs and first forks."""

from hashlib import sha256
from statistics import mean
from pathlib import Path
import math, sys, json, random
from experiments.mars_timing_v22 import ARMS, ROOTS, TRAIN, LIVES, LIMIT, seeds
from experiments.audit_mars_return_v18 import paired
from src.algorithms.mars_timing_v22 import HORIZON as H


def ledger(log, tag):
    found = {}
    for line in log.read_text().splitlines():
        if line.startswith(tag + " "):
            _, i, j, a, n, digest, _ = line.split()
            key = int(i), int(j), a
            assert key not in found
            found[key] = (int(n), digest)
    assert len(found) == ROOTS * (TRAIN + len(ARMS) * (LIVES - TRAIN))
    return found


def compare(before, after, g):
    assert (len(after) == H or after[-1]["terminal"]) and len(after) <= H
    dead = after[-1]["terminal"]
    h = g["h"]
    change = ((0 if dead else after[-1]["values"][h]) - before["values"][h]) / g[
        "scale"
    ]
    alive = sum(not o["terminal"] for o in after)
    return dict(
        dead=dead,
        delta=change,
        alive=alive,
        utility=alive / H + change,
        forced=sum(o["busy"] for o in [before] + after[:-1]),
        target_delta=after[-1]["values"][g["k"]] - before["values"][g["k"]],
    )


def value(history, g, side, context):
    pool = [
        s
        for s in history
        if s["spi"] == g["spi"] and s["h"] == g["h"] and s["now"] == side
    ]
    if len(pool) < 4:
        return None
    y = [s["result"]["utility"] for s in pool]
    weights = [
        math.exp(-math.dist(s["x"], g["x"]) ** 2 / 0.32) if context else 0.0
        for s in pool
    ]
    return (4 * mean(y) + sum(w * v for w, v in zip(weights, y, strict=True))) / (
        4 + sum(weights)
    )


def check(d, history, key):
    a = d["arm"]
    i, j = d["i"], d["j"]
    h, f, w, e = [
        key["channels"].index(k) for k in ("health", "food", "drink", "energy")
    ]
    assert d["history"] == len(history)
    stream = [d["initial"]]
    decisions = {}
    calls = ok = 0
    for row in d["records"]:
        dec = row["d"]
        assert row["events"] and not stream[-1]["busy"]
        decisions[len(stream) - 1] = dec
        if dec["mode"] == "reuse" and dec["token"] == -1:
            assert key["actions"][dec["a"]] == "sleep" and dec["k"] == e
            calls += 1
            ok += row["result"]["ok"]
        stream.extend(row["events"])
    assert not any(o["terminal"] for o in stream[:-1])
    assert len(stream) == d["steps"] + 1 <= LIMIT + 1
    assert d["steps"] == LIMIT or stream[-1]["terminal"]
    rng = random.Random(seeds(i, j)[3])
    gates = d["gates"]
    end = 0
    for g in gates:
        t = g["t"]
        assert end <= t <= LIMIT - H and t in decisions
        end = t + H
        assert g["scale"] == max(1, stream[0]["values"][g["h"]])
        assert g["result"] == compare(stream[t], stream[t + 1 : end + 1], g)
        if g["now"]:
            assert decisions[t]["mode"] == "reuse" and decisions[t]["spi"] == g["spi"]
        if a == "trial":
            assert g["now"] == (rng.random() < 0.5)
        elif a == "spaced":
            assert g["now"]
        else:
            assert a in ("context", "pooled")
            for side, y in enumerate(g["values"]):
                expected = value(history, g, side, a == "context")
                assert (y is expected is None) or math.isclose(
                    y, expected, abs_tol=1e-12
                )
            assert g["now"] == (
                None not in g["values"] and g["values"][1] > g["values"][0]
            )
    if a != "original":
        assert calls == sum(g["now"] for g in gates)
    row = dict(
        steps=d["steps"],
        alive=d["steps"] - int(stream[-1]["terminal"]),
        visited=len({tuple(o["pos"]) for o in stream}),
        stocked=sum(
            not o["terminal"] and min(o["values"][f], o["values"][w]) > 0
            for o in stream[1:]
        ),
        forced=sum(o["busy"] for o in stream[:-1]),
        busy_death=int(stream[-2]["busy"] and stream[-1]["terminal"]),
        calls=calls,
        ok=ok,
        offers=len(gates),
        incorrect_h=sum(g["h"] != h for g in gates),
        no_support=sum(g["values"] is not None and None in g["values"] for g in gates),
    )
    return row, stream


def fork(traces, streams):
    sp = traces["spaced"]["gates"]
    if not sp:
        for a in ("pooled", "context", "off"):
            assert streams[a] == streams["spaced"]
        return None
    g = sp[0]
    t = g["t"]
    out = {}
    for a in ("off", "spaced", "context", "pooled"):
        assert streams[a][: t + 1] == streams["spaced"][: t + 1]
        if a != "off":
            gate = traces[a]["gates"][0]
            assert all(gate[k] == g[k] for k in ("t", "spi", "h", "k", "scale", "x"))
            now = gate["now"]
        else:
            now = False
        ref = "spaced" if now else "off"
        assert streams[a][: t + H + 1] == streams[ref][: t + H + 1]
        out[a] = dict(
            now=now, **compare(streams[a][t], streams[a][t + 1 : t + H + 1], g)
        )
    return out


def averages(rows):
    assert rows
    return {k: mean(row[k] for row in rows) for k in rows[0]}


def audit(root, log):
    assert __debug__
    left = ledger(log / "run.log", "DONE")
    right = ledger(log / "replay.log", "MATCH")
    assert left == right
    maps = set()
    all_roots = []
    for i in range(ROOTS):
        key = json.loads((root / "replay" / str(i) / "key.json").read_bytes())
        history = []
        rows = {a: [] for a in ("trial", *ARMS)}
        forks = []
        end = None
        for j in range(LIVES):
            traces = {}
            streams = {}
            ref = None
            for a in ("trial",) if j < TRAIN else ARMS:
                raw = (root / "run" / str(i) / f"{j}-{a}" / "trace.json").read_bytes()
                d = json.loads(raw)
                assert left.pop((i, j, a)) == (d["steps"], sha256(raw).hexdigest())
                assert (d["i"], d["j"], d["arm"], d["version"]) == (i, j, a, "v22")
                assert d["seeds"] == list(seeds(i, j)) and d["limit"] == LIMIT
                assert end is None or d["begin"] == end
                match = (d["map_sha"], d["initial"], d["config"], d["actions"])
                if ref is None:
                    ref = match
                assert ref == match
                r, streams[a] = check(d, history, key)
                rows[a].append(r)
                traces[a] = d
                if j < TRAIN:
                    end = d["end"]
                    history.extend(d["gates"])
            assert ref[0] not in maps
            maps.add(ref[0])
            if j >= TRAIN:
                pair = fork(traces, streams)
                if pair:
                    forks.append(dict(j=j, arms=pair))
        summary = dict(
            means={a: averages(rs) for a, rs in rows.items()},
            forks=forks,
            rows=rows,
            train=history,
        )
        all_roots.append(summary)
        print("verified", i, len(history), len(forks), flush=True)
    assert not left and len(maps) == ROOTS * LIVES
    arms = {a: [r["means"][a] for r in all_roots] for a in rows}
    contrasts = {
        a: {
            k: paired(arms["context"], arms[a], k)
            for k in ("alive", "stocked", "visited", "forced", "busy_death")
        }
        for a in ARMS[:-1]
    }
    local = {
        a: [
            averages([p["arms"][a] for p in r["forks"]])
            for r in all_roots
            if r["forks"]
        ]
        for a in ("context", "pooled", "off", "spaced")
    }
    effects = {
        a: paired(local["context"], local[a], "utility")
        for a in ("pooled", "off", "spaced")
    }
    result = dict(
        means={a: averages(rs) for a, rs in arms.items()},
        contrasts=contrasts,
        local={a: averages(rs) for a, rs in local.items() if rs},
        effects=effects,
        steps={
            a: sum(row["steps"] for r in all_roots for row in r["rows"][a])
            for a in arms
        },
    )
    print(json.dumps(result, ensure_ascii=False))
    for i, summary in enumerate(all_roots):
        with (root / "audit" / f"{i}.json").open("x") as fp:
            json.dump(summary, fp, allow_nan=False)
    with (root / "summary.json").open("x") as fp:
        json.dump(result, fp, indent=2, allow_nan=False)


if __name__ == "__main__":
    audit(Path(sys.argv[1]), Path(sys.argv[2]))
