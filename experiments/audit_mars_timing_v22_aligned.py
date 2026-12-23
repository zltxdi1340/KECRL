"""v22.1: preserve all five full-life comparisons, align the local fork only."""

import json, sys
from hashlib import sha256
from pathlib import Path
from experiments.audit_mars_timing_v22 import (
    ARMS,
    ROOTS,
    LIVES,
    TRAIN,
    LIMIT,
    H,
    ledger,
    check,
    averages,
    paired,
    seeds,
    fork,
)


def sync_log(path):
    table = {}
    for line in path.read_text().splitlines():
        if line.startswith("SYNC "):
            _, i, j, n, digest = line.split()
            idx = int(i), int(j)
            assert idx not in table
            table[idx] = int(n), digest
    assert len(table) == ROOTS * (LIVES - TRAIN)
    return table


def ticks(d):
    return [
        (row["d"], index) for row in d["records"] for index in range(len(row["events"]))
    ]


def aligned_fork(traces, streams):
    data = fork(traces, dict(streams, off=streams["aligned"]))
    seq = {a: ticks(traces[a]) for a in ("context", "pooled", "aligned", "spaced")}
    if data is None:
        assert all(s == seq["spaced"] for s in seq.values())
        assert all(not traces[a]["gates"] for a in seq)
        return None
    g = traces["spaced"]["gates"][0]
    t = g["t"]
    for a in seq:
        gate = traces[a]["gates"][0]
        assert all(gate[k] == g[k] for k in ("t", "spi", "h", "k", "scale", "x"))
        assert seq[a][:t] == seq["spaced"][:t]
        ref = "spaced" if gate["now"] else "aligned"
        assert seq[a][: t + H] == seq[ref][: t + H]
    data["aligned"] = data.pop("off")
    return data


def audit(root, log):
    assert __debug__
    hashes = ledger(log / "run.log", "DONE")
    assert hashes == ledger(log / "replay.log", "MATCH")
    synced = sync_log(log / "aligned.log")
    assert synced == sync_log(log / "repeat.log")
    maps = set()
    all_roots = []
    policies = (*ARMS, "aligned")
    for i in range(ROOTS):
        key = json.loads((root / "replay" / str(i) / "key.json").read_bytes())
        history = []
        rows = {a: [] for a in ("trial", *policies)}
        forks = []
        end = None
        for j in range(LIVES):
            traces = {}
            streams = {}
            ref = None
            for a in ("trial",) if j < TRAIN else policies:
                sync = a == "aligned"
                folder = (
                    root / "aligned" / str(i) / str(j)
                    if sync
                    else root / "run" / str(i) / f"{j}-{a}"
                )
                raw = (folder / "trace.json").read_bytes()
                d = json.loads(raw)
                expected = synced.pop((i, j)) if sync else hashes.pop((i, j, a))
                assert expected == (d["steps"], sha256(raw).hexdigest())
                assert (d["i"], d["j"], d["arm"]) == (i, j, a)
                assert d["version"] == ("v22.1" if sync else "v22")
                assert d["seeds"] == list(seeds(i, j)) and d["limit"] == LIMIT
                assert end is None or d["begin"] == end
                match = (d["map_sha"], d["initial"], d["config"], d["actions"])
                if ref is None:
                    ref = match
                assert ref == match
                if sync:
                    assert all(not g["now"] for g in d["gates"])
                    r, streams[a] = check(dict(d, arm="pooled"), [], key)
                else:
                    r, streams[a] = check(d, history, key)
                rows[a].append(r)
                traces[a] = d
                if j < TRAIN:
                    end = d["end"]
                    history.extend(d["gates"])
            assert ref[0] not in maps
            maps.add(ref[0])
            if j >= TRAIN:
                pair = aligned_fork(traces, streams)
                if pair:
                    forks.append(dict(j=j, arms=pair))
        all_roots.append(
            dict(
                means={a: averages(rs) for a, rs in rows.items()},
                forks=forks,
                rows=rows,
                train=history,
            )
        )
        print("verified", i, len(history), len(forks), flush=True)
    assert not hashes and not synced and len(maps) == ROOTS * LIVES
    arms = {a: [r["means"][a] for r in all_roots] for a in rows}
    contrasts = {
        a: {
            k: paired(arms["context"], arms[a], k)
            for k in ("alive", "stocked", "visited", "forced", "busy_death")
        }
        for a in policies
        if a != "context"
    }
    local = {
        a: [
            averages([p["arms"][a] for p in r["forks"]])
            for r in all_roots
            if r["forks"]
        ]
        for a in ("context", "pooled", "aligned", "spaced")
    }
    effects = {
        a: paired(local["context"], local[a], "utility")
        for a in ("pooled", "aligned", "spaced")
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
    for i, summary in enumerate(all_roots):
        with (root / "audit-aligned" / f"{i}.json").open("x") as fp:
            json.dump(summary, fp, allow_nan=False)
    with (root / "summary-aligned.json").open("x") as fp:
        json.dump(result, fp, indent=2, allow_nan=False)


if __name__ == "__main__":
    audit(Path(sys.argv[1]), Path(sys.argv[2]))
