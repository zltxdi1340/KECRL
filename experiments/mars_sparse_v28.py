"""Read-only, pre-decision interventions on the released Mars v26 traces."""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path
from statistics import mean
import os, sys

from experiments.mars_cognition_v27 import (
    ROOT,
    OUT as V27,
    KEYS,
    STAGES,
    BUDGET,
    load,
    digest,
    publish,
    verify,
    validate_inputs,
    prior_state,
    build_panel,
    decision_log,
    replay,
    errors,
    label,
    contrast,
    base,
)
from experiments.mars_transfer_v26 import seeds, LIMIT, Transfer, select
from src.algorithms.mars_transfer_v26 import normalized

OUT = Path("results/mars-sparse-v28-20261224")
DOC = Path("docs") / OUT.name
ARMS = ("cold", "K", "S", "KS")
MODES = {
    "no_move": ("move",),
    "no_do": ("do",),
    "no_counts": ("move", "do"),
    "no_walk": ("walk",),
    "all": ("walk", "move", "do"),
}


def strip(agent, knowledge, tile, local_walk, parts):
    """Subtract only donor counts. No deletion of subsequent learner evidence."""
    a = deepcopy(agent)
    if "walk" in parts and tile not in local_walk and tile in knowledge["walk"]:
        assert a.walk.pop(tile) == knowledge["walk"][tile]
    for op, z, f, n, h in knowledge["rows"]:
        if z != tile or op not in parts:
            continue
        k = op, z, f
        e = a.evidence
        e.count[k] -= n
        e.hits[k] -= h
        assert 0 <= e.hits[k] <= e.count[k]
        if not e.count[k]:
            del e.count[k], e.hits[k]
    return a


def note(key, obs, d, menu):
    op, z, _ = key
    direct = "walk" if op == "move" else "probe"
    options = [
        s for k, dr, _, s in menu["hard"] if k == direct and obs["near"][dr] == z
    ]
    first = d["actions"][0]
    toward = first.startswith("move_") and obs["near"][first[5:]] == z
    return dict(
        offered=bool(options),
        selected=d["kind"] == direct and d.get("tile") == z,
        top=max(options, default=None),
        kind=d["kind"],
        first=first,
        toward=toward,
        same_action=(
            toward
            if op == "move"
            else first == "do" and obs["near"][obs["facing"]] == z
        ),
        other=max(
            (s for k, dr, _, s in menu["hard"] if k != direct or obs["near"][dr] != z),
            default=0.0,
        ),
    )


def shadow(a, key, obs, left, knowledge, local_walk):
    out = {}
    for name, parts in MODES.items():
        copy = strip(a, knowledge, key[1], local_walk, parts)
        d = copy.choose(obs, left)
        out[name] = note(key, obs, d, copy.menu)
    return out


def trace(i, arm, bank, ds, keys):
    transplanted = select(bank, arm, i)
    a = Transfer(seeds("target", i, 0)[1], arm, 5, transplanted)
    rows = {
        k: dict(visible=0, free=0, offered=0, chosen=0, shadows={}, sources=Counter())
        for k in keys
    }
    local_walk = set()
    seen_keys = set()
    n_decisions = 0
    for j, doc in enumerate(ds):
        assert doc["offset"] == a.steps and list(seeds("target", i, j)) == doc["seeds"]
        a.reset(j)
        a.rng.seed(doc["seeds"][2])
        obs = doc["initial"]
        for r in doc["records"]:
            d = r["d"]
            left = min(LIMIT - (a.steps - doc["offset"]), BUDGET - a.steps)
            for key, row in rows.items():
                if key[1] not in obs["near"].values():
                    continue
                row["visible"] += 1
                if d["kind"] == "care":
                    continue
                row["free"] += 1
                current = note(key, obs, d, r["menu"])
                row["offered"] += int(current["offered"])
                row["chosen"] += int(current["selected"])
                if "K" in arm and key not in seen_keys and not row["shadows"]:
                    row["shadows"] = dict(
                        live=current, **shadow(a, key, obs, left, bank["K"], local_walk)
                    )
                    row["point"] = a.steps
                    row["walk"] = a.walk.get(key[1])
                    row["local_walk"] = key[1] in local_walk
            pick = a.choose(obs, left)
            if d.get("aborted"):
                assert pick["kind"] == "probe"
                pick["aborted"] = True
            assert pick == d and a.menu == r["menu"], (i, arm, j, a.steps, pick, d)
            n_decisions += 1
            prev = len(a.evidence.history)
            assert a.update(obs, pick, r["events"]) == r["result"]
            for t, op, z, f, y, source, _ in a.evidence.history[prev:]:
                k = op, z, f
                if k in rows:
                    rows[k]["sources"][source] += 1
                    seen_keys.add(k)
            for event in r["events"]:
                req = event["request"]
                after = event["after"]
                if req.startswith("move_") and not after["dead"]:
                    tile = obs["near"][req[5:]]
                    if tile not in ("edge", "occupied"):
                        local_walk.add(tile)
                obs = after
        assert a.evidence.history == doc["evidence"]
        a.evidence.history = []
    assert a.steps == BUDGET
    return rows, n_decisions


def group(key):
    op, z, _ = key
    return "solid_move" if op == "move" and z != "lava" else op + "_" + z


def run_root(i):
    donor = load(base("donor", i, "cold").with_suffix(".json"))["bank"]
    initial = prior_state(donor["K"]["rows"])
    keys = [k for k in KEYS if 1 <= initial[k][0] <= 2]
    panel = build_panel(verify("panel", i, "panel")[1])
    out = {"i": i, "size": len(keys), "arms": {}, "decisions": {}}
    for arm in ARMS:
        _, ds = verify("target", i, arm)
        rows, decisions = trace(i, arm, donor, ds, keys)
        out["decisions"][arm] = decisions
        shots, _ = replay(initial, *decision_log(ds)[:2])
        assert (
            abs(
                errors(shots, panel, KEYS)["auc"]
                - load(ROOT / "target" / f"score-{i}.json")["metrics"][arm]["passive"]
            )
            < 1e-12
        )
        for k, r in rows.items():
            n, h = initial[k]
            r.update(
                key=list(k),
                group=group(k),
                n=n,
                h=h,
                auc=errors(shots, panel, [k])["auc"],
                new=shots[BUDGET][k][0] - n,
                passed=label(shots[BUDGET][k], panel[k], 80) == "pass",
            )
            assert r["new"] == sum(r["sources"].values())
        out["arms"][arm] = list(rows.values())
    return normalized(out)


def main():
    assert __debug__ and os.environ["PYTHONHASHSEED"] == "0"
    validate_inputs()
    assert all(
        digest(Path(p)) == v for p, v in load(V27 / "receipt.json")["files"].items()
    )
    with ProcessPoolExecutor(max_workers=16) as pool:
        roots = list(pool.map(run_root, range(STAGES["target"])))
    assert sum(d["size"] for d in roots) == 114
    validate_inputs()
    OUT.mkdir(exist_ok=True)
    publish(OUT / "roots.json", dict(roots=roots))
    publish(
        OUT / "receipt.json",
        dict(
            files={
                str(p): digest(p)
                for p in (
                    Path(__file__),
                    DOC / "protocol.md",
                    V27 / "receipt.json",
                    ROOT / "receipt.json",
                    OUT / "roots.json",
                )
            },
            n=len(roots),
            decisions=sum(sum(d["decisions"].values()) for d in roots),
            new_steps=0,
            python=sys.version,
        ),
    )


if __name__ == "__main__":
    main()
