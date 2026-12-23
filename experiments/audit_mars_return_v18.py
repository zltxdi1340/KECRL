"""Offline answer key. Validate decisions, raw evidence, gates and matched prefixes."""

from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import json, sys
import numpy as np

from experiments.mars_return_v18 import ARMS, ROOTS, LIMIT, Life, seeds

# P(inventory increases | empty target object, no tool, channel not full, do).
KEY = {
    "tree": ("wood", 1.0),
    "water": ("drink", 1.0),
    "grass": ("sapling", 0.5),
    "stone": ("stone", 0.0),
    "iron": ("iron", 0.0),
    "coal": ("coal", 0.0),
    "diamond": ("diamond", 0.0),
    "sand": ("stone", 0.0),
    "path": ("stone", 0.0),
    "lava": ("stone", 0.0),
}


def metrics(samples, t):
    gain = 0.0
    supported = 0
    by_tile = {}
    for tile, (_, truth) in KEY.items():
        ys = [y for step, y in samples.get(tile, []) if step <= t]
        p = (1 + sum(ys)) / (2 + len(ys))
        by_tile[tile] = 4 * ((0.5 - truth) ** 2 - (p - truth) ** 2)
        gain += by_tile[tile]
        supported += int(
            truth != 0.5 and len(ys) >= 3 and abs(p - truth) <= 0.200000001
        )
    return gain, supported, by_tile


def score(samples, gate):
    value, count, by = metrics(samples, LIMIT)
    when = gate if gate is not None else LIMIT
    base, known, _ = metrics(samples, when)
    first = sum(bool(rows) and rows[0][0] > when for rows in samples.values())
    curve = {k: metrics(samples, k)[0] for k in (60, 120, 180, 240)}
    # Integrate after each paid step; death freezes the last estimate.
    steps = sorted({t for rows in samples.values() for t, _ in rows})
    area = (
        sum(
            (end - start) * metrics(samples, start)[0]
            for start, end in zip(steps, steps[1:] + [LIMIT + 1])
        )
        / LIMIT
    )
    return dict(
        gain=value,
        supported=count,
        after=value - base,
        new=count - known,
        first=first,
        area=area,
        by=by,
        curve=curve,
        at_gate=base,
    )


def audit(data):
    i, arm = data["index"], data["arm"]
    assert data["version"] == "v18" and data["limit"] == LIMIT
    assert seeds(i) == (data["world_seed"], data["agent_seed"])
    agent = Life(data["agent_seed"], arm)
    obs = data["initial"]
    samples = defaultdict(list)
    sites = defaultdict(set)
    spent = Counter()
    checks = set()
    training = set()
    gate = None
    frozen = None
    t = 0
    for row in data["records"]:
        d = row["decision"]
        kind = d["kind"]
        events = row["events"]
        assert t == row["t"] and not obs["dead"] and events
        assert agent.choose(obs, t) == d
        before = obs
        for j, e in enumerate(events):
            assert not obs["dead"] and e["action"] == d["actions"][j]
            obs = e["after"]
            t += 1
            spent[kind] += 1
            if d.get("family") == "propulsion":
                spent["prop_" + kind] += 1
            if d.get("tile") == "water":
                spent["water_" + kind] += 1
        assert len(events) == len(d["actions"]) or obs["dead"]
        assert agent.update(row["t"], before, d, events) == row["outcome"]
        if kind == "probe":
            tile = before["near"][before["facing"]]
            assert (
                tile == d["tile"] and len(events) == 1 and events[0]["action"] == "do"
            )
            site = tuple(d["dst"])
            assert site not in sites[tile] and len(sites[tile]) < 4
            sites[tile].add(site)
            channel, truth = KEY[tile]
            old = before["inventory"][channel]
            if old < 9:
                y = int(obs["inventory"][channel] > old)
                assert truth == 0.5 or y == truth, (tile, t, y)
                samples[tile].append((t, y))
        if d.get("family") == "propulsion":
            assert arm not in ("no_prop", "no_gain")
            if d["tile"] != "water":
                assert not row["outcome"]["success"]
                continue
            site = tuple(d["dst"])
            success = (
                obs["pos"] == d["dst"]
                and not obs["dead"]
                and len(events) == len(d["actions"])
            )
            assert success == row["outcome"]["success"]
            if kind == "practice":
                assert gate is None and frozen is None
                training.add(site)
                if success:
                    frozen = d["program"]
            elif kind == "check":
                assert (
                    frozen == d["program"]
                    and gate is None
                    and site not in training | checks
                )
                checks.add(site)
                if not success:
                    training.update(checks)
                    checks.clear()
                    frozen = None
                elif len(checks) == 2:
                    gate = t
            else:
                assert (
                    kind == "reuse"
                    and frozen == d["program"]
                    and arm != "locked"
                    and gate is not None
                )
            assert bool(row["outcome"]["registered"]) == (gate == t)
    assert (
        gate == data["gate"]
        and t == data["steps"] <= LIMIT
        and (t == LIMIT or obs["dead"])
    )
    for tile, (channel, _) in KEY.items():
        rows = samples[tile]
        assert data["predictions"].get(tile + "/" + channel, 0.5) == (
            1 + sum(y for _, y in rows)
        ) / (2 + len(rows))
    assert (
        sum(spent[k] for k in ("walk", "probe", "wait", "practice", "check", "reuse"))
        == t
    )
    return dict(
        **score(samples, gate),
        gate=gate,
        dead=int(obs["dead"]),
        steps=t,
        cost=dict(spent),
        samples=dict(samples),
        wall=data["wall_seconds"],
    )


def paired(a, b, key):
    diff = np.array([x[key] - y[key] for x, y in zip(a, b, strict=True)], dtype=float)
    if not len(diff):
        return None
    rng = np.random.default_rng(182023)
    lo, hi = np.quantile(
        rng.choice(diff, (20000, len(diff))).mean(axis=1), [0.0125, 0.9875]
    )
    return dict(
        n=len(diff),
        mean=float(diff.mean()),
        lo=float(lo),
        hi=float(hi),
        wins=int((diff > 1e-10).sum()),
        losses=int((diff < -1e-10).sum()),
    )


def compare(rows):
    multi = rows["multi"]
    ids = [i for i, r in enumerate(multi) if r["gate"] is not None]
    res = {}
    for arm in ARMS[1:]:
        ix = ids if arm == "locked" else range(len(multi))
        a, b = ([rows[name][i] for i in ix] for name in ("multi", arm))
        res[arm] = {k: paired(a, b, k) for k in ("gain", "supported", "area", "steps")}
        if arm == "locked":
            res[arm].update({k: paired(a, b, k) for k in ("after", "new", "first")})
    return res


def validate_pair(m, l):
    assert m["initial"] == l["initial"] and m["gate"] == l["gate"]
    g = m["gate"] or LIMIT
    assert [r for r in m["records"] if r["t"] < g] == [
        r for r in l["records"] if r["t"] < g
    ]


def main(root):
    assert __debug__
    rows = {a: [] for a in ARMS}
    maps = set()
    configs = set()
    for i in range(ROOTS):
        group = {}
        for arm in ARMS:
            folder = root / str(i) / arm
            data = json.loads((folder / "life.json").read_text())
            assert data["arm"] == arm and data["index"] == i
            assert (
                sha256((folder / "world.yaml").read_bytes()).hexdigest()
                == data["config_sha"]
            )
            configs.add(data["config_sha"])
            group[arm] = data
            rows[arm].append(audit(data))
        assert len({r["map_sha"] for r in group.values()}) == 1
        maps.add(group["multi"]["map_sha"])
        validate_pair(group["multi"], group["locked"])
    assert len(configs) == 1 and len(maps) == ROOTS
    comp = compare(rows)
    with (root / "summary.json").open("x") as f:
        json.dump(dict(rows=rows, comparisons=comp), f, indent=2, allow_nan=False)
    for arm, rs in rows.items():
        print(
            arm,
            sum(r["gate"] is not None for r in rs),
            sum(r["steps"] for r in rs),
            [
                round(np.mean([r[k] for r in rs]), 4)
                for k in ("gain", "supported", "area")
            ],
        )
    print(comp["locked"]["after"], comp["no_prop"]["gain"])


if __name__ == "__main__":
    main(Path(sys.argv[1]))
