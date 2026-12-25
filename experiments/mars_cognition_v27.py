"""Read-only v26 replay. No panel labels enter allocation or initial strata."""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean
import os, sys
from experiments.mars_transfer_v26 import (
    ROOT,
    STAGES,
    ARMS,
    base,
    load,
    publish,
    digest,
)
from experiments.audit_mars_transfer_v26 import verify, KEY, PANELS
from experiments.stats_mars_icml_v25 import contrast
from experiments.verify_mars_transfer_v26 import inputs

OUT = ROOT.parent / "mars-cognition-v27-20261224"
DOC = Path("docs") / OUT.name
RECEIPT = "4356b98395a9b7fcb59098e9213dbf49210e1b3013137c0e9b6202d4176985ec"
BUDGET = 4200
CUTS = (75, 80, 90)
TIMES = (0, 1050, 2100, 3150, 4200)
VIEWS = ("live", "common")
KEYS = tuple(
    (op, z, KEY[z][0] if op == "do" else "reach")
    for z in PANELS["B"]
    for op in ("move", "do")
)


def direction(n, h, cut=80):
    if not 0 <= h <= n or cut not in CUTS:
        raise ValueError("invalid count or threshold")
    if n < 3:
        return None
    scaled = 100 * (h + 1)
    if scaled >= cut * (n + 2):
        return 1
    if scaled <= (100 - cut) * (n + 2):
        return 0
    return None


def phase(n, h):
    if direction(n, h) is not None:
        return "strong"
    return "weak" if n else "zero"


def build_panel(rows):
    g = defaultdict(list)
    for r in rows:
        k = r["kind"], r["tile"], r["field"]
        assert k in KEYS and r["y"] in (0, 1)
        g[k].append(r["y"])
    assert set(g) == set(KEYS) and all(len(v) == 4 for v in g.values())
    return dict(g)


def prior_state(rows):
    state = {k: (0, 0) for k in KEYS}
    for a, z, f, n, h in rows:
        key = a, z, f
        if key in state:
            assert 0 <= h <= n and n > 0 and state[key] == (0, 0)
            state[key] = (n, h)
    return state


def decision_log(ds):
    """Each intended probe and each panel-relevant sample is timestamped once."""
    probes = {}
    samples = {}
    total = 0
    actions = Counter()
    for j, d in enumerate(ds):
        assert d["offset"] == total and d["j"] == j
        for r in d["records"]:
            action = r["d"]
            paid = len(r["events"])
            assert paid > 0
            actions[action["kind"]] += paid
            if action["kind"] == "probe":
                z = action["tile"]
                key = ("do", z, KEY[z][0]) if z in PANELS["B"] else None
                probes[total + 1] = (key, paid)
            total += paid
        assert d["steps"] == total - d["offset"]
        for t, a, z, f, y, source, _ in d["evidence"]:
            k = a, z, f
            if k in KEYS:
                assert d["offset"] < t <= total and t not in samples and y in (0, 1)
                samples[t] = (k, y, source)
    assert total == BUDGET
    return probes, samples, actions


def replay(initial, probes, samples, budget=BUDGET, times=TIMES):
    state = initial.copy()
    costs = Counter()
    shots = {0: state.copy()}
    for t in range(1, budget + 1):
        if t in probes:
            key, paid = probes[t]
            group = phase(*state[key]) if key is not None else "other"
            costs["probe_" + group] += paid
        if t in samples:
            key, y, source = samples[t]
            n, h = state[key]
            costs["sample_" + phase(n, h)] += 1
            costs["from_" + source] += 1
            state[key] = n + 1, h + y
        if t in times:
            shots[t] = state.copy()
    assert tuple(shots) == times
    return shots, costs


def label(state, ys, cut):
    if len(set(ys)) > 1:
        return "mixed"
    pred = direction(*state, cut)
    if pred is None:
        return "undecided"
    return "pass" if pred == ys[0] else "wrong"


def change(start, end, panel, cut):
    counts = Counter()
    for k, ys in panel.items():
        before = label(start[k], ys, cut)
        after = label(end[k], ys, cut)
        counts["initial_" + before] += 1
        counts["end_" + after] += 1
        if after == "pass":
            if before == "pass":
                counts["kept"] += 1
            else:
                counts["gained"] += 1
                counts[
                    "gain_"
                    + (
                        "wrong"
                        if before == "wrong"
                        else "weak" if start[k][0] else "zero"
                    )
                ] += 1
        elif before == "pass":
            counts["lost"] += 1
    assert counts["initial_pass"] == counts["kept"] + counts["lost"]
    assert counts["end_pass"] == counts["kept"] + counts["gained"]
    assert counts["gained"] == sum(
        counts["gain_" + k] for k in ("zero", "weak", "wrong")
    )
    fields = [
        "initial_pass",
        "end_pass",
        "end_wrong",
        "end_undecided",
        "end_mixed",
        "kept",
        "gained",
        "lost",
        "gain_zero",
        "gain_weak",
        "gain_wrong",
    ]
    return {
        **{k: counts[k] for k in fields},
        "net_per_1000": (counts["gained"] - counts["lost"]) * 1000 / BUDGET,
    }


def errors(shots, panel, keys):
    if not keys:
        return dict(initial=None, end=None, auc=None, improvement=None)
    curve = []
    for state in shots.values():
        loss = []
        for k in keys:
            n, h = state[k]
            p = (h + 1) / (n + 2)
            loss.extend((p - y) ** 2 for y in panel[k])
        curve.append(mean(loss))
    return dict(
        initial=curve[0],
        end=curve[-1],
        auc=sum((x + y) / 8 for x, y in zip(curve, curve[1:])),
        improvement=curve[0] - curve[-1],
    )


def measure(initial, log, panel, reference):
    probes, samples, actions = log
    shots, costs = replay(initial, probes, samples)
    end = shots[BUDGET]
    full = errors(shots, panel, KEYS)
    assert abs(full["auc"] - reference) < 1e-12
    assert (
        sum(costs["probe_" + k] for k in ("zero", "weak", "strong", "other"))
        == actions["probe"]
    )
    assert sum(costs["sample_" + k] for k in ("zero", "weak", "strong")) == len(samples)
    result = {
        **full,
        "covered": sum(n > 0 for n, h in end.values()),
        "newly_seen": sum(initial[k][0] == 0 < end[k][0] for k in KEYS),
    }
    for group in ("weak", "strong"):
        keys = [
            k for k in KEYS if (direction(*initial[k]) is None) == (group == "weak")
        ]
        result[group + "_size"] = len(keys)
        result.update(
            {group + "_" + k: v for k, v in errors(shots, panel, keys).items()}
        )
    for cut in CUTS:
        result.update(
            {f"c{cut}_" + k: v for k, v in change(initial, end, panel, cut).items()}
        )
    for kind in ("probe", "sample"):
        for suffix in ("zero", "weak", "strong", "other"):
            name = kind + "_" + suffix
            result[name] = costs[name]
        result[kind + "_thin"] = costs[kind + "_weak"] + costs[kind + "_zero"]
    for src in ("care", "probe", "practice", "check", "reuse", "walk", "wait"):
        result["samples_from_" + src] = costs["from_" + src]
        result["steps_" + src] = actions[src]
    result["probe_share"] = (
        result["probe_thin"] / actions["probe"] if actions["probe"] else None
    )
    assert sum(v for k, v in result.items() if k.startswith("samples_from_")) == len(
        samples
    )
    assert sum(v for k, v in result.items() if k.startswith("steps_")) == BUDGET
    return result


def evaluate(task):
    stage, i = task
    panel = build_panel(
        verify("panel" if stage == "target" else "cpanel", i, "panel")[1]
    )
    old = load(ROOT / stage / f"score-{i}.json")["metrics"]
    source = prior_state(
        load(base("donor", i, "cold").with_suffix(".json"))["bank"]["K"]["rows"]
        if stage == "target"
        else []
    )
    rows = {}
    for a in ARMS[stage]:
        log = decision_log(verify(stage, i, a)[1])
        assert old[a]["probe"] == log[2]["probe"]
        live = source if a in ("K", "KS", "KP") else prior_state([])
        rows[a] = {
            "live": measure(live, log, panel, old[a]["auc"]),
            "common": measure(source, log, panel, old[a]["passive"]),
        }
        assert abs(rows[a]["live"]["end"] - old[a]["end"]) < 1e-12
    return stage, i, rows


def aggregate(rows):
    out = {}
    for arm in rows[0]:
        out[arm] = {}
        for view in VIEWS:
            out[arm][view] = {}
            for k in rows[0][arm][view]:
                xs = [r[arm][view][k] for r in rows if r[arm][view][k] is not None]
                out[arm][view][k] = dict(mean=mean(xs) if xs else None, roots=len(xs))
    return out


def differences(rows):
    out = {}
    for online, offline in (("K", "cold"), ("KS", "S"), ("KP", "P")):
        pair = {}
        for k in (
            "auc",
            "weak_auc",
            "weak_end",
            "strong_end",
            "c80_gained",
            "c80_end_pass",
            "c80_end_wrong",
            "probe_thin",
            "probe_strong",
            "sample_thin",
            "probe_share",
            "newly_seen",
        ):
            xs = []
            for row in rows:
                a, b = (row[arm]["common"][k] for arm in (online, offline))
                if a is not None and b is not None:
                    xs.append(a - b)
            pair[k] = dict(roots=len(xs), **(contrast(xs) if xs else {}))
        out[online + "-" + offline] = pair
    return out


def validate_inputs():
    assert __debug__ and digest(ROOT / "receipt.json") == RECEIPT
    assert digest(ROOT / "inventory.json") == load(ROOT / "receipt.json")["inventory"]
    assert all(digest(ROOT / f) == h for f, h in load(ROOT / "inventory.json").items())
    inputs()


def main():
    validate_inputs()
    tasks = [(s, i) for s in ("target", "craft") for i in range(STAGES[s])]
    by_stage = defaultdict(list)
    with ProcessPoolExecutor(max_workers=10) as pool:
        for s, i, rows in pool.map(evaluate, tasks):
            assert i == len(by_stage[s])
            by_stage[s].append(rows)
    summary = {s: aggregate(rows) for s, rows in by_stage.items()}
    summary["paired"] = differences(by_stage["target"])
    validate_inputs()
    OUT.mkdir(exist_ok=True)
    publish(OUT / "roots.json", dict(by_stage))
    publish(OUT / "summary.json", summary)
    publish(
        OUT / "receipt.json",
        dict(
            source=RECEIPT,
            files={
                str(p): digest(p)
                for p in [
                    Path(__file__),
                    DOC / "framework.md",
                    OUT / "roots.json",
                    OUT / "summary.json",
                ]
            },
            python=sys.version,
            device="CPU",
            new_steps=0,
            roots={s: len(r) for s, r in by_stage.items()},
            arms={s: len(r[0]) for s, r in by_stage.items()},
        ),
    )


if __name__ == "__main__":
    main()
