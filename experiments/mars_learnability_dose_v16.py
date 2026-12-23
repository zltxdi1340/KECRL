"""Supplementary held-out schedule sensitivity. Does not update any selector."""

from pathlib import Path
from collections import Counter, defaultdict
from statistics import mean
from math import prod
import sys, json, time
from experiments.mars_learnability_v16 import (
    base,
    policy,
    init_lab,
    templates,
    request_for,
    single,
    TARGETS,
    digest,
    SearchProfile,
    dump,
)
from experiments.mars_learnability_audit_v16 import (
    replay,
    Position,
    Placement,
    moving,
    paired,
    verify_log,
)

ROOTS = range(400, 448)
MOVE = dict(m3=(1, 1, 1), m4=(2, 1, 1), m6=(2, 2, 2), m6_skew=(4, 1, 1), m9=(3, 3, 3))
PLACE = dict(p1=(1,), p2=(2,), p4=(4,))


def plan():
    out = {}
    for key, visits in {**MOVE, **PLACE}.items():
        profile = (
            SearchProfile(
                tuple((4, v, w) for v, w in zip(visits, (6, 3, 3), strict=True))
            )
            if key in MOVE
            else SearchProfile(((3, visits[0], 12),))
        )
        out[key] = dict(visits=list(visits), prob=profile.probability(()))
    return out


def training(start, visits):
    return [
        start + 9 * j + 3 * i + j % 3 for i, v in enumerate(visits) for j in range(v)
    ]


def execute(root, r):
    tic = time.monotonic()
    folder = root / "dose" / str(r)
    lab = init_lab(folder)
    result = {}
    for i, t in enumerate(TARGETS):
        spi = request_for(t, templates())
        initial = base(r) + 9000 * (i + 1)
        result[t] = {}
        for j, (key, visits) in enumerate((MOVE if moving(t) else PLACE).items()):
            start = initial + 90 * j
            pol = policy(spi, initial)
            practice = []
            for seed in training(start, visits):
                z = single(lab, spi, pol, seed)
                pol.update(z["context"], z["hit"])
                practice.append(z)
            lock = digest(pol.order)
            checks = [single(lab, spi, pol, start + 54 + k) for k in range(12)]
            assert digest(pol.order) == lock
            result[t][key] = dict(practice=practice, checks=checks, lock=lock)
    dump(
        folder / "records.json",
        dict(
            root=r,
            data=result,
            steps=lab.steps,
            seconds=time.monotonic() - tic,
            python=sys.version,
            device="cpu",
        ),
    )


def audit(root, log):
    for name in ("before", "dose-plan", "dose"):
        verify_log(log, name)
    declared = json.loads((root / "dose-plan.json").read_bytes())
    assert plan() == declared
    results = []
    total = 0
    for r in ROOTS:
        x = json.loads((root / f"dose/{r}/records.json").read_bytes())
        assert x["root"] == r and set(x["data"]) == set(TARGETS)
        values = defaultdict(list)
        seeds = set()
        for i, t in enumerate(TARGETS):
            initial = base(r) + 9000 * (i + 1)
            group = MOVE if moving(t) else PLACE
            assert set(x["data"][t]) == set(group)
            for j, (key, visits) in enumerate(group.items()):
                z = x["data"][t][key]
                start = initial + 90 * j
                p = (Position if moving(t) else Placement)(initial)
                counts = Counter()
                for v, seed in zip(z["practice"], training(start, visits), strict=True):
                    assert seed == v["seed"] and seed not in seeds
                    seeds.add(seed)
                    counts[v["context"]] += 1
                    p.update(v["context"], replay(v, t, p))
                assert (
                    sorted(counts.values()) == sorted(visits)
                    and digest(p.order) == z["lock"]
                )
                hits = 0
                assert len(z["checks"]) == 12 and set(counts) == {
                    v["context"] for v in z["checks"]
                }
                for k, v in enumerate(z["checks"]):
                    assert v["seed"] == start + 54 + k and v["seed"] not in seeds
                    seeds.add(v["seed"])
                    hits += replay(v, t, p)
                m = 4 if moving(t) else 3
                assert declared[key]["prob"] == prod(
                    min(1, (v + 1) / m) for v in visits
                )
                values[key].append(int(hits == 12))
        assert len(seeds) == x["steps"] == 393
        total += len(seeds)
        results.append(dict(values))
    summary = {}
    for k, q in declared.items():
        static = declared["m4" if k in MOVE else "p4"]["prob"]
        diff = [
            mean((static - y) ** 2 - (q["prob"] - y) ** 2 for y in v[k])
            for v in results
        ]
        summary[k] = dict(
            n=3 * len(results),
            passed=sum(sum(v[k]) for v in results),
            predicted=q["prob"],
            actual=mean(mean(v[k]) for v in results),
            brier_advantage=paired(diff),
        )
    for fam, keys in (("movement", MOVE), ("placement", PLACE)):
        static = declared["m4" if fam == "movement" else "p4"]["prob"]
        summary[fam] = paired(
            [
                mean(
                    (static - y) ** 2 - (declared[k]["prob"] - y) ** 2
                    for k in keys
                    for y in r[k]
                )
                for r in results
            ]
        )
    return dict(summary=summary, steps=total, roots=results)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    root, log, mode = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    if mode == "plan":
        dump(root / "dose-plan.json", plan())
    elif mode == "audit":
        dump(root / "dose-audit.json", audit(root, log))
    else:
        assert int(mode) in ROOTS
        execute(root, int(mode))
