"""Focused tests, without opening development results."""

from itertools import product
import pytest


def test_geometry_and_routes():
    pytest.importorskip("mars")
    from experiments.mars_repair_v2 import (
        shapes,
        scene,
        path,
        DIRS,
        add,
        station,
        adjacent,
        ZERO,
    )

    seen = {}
    for g, parts in shapes().items():
        for role, pool in parts.items():
            for sh, variant in product(pool, range(16)):
                b = tuple(scene(g, sh, variant, 0)["board"])
                assert seen.setdefault((b[0], frozenset(b[1:])), (role, sh)) == (
                    role,
                    sh,
                )
                assert [
                    p for p in product(range(-4, 5), repeat=2) if adjacent(p, b)
                ] == [station(b)]
                for teacher in (False, True):
                    seq = path(b, True, teacher)
                    assert len(seq) <= 9 and seq.count(4) == 1 and seq[-1] == 5
                    p, f = ZERO, 3
                    for a in seq:
                        if a < 4:
                            p, f = add(p, DIRS[a]), a
                            assert p not in b
                        elif a == 4:
                            assert p == station(b)
                        else:
                            assert add(p, DIRS[f]) == b[0]


def test_partitions():
    pytest.importorskip("mars")
    from experiments.mars_repair_v2 import manifests

    seen = set()
    for r, roles in manifests().items():
        for role, items in roles.items():
            assert len(items) == dict(probe=18, support=12, qual=18, test=128)[role]
            for x in items:
                for offset in range(3 if role == "test" else 1):
                    assert x["seed"] + offset not in seen
                    seen.add(x["seed"] + offset)


def test_decision_and_no_contact():
    from experiments.mars_repair_analysis_v2 import decide, forecast, repair, GROUPS

    assert forecast(0, None) == 0.5
    assert forecast(None, None) == pytest.approx(1 / 3)
    assert forecast(0, 1) == 1
    assert forecast(0, 0) == 0
    assert not decide(1, 1, 1, 0.005)
    assert not decide(0, 0.125, 9, 0.005)
    assert decide(0, 0.875, 9, 0.005)
    pilot = [{"stage": "return"}] * 18
    prior = {g: (0.125, 9) for g in GROUPS}
    assert repair(pilot, prior, 8, 0.005, 98) == "old"
    assert repair(pilot, prior, 128, 0.005, 98) == "local"
    assert repair([{"stage": "pre"}] * 18, prior, 128, 0.005, 98) == "full"


def test_reject_invalid_contacts():
    from experiments.mars_repair_analysis_v2 import audit

    sample = {"board": [[2, 0], [-2, -1], [0, 1]]}
    row = dict(actions=[1, 5], stocks=[[1, 0, 0], [1, 0, 0]], y=0, stage="valid")
    assert audit(sample, row, "A") == 2
    with pytest.raises(AssertionError):
        audit(sample, row, "old")
    with pytest.raises(AssertionError):
        audit(sample, {**row, "actions": [0, 5]}, "A")
