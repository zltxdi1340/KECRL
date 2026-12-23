from itertools import product
import pytest


def test_disjoint_and_reachable():
    pytest.importorskip("mars")
    from experiments.mars_dependency_v3 import (
        FAMILIES,
        layout,
        route_path,
        front,
        add,
        DIRS,
        ZERO,
    )

    signatures = {}
    for role, pool in FAMILIES.items():
        for shape, v in product(pool, range(16)):
            b, sites = layout(shape, v)
            b = tuple(b)
            key = (b[0], frozenset(b[1:]))
            assert signatures.setdefault(key, role) == role
            assert len(set(b + tuple(sites) + (ZERO,))) == 6
            assert front(b) == sites[0]
            for trees in ([], sites[:1], sites[1:], sites):
                path = route_path(b, trees, "B")
                assert path and len(path) + shape[0] <= 9
                c = route_path(b, trees, "C")
                if sites[1] not in trees:
                    assert c
                if c:
                    assert c[-1] == 5 and len(c) <= 9 and c.count(4) == 1
                    p = ZERO
                    for a in c[:-1]:
                        if a != 4:
                            p = add(p, DIRS[a])
                            assert p not in trees and p != front(b)
                    assert add(p, DIRS[c[-2]]) == b[0]


def test_no_shared_route_access():
    pytest.importorskip("mars")
    from experiments.mars_dependency_v3 import play

    with pytest.raises(AssertionError):
        play(None, None, "C", None, object())
    with pytest.raises(AssertionError):
        play(None, None, "B", None, None)


def test_value_and_gates():
    from experiments.mars_dependency_analysis_v3 import choose, posterior

    assert posterior(None, None) == pytest.approx(1 / 3)
    assert posterior(None, 1) == 0.5
    assert posterior(0, None) == 0.5
    assert posterior(0, 1) == 1
    assert posterior(None, 0) == 0
    rates = {
        ("B", 0): (0.1, 6),
        ("B", 1): (0.95, 6),
        ("C", 0): (0.95, 9),
        ("C", 1): (0.95, 9),
    }

    def decision(a, c, lam=0.005, eligible="BC"):
        return choose("history", a, False, {"C": c}, rates, lam, eligible)

    assert decision(1, 9) is None
    assert decision(None, 9) == "C"
    assert decision(None, None) is None
    assert decision(None, 9, 0.01) is None
    assert decision(None, 9, eligible="B") is None
    assert decision(0, 9) == "B"


def test_no_path_is_not_negative_evidence():
    from experiments.mars_dependency_analysis_v3 import audit

    it = {"board": [[2, 0], [-1, 2], [1, 2]], "trees": [[2, 1]]}
    row = {"reason": "unavailable", "actions": [], "stocks": [], "y": None, "calls": 0}
    audit(it, "C", row)
    with pytest.raises(AssertionError):
        audit(it, "C", dict(row, y=0))
