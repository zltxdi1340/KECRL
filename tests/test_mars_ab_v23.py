import pytest
from src.algorithms.mars_ab_v23 import Risk, Evidence, Open, practice_options, survival
from experiments.mars_ab_v23 import tasks, seeds, GROUPS, A_ARMS, B_ARMS


def test_partitions():
    ids = set()
    for stage, (n, l, b, r) in GROUPS.items():
        for i in range(n):
            for arm in ("A", "B", "Ap", "Bp"):
                x = seeds(stage, i, arm, 0)[0]
                assert x not in ids
                ids.add(x)
    assert len(list(tasks("batch"))) == 16 * (len(A_ARMS) + len(B_ARMS) + 2)
    with pytest.raises(AssertionError):
        seeds("batch", 16, "A", 1)


def test_evidence_distinct_and_no_answer():
    e = Evidence()
    assert e.uncertainty("do", "tree") == (1.0, 1.0, 1.0)
    for j in [0, 0, 1]:
        e.add(1, "do", "tree", (j, 0, 0), {"wood": True}, "care")
    assert len(e.history) == 2
    assert e.uncertainty("do", "tree")[0] < 1


def test_cost_and_depth():
    args = (4, 3, 100, 3, 2.0, 1.0)
    xs = list(practice_options(*args, "kecrl", 0.5))
    assert len(xs) == 3 and xs[-1]["q"] == 0.5 and all(x["cost"] > 0 for x in xs)
    assert len(list(practice_options(*args, "one", 0.5))) == 1
    assert list(practice_options(4, 4, 8, 4, 1.0, 1.0, "kecrl", 0.5)) == []


def test_unknown_readout():
    r = Risk()
    o = dict(pos=(0, 1), adjacent=[1, 1, 2, 2], values=[8, 9])
    assert r.predict(o, 1) == [0.5] * 3
    r.add(o, 1, 0, 1)
    assert r.predict(o, 1)[2] > 0.5


def test_care_and_controls():
    o = dict(
        pos=[0, 0],
        inventory=dict(food=9, drink=6, energy=8),
        near=dict(right="water", down="path", left="grass", up="stone"),
        objects={},
        facing="right",
        here="path",
    )
    assert survival(o, {}) == "do"
    for arm in B_ARMS:
        agent = Open(3, arm)
        agent.reset(0)
        assert agent.choose(o, 100) == dict(kind="care", actions=["do"])
