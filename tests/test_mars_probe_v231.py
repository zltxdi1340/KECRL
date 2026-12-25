from src.algorithms.mars_probe_v231 import BoundOpen, aligned


def test_do_requires_same_target():
    o = dict(pos=[1, 2], facing="right", near={"right": "grass"})
    d = dict(direction="right", dst=[2, 2, 2], tile="grass")
    assert aligned(2, o, d)
    assert not aligned(3, o, d)
    assert not aligned(2, dict(o, pos=[2, 2]), d)
    assert not aligned(2, dict(o, near={"right": "tree"}), d)


def test_no_evidence_injected():
    a = BoundOpen(12, "budget")
    a.reset(1)
    o = dict(
        pos=[0, 0],
        facing="right",
        near=dict(right="edge", left="grass", up="edge", down="edge"),
        inventory=dict(food=9, drink=9, energy=9),
        objects={},
        here="path",
    )
    assert a.choose(o, 8)["kind"] == "walk"
    assert not a.evidence.seen
    a.walk["grass"] = False
    assert a.choose(o, 8)["kind"] == "probe"
    assert not a.evidence.seen
