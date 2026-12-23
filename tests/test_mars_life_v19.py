import pytest
from src.algorithms.mars_life_v19 import Controller
from src.skills.mars_life_v19 import Supply, outcome
from experiments.audit_mars_life_v19 import drain, check_gate, blank


def view(**inv):
    return dict(
        pos=[0, 0],
        near=dict(right="occupied", left="water", down="grass", up="edge"),
        objects={"right": "ripe-plant"},
        here="grass",
        sleeping=False,
        facing="right",
        inventory=dict(dict(food=9, drink=9, energy=9, sapling=1), **inv),
        dead=False,
    )


def test_control_and_trigger():
    assert Controller(1, "multi").decide(view(food=5), 52)["tile"] == "harvest"
    assert Controller(1, "passive").decide(view(food=5), 52).get("tile") != "harvest"
    assert Controller(1, "multi").decide(view(energy=6), 120)["tile"] == "rest"
    assert Controller(1, "multi").decide(view(drink=4), 100)["goal"] == "drink"
    o = view(food=4)
    o["objects"]["right"] = "plant"
    assert Controller(1, "multi").decide(o, 102).get("tile") != "harvest"
    o["objects"]["right"] = "cow"
    assert Controller(1, "multi").decide(o, 102)["kind"] == "hunt"


def test_local_routes_and_unqualified_water():
    c = Controller(3, "multi")
    o = view(food=2)
    c.observe(o)
    c.memory[0, 2] = "ripe-plant"
    assert c.route(o, "harvest", 100) is None
    c.explorer.walk["grass"] = True
    assert c.route(o, "harvest", 100)["actions"] == ["move_down"]
    del c.memory[0, 2]
    c.memory[-2, 0] = "ripe-plant"
    assert c.route(o, "harvest", 100) is None


@pytest.mark.parametrize("task", ["drink", "sow", "harvest", "rest"])
def test_frozen_program_only_reused_after_two_other_sites(task):
    s = Supply(3)
    g = blank()
    for i, phase in enumerate(("practice", "check", "check", "reuse")):
        d = s.offer(task, (i, 0))
        assert d["kind"] == phase
        module = s.record(d, True)
        check_gate(g, d, True, module)
        if i < 2:
            assert s.offer(task, (i, 0)) is None
        assert bool(module) == (i == 2)
    with pytest.raises(AssertionError):
        check_gate(blank(), d, True, None)


def test_interruption_and_clocks():
    assert not outcome("rest", view(energy=6), dict(view(), sleeping=True))
    assert not outcome("harvest", view(food=4), dict(view(), dead=True))
    assert drain(49, True, 25) == (50, 0)
    assert drain(50, True, 25) == (0, 1)
    assert drain(40, False, 20) == (0, 1)
