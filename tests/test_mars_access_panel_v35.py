from collections import Counter
from copy import deepcopy

from experiments import mars_access_panel_v35 as p
from test_mars_feedback_v34 import obs


def test_rows_and_exclusions():
    a = obs(wood_pickaxe=1)
    b = obs(wood_pickaxe=1, stone=1)
    assert p.event(a, b, "do", set()) == ("stone", "wood_pickaxe", 1)
    assert p.event(a, a, "do", set()) == ("stone", "wood_pickaxe", 0)
    assert p.event(a, b, "do", {(0, -1)}) is None
    assert p.event(a, dict(b, dead=True), "do", set()) is None
    assert p.event(obs(wood_pickaxe=1, iron_pickaxe=1), b, "do", set()) is None
    unplaced = deepcopy(a)
    unplaced["near"]["up"] = "grass"
    placed = set()
    p.event(unplaced, a, "place_stone", placed)
    assert p.event(a, b, "do", placed) is None


def test_pool():
    n = Counter({("stone", "none", 0): 8, ("stone", "wood_pickaxe", 1): 2})
    assert p.predict(n, "stone", "stone_pickaxe") == 0.5
    assert p.predict(n, "stone", "wood_pickaxe") == 0.75
    assert p.predict(n, "stone", None) == 0.25
    assert p.predict(n, "iron", None) == 0.5


def test_equal_weight_and_direction():
    predictions = {
        a: [
            dict(z=z, t=t, conditional=float(t != "none" and a == "full"), pooled=0)
            for z, t in p.CELLS
        ]
        for a in p.x.ARMS
    }
    panel = [
        [dict(i=i, z=z, t=t, y=int(t != "none")) for z, t in p.CELLS for j in range(4)]
        for i in range(40)
    ]
    result = p.evaluate([predictions] * 40, panel)
    assert result["effects"]["conditional"]["mean"] == 0.75
    assert result["effects"]["conditional_bare"]["mean"] == 0
    assert result["effects"]["conditional_held"]["mean"] == 1
    assert result["effects"]["interaction"]["mean"] == 0.75
