from copy import deepcopy
from experiments.mars_need_v33 import (
    Support,
    base,
    inject,
    readout,
    offered,
    PICK,
    SWORD,
)
from src.skills.mars_cold_v32 import RESOURCES, TOOLS


def state(face="stone", **inv):
    return dict(
        near=dict(up=face, left="table", right="grass", down="grass"),
        facing="up",
        sleeping=False,
        dead=False,
        pos=[0, 0],
        here="grass",
        objects={},
        inventory=dict(
            {
                **dict.fromkeys((*RESOURCES, *TOOLS), 0),
                "health": 9,
                "sapling": 0,
                "food": 9,
                "drink": 9,
                "energy": 9,
            },
            **inv,
        ),
    )


def test_life_order():
    s = Support()
    a = state(wood_pickaxe=1)
    b = state(wood_pickaxe=1, stone=1)
    s.add(0, 1, a, "do", b, set())
    assert not s.wood
    s.add(0, 2, state(), "do", state(), set())
    for j in range(2):
        for n in range(2):
            s.add(j, 3 + j * 2 + n, a, "do", b, set())
    assert s.wood == {0: 3, 1: 5}


def test_reject_confounds():
    s = Support()
    s.add(0, 1, state(), "do", state(), set())
    a = state(wood_pickaxe=1)
    b = state(wood_pickaxe=1, stone=1)
    s.add(0, 2, a, "do", b, {(0, -1)})
    s.add(0, 3, a, "do", dict(b, dead=True), set())
    s.add(0, 4, state(wood_pickaxe=1, stone_pickaxe=1), "do", b, set())
    assert not s.wood


def test_use_evidence_does_not_register_new_manufacture():
    a = base.Learner(11, "persistent")
    a.reset(0)
    before = state("iron", stone_pickaxe=1)
    after = state("path", stone_pickaxe=1, iron=1)
    inject(a, dict(a=before, b=after, action="do"))
    a.reset(2)
    assert offered(a, before) and not offered(a, state("iron", wood_pickaxe=1))
    assert not a.native.qualified and not a.native.history.actions
    assert not ({PICK, SWORD} & a.native.pending.keys())


def test_readout_does_not_write():
    a = base.Learner(11, "persistent")
    a.reset(0)
    o = state("iron", wood=1, stone=1, wood_pickaxe=1)
    s = a.rng.getstate()
    r = readout(a, o, 0)
    assert readout(a, deepcopy(o), 0) == r
    assert s == a.rng.getstate() and a.j == 0 and a.steps == 0 and not a.native.pending
    assert set((PICK, SWORD)) <= r["menu"].keys()
