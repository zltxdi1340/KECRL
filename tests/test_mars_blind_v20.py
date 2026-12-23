import json
import pytest
from src.environments.mars_blind_v20 import Codebook
from experiments.audit_mars_need_support_v20 import missing, inspect_life


def example():
    return dict(
        pos=[0, 0],
        near=dict(right="water", left="occupied", up="edge", down="grass"),
        objects={"left": "cow"},
        here="grass",
        inventory={"food": 3, "drink": 6, "energy": 0},
        facing="up",
        dead=False,
        sleeping=False,
        goal="do not expose",
        damage="oracle",
    )


def codec(seed):
    return Codebook(
        seed,
        example()["inventory"],
        ["water", "grass", "edge", "cow"],
        ["do", "sleep", "noop"],
    )


def test_boundary():
    o = example()
    c = codec(14)
    public = c.encode(o)
    assert set(public) == {
        "pos",
        "here",
        "adjacent",
        "facing",
        "values",
        "busy",
        "terminal",
    }
    assert not any(
        s in json.dumps(public)
        for s in ("water", "grass", "cow", "food", "drink", "oracle", "expose")
    )
    assert sorted(public["values"]) == [0, 3, 6]
    assert public == codec(14).encode(o)
    assert public != codec(15).encode(o)
    assert {c.decode(i, o) for i in c.actions} == {"do", "sleep", "noop"}
    assert public == c.encode(dict(o, goal="another", damage=123))
    with pytest.raises(ValueError):
        c.encode(dict(o, objects={}))


@pytest.mark.parametrize("action", [None, True, -1, 3, "do"])
def test_no_action_aliases(action):
    with pytest.raises(ValueError):
        codec(7).decode(action, example())


def test_busy_and_dead():
    c = codec(7)
    o = dict(example(), sleeping=True)
    assert c.decode(None, o) == "noop"
    with pytest.raises(ValueError):
        c.decode(0, o)
    with pytest.raises(ValueError):
        c.decode(None, dict(o, dead=True))


def test_exposure_and_damage_scope():
    o = example()
    assert missing(o, "sleep") == ()
    assert missing(o, "noop") == ("energy",)
    inv = dict(o["inventory"], health=8)
    o["inventory"]["health"] = 9
    end = dict(o, dead=True, inventory=inv)
    record = dict(t=0, events=[dict(action="noop", after=end)])
    life = dict(initial=o, records=[record], steps=1)
    damage = dict(
        losses=[dict(step=1, actor="Player", operation="_degen_or_regen_health")],
        inventory=inv,
    )
    counts = inspect_life(life, damage)
    assert counts["visible_only_energy"] == 1 and "sustained_only_energy" not in counts
    with pytest.raises(ValueError):
        inspect_life(dict(life, steps=0), damage)
