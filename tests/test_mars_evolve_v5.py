import pytest

from experiments.mars_evolve_analysis_v5 import audit
from experiments.mars_evolve_choice_v5 import Choice, replay


def test_short_memory_is_local():
    recent = Choice("recent", 15)
    for i in range(11):
        recent.update((0, 1), 1, i < 3)
        recent.update((1, 1), 0, 1)
    assert list(recent.memory[(0, 1), 1]) == [0] * 8
    assert list(recent.memory[(1, 1), 0]) == [1] * 8
    assert not recent.memory[(1, 1), 1]


def test_hidden_feedback():
    row = {
        "A": {"success": True, "actions": ["do"]},
        "B": {"success": False, "actions": [], "first_wood": 0},
        "C": {"success": True, "actions": ["do"], "first_wood": 0},
    }
    other = {**row, "C": dict(row["C"], success=False, actions=["do"] * 8)}
    first = replay([row], 0, "fixed0", 1)
    assert first == replay([other], 0, "fixed0", 1)
    assert first[0]["steps"] == 1 and first[0]["y"] == 0
    policy = Choice("first", 8)
    policy.update((True, 0), 1, 1)
    policy.update((True, 0), 0, 1)
    assert policy.choose((True, 0)) == 1


def test_invalid_hit_and_overspend():
    item = dict(board=[[2, 0]])
    rec = dict(
        actions=["move_right", "do"],
        inventory=[[0, 0, 1, 0], [0, 0, 1, 0]],
        success=True,
    )
    with pytest.raises(AssertionError):
        audit(rec, item)
    rec["inventory"][1][-1] = 1
    audit(rec, item)
    with pytest.raises(AssertionError):
        audit(rec, dict(board=[[3, 0]]))
    with pytest.raises(AssertionError):
        audit(
            dict(rec, actions=["noop"] * 10, inventory=[[0] * 4] * 10, success=False),
            item,
        )


def test_disjoint_roles_and_mask():
    pytest.importorskip("mars")
    from experiments.mars_evolve_v5 import identity, chooser

    ids = identity()
    assert ids == identity()
    seeds = set()
    for r in ids.values():
        for role in ("train", "qual", "check", "panel", "flow"):
            for row in r[role]:
                if role == "panel":
                    assert len({c["seed"] for c in row}) == 1
                    row = row[0]
                assert row["seed"] not in seeds
                seeds.add(row["seed"])
    assert len(seeds) == 8 * 336
    assert sum(x["binding"] for x in ids.values()) == 4
    assert chooser([[0, 1, 3, 0]], 0, ablate=True) == 1


def test_native_turn_and_craft(tmp_path):
    pytest.importorskip("mars")
    from experiments.mars_evolve_v5 import (
        WORLD,
        create,
        atlas,
        run,
        setup,
        step,
        policy_state,
    )
    from experiments.mars_evolve_turn_v5 import forward_state

    env = create(tmp_path, WORLD)
    refs = atlas()
    case = setup(17001, 0, "base")
    one = run(env, refs, case, "C", given=True)
    assert one == run(env, refs, case, "C", given=True) and one["success"]
    assert (
        run(env, refs, setup(17001, 0, "no_furnace"), "C", given=True)["reason"]
        == "craft_fail"
    )
    run(env, refs, setup(17001, 0, "no_source"), "old")
    step(env, "move_up")
    rgb, inv = step(env, "place_stone")
    forward_state.env = env
    assert forward_state(rgb, inv, refs) == 4
    assert policy_state(rgb, inv, refs) == 0
