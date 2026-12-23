"""ALF development tests use no native games."""
import pytest

from experiments.icml_alf_stream_v4 import ROOTS, Tape, schedule, v


def pool():
    return [f"train/pick_and_place_simple-{name}-None-Toilet-412/{i}/game.tw-pddl"
            for name,n in (("Candle",2),("SprayBottle",3)) for i in range(n)]


def test_stream_namespaces():
    seq = [schedule(seed,pool()) for seed in ROOTS]
    assert len({r["policy_seed"] for r in seq}) == 4
    assert seq == [schedule(seed,pool()[::-1]) for seed in ROOTS]
    assert all(len(set(row["sources"])) == 2 for row in seq)
    with pytest.raises(ValueError):
        schedule(2026122101,pool())
    with pytest.raises(ValueError):
        schedule(ROOTS[0],pool()[:-1])


def test_tape_rejects_action_and_prefix_changes():
    rows = [dict(reset="qualification",text="Your task is to place a candle."),
            dict(action="inventory",text="You are not carrying anything.",reward=0,
                 terminated=False,truncated=False)]
    tape = Tape(rows)
    tape.reset("qualification")
    assert tape.step("inventory").reward == 0
    with pytest.raises(ValueError):
        Tape(rows).reset("wrong")
    tape = Tape(rows)
    tape.reset("qualification")
    with pytest.raises(ValueError):
        tape.step("look")


def test_two_of_three_and_independent_floors():
    key = object()
    votes = [(418,key,"success"),(422,key,"failure"),(426,key,"success")]
    assert v.qualify(key,b"policy",votes)
    assert not v.qualify(key,b"policy",votes[:2]+[(426,key,"failure")])
    with pytest.raises(ValueError):
        v.qualify(key,b"policy",votes[:2]+[votes[0]])
