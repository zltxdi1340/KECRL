from dataclasses import replace
import pytest

from src.algorithms.skill_investment import Offer, Record, decide
from src.skills.mars_position_v11 import Position
from src.environments.mars_schema_v10 import layout, MOVES, MATERIALS


def offer(n=1, hits=4):
    return Offer(
        "new",
        None,
        tuple((str(i), 0.92) for i in range(n)),
        6,
        12,
        tuple(Record(4, 12 if i < hits else 8, 12) for i in range(8)),
    )


def select(*items, cap=36):
    return decide(items, cap, price=0.045, skill_weight=0.4)[0]


def test_three_modes_for_equal_budget():
    old = Offer("old", "module", (("a", 0.92),), 0, 0, ())
    assert select(old, offer()).mode == "reuse"
    assert select(old, offer(5)).mode == "develop"
    assert select(offer()) is None
    assert select() is None
    assert select(old, offer(5, 0)).mode == "reuse"
    assert select(offer(5), cap=32) is None
    assert select(offer(5), cap=33).cap == 33
    assert select(offer(5)).expected_steps == 25.5


def test_failed_qualification_and_duplicate_guards():
    with pytest.raises(ValueError):
        replace(offer(), history=())
    with pytest.raises(ValueError):
        replace(offer(), module="unverified")
    with pytest.raises(ValueError):
        replace(offer(), questions=(("x", 0.4), ("x", 0.4)))
    with pytest.raises(ValueError):
        select(offer(), offer())
    with pytest.raises(ValueError):
        Record(0, 13, 12)
    with pytest.raises(ValueError):
        decide([], 36, price=float("nan"), skill_weight=0.4)
    assert decide([offer(5)], 36, price=0, skill_weight=0)[
        0
    ].expected_bits == pytest.approx(2.3)


def test_no_training_credit_during_reuse():
    item = Offer("old", "module", (("a", 0.3),), 0, 0, ())
    assert select(item).delta == 0
    assert decide([item], 3, price=0.1, skill_weight=100)[0] is None


@pytest.mark.parametrize("target", MATERIALS)
def test_contract_feedback_learns_equivariant_moves(target):
    policy = Position(77)

    def attempt(seed, practice):
        tiles = layout(seed)
        key, act = policy.choose(tiles, target)
        x, y = MOVES[act]
        lost = [v for (i, j), v in tiles.items() if max(abs(x - i), abs(y - j)) > 1]
        if practice:
            policy.update(key, lost == [target])
        return lost == [target]

    for rep in range(3):
        for i in range(3):
            attempt(4 * i + rep, True)
    assert all(attempt(i, False) for i in range(12))
