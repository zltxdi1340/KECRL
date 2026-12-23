import pytest

from experiments.mars_sand_analysis_v1 import (
    EMPTY,
    FAILED,
    UNTRIED,
    audit,
    observe,
    policy,
    posterior,
)

TABLE = [(0, 0), (0, 1), (1, 1)]


def test_effect_and_missing():
    assert posterior(TABLE, EMPTY)[1] == pytest.approx(1 / 3)
    assert posterior(TABLE, (0, UNTRIED))[1] == 0.5
    assert posterior(TABLE, (1, UNTRIED))[1] == 0
    assert posterior(TABLE, (UNTRIED, 1))[1] == 0.5
    assert posterior(TABLE, (0, 1))[1] == 1
    assert posterior(TABLE, observe((0, UNTRIED), 1, None))[1] == 0.5
    with pytest.raises(ValueError):
        posterior(TABLE, (1, 0))


def test_competition():
    decide = policy(TABLE, 0.005, 456, 1, (1, 1), (2, 7))
    assert decide(1, 0, EMPTY)[1] == 0
    assert decide(1, 0, (0, UNTRIED))[1] is None
    assert decide(1, 1, (0, UNTRIED))[1] == 1
    assert decide(64, 0, (0, UNTRIED))[1] == 1
    assert decide(64, 0, (1, UNTRIED))[1] is None
    assert decide(64, 0, (0, FAILED))[1] is None
    assert policy(TABLE, 0.005, 456, 0, (1, 1), (2, 7))(64, 0, (0, UNTRIED))[1] is None
    assert policy(TABLE, 0.005, 0, 1, (1, 1), (7, 2))(1, 1, EMPTY)[1] == 1
    assert policy(TABLE, 1, 0, 1, (1, 1), (2, 7))(1, 1, EMPTY)[1] is None


def test_audit_missed_craft():
    row = dict(actions=[1, 5], inventory=[[1, 0, 0], [1, 0, 0]], reason="valid", y=0)
    board = [[2, 0], [-2, 1], [-2, -1]]
    assert audit(board, 0, row) == 2
    with pytest.raises(AssertionError):
        audit(board, 1, row)
    with pytest.raises(AssertionError):
        audit([[3, 0], [-2, 1], [-2, -1]], 0, row)


def test_roles_and_oracle():
    pytest.importorskip("mars")
    from experiments.mars_sand_v1 import ROLES, boards, expert

    seen = set()
    for key, classes in ROLES.items():
        assert len(set(boards(key))) == 24 * len(classes)
        for board in boards(key):
            assert board not in seen
            seen.add(board)
            for arm in (0, 1):
                script = expert(board, arm)
                assert len(script) <= 9 and script[-1] == 5 and script.count(4) == arm
