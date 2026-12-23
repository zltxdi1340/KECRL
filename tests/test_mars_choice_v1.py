"""CPU regression checks. Geometry tests also need the optional Mars checkout."""

import pytest
from experiments.mars_choice_analysis_v1 import audit, choose, gains, predict, bit


def test_history_switch_and_ability_tie():
    table = [(1, 0, 0, 0), (1, 1, 0, 1), (0, 0, 0, 0), (0, 0, 1, 1)]
    assert gains(table, 1) == [0.25, 0]
    assert gains(table, 0) == [0, 0.25]
    for k in (0, 1):
        assert choose("choice", gains(table, None), {k}, [1, 1]) == k
        assert choose("choice", gains(table, 1 - k), {1 - k}, [1, 1]) == k
    assert predict(table, 1, 0, None) == 0.5
    assert predict(table, 1, 0, 0) == 0
    with pytest.raises(ValueError):
        predict(table, 0, 0, 1)
    with pytest.raises(AssertionError):
        bit({"iron": 1}, 1)


def test_audit_rejects_false_contact_and_blocked_motion():
    board = [[2, 0], [0, 2]]
    assert audit(dict(actions=[1, 4], valid=True), board, 0) == 2
    for actions in ([4], [1, 1, 4], [3, 4]):
        with pytest.raises(AssertionError):
            audit(dict(actions=actions, valid=True), board, 0)


def test_roles_never_share_target_geometry():
    pytest.importorskip("mars")
    from experiments.mars_choice_v1 import layouts, ROOTS, canonical

    roles = {}
    seen = set()
    for r in ROOTS:
        for role, boards in layouts(r).items():
            for b in boards:
                pair = canonical(b[:2])
                assert roles.setdefault(pair, role) == role
                assert tuple(b) not in seen
                seen.add(tuple(b))
    assert len(seen) == 448
