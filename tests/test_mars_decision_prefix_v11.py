import pytest
from experiments.mars_decision_prefix_v11 import pick, outcome
from experiments.mars_decision_pool_v11 import check_symmetry


def test_local_rotations_have_same_learning_curve():
    check_symmetry()


def test_prefix_feedback_changes_preference():
    sizes = {"old": 1, "new": 4}
    assert pick("old", sizes, None)[0] == "old"
    assert pick("old", sizes, {"new": [False] * 3})[0] == "old"
    assert pick("old", sizes, {"new": [True, True, False]})[0] == "new"
    with pytest.raises(AssertionError):
        pick("old", sizes, {"new": [True] * 4})


def test_pause_still_pays_exploration():
    paused = outcome("pause", {"old": "old", "expected": {"pause": 0}}, {})
    assert paused["steps"] == 6 and paused["value"] == pytest.approx(-0.27)
