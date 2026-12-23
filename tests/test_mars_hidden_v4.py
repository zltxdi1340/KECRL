import pytest
from experiments.mars_blind_selector_v4 import Feedback, Selector
from experiments.mars_hidden_records_v4 import Stream


def test_mapping_and_feedback():
    for name, choices in [
        ("previous", ["C", "B", None]),
        ("reverse", ["B", "C", None]),
    ]:
        learner = Selector(name, 16)
        assert [learner.choose(0, v) for v in (None, 0, 1)] == choices
    s = Selector("joint", 12)
    k = s.choose(1, None)
    with pytest.raises(RuntimeError):
        s.update("B" if k == "C" else "C", Feedback(True, 6))
    with pytest.raises(RuntimeError):
        s.choose(0, 0)
    with pytest.raises(ValueError):
        s.update(k, {"valid": True, "steps": 1, "binding": 1})
    s.update(k, Feedback(False, 0))
    assert s.counts(1, False, k) == (1, 0, 0)
    s.freeze()
    with pytest.raises(RuntimeError):
        s.update(k, Feedback(True, 3))


def test_identify_switched():
    m = Selector("joint", 3)
    for _ in range(16):
        for axis in (0, 1):
            for a in (0, None):
                selected = m.choose(axis, a)
                needs_A = (selected == "B") == (axis == 0)
                m.update(selected, Feedback(needs_A == (a == 0), 7))
    m.freeze()
    assert m.dependency(0, "B") > m.dependency(0, "C")
    assert m.dependency(1, "B") < m.dependency(1, "C")
    assert m.choose(0, None) == "C" and m.choose(1, None) == "B"
    assert m.choose(1, 1) is None


def test_private_unchosen_outcomes():
    class Poison:
        def __getitem__(self, k):
            raise AssertionError("unselected outcome read")

    root = {"binding": 0, "phases": {"learn": [{"axes": [{"board": [[2, 0]]}, {}]}]}}
    rows = [
        {
            "twins": [
                {"A": {"y": None}, "B": Poison(), "C": {"actions": [2, 5], "y": 0}},
                Poison(),
            ]
        }
    ]
    s = Stream(root, "B_shared", "learn", rows)
    assert s.observe() == (0, None)
    assert s.advance("C") == Feedback(True, 2)
    with pytest.raises(IndexError):
        s.advance("B")
