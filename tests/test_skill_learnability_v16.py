import pytest
from src.algorithms.skill_learnability import SearchProfile, forecasts

PROFILES = {
    "A": SearchProfile(((4, 2, 6), (4, 1, 3), (4, 1, 3))),
    "B": SearchProfile(((3, 4, 12),)),
}
KEYS = {"x": "A", "y": "A", "z": "B"}


def test_qualification_not_training_hit():
    p = PROFILES["A"]
    assert p.probability(()) == 3 / 16
    assert p.probability((), 2) == 9 / 16
    assert p.probability((), 3) == 1
    assert p.probability((9,)) == 0.5
    assert p.probability((9, 9)) == 1
    assert PROFILES["B"].probability(()) == 1
    assert SearchProfile(((4, 1, 1),)).probability(()) == 0.5


def test_censoring_and_same_attempt():
    f = forecasts("x", KEYS, {"y": [9, 12], "z": [12]}, PROFILES)
    assert f["family"] == 1 / 3 and f["pooled"] == 0.5
    assert f["rank"] == 3 / 16
    q = forecasts("x", KEYS, {"x": [9], "y": [9, 12], "z": [12]}, PROFILES)
    assert q["family"] == q["pooled"] == q["blend"] == 2 / 3
    assert q["legacy"] == 1 / 3 and q["rank"] == 0.5
    q = forecasts("x", KEYS, {"x": [9], "y": [6, 12]}, PROFILES)
    assert q["family"] == 2 / 3 and q["blend"] == 0.5


def test_reject_invalid_history():
    for h in ([1], [True], [9, 6], [12], [-1], [9, 9, 9]):
        with pytest.raises(ValueError):
            forecasts("x", KEYS, {"x": h}, PROFILES)
    with pytest.raises(ValueError):
        forecasts("x", KEYS, {"y": [12, 12]}, PROFILES)
    with pytest.raises(ValueError):
        SearchProfile(((1, 0, 1),))


def test_isolated_pilot(tmp_path):
    pytest.importorskip("mars")
    import json
    from experiments.mars_learnability_v16 import (
        init_lab,
        trial_panel,
        LearningAgent,
        schedule,
        execute_panel,
    )

    lab = init_lab(tmp_path / "pilot")
    events = []
    trial_panel(lab, 198, events.append)
    assert len(events) % 2 == 0
    for pred, obs in zip(events[::2], events[1::2]):
        assert pred["kind"] == "prediction" and obs["kind"] == "outcome"
        assert pred["target"] == obs["target"] and pred["depth"] == obs["depth"]
    p, _ = schedule(199)
    for method in ("legacy", "rank"):
        agent = LearningAgent(method, 199, lambda _: None)
        waves = [agent.wave(lab, p, i) for i in range(3)]
        data = json.loads(json.dumps(waves, sort_keys=True))
        assert len(execute_panel(lab, 199, method, data)) == 3
