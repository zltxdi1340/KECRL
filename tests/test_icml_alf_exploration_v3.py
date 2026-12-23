from types import SimpleNamespace

from experiments import icml_alf_exploration_v3 as dev


def test_eligible_set_and_desired_priority():
    def option(desired, name):
        return (desired, SimpleNamespace(key=SimpleNamespace(operation=name)))
    options = [option(True, "go"), option(True, "open"), option(False, "go"),
               option(False, "open"), option(False, "go"), option(False, "open")]
    ranked = dev.prioritize(options)
    assert all(ranked[i] is options[j] for i, j in enumerate((0, 1, 3, 5, 2, 4)))
    assert len(ranked) == len(options)


def test_restores_legacy_planner():
    original = dev.v.planning_options
    with dev.inspection():
        assert dev.v.planning_options is not original
    assert dev.v.planning_options is original
