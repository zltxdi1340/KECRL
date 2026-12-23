import pytest
from experiments.mars_life_v18 import add_view, measure, supply


def observation(here="grass", drink=9, dead=False):
    return dict(
        here=here,
        near=dict(right="water", up="edge", left="occupied", down="grass"),
        pos=[0, 0],
        facing="right",
        inventory=dict(food=9, drink=drink),
        dead=dead,
    )


def test_location_and_visibility_are_distinct():
    sets = [set() for _ in range(4)]
    for _ in range(2):
        add_view(observation(), *sets)
    visited, seen, wet, materials = sets
    assert len(visited) == 1 and len(seen) == 3 and not wet
    assert materials == {"grass", "water"}


def test_probe_and_full_inventory():
    event = dict(action="do", after=observation())
    assert not supply(observation(), event, "probe")["drink_events"]
    c = supply(observation(drink=7), event, "practice")
    assert (
        c["drink_practice"] == 1 and c["drink_from_land"] == 1 and c["drink_units"] == 2
    )
    with pytest.raises(ValueError):
        supply(observation(drink=7), dict(event, action="noop"), "probe")


def test_death_is_not_budget_survival():
    event = dict(action="noop", after=observation(dead=True))
    data = dict(
        initial=observation(),
        records=[dict(t=0, decision=dict(kind="wait"), events=[event])],
        steps=1,
    )
    r = measure(data)
    assert not r["alive_240"] and not r["provisioned_steps"] and not r["food_any"]
    event["after"] = observation()
    with pytest.raises(ValueError):
        measure(data)
