from copy import deepcopy
import pytest
from src.skills.mars_cold_v32 import ColdSkills, TOOLS, RESOURCES, Attempts, profile
from experiments.mars_cold_v32 import Learner, ARMS, seeds


def obs(**items):
    return dict(
        pos=[0, 0],
        near=dict(up="grass", down="sand", right="tree", left="path"),
        facing="up",
        dead=False,
        sleeping=False,
        inventory={**dict.fromkeys((*TOOLS, *RESOURCES), 0), **items},
    )


def action(kind, r):
    return dict(kind=kind, tech=r.key, ref=r.ref, actions=[r.action])


def prime():
    a = Learner(5, "persistent")
    a.reset(0)
    s = a.native
    x = obs(coal=2)
    y = obs(coal=1, iron_pickaxe=1)
    s.observe(
        1,
        dict(kind="tech_try", actions=["make_iron_pickaxe"]),
        x,
        "make_iron_pickaxe",
        y,
    )
    key = "manufacture/iron_pickaxe"
    return s, x, y, s.pending[key].rules[key]


@pytest.mark.parametrize("mode", ARMS)
def test_fresh(mode):
    a = Learner(2026, mode)
    assert not a.native.pending and not a.native.qualified
    assert not a.native.responses.rows and not a.evidence.seen
    assert len(a.native.templates.libraries) == 5
    assert not any(
        lib.modules or lib.spis for lib in a.native.templates.libraries.values()
    )
    a.reset(0)
    assert len(list(a.native.menu(obs()))) == 9


def test_two_later_lives_and_frozen_ref():
    s, x, y, r = prime()
    assert r.requires == (("coal", 1),) and r.stations == ()
    assert not list(s.executable(x))
    with pytest.raises(ValueError):
        s.observe(2, action("tech_check", r), x, r.action, y)
    for j in (1, 2):
        s.begin(j)
        assert list(s.executable(x)) == [("tech_check", r.key, r)]
        with pytest.raises(ValueError):
            s.observe(
                10 * j, dict(action("tech_check", r), ref="wrong"), x, r.action, y
            )
        s.observe(10 * j + 1, action("tech_check", r), x, r.action, y)
        if j == 1:
            assert not list(s.executable(x)) and not s.qualified
    assert list(s.executable(x)) == [("tech_use", r.key, r)]
    s.begin(3)
    assert s.qualified[r.key].resolve(r.key, x)
    assert not list(s.executable(obs()))


def test_failed_qualification_and_new_attempt():
    s, x, y, r = prime()
    s.begin(1)
    s.observe(4, action("tech_check", r), x, r.action, x)
    assert not s.pending and not s.qualified and s.events[-1]["rejected"]
    s.begin(2)
    s.observe(6, action("tech_try", r), x, r.action, y)
    assert s.versions[r.key] == 2 and not s.qualified


def test_knowledge_is_conditioned_and_preserved():
    s, x, y, r = prime()
    s.begin(1)
    h = profile(x, r.action)
    assert s.tried.terms(h)[:3] == (0, 0, 0)
    assert s.history.terms(h)[:3] == (1, 1, 1)
    assert len(s.responses.rows) == 1 and len(s.templates.native[r.family].modules) == 0
    assert h != profile(obs(coal=2, wood_pickaxe=1), r.action)
    assert h != profile(obs(coal=3), r.action)


def test_changed_history_can_change_choice():
    s = Learner(4, "persistent").native
    s.begin(0)
    a, b = list(s.menu(obs()))[:2]
    assert a[2] == b[2]
    s.history.observe(profile(obs(), a[1]), False)
    x, y = list(s.menu(obs()))[:2]
    assert x[2][-1] < y[2][-1] and x[3] == y[3]


def test_passive_single_exposure_is_not_a_module():
    s = Learner(5, "persistent").native
    s.begin(0)
    x = obs()
    y = obs(iron=1)
    s.observe(1, dict(kind="probe"), x, "do", y)
    assert s.events[0]["origin"] == "probe" and not s.qualified
    assert s.pending["acquire/iron"].rules["acquire/iron"].faces == ("grass",)


def test_seed_disjointness():
    assert (
        len(
            {
                seeds(role, i, j)[0]
                for role in ("pilot", "open")
                for i in range(24)
                for j in (0, 4199)
            }
        )
        == 96
    )
