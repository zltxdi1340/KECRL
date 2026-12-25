"""Contract checks use invented outcomes, not the simulator recipe table."""

from copy import deepcopy
from dataclasses import replace
import pytest

from src.skills.mars_tech_v31 import TechSkills, TOOLS, RESOURCES, fit
from src.skills.mars_edge_v31 import ScopedTechnology, certify
from src.knowledge.mars_tech_v31 import ConditionalEvidence, context
from experiments.mars_tech_stream_v31 import Slices


def observation(front="grass", **inv):
    return dict(
        pos=[0, 0],
        near=dict(up="grass", down="grass", left="grass", right=front),
        inventory={**dict.fromkeys((*TOOLS, *RESOURCES), 0), **inv},
        dead=False,
        sleeping=False,
        facing="right",
    )


def sample():
    a = observation("coal", iron_sword=1)
    b = observation("path", iron_sword=1, stone=1)
    return a, "do", b


def learned():
    a, x, b = sample()
    s = TechSkills(1)
    s.freeze([(a, x, b)], {"train"})
    return s


def test_unknown_relationship_and_no_recipe():
    s = learned()
    assert set(s.libraries) == {
        "contact",
        "propulsion",
        "acquire",
        "place",
        "manufacture",
    }
    assert set(s.rules) == {"acquire/stone"}
    r = s.rules["acquire/stone"]
    assert r.faces == ("coal",) and r.requires == (("iron_sword", 1),)
    assert not r.applicable(observation("coal"))
    assert not r.applicable(observation("coal", iron_sword=1, stone=9))
    assert not r.applicable(observation("stone", iron_sword=1))
    with pytest.raises(ValueError):
        s.freeze([sample()], {"train"})


def test_later_distinct_qualification():
    s = learned()
    a, x, b = sample()
    k = "acquire/stone"
    ref = s.rules[k].ref
    assert s.offers(a) == {}
    with pytest.raises(ValueError):
        s.check(k, "train", a, x, b, ref)
    with pytest.raises(ValueError):
        s.check(k, "first", a, x, b, "forged")
    assert not s.check(k, "first", a, x, b, ref)
    with pytest.raises(ValueError):
        s.check(k, "first", a, x, b, ref)
    assert not s.offers(a)
    assert s.check(k, "second", a, x, b, ref)
    assert s.offers(a) == {k: "do"}
    assert not s.offers(observation("coal"))
    with pytest.raises(ValueError):
        s.check(k, "third", a, x, b, ref)
    s.rules[k] = replace(s.rules[k], action="place_table")
    with pytest.raises(ValueError):
        s.offers(a)


@pytest.mark.parametrize("bad", ["dead", "no_gain", "expense", "position"])
def test_failed_check_cannot_be_retried_to_pass(bad):
    s = learned()
    a, x, b = sample()
    z = deepcopy(b)
    if bad == "dead":
        z["dead"] = True
    if bad == "no_gain":
        z["inventory"]["stone"] = 0
    if bad == "expense":
        z["inventory"]["iron_sword"] = 0
    if bad == "position":
        z["pos"] = [1, 0]
    k = "acquire/stone"
    ref = s.rules[k].ref
    assert not s.check(k, "a", a, x, z, ref)
    assert not s.check(k, "b", a, x, b, ref)
    assert not s.offers(a)
    with pytest.raises(ValueError):
        s.check(k, "c", a, x, b, ref)


def test_distinguish_transformation_and_gain():
    a = observation("grass", wood=3)
    b = observation("stone", wood=1)
    r = fit([(a, "place_stone", b)])["place/stone"]
    assert r.requires == r.consumes == (("wood", 2),)
    assert r.passes(a, b)
    assert not r.passes(a, observation("stone", wood=3))
    assert not r.passes(observation("stone", wood=3), b)
    assert not fit([(b, "place_stone", b)])


def test_station_gating():
    a = observation("table", coal=2)
    b = observation("table", coal=1, iron_sword=1)
    s = TechSkills(1)
    s.freeze([(a, "make_iron_sword", b)], {"training"})
    k = "manufacture/iron_sword"
    r = s.rules[k]
    for m in ("c", "d"):
        s.check(k, m, a, r.action, b, r.ref)
    assert r.stations == ("table",)
    assert not s.offers(observation("grass", coal=2))
    pair = dict(
        key=k,
        side="left",
        rep=0,
        map_sha="a",
        center=dict(before=deepcopy(a), action=r.action, after=deepcopy(b)),
    )
    pair["boundary"] = deepcopy(pair["center"])
    for f in ("before", "after"):
        pair["boundary"][f]["near"]["left"] = "edge"
    assert not certify(s, [pair])
    valid = certify(s, [pair, dict(pair, rep=1, map_sha="b")])
    g = ScopedTechnology(s, valid)
    edge = pair["boundary"]["before"]
    assert g.offers(edge) == {k: r.action}
    assert not ScopedTechnology(s, set()).offers(edge)
    corner = deepcopy(edge)
    corner["near"]["up"] = "edge"
    assert not g.offers(corner)
    with pytest.raises(ValueError):
        certify(s, [pair, pair])
    changed = deepcopy(pair)
    changed["boundary"]["before"]["inventory"]["coal"] += 1
    with pytest.raises(ValueError):
        certify(s, [changed])


def test_evidence_is_conditioned_and_censoring_is_not_failure():
    a, x, b = sample()
    e = ConditionalEvidence()
    empty = observation("coal")
    e.add("a", a, x, b)
    e.add("b", empty, x, empty)
    assert e.count[context(a, x), "stone"] == e.hits[context(a, x), "stone"] == 1
    assert (
        e.count[context(empty, x), "stone"] == 1
        and e.hits[context(empty, x), "stone"] == 0
    )
    with pytest.raises(ValueError):
        e.add("b", empty, x, empty)
    full = observation("coal", stone=9)
    e.add("c", full, x, full)
    assert e.count[context(full, x), "stone"] == 0
    e.add("d", a, x, dict(b, dead=True))
    assert (
        e.rows[-1].evidence_validity == "confounded"
        and e.count[context(a, x), "stone"] == 1
    )


def test_slices_preserve_movement_and_isolate_tools():
    a = observation("stone")
    b = observation("stone", wood_pickaxe=1)
    e = Slices()
    e.select(a)
    e.add(1, "move", "stone", (0, 1, 0), {"reach": False}, "walk")
    e.add(2, "do", "stone", (0, 1, 0), {"stone": False}, "probe")
    e.select(b)
    assert (
        e.count["do", "stone", "stone"] == 0 and e.count["move", "stone", "reach"] == 1
    )
    e.add(3, "do", "stone", (0, 1, 0), {"stone": True}, "tech")
    assert e.hits["do", "stone", "stone"] == 1
    e.select(a)
    assert e.count["do", "stone", "stone"] == 1 and e.hits["do", "stone", "stone"] == 0
