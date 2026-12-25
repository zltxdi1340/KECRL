from collections import Counter
import pytest
from experiments.mars_sparse_v28 import Transfer, strip, shadow, note
from experiments.report_mars_sparse_v28 import decompose
from src.algorithms.mars_ab_v23 import Evidence
from src.environments.mars_open_v17 import DIRECTIONS


def seed_agent():
    k = dict(
        rows=[["move", "iron", "reach", 1, 0], ["do", "iron", "iron", 2, 0]],
        walk={"iron": False},
        materials=["iron"],
        beyond={},
    )
    a = Transfer(34, "K", 5, {"K": k})
    a.reset(0)
    return a, k


def obs():
    return dict(
        pos=[0, 0],
        inventory=dict(food=9, drink=9, energy=9),
        near={d: "iron" if d == "right" else "grass" for d in DIRECTIONS},
        facing="right",
        here="grass",
        objects={},
        dead=False,
        sleeping=False,
    )


@pytest.mark.parametrize(
    "n,u,e", [(0, 1, 1), (1, 4 / 9, 0.5), (2, 0.25, 0.27), (3, 0.16, 0.16)]
)
def test_scores(n, u, e):
    ev = Evidence()
    for i in range(n):
        ev.add(i, "do", "iron", (0, i, 0), {"iron": 0}, "probe")
    assert ev.uncertainty("do", "iron")[:2] == pytest.approx((u, e))


def test_subtract_preserves_local_evidence_and_rng():
    a, k = seed_agent()
    a.walk["iron"] = True
    a.evidence.add(1, "do", "iron", (0, 0, 1), dict(iron=1), "probe")
    c = strip(a, k, "iron", {"iron"}, ("walk", "move", "do"))
    assert c.walk == {"iron": True} and c.evidence.count == Counter(
        {("do", "iron", "iron"): 1}
    )
    assert (
        c.evidence.hits["do", "iron", "iron"] == 1
        and c.evidence.seen == a.evidence.seen
    )
    assert a.evidence.count["do", "iron", "iron"] == 3
    assert c.rng.random() == a.rng.random()


def test_first_nonfatal_failure_and_death_have_different_paths():
    a = Transfer(31, "cold", 5, {})
    before = obs()
    for j, dead in enumerate([True, False]):
        a.reset(j)
        a.update(
            before,
            dict(kind="walk"),
            [dict(request="move_right", after=dict(before, dead=dead))],
        )
        assert a.evidence.count["move", "iron", "reach"] == j + 1
        assert a.walk.get("iron") is (None if dead else False)


def test_direct_candidate_depends_on_walk_record():
    a, k = seed_agent()
    o = obs()
    altered = shadow(a, ("move", "iron", "reach"), o, 300, k, set())
    assert not a.visits and not a.skills.trials
    assert not altered["no_counts"]["offered"]
    assert altered["no_walk"]["offered"] and altered["no_walk"]["top"] == 0.30
    live = a.choose(o, 300)
    assert not note(("move", "iron", "reach"), o, live, a.menu)["offered"]


def test_root_weighting():
    def make(groups):
        return dict(
            size=len(groups),
            arms={
                a: [dict(key=[g], group=g, auc=x) for g in groups]
                for a, x in [("K", 0.15), ("cold", 0.05)]
            },
        )

    rows = [make(["solid_move", "move_lava"]), make(["move_lava"]), make([])]
    diff = decompose(rows, "K", "cold")
    assert diff["solid_move"]["mean"] == pytest.approx(0.025)
    assert diff["total"]["mean"] == pytest.approx(0.1)


def test_unseen_walk_priority_survives_lethal_samples():
    a = Transfer(10, "cold", 5, {})
    o = obs()
    o["near"]["right"] = "lava"
    a.walk["grass"] = True
    a.evidence.add(1, "do", "lava", (0, 0, 1), {"stone": 0}, "probe")
    for j in (1, 2):
        a.reset(j)
        dec = a.choose(o, 300)
        assert dec["kind"] == "walk" and dec["score"] == 0.30
        assert dec["tile"] == "lava"
        assert [
            s for kind, d, _, s in a.menu["hard"] if kind == "probe" and d == "right"
        ] == pytest.approx([0.32 * 4 / 9])
        a.update(o, dec, [dict(request="move_right", after=dict(o, dead=True))])
    assert a.evidence.count["move", "lava", "reach"] == 2 and "lava" not in a.walk
