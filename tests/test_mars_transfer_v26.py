import pytest
from src.algorithms.mars_transfer_v26 import Transfer, export, select
from experiments.stats_mars_transfer_v26 import score, family


def donor():
    a = Transfer(21, "cold", 5, {})
    a.reset(8)
    a.evidence.add(31, "do", "tree", (8, 0, 1), {"wood": True}, "probe")
    a.walk["tree"] = False
    a.materials.add("tree")
    a.beyond["tree"]["grass"] += 1
    a.attempts.append(("contact", "tree", 0, 1))
    for tile, fam in [("tree", "contact"), ("water", "propulsion")]:
        s = a.skills.instantiate(tile, fam)
        for i, kind in enumerate(("practice", "check", "check")):
            a.skills.record(
                dict(
                    kind=kind,
                    tile=tile,
                    family=fam,
                    dst=[8, 0, i],
                    program=s.frozen or s.order[0],
                ),
                True,
            )
    a.skills.instantiate("stone", "contact")
    return export(a)


def test_clean_split():
    b = donor()
    for arm in ("cold", "S", "K", "KS", "P", "KP"):
        x = Transfer(113, arm, 5, select(b, arm, 0))
        x.reset(0)
        assert not (
            x.steps
            or x.attempts
            or x.first
            or x.raw
            or x.visits
            or x.evidence.seen
            or x.evidence.history
        )
        assert bool(x.evidence.count) == bool(x.walk) == ("K" in arm)
        assert len(x.inherited) == (2 if "S" in arm else int("P" in arm))
        assert all(
            s.module and not s.checks and not s.sites for s in x.skills.trials.values()
        )
    assert select(b, "P", 1)["S"][0]["family"] == "propulsion"
    assert select({"S": []}, "S", 0) == {"S": []}


@pytest.mark.parametrize(
    "field",
    [
        "spi_id",
        "policy_ref",
        "implementation_contract",
        "experience_summary",
        "statistics",
        "metadata",
    ],
)
def test_reject_invalid_module(field):
    b = donor()
    b["S"][0]["module"][field] = "bad"
    with pytest.raises(AssertionError):
        Transfer(0, "S", 5, b)


def test_capped():
    for arm in ["dyn24", "first24", "no_use"]:
        a = Transfer(11, arm, 5, {})
        a.reset(1)
        a.paid = 23
        a.menu = {}
        assert (
            a.rank(
                [dict(kind="reuse", actions=["do", "advance"], score=1, dst=[1, 0, 1])],
                5,
            )["kind"]
            == "wait"
        )


def test_readout():
    panel = [
        dict(kind="do", tile=str(i), field="wood", y=1)
        for i in range(20)
        for _ in range(4)
    ]
    assert score([], panel, [])["auc"] == 0.25
    pre = [["do", str(i), "wood", 3, 3] for i in range(20)]
    assert score([], panel, pre)["auc"] == pytest.approx(0.04)
    assert not family(
        [dict(a=dict(auc=0), b=dict(auc=0.001))] * 10, dict(diff=("a", "b", "auc"))
    )["diff"]["passed"]
