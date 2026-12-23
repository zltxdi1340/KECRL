"""No simulation required for v14 checks."""

import pytest

pytest.importorskip("mars")
from experiments.mars_growth_v14 import (
    Agent,
    ARMS,
    CAP,
    ROOTS,
    KEY,
    forecast,
    schedule,
    rank,
    cube,
    Questions,
    SCOPE,
    goal,
    STATE,
)
from src.skills.mars_workshop_v14 import Placement
from src.knowledge.contracts import KnowledgeEvidence
from src.environments.mars_workshop_v14 import PLACE


def test_placement_feedback():
    p = Placement(123)
    seen = []
    for _ in PLACE:
        key, a = p.choose({(0, 1): "grass"}, "iron")
        seen.append(a)
        p.update(key, False)
    assert set(seen) == set(PLACE)
    with pytest.raises(ValueError):
        p.choose({(0, 1): "stone"}, "wood")


def test_empty_and_priors():
    for arm in ARMS:
        agent = Agent(arm, 0)
        assert not any(
            (agent.gs, agent.hist, agent.modules, agent.specs, agent.policies)
        )
        assert agent.menu({}) == ({}, {})
        assert rank(arm, {}, CAP, 0, 0) == (None, {})
    assert forecast([]) == (0.5, 0)
    assert forecast([4, 8]) == (0.25, 1 / 3)
    agent = Agent("main", 1)
    assert len(agent.tpl) == 2
    a = "make_wood_sword"
    target = goal(a)
    ev = KnowledgeEvidence(
        {p.key: True for p in STATE},
        {target.key: True},
        dict(executed=True),
        dict(scope=SCOPE),
        dict(target=target.key, window=1),
        "valid",
    )
    q = Questions(agent.bank, ev, target=target, scope=SCOPE)
    agent.gs[a] = q
    options, _ = agent.menu({})
    assert set(options) == {"wood", "iron", "stone", "table", "tree", "furnace"}
    assert not agent.policies and not agent.modules
    assert rank("main", options, 18, 1, 1)[0] is None
    assert rank("coverage", options, 19, 1, 1)[0] in options
    assert rank("reuse", options, 78, 1, 1)[0] is None
    predictions = cube(q.graph)
    for mask in range(512):
        assert predictions[mask] == pytest.approx(
            q.graph.probability(
                {key: bool(mask & (1 << i)) for i, key in enumerate(KEY.values())}
            )
        )


def test_split():
    for r in range(ROOTS):
        public, exam = schedule(r)
        assert len(set(public["order"])) == 6
        for a, states in exam.items():
            z = {frozenset(s) for s in states + public["ref"][a]}
            assert len(z) == 32 and min(map(len, z)) >= 2
            assert all(frozenset(s) not in z for s in public["exposure"][a])
