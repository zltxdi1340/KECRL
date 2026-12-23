from dataclasses import replace
import pytest

from src.capabilities import Capability as C, condition, validate
from src.knowledge.contracts import (
    InMemoryKnowledgeBank as Bank,
    Mechanism,
    KnowledgeEvidence,
)
from src.knowledge.intervention_goals import Demand, Questions
from src.planning.intervention import plan
from src.skills.intervention_spi import family
from src.skills.models import InMemoryQualifiedSkillLibrary, QualificationConfig

NEAR = C("nearby", "furnace")
TABLE = C("nearby", "table")
WOOD = C("inventory_at_least", "wood")
TOOL = C("inventory_at_least", "tool")
ORCHARD = C("nearby", "orchard")
GOAL = Demand(TOOL, NEAR, {NEAR: False, TABLE: True, WOOD: True}, 0.8, "test")
STATE = {NEAR: True, TABLE: True, WOOD: True}
POSITION = family(
    "position",
    "test",
    "nearby",
    (False,),
    ("furnace",),
    direct=True,
    program="move",
    cap=3,
)
GATHER = family(
    "gather",
    "test",
    "inventory_at_least",
    (True,),
    ("wood",),
    direct=False,
    program="gather",
    cap=5,
)
GO = family(
    "navigate",
    "test",
    "nearby",
    (True,),
    ("orchard",),
    direct=True,
    program="reach",
    cap=4,
)


def rule(id, requires, held=(), target=WOOD, status="confirmed"):
    return Mechanism(
        id,
        tuple(c.spec() for c in requires),
        tuple(c.spec() for c in held),
        target.spec(),
        {"scope": "test"},
        cognitive_status=status,
    )


def test_schema_and_bounds():
    for c in (WOOD, TABLE, C("inventory_at_least", "wood", 2)):
        assert C.from_key(c.key) == c
        assert condition(c.fact(False)) == (c, False)
    assert NEAR.detect({}, None) is None and NEAR.detect({}, set()) is False
    assert WOOD.detect({}, set()) is None and WOOD.detect({"wood": 0}, set()) is False
    with pytest.raises(ValueError):
        validate({WOOD: False, C("inventory_at_least", "wood", 2): True})
    for bad in (0, True, -1):
        with pytest.raises(ValueError):
            C("inventory_at_least", "wood", bad)
    with pytest.raises(ValueError):
        C("make_wood_pickaxe", "action")


def test_qualified_reuse_and_unqualified_proposal():
    library = InMemoryQualifiedSkillLibrary(
        POSITION, QualificationConfig(min_samples=3)
    )

    def ask():
        return plan(GOAL, STATE, Bank(), [library], [POSITION])

    p = ask()
    assert p.status == "candidate" and len(p.proposals) == 1
    spi = p.proposals[0]
    assert spi.transition_request.target_capability == NEAR.fact(False)
    assert WOOD.fact() in spi.implementation_contract.hold_capabilities
    assert not library.qualify(spi, "fixture", 1, 1, 1)
    assert ask().status == "candidate" and not library.modules
    module = library.qualify(spi, "fixture", 3, 3, 3)
    assert ask().steps[0].module_id == module.module_id and not ask().proposals
    assert plan(GOAL, STATE, Bank(), [library], []).status == "reuse"


def test_unknown_ready_unavailable():
    assert (
        plan(GOAL, {**STATE, WOOD: None}, Bank(), [], [POSITION]).reason
        == "unknown_observation"
    )
    assert plan(GOAL, {**STATE, NEAR: False}, Bank(), [], []).status == "ready"
    assert plan(GOAL, STATE, Bank(), [], []).reason == "no_supported_implementation"
    assert (
        plan(GOAL, STATE, Bank(), [], [POSITION], max_hops=0).reason == "search_limit"
    )


def test_backchain_or_hold_scope_and_cycles():
    state = {**STATE, NEAR: False, WOOD: False, ORCHARD: False}
    a = rule("wood-from-orchard", [ORCHARD], [TABLE])
    b = rule("alternative", [TABLE])
    cycle = rule("cycle", [WOOD])

    def run(rows):
        return plan(GOAL, state, Bank(rows), [], [GATHER, GO])

    p = run([a, cycle])
    assert [spi.skill_family for spi in p.proposals] == ["navigate", "gather"]
    assert TABLE.spec() in p.proposals[1].implementation_contract.hold_capabilities
    assert p.steps[1].request.execution_context["mechanism"] == a.id
    assert ORCHARD.fact() in p.steps[1].request.input_capabilities
    assert [s.candidate.skill_family for s in run([a, b]).steps] == ["gather"]
    for invalid in (
        replace(a, cognitive_status="testing"),
        replace(a, applicability_scope={"scope": "other"}),
        cycle,
    ):
        assert run([invalid]).status == "deferred"
    assert run([rule("needs-absent", [NEAR])]).status == "deferred"


def test_preservation_and_consumption_conflict():
    p = plan(GOAL, STATE, Bank(), [], [POSITION])
    spi = p.proposals[0]
    for bad in [
        dict(hold_capabilities=()),
        dict(resource_consumption={"wood": 1}),
        dict(implementation_constraints={"extra_condition": True}),
    ]:
        unsafe = replace(
            spi, implementation_contract=replace(spi.implementation_contract, **bad)
        )
        library = InMemoryQualifiedSkillLibrary(POSITION, QualificationConfig())
        library.qualify(unsafe, "fixture", 1, 1, 1)
        assert plan(GOAL, STATE, Bank(), [library], []).status == "deferred"


def test_graph_uses_bound_target_not_action():
    row = KnowledgeEvidence(
        {k.key: v for k, v in STATE.items()},
        {TOOL.key: True},
        {"executed": True, "action": "make_tool"},
        {"scope": "test"},
        {"window": 1, "base_id": "0", "target": TOOL.key, "removed": None},
        "valid",
    )
    q = Questions(
        Bank([rule("known", [WOOD], target=TOOL)]), row, target=TOOL, scope="test"
    )
    assert q.graph.edges()[WOOD.key] == pytest.approx(2 / 3)
    options = {d.change: d for d in q.demands()}
    assert set(options) == set(STATE)
    d = options[NEAR]
    assert d.desired == GOAL.desired
    trial = replace(
        row,
        before_state={k.key: v for k, v in d.desired.items()},
        intervention_metadata=dict(row.intervention_metadata, removed=NEAR.key),
    )
    q.update(d, row, trial)
    assert NEAR not in {a.change for a in q.demands()}
