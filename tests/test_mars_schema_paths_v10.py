"""Synthetic paths only. No fixture represents a mechanism confirmed in Mars."""

from dataclasses import replace

from src.capabilities import Capability
from src.knowledge.contracts import InMemoryKnowledgeBank, KnowledgeEvidence, Mechanism
from src.knowledge.intervention_goals import Demand, Questions
from src.planning.intervention import plan
from src.skills.intervention_spi import family
from src.skills.models import InMemoryQualifiedSkillLibrary, QualificationConfig


def test_propose_only_uncovered_suffix_of_path():
    scope = "synthetic"
    tree = Capability("nearby", "tree")
    furnace = Capability("nearby", "furnace")
    wood = Capability("inventory_at_least", "wood")
    tool = Capability("inventory_at_least", "tool")
    state = {furnace: False, wood: False, tree: False}
    demand = Demand(tool, furnace, {furnace: False, wood: True}, 0.8, scope)
    mechanism = Mechanism(
        "obtain-wood", (tree.spec(),), (), wood.spec(), {"scope": scope},
        cognitive_status="confirmed",
    )
    bank = InMemoryKnowledgeBank([mechanism])
    nav = family(
        "navigation", scope, "nearby", (True,), ("tree",),
        direct=True, program="go", cap=4,
    )
    gather = family(
        "gather", scope, "inventory_at_least", (True,), ("wood",),
        direct=False, program="collect", cap=3,
    )
    nav_spi, gather_spi = plan(demand, state, bank, [], [nav, gather]).proposals
    q = QualificationConfig(min_samples=3)
    known = InMemoryQualifiedSkillLibrary(nav, q)
    module = known.qualify(nav_spi, "synthetic", 3, 3, 3)
    mixed = plan(demand, state, bank, [known], [gather])
    assert mixed.status == "candidate"
    assert mixed.steps[0].module_id == module.module_id
    assert mixed.proposals == (gather_spi,)
    second = InMemoryQualifiedSkillLibrary(gather, q)
    learned = second.qualify(gather_spi, "synthetic", 3, 3, 3)
    solved = plan(demand, state, bank, [known, second], [])
    assert solved.status == "reuse" and not solved.proposals
    assert [s.module_id for s in solved.steps] == [module.module_id, learned.module_id]
    assert state == {furnace: False, wood: False, tree: False}


def test_historical_success_changes_demands_and_invalid_probe_is_not_evidence():
    table = Capability("nearby", "table")
    tree = Capability("nearby", "tree")
    tool = Capability("inventory_at_least", "tool")
    reference = KnowledgeEvidence(
        {table.key: True, tree.key: True}, {tool.key: True},
        {"executed": True, "action": "make_tool"}, {"scope": "synthetic"},
        {"window": 1, "base_id": "base", "target": tool.key, "removed": None},
        "valid",
    )
    q = Questions(InMemoryKnowledgeBank(), reference, target=tool, scope="synthetic")
    q.ingest(replace(reference, before_state={table.key: True, tree.key: False}))
    (demand,) = q.demands()
    assert demand.change == table and demand.desired == {table: False, tree: True}
    old = q.graph.edges()
    invalid = replace(
        reference, before_state={table.key: False, tree.key: True},
        after_state={tool.key: False}, evidence_validity="invalid",
        intervention_metadata=dict(reference.intervention_metadata, removed=table.key),
    )
    assert not q.update(demand, reference, invalid)
    assert q.graph.edges() == old
    assert not list(q.demands())
