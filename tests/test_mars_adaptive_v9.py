from dataclasses import replace
import pytest
from src.knowledge.contracts import InMemoryKnowledgeBank, KnowledgeEvidence, Mechanism
from src.knowledge.adaptive_intervention import Access, LocalGraph


def evidence(x, y=True, removed=None):
    return KnowledgeEvidence(
        x,
        {"out": y},
        {"executed": True},
        {"scope": "test"},
        dict(target="out", window=1, base_id="ref", removed=removed),
        "valid",
    )


BASE = {"x": True, "y": True, "z": True}
A = evidence(BASE)
COST = {p: Access(1, 2, 2) for p in BASE}


def graph(bank=None):
    return LocalGraph(bank or InMemoryKnowledgeBank(), A, target="out", scope="test")


def test_new_parent_without_menu():
    a = evidence(dict(BASE, new=True))
    g = LocalGraph(InMemoryKnowledgeBank(), a, target="out", scope="test")
    assert {o.remove for o in g.propose(dict(COST, new=Access(1, 2, 2)), 2)} == set(
        BASE
    ) | {"new"}
    assert {o.remove for o in g.propose(COST, 2)} == set(BASE)
    assert all(h.cognitive_status == "testing" for h in g.candidates())


def test_new_answer_changes_other_candidates():
    def after(hit):
        g = graph()
        g.ingest(evidence(dict(BASE, x=False, y=False), False))
        g.update("x", A, evidence(dict(BASE, x=False), hit, "x"))
        return g

    assert {p.remove for p in after(True).propose(COST, 2)} == {"z"}
    assert {p.remove for p in after(False).propose(COST, 2)} == {"y", "z"}


def test_real_bank_prior_is_soft_and_scoped():
    m = Mechanism(
        "edge",
        ({"capability": "x"},),
        (),
        {"capability": "out"},
        {"scope": "test"},
        cognitive_status="confirmed",
    )
    bank = InMemoryKnowledgeBank(
        [m, replace(m, id="miss", applicability_scope={"scope": "other"})]
    )
    g = graph(bank)
    assert g.edges()["x"] == pytest.approx(2 / 3)
    assert g.edges()["y"] == pytest.approx(1 / 3)
    g.update("x", A, evidence(dict(BASE, x=False), True, "x"))
    assert g.edges()["x"] == 0
    assert bank.retrieve_mechanisms(m.target, [], {"scope": "test"}) == (m,)


def test_invalid_unknown_or_confounded():
    g = graph()
    trial = evidence(dict(BASE, x=False), False, "x")
    initial = g.edges()
    with pytest.raises(ValueError):
        g.update("x", A, replace(trial, before_state=dict(BASE, x=False, y=False)))
    with pytest.raises(ValueError):
        g.update("x", A, replace(trial, environment_scope={"scope": "wrong"}))
    with pytest.raises(ValueError):
        g.update(
            "x",
            A,
            replace(
                trial,
                intervention_metadata=dict(
                    trial.intervention_metadata, base_id="other"
                ),
            ),
        )
    assert not g.update("x", A, replace(trial, evidence_validity="confounded"))
    assert initial == g.edges()
    assert "x" not in {q.remove for q in g.propose(COST, 2)}
    with pytest.raises(ValueError):
        g.probability({"x": True})


def test_budget_and_cost():
    g = graph()
    assert not g.propose(COST, 1)
    assert (
        g.propose(dict(COST, x=Access(0.1, 2, 2), y=Access(0, 2, 2)), 2)[0].remove
        == "z"
    )
    with pytest.raises(ValueError):
        Access(1, 3, 2)


def test_inconsistent_history_is_not_forced_to_fit():
    g = graph()
    g.ingest(evidence(BASE, False))
    with pytest.raises(ValueError, match="knowledge_gap"):
        g.propose(COST, 2)
