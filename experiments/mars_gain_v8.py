"""Mars planning adapter for a single, matched craft intervention."""

from dataclasses import replace
from statistics import mean
from src.algorithms.epistemic_gain import Belief, Probe, forecast, predict_access
from src.knowledge.contracts import KnowledgeEvidence
from experiments.mars_recheck_infer_v6 import allowed
from experiments.mars_growth_choice_v7 import Option

SCOPE = "world_terr_npc_ach"
QUESTION = "make_wood_pickaxe/one_action"
PRIOR = Belief(SCOPE, QUESTION, (0.25,) * 4)
STAGES = (0, 4, 16, 64)


def probe(mask):
    if type(mask) is not int or mask not in (1, 2):
        raise ValueError("retain exactly one facility")
    return Probe(
        SCOPE, QUESTION, str(mask), tuple(int(allowed(h, mask)) for h in range(4))
    )


def observe(belief, evidence):
    """Consume an adapter-validated observation. Never mutate the Knowledge Bank."""
    if not isinstance(evidence, KnowledgeEvidence):
        raise ValueError("missing knowledge evidence")
    if evidence.evidence_validity != "valid":
        return belief
    if evidence.environment_scope != {"world": SCOPE}:
        raise ValueError("wrong world")
    meta = evidence.intervention_metadata
    if (
        meta.get("question") != QUESTION
        or meta.get("control") is not True
        or meta.get("paired") is not True
    ):
        raise ValueError("no matched positive control")
    if (
        evidence.before_state.get("wood") != 1
        or evidence.before_state.get("wood_pickaxe") != 0
    ):
        raise ValueError("invalid starting inventory")
    return probe(meta["retained"]).conditional(belief, evidence.after_state["crafted"])


def predict_option(
    belief: Belief, plan: Option, access: float, *, baseline_bits: float
):
    """Bridge to the v7 planner; use the returned total once, not total plus delta."""
    estimate = forecast(
        belief, probe(plan.location), access, baseline_bits=baseline_bits
    )
    return replace(plan, evidence_chance=estimate.valid), estimate


def crossfit(rates, groups):
    if len(groups) != 16 or set(groups) != set(rates) or len(set(groups.values())) != 8:
        raise ValueError("bad development split")
    predictions = {}
    for k, group in groups.items():
        others = [o for o in rates if groups[o] != group]
        if len(others) != 14:
            raise ValueError("unbalanced groups")
        predictions[k] = {}
        for i, b in enumerate(STAGES[:-1]):
            current = rates[k][i]
            refs = [(rates[o][i], rates[o][-1]) for o in others]
            predictions[k][str(b)] = dict(
                current=current,
                conditional=predict_access(current, refs),
                pooled=mean(y for _, y in refs),
                hold=current,
            )
    return predictions


def predict_tests(belief, access):
    results = {}
    for mask in (1, 2):
        test = probe(mask)
        now = forecast(belief, test, access["current"], baseline_bits=0).expected_bits
        results[str(mask)] = {
            model: forecast(belief, test, access[model], baseline_bits=now).__dict__
            for model in ("conditional", "pooled", "hold")
        }
    return results
