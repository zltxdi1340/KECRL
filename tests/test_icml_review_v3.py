"""Offline fixtures, no native environment or receipt access."""
from hashlib import sha256

import pytest

from experiments import icml_review_v3 as v


def test_trace_reconstruction():
    action = ("move thing 1 to surface 1", "You move the thing 1.", 1, True, False)
    record = dict(zip(("action", "text", "reward", "done", "truncated"), action), turn=1)
    trace = dict(trace_sha256=sha256(repr(action).encode()).hexdigest())
    case = dict(game="fake", floor=405, actions={}, trace=trace, success=True, charged=1)
    fields = dict(seed=2026121912, arm="Full", skill={})
    row = dict(fields, scores=[None, case])
    header = dict(fields, game="fake", prefix=dict(total=2, steps=dict(probe=2, reuse=0)))
    end = dict(result=[True, {}, trace], ledger=dict(steps=dict(probe=2, reuse=1), total=3,
               resets=dict(final_test=0)), seconds=.5)
    assert v.check_trace([header, record, end], row)["placed"] == [1]
    with pytest.raises(ValueError):
        v.check_trace([header, dict(record, text="Nothing happens."), end], row)
    with pytest.raises(ValueError):
        v.check_trace([header, record, record, end], row)


@pytest.fixture
def pair():
    def unit(root):
        charges = {}
        for role, n, steps in (("initialization/common_K0", 39, 780),
                               ("acquisition/verified_evolution", 13, 26),
                               ("confirmation/verified_evolution", 39, 572)):
            charges[role] = dict(construct=n, reset=n, controlled_rebuild=n, probe=39 if n == 39 else 0,
                                 env_step=steps, clone=steps if n == 39 else 0)
        return dict(root=root, ready=True, backend="native", pairs=78, steps=1378, acquisition=26,
                    role_counts=charges, projection="a"*64, snapshot=f"{root:064x}")
    audit = dict(ready=48, rows=list(map(unit, v.B_ROOTS)), bridge_released=False, steps=48*1378)
    seal = dict(freeze=v.SOURCE, phase="knowledge", rows=[dict(root=r, sha256=f"{r+500:064x}") for r in v.B_ROOTS])
    index = dict(terminal_execution=False, roots={str(r): {} for r in v.B_ROOTS})
    return audit, seal, index


def test_identical_projection_different_evidence(pair):
    data = v.paired_inputs(*pair)
    assert data["matched_charge_per_arm"] == 48*1378 and not data["bridge_released"]
    assert all(row["charge_each"] == 1378 and row["arms"] == ["C", "D"] for row in data["rows"])


@pytest.mark.parametrize("fault", ["repeated", "subset", "unready", "synthetic", "unpaid", "order", "opened"])
def test_reject_unpaired_or_incomplete(pair, fault):
    data, seal, index = pair
    row = data["rows"][0]
    if fault == "repeated":
        row["snapshot"] = data["rows"][1]["snapshot"]
    elif fault == "subset":
        data["rows"].pop()
    elif fault == "unready":
        row["ready"] = False
    elif fault == "synthetic":
        row["backend"] = "synthetic"
    elif fault == "unpaid":
        row["role_counts"]["acquisition/verified_evolution"]["env_step"] = 0
    elif fault == "order":
        seal["rows"].reverse()
    elif fault == "opened":
        index["terminal_execution"] = True
    with pytest.raises(ValueError):
        v.paired_inputs(data, seal, index)


def test_projection_is_confirmed_and_bound():
    from experiments.crafter_knowledge_formal_producer_v1 import scope
    from src.knowledge.evidence_v2 import fingerprint
    projection = {target: dict(target=dict(item=target), cognitive_status="confirmed",
                               applicability_scope=scope("native"))
                  for target in ("wood_pickaxe", "stone_pickaxe")}
    receipt = dict(root=1, projection=projection, backend="native", status="sealed",
                   phase="knowledge", counts={"role": dict(env_step=17)})
    row = dict(root=1, knowledge=fingerprint(projection), charge_each=17)
    assert v.verified_view(row, receipt) == projection
    with pytest.raises(ValueError):
        v.verified_view(dict(row, root=2), receipt)
    with pytest.raises(ValueError):
        v.verified_view(dict(row, charge_each=1), receipt)
    projection["wood_pickaxe"]["cognitive_status"] = "candidate"
    with pytest.raises(ValueError):
        v.verified_view(dict(row, knowledge=fingerprint(projection)), receipt)
