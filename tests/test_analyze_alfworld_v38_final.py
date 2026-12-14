"""CPU regressions for frozen-episode auditing and five-seed statistics."""

import pytest

from experiments.analyze_alfworld_v38_final import holm, paired_statistics, read_score
from experiments.alfworld_kecrl_v1_evaluator import summarize
from src.environments.alfworld_kecrl_adapter_v1 import COUNTERS, ROLES


def test_exact_sign_flip_degenerate_and_minimum_p():
    ties = paired_statistics([0.] * 5)
    assert ties["mean"] == 0 and ties["ci95"] == [0, 0] and ties["p_exact"] == 1
    maximum = paired_statistics([0.2] * 5)
    assert maximum["ci95"] == pytest.approx([0.2, 0.2])
    assert maximum["p_exact"] == 0.0625
    assert holm({"a": .01, "b": .011, "c": .03}) == pytest.approx({"a": .03, "b": .03, "c": .03})


def test_score_rejects_module_from_future_snapshot():
    manifest = {f"T{i}": [{"game": f"game-{i}-{j}"} for j in range(5)] for i in range(12)}
    module = {"new": {"contract": {"hold_capabilities": []}}}
    steps, resets = dict.fromkeys(COUNTERS, 0), dict.fromkeys(ROLES, 0)
    training = dict(cell="test", snapshots=[dict(task=key, modules=module if key == "T11" else {}) for key in manifest],
                    events=[{"event": "candidate"}], ledger=dict(steps=steps, resets=resets, total=0, limit=48000))
    scores, events = [], []
    for task, rows in manifest.items():
        for stage in ("online", "final"):
            for index, row in enumerate(rows):
                scores.append(["final_test", row["game"], task, stage, "unavailable"])
                events.append(dict(event="reset", role="final_test", kind="reuse", game=row["game"], key=f"{task}:{index}"))
    result = dict(cell="test", scores=scores, native_final_journal=events,
                  ledger=dict(steps=steps, resets={**resets, "final_test": 120}, total=0, limit=48000))
    result["metrics"] = summarize(scores, result["ledger"], {}, module)
    assert read_score(result, training, manifest)["final_reuse_rate"] == 0
    events.insert(1, dict(event="step", episode=0, reward=0, terminated=True, truncated=False,
                         qualified_execution=dict(module="new", actual_hold=[], expected_hold=[], target=False)))
    with pytest.raises(PermissionError, match="not backed by a qualified Module"):
        read_score(result, training, manifest)
