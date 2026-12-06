"""安装版本评分分支回归；0原生Env/reset/step。"""
from dataclasses import asdict
import json
import os
from pathlib import Path
import uuid

import pytest

from experiments.crafter_knowledge_isolated_score_v3 import _load_truth_in_worker, score_snapshot_isolated
from experiments.crafter_knowledge_isolated_score_v2 import SCOPE
from experiments.run_crafter_knowledge_development_calibration_v2 import initial_knowledge


def provenance(role="development", group="static_initial"):
    return {"role": role, "mode": "development_calibration", "scope": SCOPE,
            "snapshot_id": "installed_rule_branch_regression", "config_sha256": "a" * 64,
            "source_commit": "b" * 40, "group": group}


def test_parent_cannot_load_installed_truth(monkeypatch):
    monkeypatch.delenv("KECRL_CRAFTER_SCORE_WORKER", raising=False)
    with pytest.raises(PermissionError):
        _load_truth_in_worker(None)


def test_installed_rule_branch_runs_in_separate_cpu_worker_without_pyyaml():
    output = Path("results/crafter-knowledge-score-v3-tests") / uuid.uuid4().hex
    result = score_snapshot_isolated({"mechanisms": [asdict(m) for m in initial_knowledge()]}, output_dir=output, provenance=provenance())
    assert result["aggregate_only"] and result["worker_pid"] != os.getpid()
    assert result["metrics"]["confirmed_precision"] == {"numerator": 1, "denominator": 2, "value": .5}
    assert result["loader"] == "ruamel.yaml_safe_pure"
    assert not {"recipes", "uses", "nearby", "per_mechanism", "mechanisms"}.intersection(result)
    assert json.loads((output / "process.json").read_text())["new_env_steps"] == 0


@pytest.mark.parametrize("role", ["confirmation", "final_downstream"])
def test_closed_roles_rejected_before_output_or_worker(tmp_path, role):
    with pytest.raises(PermissionError):
        score_snapshot_isolated({"mechanisms": []}, output_dir=tmp_path / "not_created", provenance=provenance(role))
    assert not (tmp_path / "not_created").exists()
