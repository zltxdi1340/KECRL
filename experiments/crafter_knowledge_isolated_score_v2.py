"""冻结知识快照的独立 CPU 进程评分；不向 learner 返回机制答案。"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Mapping

from experiments.crafter_knowledge_scene_partition_v2 import GROUPS, TARGETS, reject_private_fields


ROOT = Path("/data/zl202621/KECRL")
SCORE_SCHEMA = "crafter_knowledge_isolated_score_v2"
PROVENANCE_FIELDS = frozenset({"role", "scope", "snapshot_id", "config_sha256", "source_commit", "group", "mode"})
MECHANISM_FIELDS = frozenset({"id", "p_start", "p_hold", "target", "applicability_scope", "reference_time", "cognitive_status"})
SCOPE = {"environment": "crafter", "version": "1.8.3", "regime": "controlled_atomic_recipe_v2", "window_steps": 1}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_exclusive(path: Path, value: Mapping) -> None:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, sort_keys=True, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def _validate_provenance(provenance: Mapping) -> None:
    if set(provenance) != PROVENANCE_FIELDS:
        raise ValueError("评分缺少完整冻结来源或含额外字段")
    if provenance["role"] != "development" or provenance["mode"] != "development_calibration":
        raise PermissionError("当前评分器不开放 confirmation/final_downstream 或主实验")
    if provenance["scope"] != SCOPE or type(provenance["scope"].get("window_steps")) is not int or provenance["group"] not in GROUPS:
        raise ValueError("评分范围或实验组不匹配")
    for key, lengths in (("config_sha256", (64,)), ("source_commit", (40,))):
        value = provenance[key]
        if not isinstance(value, str) or len(value) not in lengths or any(c not in "0123456789abcdef" for c in value):
            raise ValueError("评分来源 hash/commit 格式不合法")
    if not isinstance(provenance["snapshot_id"], str) or not provenance["snapshot_id"]:
        raise ValueError("缺少冻结快照身份")


def _validate_snapshot(snapshot: Mapping) -> list[dict]:
    reject_private_fields(snapshot)
    if set(snapshot) - {"mechanisms", "lineage", "status_history"} or "mechanisms" not in snapshot:
        raise ValueError("只允许冻结知识快照，不允许轨迹或原生环境字段")
    values = snapshot["mechanisms"]
    mechanisms = list(values.values()) if isinstance(values, Mapping) else list(values)
    identifiers = []
    for mechanism in mechanisms:
        if not isinstance(mechanism, Mapping) or set(mechanism) != MECHANISM_FIELDS:
            raise ValueError("Mechanism 合约字段不完整或含额外字段")
        if mechanism["applicability_scope"] != SCOPE or type(mechanism["applicability_scope"].get("window_steps")) is not int or mechanism["p_hold"]:
            raise ValueError("评分只适用于固定一步制作范围")
        target = mechanism["target"]
        if set(target) != {"name", "item", "threshold"} or target["name"] != "inventory_at_least" or target["item"] not in {t for t, _ in TARGETS} or type(target["threshold"]) is not int or target["threshold"] != 1:
            raise ValueError("目标超出冻结清单")
        if mechanism["cognitive_status"] not in {"candidate", "testing", "confirmed", "rejected"}:
            raise ValueError("非法认知状态")
        if not isinstance(mechanism["id"], str) or not mechanism["id"]:
            raise ValueError("关系缺少身份")
        identifiers.append(mechanism["id"])
        for fact in mechanism["p_start"]:
            if fact.get("name") == "inventory_at_least":
                if set(fact) != {"name", "item", "threshold"} or fact["item"] not in {"wood", "stone"} or type(fact["threshold"]) is not int or fact["threshold"] not in (1, 2, 3):
                    raise ValueError("资源父条件超出 Schema")
            elif fact.get("name") != "nearby" or set(fact) != {"name", "object"} or fact["object"] != "table":
                raise ValueError("父条件超出 Schema")
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("重复关系身份")
    return mechanisms


def _load_truth_in_worker(truth_path: Path | None) -> tuple[dict, str, str]:
    if os.environ.get("KECRL_CRAFTER_SCORE_WORKER") != "1":
        raise PermissionError("真值只在独立评分 worker 阶段读取")
    if truth_path is not None:
        if not truth_path.resolve().is_relative_to(ROOT / "tmp") or truth_path.name != "synthetic-truth.json":
            raise PermissionError("可注入真值只允许项目 tmp 内具名合成测试文件")
        payload = json.loads(truth_path.read_text())
        if set(payload) != {"schema", "scope", "recipes"} or payload["schema"] != "crafter_knowledge_synthetic_truth_v2" or payload["scope"] != SCOPE:
            raise ValueError("合成真值来源或范围不匹配")
        return payload["recipes"], _sha(truth_path), "synthetic_fixture_only"
    # 该分支仅在 worker 被调用；父进程、规划器和候选生成器不导入配方。
    import importlib.metadata
    import yaml
    distribution = importlib.metadata.distribution("crafter")
    if distribution.version != SCOPE["version"]:
        raise ValueError("安装 Crafter 版本与冻结范围不匹配")
    path = Path(distribution.locate_file("crafter/data.yaml"))
    make = yaml.safe_load(path.read_text())["make"]
    recipes = {target: {"uses": make[target]["uses"], "nearby": make[target]["nearby"]} for target, _ in TARGETS}
    return recipes, _sha(path), "installed_crafter_controlled_atomic_rules"


def _worker_score(request_path: Path, request_sha256: str, output_path: Path) -> None:
    if _sha(request_path) != request_sha256:
        raise ValueError("冻结评分请求 hash 不匹配")
    request = json.loads(request_path.read_text())
    if set(request) != {"schema", "snapshot", "provenance", "synthetic_truth_path"} or request["schema"] != SCORE_SCHEMA:
        raise ValueError("评分请求合约不匹配")
    provenance, snapshot = request["provenance"], request["snapshot"]
    _validate_provenance(provenance)
    mechanisms = _validate_snapshot(snapshot)
    raw_truth = request["synthetic_truth_path"]
    recipes, truth_sha256, truth_kind = _load_truth_in_worker(None if raw_truth is None else Path(raw_truth))
    if set(recipes) != {t for t, _ in TARGETS}:
        raise ValueError("真机制分母必须覆盖三个事前目标")
    lineage = snapshot.get("lineage", {})
    active = [m for m in mechanisms if m["cognitive_status"] == "confirmed" and lineage.get(m["id"], {}).get("lifecycle", "current") == "current"]
    identities = [json.dumps({"parents": sorted(json.dumps(p, sort_keys=True) for p in m["p_start"]), "target": m["target"], "scope": m["applicability_scope"]}, sort_keys=True) for m in active]
    if len(set(identities)) != len(identities):
        raise ValueError("活跃关系语义重复，不能重复计入评分分母")
    def canonical(mechanism):
        target = mechanism["target"]["item"]
        parents = mechanism["p_start"]
        expected = [{"name": "inventory_at_least", "item": item, "threshold": count} for item, count in recipes[target]["uses"].items()]
        expected += [{"name": "nearby", "object": obj} for obj in recipes[target]["nearby"]]
        return sorted(json.dumps(p, sort_keys=True) for p in parents) == sorted(json.dumps(p, sort_keys=True) for p in expected)
    true = [m for m in active if canonical(m)]
    covered, accepted = {m["target"]["item"] for m in true}, {m["target"]["item"] for m in active}
    def rate(n, d):
        return {"numerator": n, "denominator": d, "value": n / d if d else None}
    has_initial = provenance["group"] != "no_knowledge"
    replacement = lineage.get("pickaxe_minwood2", {}).get("replaced_by")
    repaired = any(m["id"] == replacement and m["target"]["item"] == "wood_pickaxe" for m in true) and lineage.get("pickaxe_minwood2", {}).get("lifecycle") == "superseded"
    result = {"schema": SCORE_SCHEMA, "formal_result": False, "role": "development",
              "aggregate_only": True, "worker_pid": os.getpid(), "worker_threads": 1,
              "request_sha256": request_sha256, "snapshot_id": provenance["snapshot_id"],
              "group": provenance["group"], "truth_source_sha256": truth_sha256,
              "truth_kind": truth_kind, "scope": SCOPE,
              "metrics": {"confirmed_precision": rate(len(true), len(active)),
                          "true_slot_coverage": rate(len(covered), 3),
                          "unresolved_slot_fraction": rate(3 - len(accepted), 3),
                          "seeded_wrong_repaired": rate(int(has_initial and repaired), int(has_initial)),
                          "initial_correct_absent_or_changed_at_endpoint": rate(int(has_initial and "stone_pickaxe" not in covered), int(has_initial))},
              "not_scored": ["ever_false_confirmation_requires_complete_history", "ever_correct_change_requires_complete_history", "downstream_task_performance"],
              "boundary": "评分只供运行结束后的独立审计，不回传 learner/规划/候选生成"}
    _write_exclusive(output_path, result)


def score_snapshot_isolated(snapshot: dict, *, output_dir: str | Path, provenance: dict,
                            truth_path: str | Path | None = None, timeout_seconds: float = 30.0) -> dict:
    """冻结输入并启动新 CPU 进程；只有 worker 读取真值。"""
    _validate_provenance(provenance)
    _validate_snapshot(snapshot)
    if truth_path is not None:
        truth = Path(truth_path).resolve()
        if not truth.is_relative_to(ROOT / "tmp") or truth.name != "synthetic-truth.json":
            raise PermissionError("不得以自定义真值路径读取非合成或封存资料")
    if type(timeout_seconds) not in (int, float) or not 0 < timeout_seconds <= 60:
        raise ValueError("评分超时必须为 0—60 秒内的非布尔数")
    output = Path(output_dir).resolve()
    result_parts = output.relative_to(ROOT / "results").parts if output.is_relative_to(ROOT / "results") else ()
    in_results = bool(result_parts) and result_parts[0].startswith("crafter-knowledge-")
    in_test_scratch = truth_path is not None and output.is_relative_to(ROOT / "tmp")
    if not (in_results or in_test_scratch):
        raise ValueError("评分输出须在持久 Crafter evidence 下；合成测试可使用项目 tmp")
    output.mkdir(parents=True, exist_ok=False)
    request = {"schema": SCORE_SCHEMA, "snapshot": snapshot, "provenance": provenance,
               "synthetic_truth_path": None if truth_path is None else str(Path(truth_path).resolve())}
    request_path, result_path = output / "frozen-request.json", output / "aggregate-score.json"
    _write_exclusive(request_path, request)
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "KECRL_CRAFTER_SCORE_WORKER": "1"}
    process = subprocess.run([sys.executable, "-m", __name__, "--worker-request", str(request_path), "--request-sha256", _sha(request_path), "--worker-output", str(result_path)],
                             cwd=ROOT, env=env, capture_output=True, text=True, timeout=timeout_seconds)
    _write_exclusive(output / "process.json", {"returncode": process.returncode, "stdout": process.stdout, "stderr": process.stderr,
                                              "parent_pid": os.getpid(), "parameter_updates": 0, "new_env_resets": 0, "new_env_steps": 0})
    if process.returncode != 0:
        raise RuntimeError("独立评分 worker 失败，保留 process.json，不返回局部评分")
    result = json.loads(result_path.read_text())
    if result["worker_pid"] == os.getpid() or result["request_sha256"] != _sha(request_path) or result["aggregate_only"] is not True:
        raise RuntimeError("评分隔离/冻结来源核对失败")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker-request", required=True)
    parser.add_argument("--request-sha256", required=True)
    parser.add_argument("--worker-output", required=True)
    args = parser.parse_args()
    _worker_score(Path(args.worker_request), args.request_sha256, Path(args.worker_output))


if __name__ == "__main__":
    main()
