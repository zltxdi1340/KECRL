"""v3 离线评分适配：复用Crafter已有ruamel，不修改v2或运行环境。

沿用v2快照/来源合约及指标实现，只在独立worker中替换真值解析依赖。
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys

from experiments import crafter_knowledge_isolated_score_v2 as v2


def _load_truth_in_worker(truth_path: Path | None):
    if os.environ.get("KECRL_CRAFTER_SCORE_WORKER") != "1":
        raise PermissionError("真值只在独立评分worker读取")
    if truth_path is not None:
        raise PermissionError("v3恢复只接受安装版本的受控规则，不注入真值")
    import ruamel.yaml
    distribution = importlib.metadata.distribution("crafter")
    if distribution.version != v2.SCOPE["version"]:
        raise ValueError("安装版本不匹配")
    path = Path(distribution.locate_file("crafter/data.yaml"))
    make = ruamel.yaml.YAML(typ="safe", pure=True).load(path.read_text())["make"]
    recipes = {target: {"uses": make[target]["uses"], "nearby": make[target]["nearby"]} for target, _ in v2.TARGETS}
    return recipes, v2._sha(path), "installed_crafter_controlled_atomic_rules_ruamel_v3"


def score_snapshot_isolated(snapshot: dict, *, output_dir: str | Path, provenance: dict) -> dict:
    v2._validate_provenance(provenance)
    v2._validate_snapshot(snapshot)
    output = Path(output_dir).resolve()
    parts = output.relative_to(v2.ROOT / "results").parts if output.is_relative_to(v2.ROOT / "results") else ()
    if not parts or not parts[0].startswith("crafter-knowledge-"):
        raise ValueError("评分证据必须写持久Crafter结果目录")
    output.mkdir(parents=True, exist_ok=False)
    request = {"schema": v2.SCORE_SCHEMA, "snapshot": snapshot, "provenance": provenance, "synthetic_truth_path": None}
    request_path, result_path = output / "frozen-request.json", output / "aggregate-score.json"
    v2._write_exclusive(request_path, request)
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "KECRL_CRAFTER_SCORE_WORKER": "1"}
    process = subprocess.run([sys.executable, "-m", __name__, "--request", str(request_path), "--sha256", v2._sha(request_path), "--output", str(result_path)],
                             cwd=v2.ROOT, env=env, capture_output=True, text=True, timeout=30)
    v2._write_exclusive(output / "process.json", {"returncode": process.returncode, "stdout": process.stdout, "stderr": process.stderr,
                                                "parent_pid": os.getpid(), "new_env_resets": 0, "new_env_steps": 0, "parameter_updates": 0})
    if process.returncode != 0:
        raise RuntimeError("v3独立评分失败；保留现场，不返回部分评分")
    result = json.loads(result_path.read_text())
    if result["worker_pid"] == os.getpid() or result["request_sha256"] != v2._sha(request_path) or result["aggregate_only"] is not True:
        raise RuntimeError("评分隔离/来源核对失败")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if os.environ.get("KECRL_CRAFTER_SCORE_WORKER") != "1":
        raise PermissionError("worker标识缺失")
    # 仅当前独立子进程替换函数引用；v2磁盘文件与历史SHA保持原样。
    v2._load_truth_in_worker = _load_truth_in_worker
    intermediate = Path(args.output).with_name("v2-metric-contract-result.json")
    v2._worker_score(Path(args.request), args.sha256, intermediate)
    result = json.loads(intermediate.read_text())
    result.update(schema="crafter_knowledge_isolated_score_v3", loader="ruamel.yaml_safe_pure",
                  loader_version=importlib.metadata.version("ruamel.yaml"),
                  scorer_v2_sha256=v2._sha(Path(v2.__file__)), scorer_v3_sha256=v2._sha(Path(__file__)))
    v2._write_exclusive(Path(args.output), result)


if __name__ == "__main__":
    main()
