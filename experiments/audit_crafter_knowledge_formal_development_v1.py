"""读取已绑定的开发记录，重算物理证明、动作、成本和配对统计。"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
from statistics import NormalDist, mean, variance
import time

import numpy as np

from experiments.audit_crafter_knowledge_variance_v7 import describe, ratio, read_ledger, verify_index
from experiments.crafter_knowledge_composition_v1 import (
    DIAGNOSTIC_ARMS, CompositionPlannerV1, Navigation, RgbLocalMaterials, development_views,
)
from experiments.crafter_knowledge_formal_producer_v1 import (
    MAX_CLONES, MAX_STEPS, FormalProducerV1, adjudicate,
)
from experiments.crafter_knowledge_formal_scenes_v1 import development_schedule
from experiments.crafter_knowledge_variance_v7 import ROOT, file_sha256, public_facts, verify_sources, write_json
from experiments.run_crafter_knowledge_formal_development_v1 import query_plan, statements
from src.environments.crafter_public_grounding_v2 import CrafterPublicGrounder
from src.knowledge.evidence_v2 import canonical, fingerprint
from src.knowledge.evolution_v2 import KnowledgeEvolutionV2


def load(path):
    return json.loads(path.read_text())


def packet(folder, observation, grounder):
    name, expected = observation["rgb_file"], observation["rgb_sha256"]
    if Path(name).name != name:
        raise ValueError("帧须位于冻结本地目录")
    path = folder / "frames" / name
    if file_sha256(path) != expected:
        raise ValueError("公开帧 SHA 不符")
    rgb = np.load(path, allow_pickle=False)
    if rgb.shape != (64, 64, 3) or rgb.dtype != np.uint8:
        raise ValueError("原生帧必须为 RGB64")
    facts = observation["facts"] if "facts" in observation else public_facts(observation)
    if grounder.observe(rgb)["table_nearby"] != facts["nearby"]["table"]:
        raise ValueError("工作台事实与公开帧复算不一致")
    return dict(rgb=rgb, **facts)


def _read_physical(folder, limit, declared):
    rows, observations = read_ledger(folder / "execution-ledger.jsonl")
    counts = dict(Counter(r["kind"] for r in rows))
    if counts != declared or any(counts.get(k, 0) > n for k, n in limit.items()):
        raise ValueError("物理操作成本与摘要不一致或超预算")
    for row in rows:
        if row["kind"] in {"construct", "reset", "controlled_rebuild"} and row["internal_world_resets"] != 1:
            raise ValueError("实际原生 World.reset 计数异常")
    return {row["attempt_id"]: row for row in rows}, observations, counts


def _verify_room(rows, scene):
    rebuilds = [r for r in rows if r["kind"] == "controlled_rebuild"]
    if (len(rebuilds) != 1 or rebuilds[0]["actual_room_sha256"] != fingerprint(scene["room"])
            or any(r["scene_id"] != scene["scene_id"] or r["role"] != "development" for r in rows)):
        raise ValueError("同一尝试的真实布局或场景身份不一致")


def _check_probe(folder, entry, expected, audit_row, observations, grounder, declared):
    trace, rows = entry["trace"], entry["rows"]
    target = declared[expected["mechanism"]].target["item"]
    steps = [r["attempt_id"] for r in rows if r["kind"] == "env_step"]
    facts = [public_facts(packet(folder, observations[key], grounder)) for key in steps]
    control, early, late = (trace[k] for k in ("control", "early", "late"))
    if (facts[0] != control["launch"] or facts[0] != late["launch"] or facts[1] != control["finish"]
            or facts[2:-1] != [r["finish"] for r in early["rows"]] or facts[-1] != late["finish"]):
        raise ValueError("时序分支与原生动作公开观测不一致")
    phases = [(early["launch_phase"], steps[1], "early-launch")]
    for branch, key in ((control, steps[1]), (late, steps[-1])):
        for cut in branch["commit"]:
            phases.append((cut["original"], key, "pre-edit"))
            if cut["released"] != cut["original"]:
                phases.append((cut["released"], key, "pre-commit"))
    for phase, key, label in phases:
        if phase["rgb_file"] != f"{key}-{label}.npy":
            raise ValueError("阶段帧没有绑定到相应原生动作")
        packet(folder, phase, grounder)
    verdict = adjudicate(trace, rows, target, expected["query"]["predicate"], declared[expected["mechanism"]].p_start)
    if (verdict != audit_row["result"]["physical_verdict"] or verdict["outcome"] == "UNKNOWN"
            or verdict["start_role"] != (0 if expected["mechanism"] == "wrong_threshold" else 1)
            or audit_row["result"]["actual_steps"] != len(steps)):
        raise ValueError("实际时序证明未通过冻结的正/负校准门")
    if any(row["counted"] or row["observation"] != "bottom" for row in audit_row["result"]["updates"]):
        raise ValueError("开发证明转为正式证据")
    return len(steps), len(phases)


def _check_task(folder, scene, task, rows, observations, planner, grounder, view):
    steps = [row for row in rows if row["kind"] == "env_step"]
    frames = [packet(folder, observations[row["attempt_id"]], grounder) for row in steps]
    initial, final = frames[0], frames[-1]
    if (steps[0]["action"] != "noop" or len(steps) != task["counts"]["env_step"] or len(steps) > scene["max_steps"]
            or task["step_cap"] != scene["max_steps"] or public_facts(initial) != task["initial_public"]
            or public_facts(final) != task["final_public"]
            or hashlib.sha256(initial["rgb"].tobytes()).hexdigest() != task["initial_rgb_sha256"]
            or len(task["decisions"]) != len(steps) - 1):
        raise ValueError("任务公开初态、结局或上层预算不一致")
    state = Navigation(tuple(scene["facing"]))
    saw_tool, saw_stone = False, False
    for index, decision in enumerate(task["decisions"]):
        action, reason = planner.action(frames[index], state, view)
        if decision != dict(action=action, reason=reason) or steps[index+1]["action"] != action:
            raise ValueError("冻结规划器不能重现动作选择")
        state.advance(action)
        before, after = frames[index]["inventory"], frames[index+1]["inventory"]
        if before["wood_pickaxe"] == 0 and after["wood_pickaxe"] > 0:
            saw_tool = action == "make_wood_pickaxe"
        if before["stone"] == 0 and after["stone"] > 0:
            saw_stone = saw_tool and action == "do" and before["wood_pickaxe"] > 0
    success = final["inventory"].get("stone_pickaxe", 0) > 0 and final["inventory"].get("wood_pickaxe", 0) > 0
    if task["success"] is not success or (success and (not saw_stone or steps[-1]["action"] != "make_stone_pickaxe")):
        raise ValueError("成功必须实测木镐、采石与石镐的原生动作链")
    if not success and len(steps) != scene["max_steps"]:
        raise ValueError("未达目标的成本需在同一截止点删失")


def summarize_pairs(tasks):
    by_scene = {}
    for task in tasks:
        slot = by_scene.setdefault(task["scene_id"], {})
        if task["arm"] in slot:
            raise ValueError("重复多步任务臂")
        slot[task["arm"]] = task
    pairs = []
    for key, views in sorted(by_scene.items()):
        if set(views) != set(DIAGNOSTIC_ARMS) or len({v["initial_rgb_sha256"] for v in views.values()}) != 1:
            raise ValueError("三种知识输入未在同一公开初态配对")
        if len({fingerprint(v["initial_public"]) for v in views.values()}) != 1:
            raise ValueError("配对场景的公开库存不同")
        correct, wrong, fallback = (views[arm] for arm in ("wood1_view", "wood2_view", "public_fallback"))
        pairs.append(dict(scene_id=key, root_seed=correct["root_seed"], variant=correct["variant"],
            step_cap=correct["step_cap"], corrected_success=correct["success"], wrong_success=wrong["success"],
            blind_success=fallback["success"], corrected_steps=correct["counts"]["env_step"],
            wrong_steps=wrong["counts"]["env_step"], blind_steps=fallback["counts"]["env_step"],
            extra_steps=wrong["counts"]["env_step"]-correct["counts"]["env_step"],
            success_difference=int(correct["success"])-int(wrong["success"])))
    roots = []
    for root in sorted({p["root_seed"] for p in pairs}):
        selected = [p for p in pairs if p["root_seed"] == root]
        roots.append(dict(root_seed=root, paired_success_difference=mean(p["success_difference"] for p in selected),
                          paired_extra_steps=mean(p["extra_steps"] for p in selected)))
    paired_success = [r["paired_success_difference"] for r in roots]
    paired_steps = [r["paired_extra_steps"] for r in roots]
    joint = [p["extra_steps"] for p in pairs if p["corrected_success"] and p["wrong_success"]]
    if (not pairs or all(p["blind_success"] for p in pairs) or not all(p["corrected_success"] for p in pairs)
            or not joint or not all(delta > 0 for delta in joint)
            or not any(p["success_difference"] > 0 for p in pairs) or variance(paired_steps) == 0):
        raise ValueError("多步诊断未达到事前区分度要求")
    return dict(pairs=pairs, roots=roots, scenes=len(pairs), independent_root_count=len(roots),
                success_by_view={arm: ratio(sum(t["success"] for t in tasks if t["arm"] == arm),len(pairs)) for arm in DIAGNOSTIC_ARMS},
                paired_extra_steps_across_roots=describe(paired_steps), paired_success_difference_across_roots=describe(paired_success),
                extra_steps_across_scenes=describe([p["extra_steps"] for p in pairs]),
                joint_successes=len(joint), joint_success_extra_steps=dict(min=min(joint), max=max(joint), mean=mean(joint)))


def draft_budget(audit):
    """按事前配对流程估算上限，保留正式角色和执行绑定的裁决。"""
    k0_probes, evolution_probes, acquisition_tasks, downstream_tasks = 39, 104, 39, 15
    common = k0_probes * MAX_STEPS
    evaluated = 5 * (9 + 13 + 17)
    shared_arm = acquisition_tasks * 6 + evaluated
    verified = shared_arm + evolution_probes * MAX_STEPS
    total = common + 3 * shared_arm + verified
    inputs = audit["power_inputs"]
    norm = NormalDist()
    z = norm.inv_cdf(1-inputs["two_sided_alpha"]/2) + norm.inv_cdf(inputs["target_power"])
    repeats = math.ceil(z*z*inputs["bounded_root_difference_variance_upper"] / inputs["minimum_relevant_coverage_difference"]**2)
    seconds_per_probe = audit["probe_seconds_per_pair"]["maximum"]
    seconds_per_chain = audit["task_seconds_per_episode"]["maximum"]
    # 用本轮较慢的多步任务整段壁钟估计旧的至多6步普通采集任务。
    conservative_observed_seconds = (k0_probes+evolution_probes)*seconds_per_probe + 4*(acquisition_tasks+downstream_tasks)*seconds_per_chain
    return dict(
        per_root=dict(common_k0_env_step_cap=common, nonverification_arm_env_step_cap=shared_arm,
                      verified_arm_env_step_cap=verified, global_env_step_cap=total,
                      explicit_env_reset_cap=k0_probes+evolution_probes+4*(acquisition_tasks+downstream_tasks),
                      probe_cap=k0_probes+evolution_probes, clone_cap=(k0_probes+evolution_probes)*MAX_CLONES,
                      observed_cost_projection_seconds=conservative_observed_seconds),
        conservative_normal_candidate_repeats=repeats, across_candidate_repeats_env_step_cap=repeats*total,
        serial_cpu_observed_cost_projection_hours=repeats*conservative_observed_seconds/3600,
        power_basis="固定样本量的两侧正态规划近似，配对差值范围 [-1,1] 的方差上界 1",
        inference_limit="多步固定视图差值只诊断场景区分度，正式知识主终点使用事前方差上界")


def audit(directory, *, expected_index_sha256):
    started = time.perf_counter()
    directory = Path(directory).resolve()
    index = verify_index(directory, expected_index_sha256)
    checked, summary = (load(directory / name) for name in ("preflight.json", "result.json"))
    if checked["role"] != "development" or summary["role"] != "development":
        raise PermissionError("审计只开放 development")
    verify_sources(checked["source_sha256"])
    expected_schedule = development_schedule()
    if checked["seed_blocks"] != expected_schedule or checked["probes"] != query_plan(expected_schedule, statements()):
        raise ValueError("冻结清单不能确定性重现")
    config, manifest = checked["config"], checked["manifest"]
    if any(summary[k] != 0 for k in ("parameter_updates", "initialization_accesses", "confirmation_accesses", "final_downstream_accesses")):
        raise PermissionError("校准权限或更新数错误")
    probe_folder, task_folder = directory / "probe", directory / "task"
    probe_physical, probe_obs, probe_counts = _read_physical(probe_folder, config["probe_limits"], summary["ledgers"]["probe"]["attempted"])
    task_physical, task_obs, task_counts = _read_physical(task_folder, config["task_limits"], summary["ledgers"]["task"]["attempted"])
    if summary["wall_seconds"] > config["wall_seconds_cap"]:
        raise ValueError("开发壁钟超过声明预算")
    probe_rows = [load(path) for path in sorted((probe_folder / "rows").glob("*.json"))]
    tasks = [load(path) for path in sorted((task_folder / "rows").glob("*.json"))]
    if len(probe_rows) != len(checked["probes"]) or len(tasks) != summary["task_count"] or len(tasks) != 45:
        raise ValueError("开发计划未完整执行")
    archive = load(directory / "probe-receipts.json")
    saved_state = load(directory / "engine.json")
    declared = statements()
    grounder = CrafterPublicGrounder(assume_legal_player_cell=True)
    phase_frame_count = 0
    used_probes, used_tasks = set(), set()
    source_scenes = {scene["scene_id"]: scene for scene in manifest["scenes"]}
    for expected, item in zip(checked["probes"], probe_rows):
        if any(item[k] != v for k, v in expected.items()):
            raise ValueError("探针顺序与冻结清单不符")
        entry = archive["entries"][item["result"]["attempt_id"]]
        if entry["failure"] is not None or entry["query"] != expected["query"]:
            raise ValueError("探针执行失败或归档请求变更")
        for row in entry["rows"]:
            key = row["attempt_id"]
            if row != probe_physical[key] or key in used_probes:
                raise ValueError("共享核心探针回执与物理账本不一致")
            used_probes.add(key)
        _verify_room(entry["rows"], source_scenes[expected["query"]["scene_id"]])
        _, phases = _check_probe(probe_folder, entry, expected, item, probe_obs, grounder, declared)
        phase_frame_count += phases
    if used_probes != set(probe_physical):
        raise ValueError("存在未入账的物理探针事件")
    planner, views = CompositionPlannerV1(RgbLocalMaterials(grounder)), development_views()
    scenes = {s["scene_id"]: s for block in expected_schedule for s in block["tasks"]}
    for task in tasks:
        scene = scenes[task["scene_id"]]
        rows = [task_physical[key] for key in task["physical_ids"]]
        for key in task["physical_ids"]:
            if key in used_tasks:
                raise ValueError("普通任务重复引用物理操作")
            used_tasks.add(key)
        _verify_room(rows, scene)
        _check_task(task_folder, scene, task, rows, task_obs, planner, grounder, views[task["arm"]])
    if used_tasks != set(task_physical):
        raise ValueError("存在未入账的普通物理操作")
    producer = FormalProducerV1(manifest, expected_manifest_sha256=fingerprint(manifest))
    producer.restore_archive(archive, list(declared.values()), expected_archive_sha256=summary["archive_sha256"])
    engine = KnowledgeEvolutionV2.from_dict(saved_state, authorities=[producer.authority])
    if (canonical(engine.to_dict()) != canonical(saved_state) or engine.confirmed_mechanism_ids()
            or any(p.support or p.counterevidence for p in engine.propositions.values())
            or engine.config["budget"] - engine.budget_remaining != probe_counts["env_step"]):
        raise ValueError("开发核心出现正式计数或留存成本错误")
    pairs = summarize_pairs(tasks)
    outcomes = Counter(p["result"]["physical_verdict"]["outcome"] for p in probe_rows)
    roots = [block["root_seed"] for block in expected_schedule]
    result = dict(passed=True, role="development", artifact_index_sha256=expected_index_sha256, files=len(index["files"]),
        probe_counts=probe_counts, task_counts=task_counts, total_native_env_steps=probe_counts["env_step"]+task_counts["env_step"],
        total_explicit_resets=probe_counts["reset"]+task_counts["reset"], frame_groundings=len(probe_obs)+len(task_obs)+phase_frame_count,
        phase_frames_checked=phase_frame_count, physical_outcomes=dict(outcomes),
        role_supporting=len(probe_rows)-outcomes["FOUND"], role_refuting=outcomes["FOUND"],
        initialization_calibration_steps=sum(row["result"]["actual_steps"] for row in probe_rows if row["stage"] == "K0_calibration"),
        initialization_calibration_pairs=sum(row["stage"] == "K0_calibration" for row in probe_rows),
        confirmation_calibration_steps_across_roots=describe([sum(row["result"]["actual_steps"] for row in probe_rows
            if row["root_seed"] == seed and row["stage"] == "confirmation_calibration") for seed in roots]),
        probe_seconds_per_pair=describe([p["seconds"] for p in probe_rows]), task_seconds_per_episode=describe([t["seconds"] for t in tasks]),
        restored_native_v2=True, formal_evidence_count=0, pairs=pairs, power_inputs=config["formal_power_inputs"],
        execution_wall_seconds=summary["wall_seconds"], audit_seconds=time.perf_counter()-started)
    result["budget_and_power_candidate"] = draft_budget(result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--expected-index-sha256", required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.report.resolve().is_relative_to(args.input.resolve()):
        parser.error("审计输出必须在冻结原始证据目录之外")
    result = audit(args.input, expected_index_sha256=args.expected_index_sha256)
    write_json(args.report, result)
    print(json.dumps({k: result[k] for k in ("passed", "total_native_env_steps", "total_explicit_resets", "physical_outcomes",
                                          "execution_wall_seconds", "audit_seconds", "budget_and_power_candidate")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
