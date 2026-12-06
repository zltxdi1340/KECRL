"""只读独立 CPU 审计：不构造世界，不将评分真值回传 Agent。

先核对外部绑定的完整文件索引，再读开发载荷。布局、RGB 事实、四臂配对、
真实物理成本、原生 v2 恢复及全部分母均重算。正式配置只输出草案。
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import json
import math
from pathlib import Path
from statistics import NormalDist, mean, variance
import time

from experiments.crafter_knowledge_variance_v7 import (
    GROUPS, ROOT, SCOPE, TARGET_ORDER, VERSION, CrafterAuthorityV7, TaskReceiptsV7,
    audit_generated_manifest, claim_specs, connected_vertices, file_sha256, initial_knowledge,
    mechanism_dto, public_assignment_held, verify_sources, write_json,
)
from src.environments.crafter_public_grounding_v2 import CrafterPublicGrounder
from src.knowledge.contracts import Mechanism
from src.knowledge.evidence_v2 import canonical, fingerprint
from src.knowledge.evolution_v2 import KnowledgeEvolutionV2


def ratio(numerator, denominator):
    return dict(numerator=numerator, denominator=denominator,
                value=numerator / denominator if denominator else None)


def describe(values):
    return dict(n=len(values), values=values, mean=mean(values), sample_variance=variance(values),
                minimum=min(values), maximum=max(values),
                sample_sd=math.sqrt(variance(values)))


def _read(path):
    return json.loads(Path(path).read_text())


def verify_index(directory, expected_index_sha256):
    directory = Path(directory).resolve()
    if not directory.is_relative_to(ROOT / "results"):
        raise PermissionError("只审计项目 results 下的新开发目录")
    if file_sha256(directory / "artifact-index.json") != expected_index_sha256:
        raise PermissionError("文件索引与可信驱动的独立 SHA 不符")
    index = _read(directory / "artifact-index.json")
    if index.get("role") != "development":
        raise PermissionError("不读取封存分区")
    for name in index["files"]:
        path = directory / name
        if (Path(name).is_absolute() or ".." in Path(name).parts or path.is_symlink()
                or not path.resolve().is_relative_to(directory)
                or any(p in {"confirmation", "final_downstream"} for p in Path(name).parts)):
            raise PermissionError("索引路径越界/封存角色")
    for name, sha in index["files"].items():
        if file_sha256(directory / name) != sha:
            raise ValueError("冻结证据字节改变：" + name)
    actual = {str(p.relative_to(directory)) for p in directory.rglob("*") if p.is_file()}
    if actual != set(index["files"]) | {"artifact-index.json"}:
        raise ValueError("冻结证据存在未声明文件或缺失")
    return index


def read_ledger(path):
    begins, finishes, observations = {}, {}, {}
    for line in Path(path).read_text().splitlines():
        row = json.loads(line)
        event, key = row["event"], row["attempt_id"]
        target = {"begin": begins, "finish": finishes, "public_observation": observations}.get(event)
        if target is None or key in target:
            raise ValueError("未知或重复物理日志事件")
        if row.get("role", "development") != "development":
            raise PermissionError("账本混入非开发角色")
        target[key] = row
    if set(begins) != set(finishes) or any(r["completed"] is not True for r in finishes.values()):
        raise ValueError("物理操作未完成")
    rows = [{k:v for k,v in r.items() if k != "event"} for r in finishes.values()]
    rows.sort(key=lambda r:int(r["attempt_id"].removeprefix("attempt_")))
    if any(row["attempt_id"] != f"attempt_{i:06d}" for i,row in enumerate(rows)):
        raise ValueError("全局物理身份不连续")
    if set(observations) != {r["attempt_id"] for r in rows if r["kind"] == "env_step"}:
        raise ValueError("实际 env.step 缺失公开观测")
    for row in rows:
        begin = begins[row["attempt_id"]]
        if any(begin[k] != row[k] for k in ("kind", "scene_id", "role")):
            raise ValueError("物理开始/结束身份不符")
        if row["kind"] == "env_step" and (type(row["native_step_delta"]) is not int or row["native_step_delta"] != 1 or row["world_tick_delta"] != 1):
            raise ValueError("原生子步与上层 step 不一致")
    return rows, observations


def _truth_class(raw):
    """独立评分器的开发参考机制；运行器不导入此函数/真值。"""
    m = Mechanism(**raw)
    target = m.target["item"]
    expected = [dict(name="inventory_at_least", item="wood", threshold=1), dict(name="nearby", object="table")]
    if target == "stone_pickaxe":
        expected.append(dict(name="inventory_at_least", item="stone", threshold=1))
    return (target in TARGET_ORDER and sorted(m.p_start,key=canonical) == sorted(expected,key=canonical)
            and not m.p_hold and m.target["threshold"] == 1 and m.applicability_scope == SCOPE)


def _restore_group(folder, binding, overlay, expected, physical_rows):
    snapshot = _read(folder / "runner.json")
    archive = _read(folder / "probe-receipts.json")
    tasks = _read(folder / "task-receipts.json")
    probe_source = CrafterAuthorityV7.restore_readonly(binding, overlay, archive,
        expected_archive_sha256=expected["probe_archive_sha256"])
    task_source = TaskReceiptsV7(binding["run_id"], overlay, tasks)
    for row in tasks.values():
        ledger_rows = row["ledger_rows"]
        if any(physical_rows[r["attempt_id"]] != r for r in ledger_rows):
            raise ValueError("任务回执偏离独立物理日志")
        receipt = row["receipt"]
        if receipt["cost"] != sum(r["kind"] == "env_step" for r in ledger_rows):
            raise ValueError("普通任务成本不等于实际物理执行")
    for entry in archive["entries"].values():
        if any(physical_rows[r["attempt_id"]] != r for r in entry["ledger_rows"]):
            raise ValueError("探针回执偏离独立物理日志")
        if not public_assignment_held(entry["intervention"],entry["public_steps"]):
            raise ValueError("全窗公开干预未保持或含 unknown")
    core = KnowledgeEvolutionV2.from_dict(snapshot["knowledge_evolution"],
        authorities=[probe_source.authority, task_source.authority])
    if canonical(core.to_dict()) != canonical(snapshot["knowledge_evolution"]):
        raise ValueError("原生恢复不确定")
    if core.confirmed_mechanism_ids() or any(p.support or p.counterevidence or p.status != "candidate" for p in core.propositions.values()):
        raise ValueError("development 状态非法确认或累计正式样本")
    if any(r["observation"] != "bottom" or r["counted"] for r in core.evidence):
        raise ValueError("development 证据越权")
    if set(snapshot["mechanisms"]) != set(core.mechanisms):
        raise ValueError("机制声明与原生核心不符")
    for key, raw in snapshot["mechanisms"].items():
        specs = claim_specs(Mechanism(**raw))
        if tuple(s["id"] for s in specs) != core.mechanisms[key]:
            raise ValueError("required claims 丢失")
        if any(core.claims[s["id"]] != {k:v for k,v in s.items() if k != "id"} for s in specs):
            raise ValueError("机制上下文/精确阈值改变")
    # 同一物理回执/证据重放不改变任何核心状态、费用或有效分母。
    before = canonical(core.to_dict())
    if archive["entries"]:
        first = next(iter(archive["entries"]))
        if core.record_attempt(probe_source.verified_attempt(first))["charged_cost"] != 0:
            raise ValueError("恢复后重复计费")
    if before != canonical(core.to_dict()):
        raise ValueError("免费重放改变核心状态")
    correct = [m for m in snapshot["mechanisms"].values() if _truth_class(m)]
    false = [m for m in snapshot["mechanisms"].values() if not _truth_class(m)]
    return dict(native_spent=core.config["budget"]-core.budget_remaining,
        attempts=len(core.to_dict()["attempts"]), atomic_associations=len(core.evidence),
        native_restore_exact=True, replay_free=True,
        confirmed_precision=ratio(0,0), confirmed_slot_coverage=ratio(0,3),
        unresolved_atomic=ratio(len(core.propositions),len(core.propositions)),
        false_candidates_confirmed=ratio(0,len(false)),
        experimental_wrong_slot_corrected=ratio(0,int("prior_wrong_pickaxe_wood2" in snapshot["mechanisms"])),
        formally_confirmed_initial_items_falsely_changed=ratio(0,0),
        correct_candidate_slot_coverage=ratio(len({m['target']['item'] for m in correct}),3),
        candidate_count=len(snapshot["mechanisms"]), false_candidate_count=len(false))


def audit(directory, *, expected_index_sha256):
    started = time.perf_counter()
    directory = Path(directory).resolve()
    index = verify_index(directory, expected_index_sha256)
    checked, config, manifest, summary = (_read(directory/name) for name in ("preflight.json", "config.json", "manifest.json", "result.json"))
    if checked["role"] != config["role"] or config["role"] != "development":
        raise PermissionError("角色不匹配")
    verify_sources(checked["source_sha256"])
    generation = audit_generated_manifest(manifest)
    import numpy as np
    grounder = CrafterPublicGrounder(assume_legal_player_cell=True)
    root_results, actual_anchor_vertices, actual_anchor_rgb, actual_anchor_public = [], [], [], []
    all_step_counts = Counter()
    for root in manifest["roots"]:
        folder = directory / str(root["root_seed"])
        result, bindings = _read(folder/"result.json"), _read(folder/"bindings.json")
        rows, observations = read_ledger(folder/"execution-ledger.jsonl")
        row_map = {r["attempt_id"]:r for r in rows}
        counts = dict(Counter(r["kind"] for r in rows))
        internal_resets = {
            "constructor_world_resets":sum(r["internal_native_constructor_world_resets"] for r in rows if r["kind"]=="construct"),
            "explicit_env_reset_world_resets":sum(r["internal_world_reset_calls"] for r in rows if r["kind"]=="reset"),
            "controlled_rebuild_world_resets":sum(r["internal_world_reset_calls"] for r in rows if r["kind"]=="controlled_rebuild"),
        }
        if any(v!=counts["reset"] for v in internal_resets.values()):
            raise ValueError("原生内部 World.reset 计数与实际构造/重建不符")
        all_step_counts.update(counts)
        if counts != result["ledger"]["attempted"] or any(counts[k] > config["per_seed_limits"][k] for k in counts):
            raise ValueError("实际物理计数/预算不符")
        scenes = {s["scene_id"]:s for s in root["scenes"]}
        for setup_path in sorted((folder/"setups").glob("*.json")):
            setup = _read(setup_path)
            scene = scenes[setup["scene_id"]]
            expected = deepcopy(root["rooms"][scene["scene_id"]])
            iv = setup["intervention"]
            if iv and iv["kind"] == "table_nearby":
                dx,dy=scene["table_offset"]
                expected[4+dx][4+dy],expected[4+2*dx][4+2*dy]="stone","table"
            actual = setup["actual_setup"]
            if actual["materials"] != expected or actual["objects"] != [["Player",[4,4]]]:
                raise ValueError("实际房间偏离冻结布局/出现敌怪混杂")
            if actual["position"] != [4,4] or actual["facing"] != scene["player_facing"]:
                raise ValueError("实际起点/朝向不符")
            for item,value in scene["initial_inventory"].items():
                if iv and iv["kind"]=="inventory" and iv["item"]==item:
                    value=iv["value"]
                if actual["inventory"][item] != value:
                    raise ValueError("实际初态库存不符")
            vertices, seen = connected_vertices(actual["materials"])
            if vertices != seen or len(vertices) != 46-root["room_stratum"]:
                raise ValueError("实际房间图连通性/非同构证明失败")
        if len(list((folder/"setups").glob("*.json"))) != counts["construct"]:
            raise ValueError("实际世界构造缺失布局证据")
        # 全部真实帧重做公开 grounding；不用 semantic/world 数据凑数。
        for key, obs in observations.items():
            frame = folder/"frames"/obs["rgb_file"]
            if file_sha256(frame) != obs["rgb_sha256"]:
                raise ValueError("公开帧 SHA 不匹配")
            rgb = np.load(frame,allow_pickle=False)
            if rgb.shape != (64,64,3) or rgb.dtype != np.uint8:
                raise ValueError("RGB64 事实边界不符")
            if grounder.observe(rgb)["table_nearby"] != obs["nearby"]["table"]:
                raise ValueError("公开邻近事实不能由 RGB 重现")
        tasks = [_read(p) for p in sorted((folder/"tasks").glob("*.json"))]
        probes = [_read(p) for p in sorted((folder/"probes").glob("*.json"))]
        if len(tasks)!=204 or len(probes)!=143:
            raise ValueError("四臂/探针清单不完整")
        paired = defaultdict(list)
        for task in tasks:
            paired[task["scene_id"]].append(task)
            first=observations[task["first_env_attempt"]]
            if {"inventory":first["inventory"],"nearby":first["nearby"]} != task["initial_public"]:
                raise ValueError("任务公开初态与真实帧旁录不符")
            import hashlib
            rgb=np.load(folder/"frames"/first["rgb_file"],allow_pickle=False)
            if hashlib.sha256(rgb.tobytes()).hexdigest()!=task["initial_rgb_sha256"]:
                raise ValueError("任务初始 RGB 与真实帧不符")
            if task["counts"]["env_step"]>6:
                raise ValueError("任务 step 超预算")
            target=task["target_item"]
            if task["success"] != (task["final_public"]["inventory"].get(target,0)>0):
                raise ValueError("公开目标与任务成功标记不符")
        for group_tasks in paired.values():
            if (set(t["group"] for t in group_tasks)!=set(GROUPS) or len(group_tasks)!=4
                    or len({t["initial_private_fingerprint"] for t in group_tasks})!=1
                    or len({fingerprint(t["initial_public"]) for t in group_tasks})!=1
                    or len({t["initial_rgb_sha256"] for t in group_tasks})!=1):
                raise ValueError("四臂真实初态/朝向/可达性不配对")
        anchor=next(t for t in tasks if t["stage"]=="acquisition" and t["target_item"]=="wood_sword" and scenes[t["scene_id"]]["context_index"]==0)
        actual_anchor_vertices.append(46-root["room_stratum"])
        actual_anchor_rgb.append(anchor["initial_rgb_sha256"])
        actual_anchor_public.append(fingerprint(anchor["initial_public"]))
        groups={}
        for group in ("common_initialization",*GROUPS):
            folder_group=folder/"snapshots"/group
            expected=result["snapshots"][group]
            for name,field in [("runner.json","checkpoint_sha256"),("probe-receipts.json","probe_archive_sha256"),("task-receipts.json","task_archive_sha256")]:
                if file_sha256(folder_group/name)!=expected[field]:
                    raise ValueError("恢复来源摘要改变")
            groups[group]=_restore_group(folder_group,bindings["v6_bindings"][group],bindings["v7_overlay"],expected,row_map)
            if group in GROUPS:
                selected=[t for t in tasks if t["group"]==group]
                groups[group]["acquisition_success"]=ratio(sum(t["success"] for t in selected if t["stage"]=="acquisition"),39)
                groups[group]["use_check_success"]=ratio(sum(t["success"] for t in selected if t["stage"]=="use_check"),12)
                frozen=_read(folder/"acquisition-frozen"/(group+".json"))
                view_sha=fingerprint(frozen["planning_view"])
                if any(t["knowledge_view_sha256"]!=view_sha for t in selected if t["stage"]=="use_check"):
                    raise ValueError("开发下游阶段知识视图发生更新")
        if sum(g["native_spent"] for g in groups.values())!=counts["env_step"]:
            raise ValueError("核心总费用与物理总费用不一致")
        if result["wall_seconds"]>config["per_seed_wall_seconds_cap"]:
            raise ValueError("单根种子超时")
        root_results.append(dict(root_seed=root["root_seed"],counts=counts,internal_world_reset_counts=internal_resets,
            groups=groups,wall_seconds=result["wall_seconds"],
            valid_probe_rate=ratio(sum(p["validity"]=="valid" for p in probes),143),
            probe_outcomes=dict(Counter(p["outcome"] for p in probes)),
            paired_use_check_delta=groups["verified_evolution"]["use_check_success"]["value"]-groups["empirical_unverified"]["use_check_success"]["value"]))
    if len(set(actual_anchor_vertices))!=5 or len(set(actual_anchor_rgb))!=5 or len(set(actual_anchor_public))!=5:
        raise ValueError("实际五根种子布局/公开初态重复")
    if dict(all_step_counts)!=summary["global_counts"] or any(all_step_counts[k]>config["global_limits"][k] for k in all_step_counts):
        raise ValueError("五根种子合计超预算/账本不一致")
    if summary["wall_seconds"]>config["global_wall_seconds_cap"]:
        raise ValueError("五根种子总壁钟超预算")
    return dict(schema_version=VERSION,passed=True,role="development",scope="controlled_H1_five_structural_strata",
        expected_artifact_index_sha256=expected_index_sha256,indexed_files=len(index["files"]),
        generation_audit=generation,actual_anchor_vertices=actual_anchor_vertices,
        actual_anchor_rgb_sha256=actual_anchor_rgb,actual_anchor_public_sha256=actual_anchor_public,
        roots=root_results,total_counts=dict(all_step_counts),
        total_internal_world_reset_counts={k:sum(r["internal_world_reset_counts"][k] for r in root_results)
            for k in root_results[0]["internal_world_reset_counts"]},
        cross_root_statistics={**{k:describe([r["counts"][k] for r in root_results]) for k in ("env_step","reset","clone","probe")},
            "wall_seconds":describe([r["wall_seconds"] for r in root_results]),
            "paired_use_check_delta":describe([r["paired_use_check_delta"] for r in root_results])},
        native_recovery_groups=25,actual_rgb_frames_recomputed=all_step_counts["env_step"],
        parameter_updates=0,confirmation_payload_accesses=0,final_downstream_payload_accesses=0,
        audit_wall_seconds=time.perf_counter()-started,formal_scientific_freeze=False)


def formal_draft(audited, config, *, evidence_path):
    if not audited["passed"] or audited["role"]!="development" or len(audited["roots"])!=5:
        raise ValueError("只有完整开发审计才可生成正式草案")
    assumptions=config["draft_design_assumptions_before_execution"]
    z=NormalDist().inv_cdf(1-assumptions["alpha_two_sided"]/2)+NormalDist().inv_cdf(assumptions["target_power"])
    conservative=math.ceil(z*z/assumptions["minimum_relevant_difference"]**2)
    return dict(protocol_id="crafter_knowledge_formal_protocol_v1",date="2026-12-02",status="draft_not_frozen",
        execution_allowed=False,formal_run_allowed=False,formal_scientific_freeze=False,
        evidence=evidence_path,evidence_index_sha256=audited["expected_artifact_index_sha256"],
        scope="prespecified controlled Crafter H1 rooms; natural full-world conclusions excluded",
        groups=list(GROUPS),planner="one DeterministicCrafterPlanner v2 instance; shared public goal/fallback",
        executor="same PublicPrimitiveExecutor; trusted legal intervention tool; no Policy training",
        data_roles=dict(initialization="future independently bound real K0 source",acquisition="future independent task/candidate streams",
                        confirmation="sealed_not_materialized",final_downstream="sealed_not_materialized"),
        confirmation_payload_access=False,final_downstream_payload_access=False,parameter_updates=0,device="cpu",threads=1,
        calibration_measured_total=audited["total_counts"],calibration_root_statistics=audited["cross_root_statistics"],
        calibration_internal_world_resets=audited.get("total_internal_world_reset_counts"),
        calibrated_fixed_schedule_envelope=dict(common_initialization_env_steps=780,per_arm_stream_env_steps=2386,
            global_per_root_env_steps=4084,explicit_resets=490,clones=2431,probe_pairs=143,
            excludes_unimplemented_temporal_probes_and_real_confirmation_K0=True),
        real_main_budget=None,real_repeats=None,
        repeat_planning=dict(primary_contrast="verified_evolution - empirical_unverified; root stream is independent unit",
            development_proxy="paired use_check success; not final_downstream and not formal confirmed knowledge efficacy",
            assumptions=assumptions,observed_proxy_variance=audited["cross_root_statistics"]["paired_use_check_delta"]["sample_variance"],
            conservative_normal_candidate_repeats=conservative,variance_used_for_candidate=1.0,
            method="ceil((z_0.975+z_0.8)^2 * 1 / 0.2^2); normal planning approximation, not guaranteed exact power",
            conclusion="zero/degenerated development variance does not justify shrinking repetitions; formal knowledge power unresolved"),
        metrics=dict(confirmed_precision="correct confirmed / all confirmed; 0/0 is null",
            confirmed_coverage="correct confirmed schema slots / 3 per root",unresolved="unresolved required atomic claims / registered claims",
            false_confirmation="false candidates confirmed / false candidates; record prior/new origins separately",
            correction="wrong experimental slots replaced by correctly confirmed mechanisms / wrong slots",
            false_change="legally confirmed correct initial items changed/retracted / legally confirmed correct initial items; 0/0 null",
            costs="once per actual task/probe attempt; reset, step, clone, wall and repair costs separate",
            downstream="independent sealed final scenes under same executor after knowledge freeze"),
        required_before_freeze=["legitimate temporal-role probes and kind verifier; no deletion of required claims to bypass gate",
            "real K0 initialization provenance and role permissions; no shadow/candidate confirmation migration",
            "versioned confirmation/final_downstream manifest and strict independence; keep payloads sealed until authorized",
            "primary scientific endpoint/MDE review and paired-root repeat design; development proxy is insufficient efficacy evidence",
            "add real temporal/confirmation costs to measured fixed-schedule envelope and refreeze actual hard budget",
            "new binding of final code/config/native/assets; no historical binding edits"],
        stopping_rules=["reject source/role/scope mismatch before payload access","keep unresolved on invalid/confounded/insufficient evidence",
            "record executed costs even on conversion failure","stop executed-budget violations and retain failure journal",
            "no extra seeds/budget or rule tuning from final_downstream"],
        expected_benefit_assumed=False)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--input",type=Path,required=True)
    parser.add_argument("--expected-index-sha256",required=True)
    parser.add_argument("--report",type=Path,required=True)
    parser.add_argument("--formal-draft",type=Path)
    args=parser.parse_args()
    result=audit(args.input,expected_index_sha256=args.expected_index_sha256)
    write_json(args.report,result)
    if args.formal_draft:
        write_json(args.formal_draft,formal_draft(result,_read(args.input/"config.json"),evidence_path=str(args.input)))
    print(json.dumps({k:result[k] for k in ("passed","total_counts","cross_root_statistics","audit_wall_seconds")}),flush=True)


if __name__=="__main__":
    main()
