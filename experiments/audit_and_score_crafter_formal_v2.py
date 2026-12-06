"""独立评分、原生回执重放和固定 N 的配对推断。"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from fractions import Fraction
import json
import math
from pathlib import Path
import time

from experiments.crafter_knowledge_composition_v1 import CompositionPlannerV1, Navigation, RgbLocalMaterials
from experiments.crafter_knowledge_controlled_probe_v2 import ACTION_NAMES
from experiments.crafter_knowledge_deterministic_planner_v2 import DeterministicCrafterPlanner
from experiments.crafter_knowledge_formal_manifests_v2 import (
    ANALYSIS, GROUPS, ROLES, ROOT_SEEDS, TARGETS, RoleVault, central, check_geometry,
    development_exclusions, load, ticket,
)
from experiments.crafter_knowledge_formal_producer_v1 import INIT_ID, initial_error, inventory, scope, specs
from experiments.crafter_knowledge_formal_review_v2 import write_new
from experiments.crafter_knowledge_variance_v7 import file_sha256, public_facts
from experiments.run_crafter_knowledge_formal_v2 import (
    COMMON, EMPIRICAL, VERIFIED, RoleLedger, _own_receipt, _packet_record, _preseal, book_path, check_runtime,
    empirical_update, k0_projection, planning_view, producer_for, project_verified, reached, task_actions, task_candidate,
)
from src.knowledge.contracts import Mechanism
from src.knowledge.evidence_v2 import canonical, fingerprint
from src.knowledge.evolution_v2 import KnowledgeEvolutionV2


N = 30
ALPHA = .05
T_CRITICAL_29 = 2.045229642132703


def _permitted_contract():
    spec = load(ANALYSIS)
    if (spec["fixed_n"] != N or spec["alpha_two_sided"] != ALPHA or spec["interval_level"] != .95
            or spec["minimum_relevant_difference"] != .2 or spec["no_optional_stopping"] is not True
            or spec["formal_run_allowed"] is not False or spec["parameter_updates"] != 0):
        raise ValueError("预注册规约与中央参数不同")
    return spec


def _truth(backend):
    """此表只存在于独立评分器，角色和窗口使用冻结受控范围。"""
    base = [inventory("wood"), dict(name="nearby", object="table")]
    return {target: dict(p_start=sorted(base + ([inventory("stone")] if target == "stone_pickaxe" else []), key=canonical),
                         p_hold=[], target=inventory(target), applicability_scope=scope(backend), reference_time={"window_steps": 1})
            for target in TARGETS}


def content_score(view, backend):
    truth = _truth(backend)
    candidates = {target: [] for target in TARGETS}
    for row in view:
        m = row["mechanism"]
        target = m["target"]["item"]
        if target not in candidates:
            raise ValueError("待评分条目超出冻结知识槽")
        statement = {key: deepcopy(m[key]) for key in truth[target]}
        statement["p_start"].sort(key=canonical)
        statement["p_hold"].sort(key=canonical)
        candidates[target].append(statement == truth[target])
    slots = {target: ("unresolved" if not values else "correct" if all(values) else "conflict_or_incorrect")
             for target, values in candidates.items()}
    return dict(numerator=sum(value == "correct" for value in slots.values()), denominator=3,
                slots=slots, entry_correctness=candidates)


def _descriptive_view(view, quality):
    confirmed_origins = {"measured_initialization", "verified_confirmation"}
    seen = Counter()
    for row in view:
        target = row["mechanism"]["target"]["item"]
        right = quality["entry_correctness"][target][seen[target]]
        seen[target] += 1
        if row["origin"] in confirmed_origins:
            seen["confirmed_entries"] += 1
            seen["confirmed_correct"] += int(right)
        if row["origin"] == "experimental_injection":
            seen["injected_active"] += 1
    return dict(confirmed_precision=[seen["confirmed_correct"], seen["confirmed_entries"]],
                incorrect_confirmed=[seen["confirmed_entries"]-seen["confirmed_correct"], seen["confirmed_entries"]],
                unresolved_slots=[sum(v=="unresolved" for v in quality["slots"].values()), 3],
                initial_correct_slot_retained=quality["slots"]["stone_pickaxe"] == "correct",
                initially_wrong_slot_repaired=quality["slots"]["wood_pickaxe"] == "correct",
                injected_error_still_active=seen["injected_active"])


def _two_sided_p_df29(t):
    # 用 t=sqrt(df)*tan(theta) 化为 cos^28 积分，固定 1024 段 Simpson。
    width = math.atan2(math.sqrt(29), abs(t))
    delta = width/1024
    total = math.sin(width)**28
    total += 4*sum(math.sin(k*delta)**28 for k in range(1, 1024, 2))
    total += 2*sum(math.sin(k*delta)**28 for k in range(2, 1024, 2))
    factor = 2*math.exp(math.lgamma(15)-math.lgamma(14.5))/math.sqrt(math.pi)
    return min(1., max(0., factor*delta*total/3))


def paired_analysis(rows):
    """固定 N，以 Fraction 判断离散配对差值是否精确退化。"""
    if tuple(rows) != ROOT_SEEDS:
        raise ValueError("推断输入必须按中央顺序保留全部30个根流")
    present = [v for v in rows.values() if v is not None]
    if any(not isinstance(value, Fraction) or not -1 <= value <= 1 for value in present):
        raise ValueError("根流差值须为有界精确分数")
    total = sum(present, Fraction())
    missing = N-len(present)
    mu = total/len(present) if present else None
    result = dict(fixed_n=N, observed_n=len(present), missing_n=missing,
                  missing_roots=[key for key, value in rows.items() if value is None],
                  paired_root_values={str(key): None if value is None else float(value) for key, value in rows.items()},
                  observed_mean=float(mu) if mu is not None else None,
                  full_N_identification_bounds=[float((total-missing)/N), float((total+missing)/N)],
                  sample_variance=None, t=None, ci95=None, p=None, significant=False)
    if missing:
        return result | {"status": "technical_missing_no_inference"}
    variance = sum((d-mu)**2 for d in present)/(N-1)
    result["sample_variance"] = float(variance)
    if not variance:
        return result | {"status": "zero_variance_no_inference"}
    se = math.sqrt(float(variance)/N)
    t = float(mu)/se
    p = _two_sided_p_df29(t)
    half_width = T_CRITICAL_29*se
    return result | dict(status="paired_t_df29", t=t, ci95=[float(mu)-half_width, float(mu)+half_width],
                         p=p, significant=p <= ALPHA)


def holm(results, *, gate):
    ranked = sorted(results, key=lambda name: (1 if results[name]["p"] is None else results[name]["p"], name))
    adjusted, running = {}, 0.
    for rank, name in enumerate(ranked):
        raw = results[name]["p"]
        running = max(running, min(1., (len(results)-rank)*(1 if raw is None else raw)))
        adjusted[name] = dict(**results[name], holm_p=running, confirmatory_rejection=bool(gate and raw is not None and running <= ALPHA))
    return adjusted


def analyse(root_rows, analysis):
    if [r["root_seed"] for r in root_rows] != list(ROOT_SEEDS):
        raise ValueError("需要中央规定的30个根流，禁止删流或替补")
    def contrast(spec):
        rows = {}
        for row in root_rows:
            left = row["arms"].get(spec["positive"], {}).get(spec["metric"])
            right = row["arms"].get(spec["negative"], {}).get(spec["metric"])
            rows[row["root_seed"]] = None if left is None or right is None else Fraction(*left)-Fraction(*right)
        return paired_analysis(rows)
    primary = contrast(analysis["primary"])
    secondary = {spec["id"]: contrast(spec) for spec in analysis["secondary_family"]}
    return dict(primary=primary, confirmatory_secondary=holm(secondary, gate=primary["significant"]),
                minimum_relevant_difference=analysis["minimum_relevant_difference"])


def _verify_index(folder, files):
    expected = set(files) | {"index.json", "receipt.json"}
    actual = {str(p.relative_to(folder)) for p in folder.rglob("*") if p.is_file()}
    if actual != expected:
        raise ValueError("根流文件与冻结索引不完整")
    for relative, sha in files.items():
        target = folder / relative
        if Path(relative).is_absolute() or ".." in Path(relative).parts or target.resolve() != target or file_sha256(target) != sha:
            raise PermissionError("根流索引中有越界路径或文件字节改变")


def _journals(folder, receipt):
    """对照物理尝试、已完成记录和角色费用，保留未完成尝试。"""
    books, observations = {}, {}
    expected = Counter()
    for name, summary in receipt["counts"].items():
        role, arm = name.split("/")
        if (receipt["phase"] == "knowledge") != (role != "final_downstream"):
            raise ValueError("账本角色跨越阶段封存")
        limit = RoleLedger(role, arm, started=0).limits
        rows = load(folder/name/"operations.json")
        counts = Counter()
        for index, row in enumerate(rows):
            if (row["attempt_id"] != f"attempt_{index:06d}" or row["role"] != role or row["arm"] != arm
                    or row["kind"] not in limit or type(row["completed"]) is not bool):
                raise ValueError("物理身份、角色或次数不符")
            counts[row["kind"]] += 1
            if row["completed"] and row["kind"] == "env_step" and (
                    row["native_step_delta"] != 1 or row["world_tick_delta"] != 1):
                raise ValueError("上层步和原生子步不同")
            if row["completed"] and row["kind"] in {"construct", "reset", "controlled_rebuild"}:
                resets = row.get("internal_world_resets", 0)
                if resets != (1 if receipt["backend"] == "native" else 0):
                    raise ValueError("内部 World.reset 单列计数不符")
                expected[f"internal_{row['kind']}_world_reset"] += resets
            if receipt["status"] == "sealed" and row["completed"] is not True:
                raise ValueError("完整根流含未完成物理操作")
        if dict(counts) != summary or any(counts[k] > limit[k] for k in counts):
            raise ValueError("独立物理计费与角色预算不符")
        journal, frames = folder/name/"execution.jsonl", {}
        if receipt["backend"] == "native" and (rows or journal.exists()):
            starts, finishes = {}, {}
            for line in journal.read_text().splitlines():
                op = json.loads(line)
                target = {"begin": starts, "finish": finishes, "public_observation": frames}[op["event"]]
                if op["attempt_id"] in target:
                    raise ValueError("物理日志重复")
                target[op["attempt_id"]] = op
            if set(starts) != {r["attempt_id"] for r in rows} or set(finishes) != {r["attempt_id"] for r in rows if r["completed"]}:
                raise ValueError("实际物理日志的开始或结束数量不符")
            for row in rows:
                key = row["attempt_id"]
                if any(starts[key][k] != row[k] for k in ("scene_id", "arm", "role", "kind")):
                    raise ValueError("日志重复使用物理身份")
                if row["completed"] and {k: v for k, v in finishes[key].items() if k != "event"} != row:
                    raise ValueError("完成成本不是独立物理回执")
        observations[name] = frames
        books[name] = {r["attempt_id"]: r for r in rows}
        expected.update(counts)
    return books, observations, expected


def _native_packet(folder, observation, grounder, *, facts=None):
    import numpy as np
    name = observation["rgb_file"]
    if Path(name).name != name or file_sha256(folder / name) != observation["rgb_sha256"]:
        raise ValueError("公开帧不在原始档案或 SHA 错误")
    rgb = np.load(folder/name, allow_pickle=False)
    if rgb.shape != (64, 64, 3) or rgb.dtype != np.uint8:
        raise ValueError("公开帧不是冻结 RGB64")
    facts = public_facts(observation) if facts is None else facts
    if grounder.observe(rgb)["table_nearby"] != facts["nearby"]["table"]:
        raise ValueError("RGB 工作台事实不能复算")
    return dict(rgb=rgb, **facts)


def _validate_attempt_scene(rows, scene):
    if any(row["scene_id"] != scene["scene_id"] for row in rows):
        raise ValueError("物理记录与原场景不同")
    setups = [r for r in rows if r["kind"] == "controlled_rebuild"]
    if len(setups) != 1 or setups[0].get("actual_room_sha256") != fingerprint(scene["room"]):
        raise ValueError("物理重建房间与事前清单不同")
    if (scene["partition"] in {"acquisition", "final_downstream"}
            and setups[0].get("actual_initial_sha256") != scene["initial_sha256"]):
        raise ValueError("物理初态与事前清单不同")


def _task_replay(task, scene, view, planner, rows, frames, folder, grounder, backend):
    _validate_attempt_scene(rows, scene)
    ticks = [r for r in rows if r["kind"] == "env_step"]
    if not (len(ticks) == task["spent"] == len(task["observations"]) == len(task["actions"]) <= scene["step_cap"]):
        raise ValueError("任务账本或步数包络不符")
    if (not ticks or task["step_cap"] != scene["step_cap"] or task["stage"] != scene["partition"]
            or task["actions"][0] != {"action": "noop", "reason": "public_initial_observation"}
            or task["view_sha256"] != fingerprint(view) or any(r["action"] != a["action"] for r, a in zip(ticks, task["actions"]))):
        raise ValueError("动作或冻结知识视图不能复算")
    packets = []
    for tick, obs in zip(ticks, task["observations"]):
        if backend == "native":
            packet = _native_packet(folder, frames[tick["attempt_id"]], grounder)
        else:
            packet = public_facts(obs) | {"rgb": {(x, y): val for x, y, val in obs["local_tiles"]}}
        if _packet_record(packet, backend) != obs:
            raise ValueError("公开事实或帧与执行不同")
        packets.append(packet)
    active = planning_view(view, backend, composition=scene["partition"] == "final_downstream")
    state = Navigation(tuple(scene["facing"]))
    saw_tool = saw_mining = False
    for index, (before, after) in enumerate(zip(packets, packets[1:]), 1):
        if reached(scene["partition"], scene, before):
            raise ValueError("已达目标后继续花费步数")
        action, reason = task_actions(scene["partition"], planner, before, state, scene, active)
        if task["actions"][index] != {"action": action, "reason": reason}:
            raise ValueError("公开输入未能独立重放固定规划器")
        state.advance(action)
        old, new = before["inventory"], after["inventory"]
        if old.get("wood_pickaxe", 0) == 0 and new.get("wood_pickaxe", 0) > 0:
            saw_tool = action == "make_wood_pickaxe"
        if old.get("stone", 0) == 0 and new.get("stone", 0) > 0:
            saw_mining = saw_tool and action == "do"
    success = reached(scene["partition"], scene, packets[-1])
    if (task["success"] is not success or success and scene["partition"] == "final_downstream"
            and (not saw_mining or task["actions"][-1]["action"] != "make_stone_pickaxe")):
        raise ValueError("任务得分不符，合成链必须经公开转移核验")


def _replay_tasks(folder, role, manifest, views, books, frames, backend, grounder):
    tasks = load(folder / "tasks.json")
    local = RgbLocalMaterials(grounder) if backend == "native" else lambda rgb: rgb
    planner = (DeterministicCrafterPlanner(ACTION_NAMES, scope(backend)) if role == "acquisition"
               else CompositionPlannerV1(local))
    expected = []
    for offset, scene in enumerate(manifest["scenes"]):
        shift = offset % len(GROUPS)
        expected.extend((scene, arm) for arm in GROUPS[shift:] + GROUPS[:shift])
    if len(tasks) != len(expected):
        raise ValueError("完整阶段的四臂任务数不足")
    candidates = []
    totals = {arm: Counter() for arm in GROUPS}
    initials, used = defaultdict(set), defaultdict(set)
    for task, (scene, arm) in zip(tasks, expected):
        name = book_path(role, arm)
        if task["scene_id"] != scene["scene_id"] or task["arm"] != arm or used[name].intersection(task["ledger_ids"]):
            raise ValueError("错误的配对顺序或重复任务计费")
        rows = [books[name][key] for key in task["ledger_ids"]]
        used[name].update(task["ledger_ids"])
        _task_replay(task, scene, views[arm], planner, rows, frames[name], folder/name/"frames", grounder, backend)
        initials[scene["scene_id"]].add(fingerprint(task["observations"][0]))
        totals[arm].update(dict(success=int(task["success"]), spent=task["spent"],
            deadline_charged=task["spent"] if task["success"] else scene["step_cap"]))
        if role == "acquisition" and arm in {EMPIRICAL, VERIFIED}:
            proposal = task_candidate(task, scene["target_item"], backend)
            if arm == EMPIRICAL:
                empirical_update(views[arm], proposal)
            elif proposal is not None and proposal.target == inventory("wood_sword"):
                candidates.append(proposal)
    if any(len(s) != 1 for s in initials.values()):
        raise ValueError("同一场景四臂公开初态不同")
    if any(used[name] != set(books[name]) for name in used):
        raise ValueError("存在未归属任务的物理步骤")
    return totals, candidates


def _replay_source(folder, manifest, declared, books, frames, backend, grounder):
    role = manifest["partition"]
    name = book_path(role, COMMON if role == "initialization" else VERIFIED)
    archive_path = folder / f"{role}-probe-archive.json"
    archive = load(archive_path)
    original = {s["scene_id"]: s for s in manifest["scenes"]}
    used = set()
    for entry in archive["entries"].values():
        rows, trace = entry["rows"], entry["trace"]
        _validate_attempt_scene(rows, original[entry["query"]["scene_id"]])
        for row in rows:
            key = row["attempt_id"]
            if books[name][key] != row or key in used:
                raise ValueError("探针回执重复用物理成本或来源不符")
            used.add(key)
        if backend == "native" and trace is not None:
            tick = [r["attempt_id"] for r in rows if r["kind"] == "env_step"]
            facts = [_native_packet(folder/name/"frames", frames[name][k], grounder) for k in tick]
            control, early, late = (trace[k] for k in ("control", "early", "late"))
            if [public_facts(p) for p in facts] != [control["launch"], control["finish"],
                    *[r["finish"] for r in early["rows"]], late["finish"]]:
                raise ValueError("原生公开轨迹与取证绑定不符")
            phases = [early["launch_phase"]]
            for branch in (control, late):
                phases.extend(p for cut in branch["commit"] for p in (cut["original"], cut["released"]))
            for phase in phases:
                _native_packet(folder/name/"frames", phase, grounder, facts=phase["facts"])
    if used != set(books[name]):
        raise ValueError("探针物理账本中存在未记账尝试")
    producer = producer_for(manifest)
    producer.restore_archive(archive, declared, expected_archive_sha256=file_sha256(archive_path))
    return producer, archive


def _knowledge(folder, manifest_map, books, frames, backend, grounder):
    snapshot = load(folder / "primary.json")
    if (snapshot["backend"] != backend or snapshot["root_seed"] != manifest_map[ROLES[0]]["root_seed"]
            or snapshot["knowledge_frozen"] is not True or snapshot["final_payload_accessed"] is not False
            or set(snapshot["views"]) != set(GROUPS)
            or load(folder/"access.json") != {role:fingerprint(manifest_map[role]) for role in ROLES[:3]}):
        raise ValueError("原生知识封存或角色读取记录不符")
    declared = {m["id"]: Mechanism(**m) for m in snapshot["declared"]}
    if len(declared) != len(snapshot["declared"]):
        raise ValueError("重复的原子机制声明")
    init, init_archive = _replay_source(folder, manifest_map["initialization"], list(declared.values()), books, frames, backend, grounder)
    confirm, confirm_archive = _replay_source(folder, manifest_map["confirmation"], list(declared.values()), books, frames, backend, grounder)
    earlier = KnowledgeEvolutionV2.from_dict(load(folder/"initial-core.json"), authorities=[init.authority])
    engine = KnowledgeEvolutionV2.from_dict(load(folder/"knowledge-core.json"), authorities=[init.authority, confirm.authority])
    common = k0_projection(backend, earlier)
    paths = [folder/"K0"/f"{arm}.json" for arm in GROUPS[1:]]
    if not all(file_sha256(path) == fingerprint(common) for path in paths) or snapshot["common_k0_sha256"] != fingerprint(common):
        raise ValueError("三臂的共同正确 K0 与独立错误注入未按字节配对")
    expected_claims = {key: claim for m in declared.values() for key, claim in specs(m)}
    if engine.claims != expected_claims:
        raise ValueError("快照声明与全部原生原子命题不一致")
    init_cost = sum(a["receipt"]["cost"] for a in init_archive["entries"].values())
    confirmation_cost = sum(a["receipt"]["cost"] for a in confirm_archive["entries"].values())
    if (earlier.config["budget"]-earlier.budget_remaining != init_cost
            or engine.config["budget"]-engine.budget_remaining != init_cost+confirmation_cost
            or len(earlier.to_dict()["attempts"]) != len(init_archive["entries"])
            or len(engine.to_dict()["attempts"]) != len(init_archive["entries"])+len(confirm_archive["entries"])):
        raise ValueError("原生核心一次计费不能从独立回执重放")
    views = {arm: [] if arm == GROUPS[0] else deepcopy(common) for arm in GROUPS}
    _, public_candidates = _replay_tasks(folder, "acquisition", manifest_map["acquisition"], views, books, frames, backend, grounder)
    if any(m.target == inventory("wood_sword") and m not in public_candidates for m in declared.values()):
        raise ValueError("验证臂发现候选缺少公开取得转移")
    events = load(folder/"confirmation-events.json")
    if [e["query"] for e in events] != confirm.manifest["queries"]:
        raise ValueError("确认事件丢失冻结查询或添加补采")
    attempted = {e["result"]["attempt_id"] for e in events if "result" in e}
    if attempted != set(confirm_archive["entries"]) or len(attempted) != sum("result" in e for e in events):
        raise ValueError("确认物理谱系与未决事件不符")
    init_events = load(folder/"initialization-events.json")
    if ([e["query"] for e in init_events] != init.manifest["queries"]
            or {e["result"]["attempt_id"] for e in init_events} != set(init_archive["entries"])):
        raise ValueError("共同 K0 的冻结查询未逐次产出物理回执")
    for event in engine.extension_history:
        if event["kind"] != "supersede" or event["parent_id"] != initial_error(backend).id:
            raise ValueError("非预注册阈值替换")
        child = declared[event["child_id"]]
        old = initial_error(backend)
        denied = [engine.propositions[key].status for key, claim in specs(old)
                  if claim["kind"] == "necessity" and claim["subject"] not in {c["subject"] for _,c in specs(child)}]
        if (denied != ["rejected"] or child.id not in engine.confirmed_mechanism_ids()
                or engine.lineage[child.id]["derived_from"] != old.id):
            raise ValueError("纠错缺少拒绝、派生或新确认")
    views[VERIFIED] = project_verified(common, engine, declared)
    if canonical(views) != canonical(snapshot["views"]):
        raise ValueError("独立重放的实际规划视图与主终点输入不同")
    restored = dict(core_sha256=fingerprint(engine.to_dict()), init_probe_steps=init_cost, confirmation_probe_steps=confirmation_cost,
                    supersede_count=len(engine.extension_history), confirmed=list(engine.confirmed_mechanism_ids()))
    return views, restored


def score(vault, output, *, permit, expected_permit_sha256, knowledge_seal, expected_knowledge_seal_sha256,
          final_seal, expected_final_seal_sha256):
    check_runtime()
    started = time.perf_counter()
    binding, backend = vault.binding, vault.binding["backend"]
    _preseal(knowledge_seal, expected_knowledge_seal_sha256, binding, "knowledge")
    _preseal(final_seal, expected_final_seal_sha256, binding, "final")
    if final_seal["prerequisite_sha256"] != expected_knowledge_seal_sha256:
        raise PermissionError("评分与知识封存不匹配")
    vault.check_permit(permit, expected_permit_sha256, "score", None, expected_final_seal_sha256)
    analysis = _permitted_contract()
    _, decision, plan = central()
    manifests = {}
    results, costs, shards = [], Counter(), Counter()
    grounder = None
    if backend == "native":
        from src.environments.crafter_public_grounding_v2 import CrafterPublicGrounder
        grounder = CrafterPublicGrounder(assume_legal_player_cell=True)
    for root in ROOT_SEEDS:
        if time.perf_counter()-started >= analysis["audit_wall_seconds_cap"]:
            raise RuntimeError("只读审计超过预注册预算")
        manifest_map = {role:vault.open_role(root, role, permit=permit, expected_permit_sha256=expected_permit_sha256,
                        purpose="score", shard=None, seal_sha256=expected_final_seal_sha256) for role in ROLES}
        manifests.update({(root, role): m for role,m in manifest_map.items()})
        stages = {}
        total = Counter()
        for phase, seal in (("knowledge", knowledge_seal), ("final", final_seal)):
            folder, rec, files = _own_receipt(output, phase, root, seal["roots"][str(root)])
            if (rec["backend"] != backend or rec["binding_sha256"] != fingerprint(binding) or rec["parameter_updates"] != 0
                    or rec["permit_sha256"] != fingerprint(ticket(binding, phase, rec["shard"], rec["prerequisite_sha256"]))):
                raise PermissionError("根流运行回执与阶段权限不符")
            _verify_index(folder, files)
            book, frames, count = _journals(folder, rec)
            total.update(count)
            stages[phase] = (folder, rec, book, frames)
        kfolder, first, kbook, kframes = stages["knowledge"]
        ffolder, last, fbook, fframes = stages["final"]
        limits = decision["budget"]
        if (total["env_step"] > limits["env_steps_per_root"] or total["reset"] > limits["explicit_resets_per_root"]
                or total["probe"] > limits["probe_pairs_per_root"] or total["clone"] > 2860):
            raise ValueError("实际根流成本超过中央裁决")
        if last["prerequisite_sha256"] != expected_knowledge_seal_sha256:
            raise PermissionError("终局使用其他知识封存")
        if first["status"] == "sealed" and last["status"] == "blocked_by_knowledge_fault":
            raise ValueError("终局封存错误标记根流故障")
        if first["status"] == "technical_fault" and (last["status"] != "blocked_by_knowledge_fault" or fbook):
            raise PermissionError("技术故障根流访问了终局")
        arms = {arm:{} for arm in GROUPS}
        restored = None
        if first["status"] == "sealed":
            views, restored = _knowledge(kfolder, manifest_map, kbook, kframes, backend, grounder)
            for arm in GROUPS:
                quality = content_score(views[arm], backend)
                arms[arm].update(active_correct_slots_over_3=[quality["numerator"], 3], content=quality,
                                 knowledge_descriptives=_descriptive_view(views[arm], quality))
            if last["status"] == "sealed":
                access = load(ffolder/"access.json")
                if access != {"final_downstream":fingerprint(manifest_map["final_downstream"]),
                              "primary_sha256":file_sha256(kfolder/"primary.json")}:
                    raise PermissionError("终局与当前主终点快照不同")
                final, _ = _replay_tasks(ffolder, "final_downstream", manifest_map["final_downstream"], views, fbook, fframes, backend, grounder)
                for arm, count in final.items():
                    arms[arm].update(final_success_over_15=[count["success"],15],
                        deadline_charged_steps_over_195=[count["deadline_charged"],195], final_task_cost=dict(count))
        costs.update(total)
        shards[first["shard"]] += 1
        results.append(dict(root_seed=root, shard=first["shard"], arms=arms, knowledge_status=first["status"],
            final_status=last["status"], faults=[r["fault"] for r in (first,last) if r["fault"] is not None],
            actual_cost_counts=dict(total), native_core_replay=restored))
    geometry = check_geometry(manifests, plan, backend, development_exclusions(vault.prepared["development_exclusions"]))
    limits = decision["budget"]
    if (costs["env_step"] > limits["env_steps_total"] or costs["reset"] > limits["explicit_resets_total"]
            or costs["probe"] > limits["probe_pairs_total"] or costs["clone"] > limits["clone_cap_total"]
            or [shards[k] for k in range(4)] != limits["four_shard_root_counts"]):
        raise ValueError("全局费用或分片超出冻结裁决")
    if time.perf_counter()-started > analysis["audit_wall_seconds_cap"]:
        raise RuntimeError("只读审计完成时已超预注册壁钟")
    return dict(status="audited", backend=backend, observed_roots=len(results), shard_counts=[shards[k] for k in range(4)],
                total_cost_counts=dict(costs), roots=results, analysis=analyse(results, analysis),
                geometric_preflight_replay_sha256=fingerprint(geometry), execution_binding_sha256=fingerprint(binding),
                model_or_api_budget=0, parameter_updates=0, audit_wall_seconds=time.perf_counter()-started)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifests", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--closure", type=Path, required=True)
    parser.add_argument("--binding", type=Path, required=True)
    parser.add_argument("--expected-binding-sha256", required=True)
    parser.add_argument("--permit", type=Path, required=True)
    parser.add_argument("--expected-permit-sha256", required=True)
    parser.add_argument("--knowledge-seal-sha256", required=True)
    parser.add_argument("--final-seal-sha256", required=True)
    args = parser.parse_args()
    if args.report.resolve().is_relative_to(args.input.resolve()) or args.report.resolve().is_relative_to(args.manifests.resolve()):
        parser.error("审计报告在封存原始目录之外保存")
    vault = RoleVault(args.manifests, binding=load(args.binding), expected_binding_sha256=args.expected_binding_sha256,
                      prepared=load(args.closure))
    result = score(vault, args.input, permit=load(args.permit), expected_permit_sha256=args.expected_permit_sha256,
        knowledge_seal=load(args.input/"knowledge-seal.json"), expected_knowledge_seal_sha256=args.knowledge_seal_sha256,
        final_seal=load(args.input/"final-seal.json"), expected_final_seal_sha256=args.final_seal_sha256)
    write_new(args.report, result)
    print(file_sha256(args.report))


if __name__ == "__main__":
    main()
