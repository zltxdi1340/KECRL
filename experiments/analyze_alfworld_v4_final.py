"""Audit sealed ALFWorld v4 receipts and export five-seed paper statistics.

This entry point never constructs an environment or loads a policy for inference.
"""
from collections import Counter
import csv
from hashlib import sha256
from io import StringIO
import json
from math import isclose
import os
from pathlib import Path
from subprocess import check_output

from experiments.analyze_alfworld_v38_final import (
    SCOPES, description, holm, knowledge_states, paired_statistics, require,
)
from experiments.alfworld_kecrl_v1_evaluator import summarize
from experiments.alfworld_kecrl_v3_production import local_path
from experiments.alfworld_kecrl_v3_scorer import validate_final
from experiments.alfworld_kecrl_v4_acceptance import parent_inputs
from experiments.alfworld_kecrl_v4_custody import (
    OUTPUT, check_prepared, cpu_only, matrix, preparation_barrier, readonly, release, scope, sha, verify_stage2,
)
from experiments.alfworld_kecrl_v4_driver import CONFIG
from src.environments.alfworld_kecrl_adapter_v1 import COUNTERS, ROLES


FREEZE_SHA = "63a74d5f0b6c2594e80e1b316c4c4e3517fecdcfd35cba52c2c1410c7a0c2924"
BINDING = "configs/alfworld_kecrl_v4_stage1_binding.json"
BINDING_SHA = "7d1e81c246db15aad6356989c1389d594968866139ab7f05f93fa6db4fb8bd4f"
AUTHORIZATION_COMMIT = "47433bb702a883b34f3a9b14c6b4974c965a0f01"
STAGE1_SHA = "a80a99aa7ec5d261e3630bb5d27f89905113062c7a7bf2694bb4ecaced6007dd"
STAGE1_AUDIT = Path("docs/evidence/alfworld-v4-stage1-audit-2026-12-14.json")
STAGE1_AUDIT_SHA = "271583e026559953b9671e57099c03f0938b90046bb7d3c123cbe9db565b551d"
FINAL_SHA = "cdcc9cdf79bdfc2f9b99629f246f83d73af5ec3137ed391bf125af01b19148c4"
PERMIT = Path("configs/alfworld_kecrl_v4_stage2_permit.json")
PERMIT_SHA = "e8572cb39af781a8f943077d8049b4393d7ce31a3c1c0fd3d364179514f72bb3"
STAGE2_SHA = "1c9299df2a88fecf7ae070bff0bdb76abba9c032415ce610711d37e826d9a072"
METHODS = ("Static", "K-only", "S-only", "Full", "STRIPS-RL", "MTSGI", "Causal HRL", "Unverified-Rule-Update")
NOISE = (0, .05, .10, .20)
VIEWS = ("trivalent", "closed_world")
DIAGNOSTICS = ("unavailable", "pre_guard", "hold_unverified", "truncation")
SUMMARY = Path("docs/evidence/alfworld-v4-final-summary-2026-12-14.json")
PLOT = Path("docs/evidence/alfworld-v4-fp-robustness-2026-12-14.csv")
TABLES = Path("paper/alfworld-v4-final-tables.tex")


def channels(counts):
    return {k: counts[k] for k in COUNTERS}


def checked_seal(path, pin):
    require(path.stat().st_mode & 0o777 == 0o444, f"expected 0444 seal: {path}")
    return readonly(path, pin)


def read_ep(events):
    episodes = []
    for offset, row in enumerate(events):
        kind = row["event"]
        if kind == "reset":
            require(not episodes or episodes[-1][2] is not None, "previous episode without score")
            require((row["role"], row["kind"]) == ("final_test", "reuse"), "terminal role leak")
            episodes.append((offset, [row], None))
        else:
            require(bool(episodes), "event before reset")
            key, steps, score = episodes[-1]
            require(row["episode"] == key and score is None, "noncontiguous terminal episode")
            if kind == "step":
                steps.append(row)
            else:
                require(kind == "score", "unknown terminal event")
                episodes[-1] = key, steps, row
    require(all(score is not None for _, _, score in episodes), "missing episode result")
    return episodes


def audit_executions(steps, modules):
    counts = Counter()
    for offset, step in enumerate(steps):
        receipt = step.get("v4_execution")
        require(receipt is not None, "primitive action without a qualified Module receipt")
        label = receipt["contract"]
        require(label in modules and receipt["pre_verified"] is True, "action bypassed its active qualified Module")
        operation = label.split("/", 1)[0]
        require(receipt["action"].split()[0] == operation, "primitive action differs from qualified operation")
        require(type(step["reward"]) is int and step["reward"] in (0, 1) and
                type(step["terminated"]) is bool and type(step["truncated"]) is bool and
                receipt["reward"] == step["reward"] and receipt["terminated"] is step["terminated"] and
                any(receipt["target"] is v for v in (True, False, None)), "invalid native action evidence")
        hold, expected, actual = (receipt[key] for key in ("hold", "expected_hold", "actual_hold"))
        require(len(hold) == len(expected) == len(actual) and
                all(len(atom) == 3 and type(atom[2]) is bool and atom[2] is e and
                    any(a is v for v in (True, False, None))
                    for atom, e, a in zip(hold, expected, actual, strict=True)), "malformed post-action p_hold")
        failed_hold = actual != expected
        if step["terminated"] or step["truncated"] or failed_hold:
            require(offset == len(steps) - 1, "action after native stop or p_hold failure")
        counts["checked_actions"] += 1
        counts["actions_with_nonempty_p_hold"] += bool(hold)
        counts["p_hold_literals_checked"] += len(hold)
        counts["hold_unverified"] += failed_hold
        counts["truncation"] += step["truncated"]
    require(len(steps) <= 60, "episode exceeded 60 actions")
    return counts


def audit_score(result, train, manifest):
    require(result["cell"] == train["cell"], "terminal score belongs to another cell")
    snapshots = {view["slot"]: view["modules"] for view in train["snapshots"]}
    final_modules = train["snapshots"][-1]["modules"]
    expected = [(task, case, phase, row["game"]) for task, rows in manifest.items()
                for phase in ("online", "final") for case, row in enumerate(rows)]
    episodes = read_ep(result["journal"])
    require(len(episodes) == len(result["scores"]) == len(expected) == 120, "invalid terminal episode envelope")
    scored, coverage = Counter(), Counter()
    diagnostics = {phase: Counter() for phase in ("online", "final")}
    outcomes = {phase: Counter() for phase in diagnostics}
    summary_rows = []
    by_case = {}
    for (_, episode, receipt), score, (task, case, phase, game) in zip(episodes, result["scores"], expected, strict=True):
        reset, steps = episode[0], episode[1:]
        join = {"task": task, "case": case, "phase": phase, "outcome": score["outcome"], "steps": len(steps)}
        require(all(receipt[k] == score[k] == v for k, v in join.items()) and reset["game"] == game and
                reset["key"] == f"{task}:{case}" and score["outcome"] in ("success", "failure", "unavailable"),
                "terminal journal/score/manifest pairing mismatch")
        checked = audit_executions(steps, snapshots[task] if phase == "online" else final_modules)
        last = steps[-1]["v4_execution"] if steps else {}
        success = (bool(last) and last["terminated"] and last["reward"] == 1 and
                   last["target"] is True and checked["hold_unverified"] == 0)
        outcome = score["outcome"]
        require((outcome == "success") == success, "invalid native success receipt")
        if checked["hold_unverified"] or checked["truncation"] or (last and last["terminated"] and not success):
            require(outcome == "failure", "native or p_hold failure mislabeled")
        raw = score["diagnostic"]
        require(all(type(v) is int and v >= 0 for v in raw.values()) and
                raw.get("hold_unverified", 0) == checked["hold_unverified"], "diagnostic count differs from p_hold receipt")
        diagnostics[phase].update(checked)
        diagnostics[phase]["pre_guard"] += raw.get("pre_guard", 0)
        diagnostics[phase]["unavailable"] += outcome == "unavailable"
        outcomes[phase][outcome] += 1
        scored[phase] += success
        coverage[phase] += bool(steps)
        by_case[task, case, phase] = outcome
        summary_rows.append(("final_test", game, task, phase, outcome))
    terminal_steps = sum(row["steps"] for row in result["scores"])
    require(terminal_steps <= 7200 and result["final_ledger"] ==
            dict(total=terminal_steps, limit=7200, steps={k: terminal_steps if k == "reuse" else 0 for k in COUNTERS},
                 resets={k: 120 if k == "final_test" else 0 for k in ROLES}),
            "terminal exit ledger mismatch")
    physical = {k: train["native"]["steps"][k] + (terminal_steps if k == "reuse" else 0) for k in COUNTERS}
    charged = {k: physical[k] + train["common_preparation"]["steps"][k] for k in COUNTERS}
    owners = {r["game"] for r in train["journal"] if r["event"] == "reset" and r["kind"] == "training"}
    lost = sum(outcome == "success" and by_case[task, case, "final"] != "success"
               for (task, case, phase), outcome in by_case.items() if phase == "online")
    metrics = summarize(summary_rows, {"total": sum(charged.values()), "steps": charged}, owners, final_modules)
    require(result["metrics"] == dict(metrics, paired_success_lost=lost, final_outcomes=dict(outcomes["final"])),
            "final published metrics differ from independent projection")
    return {
        "terminal_steps": terminal_steps, "charged": charged, "direct_physical": physical,
        "final_success_count": scored["final"], "online_success_count": scored["online"],
        "final_success": scored["final"] / 60, "online_success": scored["online"] / 60,
        "forgetting": (scored["online"] - scored["final"]) / 60, "paired_success_lost": lost,
        "registered_modules": len(final_modules), "qualification_candidates": len(train["admissions"]),
        "qualification_rate": len(final_modules) / len(train["admissions"]) if train["admissions"] else None,
        "final_reuse_coverage": coverage["final"] / 60,
        "outcomes": {phase: dict(rows) for phase, rows in outcomes.items()},
        "diagnostics": {phase: dict(rows) for phase, rows in diagnostics.items()},
        "knowledge": knowledge_states({
            "bank_status": train["bank_status"], "surface_snapshots": [train["surface_status"]],
        }),
        "active_rule_scopes": train["snapshots"][-1]["known"],
    }


def preparation(root, freeze, identity):
    pins = preparation_barrier(root, freeze["seeds"], identity)
    prepared = {}
    physical = Counter()
    for seed in freeze["seeds"]:
        payload = checked_seal(root / "prepared" / f"{seed}.json", pins[str(seed)])
        check_prepared(payload, seed, identity, freeze["prepared_seeds_science_sha256"][str(seed)])
        steps, resets = Counter(), Counter()
        for row in payload["records"]:
            channel = {"development": "training", "qualification": "qualification"}[row["role"]]
            tally = row["ledger"]
            require(set(tally["steps"]) == set(COUNTERS) and set(tally["resets"]) == set(ROLES) and
                    tally["total"] == tally["steps"][channel] == sum(tally["steps"].values()) <= tally["limit"] and
                    not tally["resets"]["final_test"], "invalid shared preparation counter")
            steps.update(tally["steps"])
            resets.update(tally["resets"])
        prepared[seed] = dict(total=sum(steps.values()), steps=channels(steps), resets=dict(resets))
        physical.update(steps)
    return prepared, channels(physical)


def train_ledger(train, shared):
    require(train["common_preparation"] == shared, "stage1 shared preparation changed")
    steps, resets, channel = Counter(), Counter(), {}
    for offset, row in enumerate(train["journal"]):
        if row["event"] == "reset":
            require(row["role"] != "final_test" and row["kind"] in ROLES[row["role"]] and
                    row["game"].startswith("train/"), "stage1 terminal or cross-role reset")
            channel[offset] = row["kind"]
            resets[row["role"]] += 1
        elif row["event"] == "step":
            steps[channel[row["episode"]]] += 1
        else:
            require(row["event"] == "score" and channel[row["episode"]] == "reuse", "unknown stage1 journal row")
    ledger = train["native"]
    require(ledger["steps"] == channels(steps) and ledger["resets"] == {r: resets[r] for r in ROLES} and
            ledger["total"] == sum(steps.values()) <= ledger["limit"] == 40800 - shared["total"], "stage1 counter drift")


def audit():
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "hide CUDA before the audit")
    cpu_only(1)
    freeze = release(FREEZE_SHA, BINDING, BINDING_SHA)
    committed = check_output(["git", "show", f"{AUTHORIZATION_COMMIT}:{BINDING}"])
    require(sha256(committed).hexdigest() == BINDING_SHA, "Stage 1 authorization commit disagrees")
    upstream_id = scope(FREEZE_SHA, BINDING_SHA)
    protocol, _ = parent_inputs(json.loads(CONFIG.read_bytes()))
    keys = matrix(json.loads(CONFIG.read_bytes()), protocol["seeds"])
    require(keys == freeze["cells"], "frozen cell order changed")
    root = OUTPUT
    stage1, manifest_path, manifest_sha = verify_stage2(root, upstream_id, keys, STAGE1_SHA, PERMIT, PERMIT_SHA)
    require(manifest_sha == FINAL_SHA, "manifest does not match the independent authorization")
    manifest = checked_seal(manifest_path, FINAL_SHA)
    validate_final(protocol, manifest)
    corpus = Path(protocol["corpus"]["root"])
    hashes = {}
    for groups in manifest.values():
        for rows in groups.values():
            for row in rows:
                game = row["game"]
                if game not in hashes:
                    hashes[game] = sha(local_path(corpus / game, (corpus / "valid_unseen",)))
                require(hashes[game] == row["sha256"], "custodian terminal game pin changed")
    stage1_audit = checked_seal(STAGE1_AUDIT, STAGE1_AUDIT_SHA)
    require(stage1_audit["status"] == "passed" and stage1_audit["pins"]["stage1_seal_sha256"] == STAGE1_SHA and
            stage1_audit["identity"] == upstream_id and stage1_audit["stage1_final_test_resets"] == 0,
            "independent Stage 1 audit mismatch")
    stage2 = checked_seal(root / "stage2-seal.json", STAGE2_SHA)
    identity = dict(upstream_id, stage1_seal_sha256=STAGE1_SHA, permit_sha256=PERMIT_SHA, manifest_sha256=FINAL_SHA)
    n = stage2["num_shards"]
    require(n == stage1["num_shards"] == 20 and stage2["identity"] == identity and
            stage2["schema"] == "alfworld-v4-stage2-seal" and stage2["stage1_seal_sha256"] == STAGE1_SHA and
            set(stage2["cells"]) == set(stage1["cells"]) == set(keys), "invalid global seal topology")
    for area in (root / "score", root / "scratch" / "score"):
        require({p.name for p in area.iterdir() if p.is_dir()} == set(keys), "missing or extra terminal cell")
    require({p.name for p in (root / "score").iterdir() if p.is_file()} ==
            {f"shard-{n}-{k}.json" for k in range(n)}, "unexpected terminal shard marker")
    prepared, preparation_steps = preparation(root, freeze, upstream_id)
    clock_path = root / "wall-clock.json"
    clock = json.loads(clock_path.read_bytes())
    require(set(clock) == {f"{stage}:{key}" for stage in ("train", "score") for key in keys}, "invalid watchdog coverage")

    shards, cells = {}, {}
    starts, ends = [], []
    for k in range(n):
        path = root / "score" / f"shard-{n}-{k}.json"
        pin = sha(path)
        shard = checked_seal(path, pin)
        assigned = keys[k::n]
        require(shard["identity"] == identity and shard["exit_code"] == 0 and shard["assigned"] == assigned and
                set(shard["cells"]) == set(assigned) and shard["ended"] >= shard["started"], "invalid terminal shard")
        starts.append(shard["started"])
        ends.append(shard["ended"])
        shards[str(k)] = {"sha256": pin, "cell_count": len(assigned)}
        for key in assigned:
            train_ref = stage1["cells"][key]
            ref = stage2["cells"][key]
            require(shard["cells"][key] == ref and key not in cells and
                    stage1_audit["cells"][key]["seal_sha256"] == train_ref["sha256"], f"shard provenance: {key}")
            train = checked_seal(root / "train" / key / "seal.json", train_ref["sha256"])
            area = root / "score" / key
            require({p.name for p in area.iterdir()} == {"cell.lock", "final-evaluation-started.json", "seal.json"},
                    f"single-shot terminal marker: {key}")
            launch_path = area / "final-evaluation-started.json"
            launch_pin = sha(launch_path)
            launch = checked_seal(launch_path, launch_pin)
            require(launch == dict(stage="score", cell=key, identity=identity, max_seconds=4800 - train_ref["seconds"]),
                    f"terminal launch identity: {key}")
            score = checked_seal(area / "seal.json", ref["sha256"])
            scientific = root / "scratch" / "score" / key / "scientific.json"
            science_pin = sha(scientific)
            require(checked_seal(scientific, science_pin) == score["payload"], f"isolated payload drift: {key}")
            require(score["identity"] == identity and score["stage"] == "score" and score["seconds"] == ref["seconds"]
                    and train["identity"] == upstream_id and train["stage"] == "train" and
                    train["payload"]["cell"] == key and train["seconds"] == train_ref["seconds"] and
                    0 <= clock[f"train:{key}"] <= train["seconds"] and 0 <= clock[f"score:{key}"] <= score["seconds"] and
                    train["seconds"] + score["seconds"] <= 4800, f"elapsed budget: {key}")
            source = train["payload"]
            train_ledger(source, prepared[source["seed"]])
            results = audit_score(score["payload"], source, manifest[str(source["seed"])])
            require(sum(results["charged"].values()) <= 48000, f"combined step budget exceeded: {key}")
            cells[key] = dict(results, method=source["method"], seed=source["seed"], order=source["order"],
                              fp_rate=source["fp_rate"], detector=source["detector"], train_sha256=train_ref["sha256"],
                              score_sha256=ref["sha256"], launch_sha256=launch_pin, scratch_sha256=science_pin,
                              seconds_stage1=train["seconds"], seconds_stage2=score["seconds"])

    elapsed = sum(row["seconds_stage1"] + row["seconds_stage2"] for row in cells.values())
    require(isclose(elapsed, stage2["matrix_elapsed_sum_seconds"], abs_tol=1e-8)
            and isclose(max(ends) - min(starts), stage2["concurrent_span_seconds"], abs_tol=1e-8)
            and sum(clock.values()) <= elapsed <= 576000, "matrix wall-clock ledger mismatch")
    charged = Counter()
    physical = Counter(preparation_steps)
    outcomes = Counter()
    diagnostics = Counter()
    for row in cells.values():
        charged.update(row["charged"])
        physical.update(row["direct_physical"])
        for phase in ("online", "final"):
            outcomes.update(row["outcomes"][phase])
            diagnostics.update(row["diagnostics"][phase])
    terminal_steps = sum(row["terminal_steps"] for row in cells.values())
    require(len(cells) == 115 and sum(outcomes.values()) == 13800 and diagnostics["checked_actions"] == terminal_steps
            and sum(physical.values()) == stage1_audit["steps"]["physical_total_steps"] + terminal_steps
            and sum(charged.values()) == stage1_audit["steps"]["charged_total_steps"] + terminal_steps
            and sum(charged.values()) <= 5520000, "combined experiment total")
    return {
        "schema": "alfworld-v4-formal-final-summary", "status": "passed", "cells": cells, "shards": shards,
        "seeds": protocol["seeds"], "terminal_manifest_unique_games": len(hashes), "scoring_episodes": 13800,
        "scoring_outcomes": dict(outcomes), "scoring_diagnostics": dict(diagnostics), "primitive_fallback_steps": 0,
        "physical": channels(physical), "charged": channels(charged), "shared_preparation_physical": preparation_steps,
        "terminal_steps": terminal_steps, "max_charged_cell_steps": max(sum(row["charged"].values()) for row in cells.values()),
        "elapsed_seconds": {"matrix_sum_both_stages": stage2["matrix_elapsed_sum_seconds"],
                            "stage1_concurrent_span": stage1["concurrent_span_seconds"],
                            "stage2_concurrent_span": stage2["concurrent_span_seconds"],
                            "max_combined_cell": max(row["seconds_stage1"] + row["seconds_stage2"] for row in cells.values())},
        "runtime": {"device": "cpu", "shards": n, "worker_threads": 1, "cuda_visible_devices": "",
                    "elapsed_definition": "per-cell wall times include contention; concurrent span is per stage"},
        "pins": {"freeze_sha256": FREEZE_SHA, "stage1_binding_sha256": BINDING_SHA, "stage1_binding_path": BINDING,
                 "authorization_commit": AUTHORIZATION_COMMIT, "stage1_seal_sha256": STAGE1_SHA,
                 "stage1_audit_sha256": STAGE1_AUDIT_SHA, "stage2_seal_sha256": STAGE2_SHA,
                 "stage2_permit_sha256": PERMIT_SHA, "final_manifest_sha256": FINAL_SHA, "wall_clock_sha256": sha(clock_path)},
    }

REPORT = Path("docs/alfworld-v4-formal-final-results-2026-12-14.md")


def paired_success(left, right):
    differences = [a["final_success_count"] - b["final_success_count"] for a, b in zip(left, right, strict=True)]
    result = paired_statistics(differences)
    for key in ("per_seed", "ci95"):
        result[key] = [v * 100 / 60 for v in result[key]]
    result["mean"] *= 100 / 60
    return result


def statistics(audited):
    cells, seeds = audited["cells"], audited["seeds"]

    def rows(method, order="default", fp=0, view="trivalent"):
        return [cells[f"{method}:{seed}:{order}:{fp:g}:{view}"] for seed in seeds]

    main, order = {}, {}
    normal = {method: rows(method) for method in METHODS}
    fields = ("final_success", "online_success", "forgetting", "registered_modules", "qualification_candidates",
              "qualification_rate", "final_reuse_coverage", "paired_success_lost")
    for method, group in normal.items():
        main[method] = {field: description([row[field] for row in group]) for field in fields}
        for cost in ("charged", "direct_physical"):
            main[method][cost] = {key: description([row[cost][key] for row in group]) for key in COUNTERS}
            main[method][cost]["total"] = description([sum(row[cost].values()) for row in group])
        main[method]["knowledge"] = {}
        for target in SCOPES:
            states = [row["knowledge"][target] for row in group if row["knowledge"][target]["v2_bank"]]
            main[method]["knowledge"][target] = {
                "verified_correction": description([int(row["corrected"]) for row in states]),
                "prior": dict(Counter(row["prior"] for row in states)),
                "replacement": dict(Counter(row["replacement"] for row in states)),
                "active_in_planner": description([int(target in row["active_rule_scopes"]) for row in group]),
            }
        reverse = rows(method, order="reverse")
        order[method] = {"default": main[method]["final_success"],
                         "reverse": description([row["final_success"] for row in reverse]),
                         "reverse_minus_default": description([(a["final_success_count"] - b["final_success_count"]) / 60
                                                               for a, b in zip(reverse, group, strict=True)])}
    contrasts = {method: paired_success(normal["Full"], group) for method, group in normal.items() if method != "Full"}
    for name, p in holm({method: row["p_exact"] for method, row in contrasts.items()}).items():
        contrasts[name]["p_holm"] = p

    subsidiary = {}
    for category, pairs in (
        ("skill", (("Full", "K-only"), ("S-only", "Static"))),
        ("knowledge", (("Full", "S-only"), ("K-only", "Static"))),
    ):
        subsidiary[category] = {}
        for left, right in pairs:
            a, b = normal[left], normal[right]
            effect = paired_success(a, b)
            effect["mean_nonnegative"] = effect["mean"] >= 0
            effect["all_seed_nonnegative"] = all(x >= 0 for x in effect["per_seed"])
            effect["paired_charged_step_difference"] = description([sum(x["charged"].values()) - sum(y["charged"].values())
                                                                   for x, y in zip(a, b, strict=True)])
            subsidiary[category][f"{left} - {right}"] = effect

    robustness, plot = {}, []
    for rate in NOISE:
        views = {view: rows("Full", fp=rate, view=view) for view in VIEWS}
        paired = [a["final_success_count"] - b["final_success_count"]
                  for a, b in zip(*(views[view] for view in VIEWS), strict=True)]
        robustness[f"{rate:g}"] = {
            "trivalent_minus_closed_world": description([v / 60 for v in paired]),
            "views": {view: {"final_success": description([row["final_success"] for row in group]),
                             "diagnostics": {key: description([row["diagnostics"]["final"].get(key, 0) for row in group])
                                             for key in DIAGNOSTICS}}
                      for view, group in views.items()},
        }
        for i, seed in enumerate(seeds):
            line = {"fp_rate": rate, "seed": seed, "paired_delta_pp": paired[i] * 100 / 60}
            for view, group in views.items():
                line[f"{view}_success_count"] = group[i]["final_success_count"]
                line[f"{view}_success_pct"] = group[i]["final_success"] * 100
                for key in DIAGNOSTICS:
                    line[f"{view}_{key}"] = group[i]["diagnostics"]["final"].get(key, 0)
            plot.append(line)
    return dict(stage_a=main, paired=contrasts, supplementary=subsidiary, reverse_order=order,
                fp_robustness=robustness), plot


def ms(row, scale=1):
    if row["mean"] is None:
        return "—"
    spread = f'{row["sd"] * scale:.2f}' if row["sd"] is not None else "—"
    return f'{row["mean"] * scale:.2f} ± {spread}'


def effect_columns(row):
    return [f'{row["mean"]:+.2f}', f'[{row["ci95"][0]:+.2f}, {row["ci95"][1]:+.2f}]', f'{row["p_exact"]:.4f}']


def table_data(stats):
    main = stats["stage_a"]
    yield "Stage A 主表", ("方法", "终局成功 (%)", "在线成功 (%)", "遗忘 (pp)", "注册数", "资格通过 (%)", "终局复用覆盖 (%)"), [
        [name, *(ms(row[field], scale) for field, scale in
                 (("final_success", 100), ("online_success", 100), ("forgetting", 100), ("registered_modules", 1),
                  ("qualification_rate", 100), ("final_reuse_coverage", 100)))]
        for name, row in main.items()
    ]
    yield "Stage A 交互成本（协议计费）", ("方法", "Probe", "Training", "Qualification", "Reuse", "总步数"), [
        [name, *(ms(row["charged"][key]) for key in (*COUNTERS, "total"))] for name, row in main.items()
    ]
    yield "Stage A 知识纠错", ("方法", *SCOPES), [
        [name, *(ms(row["knowledge"][key]["verified_correction"], 100) for key in SCOPES)] for name, row in main.items()
    ]
    yield "Full 对其余七臂的配对检验", ("对照", "均差 (pp)", "95% CI (pp)", "精确 p", "Holm p"), [
        [name, *effect_columns(row), f'{row["p_holm"]:.4f}'] for name, row in stats["paired"].items()
    ]
    yield "同知识开关下的技能检查与知识收益", ("配对", "均差 (pp)", "95% CI (pp)", "精确 p", "协议步数差"), [
        [name, *effect_columns(row), ms(row["paired_charged_step_difference"])]
        for group in stats["supplementary"].values() for name, row in group.items()
    ]
    yield "Stage B 逆序稳健性", ("方法", "默认 (%)", "逆序 (%)", "逆序 − 默认 (pp)"), [
        [name, *(ms(row[k], 100) for k in ("default", "reverse", "reverse_minus_default"))]
        for name, row in stats["reverse_order"].items()
    ]
    yield "Stage B 检测器 FP 噪声", ("FP", "三值成功 (%)", "二值成功 (%)", "三值 − 二值 (pp)"), [
        [f"{100 * float(rate):.0f}%", *(ms(row["views"][view]["final_success"], 100) for view in VIEWS),
         ms(row["trivalent_minus_closed_world"], 100)] for rate, row in stats["fp_robustness"].items()
    ]
    yield "Stage B 终局诊断", ("FP", "视图", "Unavailable（局）", "Pre-guard（次）", "p_hold 未验证（次）", "Truncation（局）"), [
        [f"{100 * float(rate):.0f}%", view, *(ms(row["views"][view]["diagnostics"][key]) for key in DIAGNOSTICS)]
        for rate, row in stats["fp_robustness"].items() for view in VIEWS
    ]


def latex(tables):
    headers = [
        ("Method", "Final (\\%)", "Online (\\%)", "Forgetting (pp)", "Modules", "Qualification (\\%)", "Reuse (\\%)"),
        ("Method", "Probe", "Training", "Qualification", "Reuse", "Total"),
        ("Method", *SCOPES),
        ("Comparator", "Gain (pp)", "95\\% CI", "Exact $p$", "Holm $p$"),
        ("Contrast", "Gain (pp)", "95\\% CI", "Exact $p$", "Charged step delta"),
        ("Method", "Default (\\%)", "Reverse (\\%)", "Reverse minus default (pp)"),
        ("FP", "Trivalent (\\%)", "Binary (\\%)", "Paired delta (pp)"),
        ("FP", "View", "Unavailable", "Pre-guard", "Unverified hold", "Truncated"),
    ]
    names = ("main", "cost", "knowledge", "paired", "mechanisms", "reverse", "fp", "fp_diagnostics")

    def escape(value):
        return (value.replace("%", r"\%").replace("_", r"\_").replace("±", r"\(\pm\)")
                     .replace("−", "-").replace("—", "--"))

    output = ["% ALFWorld v4 formal results. Requires booktabs."]
    for name, (_, _, rows), header in zip(names, tables, headers, strict=True):
        output.extend(["", f"% {name}", r"\begin{tabular}{" + "l" + "r" * (len(header) - 1) + "}",
                       r"\toprule", " & ".join(header) + r" \\", r"\midrule"])
        output.extend(" & ".join(map(escape, row)) + r" \\" for row in rows)
        output.extend([r"\bottomrule", r"\end{tabular}"])
    return "\n".join(output) + "\n"


def report(audit, stats, tables):
    scores = list(audit["cells"].values())
    successes = {name: sum(cell[f"{name}_success_count"] for cell in scores) for name in ("online", "final")}
    physical, charged = sum(audit["physical"].values()), sum(audit["charged"].values())
    full = stats["stage_a"]["Full"]
    skill = stats["supplementary"]["skill"]
    knowledge = stats["supplementary"]["knowledge"]
    rejects = sum(row["p_holm"] < .05 for row in stats["paired"].values())
    diag = audit["scoring_diagnostics"]
    times = audit["elapsed_seconds"]
    lines = [
        "# ALFWorld v4 正式终局结果（2026-12-14）", "",
        f"**独立终审通过，115/115 格、13,800 局。** 全矩阵在线快照成功 {successes['online']:,}/6,900，"
        f"终局快照成功 {successes['final']:,}/6,900。Stage A 的 Full 终局成功率 {ms(full['final_success'],100)}%，"
        f"七项主对比 Holm 校正后显著项为 {rejects}/7。明细及输入哈希见"
        " [机器摘要](evidence/alfworld-v4-final-summary-2026-12-14.json)。", "",
        f"保持技能开关相同，知识演化的观察净增分别为 "
        f"{knowledge['K-only - Static']['mean']:+.2f} 和 {knowledge['Full - S-only']['mean']:+.2f} 个百分点。"
        f"保持知识开关相同，技能演化的观察净增分别为 "
        f"{skill['S-only - Static']['mean']:+.2f} 和 {skill['Full - K-only']['mean']:+.2f} 个百分点。"
        "两项技能对照的终局成功和计费步数逐种子持平。", "",
        "## 审计、预算与计时", "",
        "按冻结矩阵复算 20 份分片回执、115 份单次启动标记、逐格封存及沙箱输出 SHA。"
        "120 局/格按 12 槽、每槽 5 局、两种快照配对，均匹配密封清单。"
        f"全部 {audit['terminal_steps']:,} 个终局动作均有当前快照合格 Module 的原生执行回执，原语回退 0。"
        f"{diag['actions_with_nonempty_p_hold']:,} 步的 p_hold 非空，共核对 {diag['p_hold_literals_checked']:,} 条执行后字面，"
        f"未验证 {diag['hold_unverified']:,} 次。p_hold 核查来自执行时封存的公开检测回执。", "",
        "| 成本口径 | Probe | Training | Qualification | Reuse | 合计 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
        "| 实际物理交互 | " + " | ".join(f"{audit['physical'][k]:,}" for k in COUNTERS) + f" | {physical:,} |",
        "| 协议计费 | " + " | ".join(f"{audit['charged'][k]:,}" for k in COUNTERS) + f" | {charged:,} |", "",
        f"实际物理交互含一次性五种子准备，共 {sum(audit['shared_preparation_physical'].values()):,} 步，协议将该准备按格全额计入。"
        f"Stage 2 新增 {audit['terminal_steps']:,} 步，全部记入 reuse。"
        f"最大单格合计 {audit['max_charged_cell_steps']:,}/48,000 步、{times['max_combined_cell']:,.2f}/4,800 秒，"
        f"全矩阵累计单格墙钟 {times['matrix_sum_both_stages']:,.2f}/576,000 秒。"
        f"纯 CPU 单线程每路、20 路静态分片的并发跨度分别为 Stage 1 {times['stage1_concurrent_span']:,.2f} 秒、"
        f"Stage 2 {times['stage2_concurrent_span']:,.2f} 秒，均包含共享 CPU 调度竞争。"
        "并发跨度按分片启动至封存定义，五种子准备与阶段间签发耗时另计。", "",
    ]
    notes = [
        "默认顺序、0% FP、三值，40 格。每臂 5 颗种子，每种子每快照 60 局。均报均值 ± 样本标准差。"
        "遗忘为在线 − 终局，逐局在线成功丢失数另存机器摘要。资格通过率为注册数／独立资格候选数。"
        "终局复用覆盖率为至少执行一步合格 Module 的终局局数占比。",
        "Reuse 含 Stage 1 开发复用与 Stage 2 两种快照评分。每臂直计物理步数和四类分账另存机器摘要。",
        "表中为同时达到旧先验拒绝或撤回与替代命题确认的种子百分比。"
        "破折号表示该作用域无 KnowledgeEvolutionV2 bank，外部方法的规则状态另存。"
        "机器摘要逐种子记录旧先验、替代命题及规划器实际启用的作用域。"
        "Full 与 K-only 的 sidetable 旧先验均已撤回（5/5），替代命题均仍为 testing（5/5）。",
        "五颗共享种子配对。穷举 3,125 个有放回重采样取百分位区间，32 种符号翻转给出双侧精确 p。"
        "Holm 校正覆盖七项主对比。五个配对种子的双侧检验最小可能 p 为 0.0625。"
        "百分位区间与显著性检验分别报告。",
        "技能检查沿用同知识开关下观测均值不退化的口径，逐种子不退化另存机器摘要。"
        "这里的零差门是观察性护栏，统计非劣需额外的事前界值。知识收益分别在技能关闭和开启下计算。附表 p 未作多重校正。",
        "同种子配对，差值为逆序减默认。任务顺序比较限定 0% FP 三值。",
        "Stage B 35 格加 Stage A 的 5 格 0% FP 三值锚点。差值按种子配对。",
        "诊断只针对终局快照 60 局。Unavailable 为局数，pre-guard 为执行前拒止次数，"
        "p_hold 为动作后未验证次数，truncation 为原生截断局数。",
    ]
    for (title, header, rows), note in zip(tables, notes, strict=True):
        lines.extend([f"## {title}", "", note, "", "| " + " | ".join(header) + " |",
                      "| " + " | ".join(["---"] * len(header)) + " |"])
        lines.extend("| " + " | ".join(row) + " |" for row in rows)
        lines.append("")
    lines.extend(["## 证据链与历史对照", "",
                  "| 证据 | 值 |", "| --- | --- |"])
    lines.extend(f"| {name} | " + chr(96) + value + chr(96) + " |" for name, value in audit["pins"].items())
    lines.extend(["", "v3.8 的八臂均落在端到端 0% 地板。尸检定位到资格配方缺少放置和点灯输出，"
                  "以及低层动作与选定提案绑定不足。v4 扩展了类型化资格覆盖，实施了动作参数绑定、干净守卫及执行后 p_hold 检查。"
                  "版本间差值描述整套实现改变。"
                  " [v3.8 终审](alfworld-v38-formal-final-results-2026-12-14.md)"
                  " · [v3.8 尸检](alfworld-v38-failure-autopsy-2026-12-14.md)", "",
                  "[终局 FP 作图数据](evidence/alfworld-v4-fp-robustness-2026-12-14.csv)"
                  " · [完整 LaTeX 表格](../paper/alfworld-v4-final-tables.tex)", ""])
    return "\n".join(lines)


def export(path, content):
    # Rerunning permits identical derived output only; research inputs are never destinations.
    data = content.encode("utf-8")
    from experiments.alfworld_kecrl_v3_checkpoint import durable_write
    path = local_path(path, ("docs", "paper"))
    if path.exists():
        require(path.read_bytes() == data, f"existing export differs: {path}")
    else:
        durable_write(path, data, exclusive=True)


def main():
    audited = audit()
    stats, plot = statistics(audited)
    tables = list(table_data(stats))
    output = StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=list(plot[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(plot)
    export(SUMMARY, json.dumps(dict(audited, statistics=stats), ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    export(PLOT, output.getvalue())
    export(TABLES, latex(tables))
    export(REPORT, report(audited, stats, tables))
    print(f"Audited {len(audited['cells'])}/115 cells and {audited['scoring_episodes']:,} episodes")
    for path in (SUMMARY, PLOT, TABLES, REPORT):
        print(sha(path), path)


if __name__ == "__main__":
    main()
