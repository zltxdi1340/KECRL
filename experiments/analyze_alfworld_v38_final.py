"""Read-only ALFWorld v3.8 final audit and deterministic five-seed statistics."""

from collections import Counter, defaultdict
from datetime import datetime
from hashlib import sha256
from itertools import product
import json
from math import floor, ceil
import os
from pathlib import Path
import re
from statistics import mean, stdev
from types import SimpleNamespace

from experiments.alfworld_kecrl_baselines_v1 import METHODS
from experiments.alfworld_kecrl_v1_evaluator import summarize
from experiments.alfworld_kecrl_v3_checkpoint import durable_write
from experiments.alfworld_kecrl_v3_production import CHECKPOINTS, local_path, pinned_json
from experiments.alfworld_kecrl_v3_scorer import audit_final_journal, validate_final
from experiments.alfworld_kecrl_v36_production import audited_reuse_events
from experiments.alfworld_kecrl_v38_custody import (
    CONTROL, FINAL_RELEASE, FREEZE, GPU0, GPU1, ROOT, STAGE1_SEAL,
    inspect_cell, phase_cells, run_directory, stage1_binding,
)
from experiments.alfworld_kecrl_v38_supervisor import wall_clock
from src.environments.alfworld_kecrl_adapter_v1 import COUNTERS, ROLES
from src.environments.alfworld_kecrl_adapter_v3 import encoded


FREEZE_SHA = "a884d992de049e97a7ba4440e94f3b0f2d0fe1b49e571e0e9ff3b6187ea16084"
BINDING = Path("configs/alfworld_kecrl_v1_stage1_binding_v38.json")
BINDING_SHA = "77890626e3530ec1f4202af333d9fcedcde3a1fc75ac82cebd0fd47246a2a1f4"
STAGE1_SHA = "97b4265a7c054d8999f5fa14d54d84de658db86db759672aee6ba106e236d979"
FINAL_SHA = "cdcc9cdf79bdfc2f9b99629f246f83d73af5ec3137ed391bf125af01b19148c4"
PERMIT = Path("configs/alfworld_kecrl_v1_stage2_permit_v38.json")
PERMIT_SHA = "02d37af98007df71cc74d89ed956cb04bf5ef386d385309c1c152ecd7225201a"
STAGE1_AUDIT = Path("docs/evidence/alfworld-v38-stage1-audit-2026-12-14.json")
STAGE1_AUDIT_SHA = "70745e5b30987b9c6f40dd1dcf61603cc4fb910f6ab6c646b267a3acd03eabf3"
LOG = Path("logs/alfworld-kecrl-v1/v38-stage2-cpu")
STAGE2_SEAL = LOG / "stage2-seal.json"
SUMMARY = Path("docs/evidence/alfworld-v38-final-summary-2026-12-14.json")
TABLES = Path("paper/alfworld-v38-final-tables.tex")
REPORT = Path("docs/alfworld-v38-formal-final-results-2026-12-14.md")
SCOPES = ("microwave", "fridge", "countertop", "sidetable")
FIELDS = ("final_success", "online_success", "forgetting", "registered_modules",
          "registration_rate", "final_reuse_rate", "stage1_reuse_rate")
HEADER = ("probe", "training", "qualification", "reuse")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def readonly(path):
    require(path.is_file() and path.stat().st_mode & 0o777 == 0o444, f"expected immutable file: {path}")
    return path


def pin(path, data=None):
    return {"path": str(path.relative_to(ROOT)), "sha256": sha256(data if data is not None else path.read_bytes()).hexdigest()}


def publish(relative, data, *, seal=False):
    path = local_path(relative, ("docs", "paper", LOG))
    if path.exists():
        require(path.read_bytes() == data, f"existing output differs: {path}")
        if seal:
            readonly(path)
        return
    durable_write(path, data, exclusive=True)
    if seal:
        path.chmod(0o444)


def aggregate_steps(rows):
    counts = Counter()
    for row in rows:
        counts.update(row)
    return {kind: counts[kind] for kind in HEADER}


def terminal_episodes(events):
    episodes = []
    for offset, event in enumerate(events):
        if event["event"] == "reset":
            require(event["role"] == "final_test" and event["kind"] == "reuse", "invalid terminal reset")
            episodes.append((offset, [event]))
        else:
            require(episodes and event["event"] == "step" and event["episode"] == episodes[-1][0],
                    "noncontiguous terminal episode")
            require(type(event["reward"]) is int and event["reward"] in (0, 1)
                    and all(type(event[name]) is bool for name in ("terminated", "truncated")),
                    "invalid native terminal step fields")
            episodes[-1][1].append(event)
    return episodes


def read_score(result, training, manifest):
    require(set(result) == {"cell", "metrics", "ledger", "scores", "native_final_journal"}
            and result["cell"] == training["cell"], "score identity mismatch")
    snapshots = {row["task"]: row["modules"] for row in training["snapshots"]}
    final_modules = training["snapshots"][-1]["modules"]
    expected = [(task, row["game"], stage, f"{task}:{i}")
                for task, rows in manifest.items() for stage in ("online", "final") for i, row in enumerate(rows)]
    events, scores = result["native_final_journal"], result["scores"]
    episodes = terminal_episodes(events)
    require(len(expected) == len(scores) == len(episodes) == 120, "terminal episode count")
    counts = defaultdict(Counter)
    reused = Counter()
    raw_success = Counter()
    projected = []
    for (_, episode), score, (task, game, stage, key) in zip(episodes, scores, expected, strict=True):
        require(score[:4] == ["final_test", game, task, stage] and episode[0]["game"] == game
                and episode[0]["key"] == key and score[-1] in {"success", "failure", "unavailable"},
                "terminal episode differs from the manifest")
        modules = snapshots[task] if stage == "online" else final_modules
        rebased = [episode[0], *({**step, "episode": 0} for step in episode[1:])]
        checked = audited_reuse_events(rebased, modules=modules)
        last = checked[-1]
        success = len(checked) > 1 and last["reward"] == 1
        require((score[-1] == "success") == success, "score differs from its executed Module receipt")
        failed_hold = any(any(a is not b for a, b in zip(
            step["qualified_execution"]["actual_hold"], step["qualified_execution"]["expected_hold"], strict=True))
                          for step in episode[1:])
        if failed_hold or (len(checked) > 1 and (last["terminated"] or last["truncated"]) and not success):
            require(score[-1] == "failure", "terminal failure mislabeled")
        counts[stage][score[-1]] += 1
        reused[stage] += int(len(episode) > 1)
        raw_success[stage] += int(len(episode) > 1 and episode[-1]["reward"] == 1)
        projected.extend([checked[0], *({**step, "episode": episode[1]["episode"]} for step in checked[1:])])
    final_steps = len(events) - len(episodes)
    final = dict(steps={kind: final_steps if kind == "reuse" else 0 for kind in COUNTERS},
                 resets={kind: 120 if kind == "final_test" else 0 for kind in ROLES},
                 total=final_steps, limit=7200)
    view = SimpleNamespace(events=projected, total=final_steps, snapshot=lambda: final)
    total = audit_final_journal(training, view, manifest, scores)
    require(total == result["ledger"], "cumulative native ledger mismatch")
    training_games = {event["game"] for event in training["events"]
                      if event["event"] == "reset" and event["kind"] == "training"}
    metrics = summarize(scores, total, training_games, final_modules)
    require(metrics == result["metrics"], "derived metrics mismatch")
    candidates = sum(event["event"] == "candidate" for event in training["events"])
    stage1_reuse = [event for event in training["events"] if event["event"] == "score"]
    return {
        "final_success": metrics["Final Success"], "online_success": metrics["Online Retention"],
        "forgetting": metrics["Forgetting"], "registered_modules": len(final_modules),
        "qualification_candidates": candidates, "registration_rate": len(final_modules) / candidates if candidates else None,
        "final_reuse_rate": reused["final"] / 60, "stage1_reuse_rate":
            sum(bool(event["modules"]) for event in stage1_reuse) / len(stage1_reuse) if stage1_reuse else None,
        "stage1_reuse_trials": len(stage1_reuse), "stage2_outcomes": {key: dict(value) for key, value in counts.items()},
        "native_reward1": {stage: raw_success[stage] for stage in ("online", "final")},
        "reuse_episodes": {stage: reused[stage] for stage in ("online", "final")},
        "stage1_steps": training["ledger"]["steps"], "steps": total["steps"], "final_steps": final_steps,
    }


def knowledge_states(training):
    states = {}
    for scope in SCOPES:
        surface = scope in ("countertop", "sidetable")
        banks = training["surface_snapshots"][-1] if surface else training["bank_status"]
        if scope not in banks:
            states[scope] = {"v2_bank": False}
            continue
        state = banks[scope]
        replacement = "reachable_with_open_false" if surface else "reachable_without_open_guard"
        status = state["propositions"][replacement]["status"] if replacement in state["propositions"] else "absent"
        prior = ("withdrawn" if any(row["counted"] and row["observation"] == 1 for row in state["evidence"])
                 else "retained") if surface else state["propositions"]["open_necessary"]["status"]
        states[scope] = dict(v2_bank=True, prior=prior, replacement=status,
                             corrected=prior in ("withdrawn", "rejected") and status == "confirmed")
    return states


def quantile_sorted(values, probability):
    index = (len(values) - 1) * probability
    lo, hi = floor(index), ceil(index)
    return values[lo] + (values[hi] - values[lo]) * (index - lo)


def paired_statistics(differences):
    n = len(differences)
    require(n == 5, "statistics require the five paired seeds")
    draws = sorted(sum(draw) / n for draw in product(differences, repeat=n))
    observed = abs(sum(differences))
    extremes = sum(abs(sum(sign * value for sign, value in zip(signs, differences, strict=True))) >= observed - 1e-12
                   for signs in product((-1, 1), repeat=n))
    return dict(per_seed=list(differences), mean=mean(differences),
                ci95=[quantile_sorted(draws, p) for p in (0.025, 0.975)],
                p_exact=extremes / 2**n)


def holm(pvalues):
    ordered = sorted(pvalues.items(), key=lambda row: (row[1], row[0]))
    adjusted = {}
    running = 0.
    for index, (key, value) in enumerate(ordered):
        running = max(running, min(1., (len(ordered) - index) * value))
        adjusted[key] = running
    return adjusted


def description(values):
    known = [value for value in values if value is not None]
    return dict(mean=mean(known) if known else None, sd=stdev(known) if len(known) > 1 else None, n=len(known))


def batch_duration(files, permit_sha, keys):
    start = (files / "batch-started").read_bytes()
    log = (files / "run.log").read_bytes()
    match = re.fullmatch(fr"pid=\d+ permit={permit_sha} utc=([^\n]+)\n", start.decode())
    require(match is not None, "batch marker mismatch")
    lines = log.decode().splitlines()
    require([line for line in lines if line.startswith("score ")] ==
            [f"score {i}/115 {cell}" for i, cell in enumerate(keys, 1)], "batch dispatch mismatch")
    end = re.fullmatch(r"Stage 2 complete 115/115 utc=(.+)", lines[-1])
    require(end is not None, "batch completion absent")
    seconds = int((datetime.fromisoformat(end[1]) - datetime.fromisoformat(match[1])).total_seconds())
    require(seconds == 21947, "Stage 2 elapsed seconds differ")
    return seconds, pin(files / "batch-started", start), pin(files / "run.log", log)


def verify_manifest(protocol, manifest):
    validate_final(protocol, manifest)
    root = Path(protocol["corpus"]["root"])
    hashes = {}
    for group in manifest.values():
        for rows in group.values():
            for row in rows:
                game = row["game"]
                if game not in hashes:
                    source = local_path(root / game, (root / "valid_unseen",))
                    hashes[game] = sha256(source.read_bytes()).hexdigest()
                require(hashes[game] == row["sha256"], "terminal payload hash mismatch")
    return len(hashes)


def audit():
    require(Path.cwd() == ROOT and os.environ.get("CUDA_VISIBLE_DEVICES") == "", "use SSD root with hidden CUDA")
    config, binding = stage1_binding(BINDING, BINDING_SHA, FREEZE_SHA)
    seal1 = pinned_json(readonly(local_path(STAGE1_SEAL, (CHECKPOINTS,))), STAGE1_SHA)
    permit = pinned_json(local_path(PERMIT, ("configs",)), PERMIT_SHA)
    manifest = pinned_json(readonly(local_path(FINAL_RELEASE, ("results/alfworld-kecrl-v1",))), FINAL_SHA)
    audit1 = pinned_json(local_path(STAGE1_AUDIT, ("docs/evidence",)), STAGE1_AUDIT_SHA)
    header = dict(freeze_sha256=FREEZE_SHA, stage1_binding_sha256=BINDING_SHA)
    require(permit == {**header, "stage1_seal_sha256": STAGE1_SHA, "schema": "alfworld-v38-stage2-permit",
                       "status": "authorized", "final_manifest": {"path": str(FINAL_RELEASE), "sha256": FINAL_SHA}},
            "Stage 2 permit mismatch")
    require(seal1 == {**header, "schema": "alfworld-v38-stage1-seal", "runs": seal1["runs"]}
            and audit1["status"] == "passed" and audit1["stage1_seal_sha256"] == STAGE1_SHA, "Stage 1 chain mismatch")
    unique_games = verify_manifest(config["protocol"], manifest)
    a, b = phase_cells(config)
    keys = a + b
    require((len(a), len(b), len(set(keys))) == (40, 75, 115)
            and set(seal1["runs"]) == set(keys) == set(binding["runs"]), "matrix coverage mismatch")
    logs = local_path(LOG, (LOG,))
    files = [logs / f"cell-{i:03d}.json" for i in range(1, 116)]
    require(set(logs.glob("cell-*.json")) == set(files) and not list(logs.glob("*.pending.*")), "incomplete result directory")
    wall_seconds, batch, run_log = batch_duration(logs, PERMIT_SHA, keys)
    clock = wall_clock(config, SimpleNamespace(freeze_sha=FREEZE_SHA, binding_sha=BINDING_SHA))
    require(set(clock.runs) == set(keys), "wall-clock coverage mismatch")
    stage2_charged = sum(clock.runs.values()) - audit1["budget"]["charged_seconds"]
    require(0 < stage2_charged <= wall_seconds and sum(clock.runs.values()) <= 576000, "wall-clock budget mismatch")
    cells, receipts = {}, {}
    for cell, file in zip(keys, files, strict=True):
        training, entry = inspect_cell(config, binding, cell, FREEZE_SHA, BINDING_SHA)
        require(entry == seal1["runs"][cell], f"Stage 1 commitment mismatch: {cell}")
        directory = local_path(run_directory(cell), (CHECKPOINTS,))
        marker = local_path(directory / "final-evaluation-started.json", (CHECKPOINTS,))
        require(json.loads(marker.read_bytes()) == {"cell": cell, "permit": PERMIT_SHA, "stage1_seal": STAGE1_SHA},
                "Stage 2 run marker mismatch")
        path = readonly(local_path(file, (LOG,)))
        raw = path.read_bytes()
        data = read_score(json.loads(raw), training, manifest[str(training["seed"])])
        require(0 < training["seconds"] <= clock.runs[cell] <= 4800, "cell wall budget mismatch")
        cells[cell] = dict(data, knowledge=knowledge_states(training), method=training["method"], seed=training["seed"],
                           order=training["order"], fp_rate=training["fp_rate"], detector=training["detector"])
        receipts[cell] = dict(result=pin(path, raw), start_marker=pin(marker), training_sha256=entry["sha256"],
                              device=entry["device"], final_steps=data["final_steps"], combined_steps=sum(data["steps"].values()))
    devices = Counter((entry["device"]["revision"],entry["device"]["gpu_uuid"]) for entry in receipts.values())
    require(devices == {("v3.7", GPU1): 33, ("v3.8", GPU0): 82}, "training device lineage mismatch")
    stage1 = aggregate_steps(cell["stage1_steps"] for cell in cells.values())
    combined = aggregate_steps(cell["steps"] for cell in cells.values())
    final = {key: combined[key] - stage1[key] for key in HEADER}
    outcomes = Counter()
    for cell in cells.values():
        for bucket in cell["stage2_outcomes"].values():
            outcomes.update(bucket)
    require(stage1 == audit1["stage1_steps"] and final == dict(probe=0, training=0, qualification=0, reuse=149478)
            and sum(combined.values()) == 740726 and outcomes.total() == 13800, "matrix ledger reconciliation failed")
    pins = dict(freeze=pin(FREEZE), stage1_binding=pin(ROOT/BINDING), stage1_seal=pin(ROOT/STAGE1_SEAL),
                stage1_audit=pin(ROOT/STAGE1_AUDIT), final_manifest=pin(ROOT/FINAL_RELEASE), stage2_permit=pin(ROOT/PERMIT),
                wall_clock=pin(ROOT/CONTROL/"wall-clock.json"), batch_started=batch, run_log=run_log)
    seal = dict(schema="alfworld-v38-stage2-seal", status="passed_independent_read_only_audit",
                pins=pins, runs=receipts, budget=dict(stage1=stage1, stage2=final, combined=combined,
                total_interactions=sum(combined.values()), evaluation_episodes=outcomes.total(),
                stage2_wall_seconds=wall_seconds, stage2_charged_seconds=stage2_charged,
                matrix_charged_seconds=sum(clock.runs.values())), outcomes=dict(outcomes))
    return config["protocol"], cells, seal, unique_games


def group_summary(rows):
    stats = {name: description([row[name] for row in rows]) for name in FIELDS}
    knowledge = {}
    for scope in SCOPES:
        entries = [row["knowledge"][scope] for row in rows]
        enabled = [row for row in entries if row["v2_bank"]]
        knowledge[scope] = dict(v2_banks=len(enabled), corrected=sum(row["corrected"] for row in enabled),
                                prior=dict(Counter(row["prior"] for row in enabled)),
                                replacement=dict(Counter(row["replacement"] for row in enabled)))
    outcomes = {}
    for stage in ("online", "final"):
        counts = Counter()
        for row in rows:
            counts.update(row["stage2_outcomes"][stage])
        outcomes[stage] = dict(counts)
    return dict(**stats, knowledge=knowledge, outcomes=outcomes, stage1_steps=aggregate_steps(row["stage1_steps"] for row in rows),
                combined_steps=aggregate_steps(row["steps"] for row in rows),
                stage2_steps=sum(row["final_steps"] for row in rows))


def analyze(protocol, cells, seal, unique_games, seal_sha):
    seeds = protocol["seeds"]
    methods = list(METHODS)
    require(set(methods) == set(protocol["methods"]), "method roster differs from the freeze")
    grouped = defaultdict(dict)
    for row in cells.values():
        key = row["method"], row["order"], row["fp_rate"], row["detector"]
        require(row["seed"] not in grouped[key], "duplicate seed")
        grouped[key][row["seed"]] = row

    def samples(method, order="default", rate=0, detector="trivalent"):
        return [grouped[method, order, rate, detector][seed] for seed in seeds]

    def diff(left, right):
        return [a["final_success"] - b["final_success"] for a, b in zip(left, right, strict=True)]

    main = {method: group_summary(samples(method)) for method in methods}
    comparisons = {method: paired_statistics(diff(samples("Full"), samples(method))) for method in methods if method != "Full"}
    for method, value in holm({key: test["p_exact"] for key, test in comparisons.items()}).items():
        comparisons[method]["p_holm"] = value
        comparisons[method]["ci_contains_zero"] = comparisons[method]["ci95"][0] <= 0 <= comparisons[method]["ci95"][1]
    orders = {}
    for method in methods:
        forward, reverse = samples(method), samples(method, order="reverse")
        orders[method] = {key: description(values) for key, values in
                          dict(default=[row["final_success"] for row in forward],
                               reverse=[row["final_success"] for row in reverse], reverse_minus_default=diff(reverse, forward)).items()}
    noise = []
    for rate in protocol["noise"]["fp_rates"]:
        ternary, binary = samples("Full", rate=rate), samples("Full", rate=rate, detector="closed_world")
        noise.append(dict(fp_rate=rate, trivalent=description([row["final_success"] for row in ternary]),
                          closed_world=description([row["final_success"] for row in binary]),
                          trivalent_minus_closed_world=description(diff(ternary, binary)),
                          paired_differences=diff(ternary, binary)))
    return dict(schema="alfworld-v38-final-summary-v1", stage2_seal=seal_sha, source_pins=seal["pins"],
                methods=methods, seeds=seeds, final_unique_games=unique_games, budget=seal["budget"],
                all_outcomes=seal["outcomes"], stats=dict(unit="paired seed", ci="exhaustive percentile paired bootstrap",
                bootstrap_resamples=5**5, sign_assignments=2**5, multiplicity="Holm over seven Stage A contrasts",
                sd="sample"), main=main, full_comparisons=comparisons, order_robustness=orders, noise_plot_data=noise,
                seed_cells=cells)


def rate(value, *, scale=100):
    if value["mean"] is None:
        return "—"
    if value["sd"] is None:
        return f"{value['mean'] * scale:.2f}"
    return f"{value['mean'] * scale:.2f} ± {value['sd'] * scale:.2f}"


def tables(summary):
    methods = summary["methods"]
    main = summary["main"]
    return {
        "main": (["方法", "终局成功 (%)", "在线成功 (%)", "遗忘 (pp)", "注册数", "资格通过 (%)", "终局复用覆盖 (%)"],
                 [[m, *(rate(main[m][k], scale=1 if k == "registered_modules" else 100) for k in
                         ("final_success", "online_success", "forgetting", "registered_modules", "registration_rate",
                          "final_reuse_rate"))] for m in methods]),
        "knowledge": (["方法", *SCOPES], [[m, *(f"{main[m]['knowledge'][s]['corrected']}/5"
                          if main[m]["knowledge"][s]["v2_banks"] else "—" for s in SCOPES)] for m in methods]),
        "cost": (["方法", "探针", "训练", "资格", "复用（合计）", "其中终局", "总计"],
                 [[m, *(f"{main[m]['combined_steps'][k]:,}" for k in HEADER),
                   f"{main[m]['stage2_steps']:,}", f"{sum(main[m]['combined_steps'].values()):,}"] for m in methods]),
        "pair": (["Full 对照", "均差 (pp)", "95% CI (pp)", "精确 p", "Holm p"],
                 [[m, f"{d['mean'] * 100:.2f}", f"[{d['ci95'][0] * 100:.2f}, {d['ci95'][1] * 100:.2f}]",
                   f"{d['p_exact']:.4f}", f"{d['p_holm']:.4f}"] for m in methods if m != "Full"
                  for d in (summary["full_comparisons"][m],)]),
        "order": (["方法", "默认 (%)", "逆序 (%)", "逆序 − 默认 (pp)"],
                  [[m, *(rate(summary["order_robustness"][m][k]) for k in ("default", "reverse", "reverse_minus_default"))]
                   for m in methods]),
        "noise": (["FP (%)", "三值 (%)", "二值 (%)", "三值 − 二值 (pp)"],
                  [[f"{row['fp_rate'] * 100:g}", *(rate(row[k]) for k in
                     ("trivalent", "closed_world", "trivalent_minus_closed_world"))] for row in summary["noise_plot_data"]]),
    }


def markdown_table(headers, rows):
    return "\n".join("| " + " | ".join(row) + " |" for row in [headers, ["---"] * len(headers), *rows])


def latex_tables(t):
    headings = {
        "main": ["Method", "Final (\\%)", "Online (\\%)", "Forgetting (pp)", "Modules", "Qual. (\\%)", "Reuse (\\%)"],
        "knowledge": ["Method", *SCOPES],
        "cost": ["Method", "Probe", "Train", "Qual.", "Reuse", "Final subset", "Total"],
        "pair": ["Full vs.", "Mean (pp)", "95\\% CI (pp)", "Exact $p$", "Holm $p$"],
        "order": ["Method", "Default (\\%)", "Reverse (\\%)", "Reverse $-$ default (pp)"],
        "noise": ["FP (\\%)", "Trivalent (\\%)", "Binary (\\%)", "Tri. $-$ bin. (pp)"],
    }
    fragments = {}
    for key, (_, rows) in t.items():
        fmt = "l" + "r" * (len(headings[key]) - 1)
        def line(row):
            return " & ".join(value.replace(" ± ", " \\(\\pm\\) ").replace("—", "--") for value in row) + r" \\"
        fragments[key] = "\n".join([rf"\begin{{tabular}}{{{fmt}}}", r"\toprule", line(headings[key]), r"\midrule",
                                    *(line(row) for row in rows), r"\bottomrule", r"\end{tabular}"])
    return fragments


def write_report(summary, t, tex):
    outcomes, budget = summary["all_outcomes"], summary["budget"]
    cells = summary["seed_cells"].values()
    final_trials = sum(sum(row["stage2_outcomes"]["final"].values()) for row in cells)
    online_trials = sum(sum(row["stage2_outcomes"]["online"].values()) for row in cells)
    fin_success = sum(row["stage2_outcomes"]["final"].get("success", 0) for row in cells)
    on_success = sum(row["stage2_outcomes"]["online"].get("success", 0) for row in cells)
    raw_success = sum(sum(row["native_reward1"].values()) for row in cells)
    sidetable = summary["main"]["Full"]["knowledge"]["sidetable"]
    h = ["# ALFWorld v3.8 正式终局结果（2026-12-14）", "",
         f"**Stage 2 独立终审通过。115/115 格、{budget['evaluation_episodes']:,} 局。"
         f"在线快照成功 {on_success:,}/{online_trials:,}，终局快照成功 {fin_success:,}/{final_trials:,}。** "
         f"全矩阵 {outcomes.get('unavailable', 0):,} 局不可用、{outcomes.get('failure', 0):,} 局失败，"
         f"原生末步奖励为 1 的回执共 {raw_success} 局。正式端到端指标出现地板效应。"
         "注册、复用动作和知识纠错仍按各自账本口径报告。",
         "", "## Stage A 主表", "",
         "默认顺序、0% FP、三值。每臂 5 个配对种子，每种子每快照 60 局，12 槽等权。均值 ± 样本标准差。"
         "在线成功来自各槽结束快照。遗忘为在线成功率减终局成功率，零差值与两端均为零同时出现。"
         "资格通过率为注册 Module 数除以已提交的独立资格候选数。"
         "终局复用覆盖率为终局快照 60 局中至少执行一次合格 Module 动作的比例，复用覆盖包含未完成任务的局。",
         "", markdown_table(*t["main"]), "", "### 知识先验与操作预算", "",
         "知识列为同时满足旧先验拒绝或撤回及替代命题确认的种子数。"
         "固定表面的一条已计数反例即可撤回通用开放条件，替代规则仍需独立过确认阈值。"
         "破折号表示该方法未启用对应的 KnowledgeEvolutionV2 bank，外部方法自有规则状态不按 V2 确认口径计。",
         "", markdown_table(*t["knowledge"]), "",
         f"Full 的 sidetable 旧先验撤回 {sidetable['prior'].get('withdrawn', 0)}/5，"
         f"替代命题仍为 testing 的有 {sidetable['replacement'].get('testing', 0)}/5。",
         "",
         "各臂成本为五个种子的总和。复用合计包含 Stage 1 复用及 Stage 2 终局评分，“其中终局”已计入复用。",
         "", markdown_table(*t["cost"]), "", "### 七项配对检验", "",
         "以五颗共同种子为配对单位，穷举 3,125 个有放回重采样求百分位 95% 区间，"
         "穷举 32 种符号翻转求双侧精确 p。Holm 仅用于这七项主对比。"
         "本批配对差为零导致 Bootstrap 区间退化为 [0, 0]，七项均未显著。"
         "这组地板数据无法检验实用等价，也无法建立正向端到端收益。",
         "", markdown_table(*t["pair"]), "", "## 逆序任务流与 FP 噪声", "",
         markdown_table(*t["order"]), "", markdown_table(*t["noise"]), "",
         "FP 表使用 Stage A 的 Full 三值 0% 锚点及 Stage B 的其余 35 格。"
         "所有配对终局差值均落在相同地板，顺序与噪声结果只描述本指标。"
         "逐种子差、均值和标准差见机器摘要的 order_robustness、noise_plot_data 和 seed_cells。",
         "", "## 全矩阵账本与证据", "",
         f"Stage 1 为 {sum(budget['stage1'].values()):,} 步，Stage 2 为 {sum(budget['stage2'].values()):,} 步，合计 "
         f"{budget['total_interactions']:,} 步。GPU1 用于 Stage 1 的 v3.7 33 格，GPU0 用于 v3.8 的 82 格。"
         "Stage 2 在 CPU 评分。本次终审复算回执，未启动 rollout 或写入原封存。"
         "阶段完成跨度为 6 小时 5 分 47 秒。评分样本包含重复使用的场景簇，"
         f"300 条种子槽位绑定涉及 {summary['final_unique_games']} 个独立场景文件。",
         "", markdown_table(["计费阶段", *HEADER, "总步数"],
            [[name, *(f"{budget[name][k]:,}" for k in HEADER), f"{sum(budget[name].values()):,}"]
             for name in ("stage1", "stage2", "combined")]), "",
         f"Stage 2 监督器计费 {budget['stage2_charged_seconds']:,.2f} 秒，全矩阵累计 "
         f"{budget['matrix_charged_seconds']:,.2f} 秒。全矩阵时间上限 576,000 秒。单格联合上限 4,800 秒、48,000 步，"
         "其中终局复用预留 7,200 步。",
         "", markdown_table(["证据", "SHA256"], [[name, f"`{entry['sha256']}`"] for name, entry in summary["source_pins"].items()]
             + [["Stage 2 全局封存", f"`{summary['stage2_seal']}`"]]),
         "", "全局封存位于 SSD 的 `logs/alfworld-kecrl-v1/v38-stage2-cpu/stage2-seal.json`。"
         "全局封存和逐格原始封存均留在 SSD。 [机器摘要](evidence/alfworld-v38-final-summary-2026-12-14.json) · "
         "[LaTeX 全表](../paper/alfworld-v38-final-tables.tex) · [复算脚本](../experiments/analyze_alfworld_v38_final.py)",
         "", "## 论文主表 LaTeX 片段", "", "```latex", tex["main"], "```", ""]
    return "\n".join(h).encode()


def main():
    protocol, records, seal, unique_games = audit()
    data = encoded(seal)
    seal_sha = sha256(data).hexdigest()
    summary = analyze(protocol, records, seal, unique_games, seal_sha)
    t = tables(summary)
    tex = latex_tables(t)
    publish(STAGE2_SEAL, data, seal=True)
    publish(SUMMARY, encoded(summary))
    publish(TABLES, ("\n\n".join("% " + key + "\n" + value for key, value in tex.items()) + "\n").encode())
    publish(REPORT, write_report(summary, t, tex))
    print(f"Stage 2 seal SHA256 {seal_sha}")


if __name__ == "__main__":
    main()
