"""Independent CPU development probe of exact-budget v4 skill transfer."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from hashlib import sha256
import json
import multiprocessing
from pathlib import Path
from time import monotonic

import torch

from experiments.alfworld_kecrl_baselines_v1 import METHODS, make_arm
from experiments.alfworld_kecrl_planner_v1 import category, named_locations
from experiments.alfworld_kecrl_skills_v1 import Decision
from experiments.alfworld_kecrl_v3_production import ROOT, game_path
from experiments.alfworld_kecrl_v3_workers import eligible_games, split_for
from experiments.alfworld_kecrl_v4_acceptance import parent_inputs, probe_rows
from experiments.alfworld_kecrl_v4_control import InstanceDetector, atom, choices, dispatch, qualify, request
from experiments.alfworld_kecrl_v4_custody import cpu_only, publish, readonly, sha
from experiments.alfworld_kecrl_v4_driver import (
    BoundPolicy, BoundSkills, CONFIG, Example, check_ledger, open_public,
    prepared_precondition, qualify_cases, reuse_episode, sandbox, train_case,
)
from experiments.alfworld_kecrl_v4_formal import decode_example, encode_example, prepared_inputs, signed_acquisition
from experiments.alfworld_kecrl_v4_skill_probe import NaturalTokenPolicy, PAIRED_PLAN_SHA
from src.environments.alfworld_kecrl_adapter_v1 import COUNTERS, InteractionLedger, Truth
from src.environments.alfworld_kecrl_adapter_v3 import encoded


SEED = 2026121101
GRID = (0, 1, 2, 4, 8, 12)
GROUPS = ("drawer", "cabinet", "fridge")
OPERATIONS = ("go", "open", "take", "move")
STREAM = [(op, group) for group in GROUPS for op in OPERATIONS]
METHOD_ORDER = ("Static", "K-only", "S-only", "Full")
POLICIES = {"Round 2": BoundPolicy, "词元": NaturalTokenPolicy}
BASE = ROOT / "results/alfworld-kecrl-v1/v4-cpu-development"
OUTPUT = ROOT / "logs/alfworld-kecrl-v1/v4-skill-probe"
FREEZE = ROOT / "configs/alfworld_kecrl_v4_formal_freeze_2026-12-14.json"


def rank(game):
    return sha256(f"{SEED}:skill-efficiency:{game}".encode()).digest(), game


def public_decision(case, detector, obs):
    req = request(case.operation, case.r, detector=detector, obj=case.obj, known={category(case.r)})
    if req is None or not prepared_precondition(obs, req, False):
        return None
    actions = choices(obs, req)
    return case, req.key, Decision(obs, req, req.key.family, actions, actions.index(req.command), 1., True)


def training_pool(prepared):
    records = defaultdict(list)
    for row in prepared["records"]:
        if row["role"] != "development":
            continue
        for raw in row["examples"]:
            case, key, record = decode_example(raw)
            if case.operation == "go":
                detector = InstanceDetector()
                for group in GROUPS:
                    name = next((name for name in named_locations(record.observation) if category(name) == group
                                 and record.observation.detect(atom("At", name)) is not Truth.TRUE), None)
                    if name:
                        entry = public_decision(replace(case, r=name), detector, record.observation)
                        if entry:
                            records["go", group].append(entry)
            elif (case.operation, category(case.r)) in STREAM:
                records[case.operation, category(case.r)].append((case, key, record))
    return records


def public_scene(args):
    protocol, row, role, scratch = args
    cpu_only(1)
    sandbox(scratch)
    ledger = InteractionLedger(1000)
    kind = "qualification" if role == "qualification" else "training"
    game_path(protocol, row["game"], role, row["sha256"])
    out = {}
    adapter = open_public(protocol, ledger, row["game"], role, kind)
    try:
        intro = adapter.reset("s1-catalog").text
        initial = InstanceDetector().observe(intro)
        locations = named_locations(initial)
        for group in GROUPS:
            matches = [r for r in locations if category(r) == group]
            if not matches:
                continue
            for r in matches[:3]:
                detector = InstanceDetector()
                obs = detector.observe(adapter.reset("s1-catalog").text)
                prefix = []

                def perform(action):
                    result = adapter.step(action)
                    prefix.append(action)
                    return detector.observe(result.observation.text, action), result.terminated or result.truncated

                def record(op, obj=""):
                    item = Example(row["game"], row["floor"], tuple(prefix), op, r, obj)
                    found = public_decision(item, detector, obs)
                    if found is not None:
                        out.setdefault((op, group), found)

                record("go")
                obs, done = perform(f"go to {r}")
                if done:
                    continue
                record("open")
                if obs.detect(atom("Open", r)) is Truth.FALSE:
                    obs, done = perform(f"open {r}")
                if done:
                    continue
                obj = next((a.args[0] for a, truth in obs.facts if a.name == "In" and a.args[1] == r
                            and truth is Truth.TRUE and category(a.args[0]) not in {"desklamp", "floorlamp"}), None)
                if not obj:
                    continue
                obs, done = perform("inventory")
                if done:
                    continue
                record("take", obj)
                obs, done = perform(f"take {obj} from {r}")
                if not done:
                    record("move", obj)
                    if ("move", group) in out:
                        break
    finally:
        adapter.close()
    return row["game"], role, list(out.values()), check_ledger(ledger)


def make_catalog(protocol, parent, prepared, scratch, context):
    selection = {"qualification": (22, 24, 25, 216, 218, 303), "query": (5, 224, 306)}
    blocked = {e["game"] for slot in prepared["plan"].values() for rows in slot.values() for e in rows}
    eligible = defaultdict(list)
    for floor, game in eligible_games(parent, "development"):
        if game not in blocked:
            eligible[floor].append(game)
    jobs = []
    for phase, floors in selection.items():
        for floor in floors:
            # Sample more of the independent kitchen query floor, which alone
            # contains the fridge and cabinet queries. Use no policy outcomes.
            count = 12 if phase == "query" and floor == 5 else 4
            for game in sorted(eligible[floor], key=rank)[:count]:
                row = dict(game=game, floor=floor, sha256=sha(Path(parent["corpus"]["root"]) / game))
                jobs.append((protocol, row, "qualification" if phase == "qualification" else "development",
                             scratch / "catalog" / str(len(jobs))))
    with context.Pool(12, maxtasksperchild=1) as pool:
        raw = pool.map(public_scene, jobs, chunksize=1)
    scenes = defaultdict(lambda: defaultdict(list))
    for _, role, items, _ in raw:
        for case, key, decision in items:
            scenes[case.operation, category(case.r)][role].append((case, key, decision))
    train = training_pool(prepared)
    chosen = []
    used = defaultdict(set)
    for position, spi in enumerate(STREAM):
        q = scenes[spi]["qualification"]
        queries = scenes[spi]["development"]
        for case, key, decision in sorted(train[spi], key=lambda row: rank(row[0].game)):
            if case.game in used[key.family]:
                continue
            floors, witnesses = set(), []
            for test, test_key, _ in q:
                if test_key == key and test.floor not in floors:
                    floors.add(test.floor)
                    witnesses.append(test)
            unseen = [(e, r) for e, candidate, r in queries if candidate == key]
            if len(witnesses) >= 3 and len(unseen) >= 2:
                used[key.family].add(case.game)
                chosen.append((position, spi, key, case, decision, witnesses[:3], unseen[:2]))
                break
        else:
            raise RuntimeError(f"public geometry cannot support a paired SPI: {spi} "
                               f"(training={len(train[spi])}, qualification={[(e.floor, k.scope) for e,k,_ in q]}, "
                               f"query={[(e.floor, k.scope) for e,k,_ in queries]})")
    publish(scratch / "s1-scenes.json", dict(
        split=selection, preparation_ledger=[dict(role=role, ledger=tally) for _, role, _, tally in raw],
        stream=[dict(position=i, spi=spi, training=encode_example(case, key, decision),
                     qualification=[dict(game=e.game, floor=e.floor, prefix=e.prefix, r=e.r, obj=e.obj) for e in qual],
                     query=[encode_example(e, key, r) for e, r in queries])
                for i, spi, key, case, decision, qual, queries in chosen]))
    return chosen


def curve(args):
    protocol, stream, feature, family, evolve, scratch = args
    cpu_only(1)
    sandbox(scratch)
    torch.random.default_generator.manual_seed(SEED)
    policy_type = POLICIES[feature]
    skills = BoundSkills(torch.device("cpu"), evolve=evolve, policy_type=policy_type)
    ledger = InteractionLedger(20000)
    results = []
    for position, spi, key, _, learn, qual, query in stream:
        assert key.family == family
        model = skills.instantiate(family)
        # Freeze every k before any qualification is opened for the current SPI.
        candidates = {}
        for k in range(GRID[-1]+1):
            if k in GRID:
                candidates[k] = model.frozen()
            if k < GRID[-1]:
                skills.adapt(model, [learn])
        for k, weights in candidates.items():
            actor = policy_type.from_frozen(weights, torch.device("cpu")).eval().requires_grad_(False)
            module, receipts = qualify_cases(protocol, key, actor, qual, ledger)
            hits = sum(actor.select(record.observation, record.goal, record.actions) == record.goal.command
                       for _, record in query)
            results.append(dict(spi=list(spi), position=position, k=k, passed=module is not None,
                                qualification=[state for _, _, state in receipts], query_hits=hits,
                                query_n=len(query), source_version=skills.versions[family]))
        # Source updates never use the snapshot, query, or qualification result.
        skills.commit_sources(position, {family: [learn]})
    return dict(feature=feature, family=family, evolve=evolve, results=results, ledger=check_ledger(ledger),
                updates=skills.optimizer_steps)


def curve_summary(runs):
    out = {}
    for evolve in (False, True):
        data = [row for run in runs if run["evolve"] == evolve for row in run["results"]]
        first = {}
        for row in sorted(data, key=lambda row: row["k"]):
            if row["passed"]:
                first.setdefault(row["position"], row["k"])
        stats = {}
        for k in GRID:
            current = [row for row in data if row["k"] == k]
            reached = [updates for updates in first.values() if updates <= k]
            stats[str(k)] = dict(qualified=sum(r["passed"] for r in current), n=len(current),
                                 query_hits=sum(r["query_hits"] for r in current),
                                 query_n=sum(r["query_n"] for r in current),
                                 first_mean=sum(reached)/len(reached) if reached else None, ever=len(reached),
                                 restricted_mean=sum(min(first.get(i, 13), k+1) for i in range(len(STREAM)))/len(STREAM))
        out["evolved" if evolve else "cold"] = stats
    return out


def select_budget(summaries):
    ranked = []
    for feature, cols in summaries.items():
        for k in (0, 1, 2):
            cold, evolved = (cols[arm][str(k)]["qualified"] for arm in ("cold", "evolved"))
            ranked.append((evolved-cold, evolved, -k, feature == "Round 2", feature))
    gain, reached, negative_k, _, feature = max(ranked)
    return dict(feature=feature, k=-negative_k, gain=gain, reached=reached, clear=gain >= 2)


def s2_arm(args):
    protocol, prepared, acquisition, pins, method, choice, output = args
    cpu_only(1)
    sandbox(output)
    torch.random.default_generator.manual_seed(SEED)
    started = monotonic()
    train, qualification, common = prepared_inputs(prepared["plan"], prepared["records"])
    ledger = InteractionLedger(pins["max_steps_per_cell"] - pins["final_reserved_reuse"] - common["total"])
    model_type = POLICIES[choice["feature"]]
    skills = BoundSkills(torch.device("cpu"), evolve=METHODS[method][1], policy_type=model_type)
    arm = make_arm(method)
    telemetry, events = [], []
    acquire, _, _ = signed_acquisition(protocol, acquisition, pins["parent_binding_sha256"], method, telemetry)
    modules, frozen, admissions, evaluations = {}, {}, [], []
    for position, slot in enumerate(protocol["orders"]["default"]):
        arm.begin_task()
        known = acquire(slot, arm, ledger, events)
        present = train[slot]
        records = defaultdict(list)
        for _, key, decision in present:
            records[key.family].append(decision)
        policies = {family: skills.instantiate(family) for family in records}
        for family, model in policies.items():
            for _ in range(choice["k"]):
                skills.adapt(model, records[family])
        # Native training practice remains costed. Its selection-dependent receipts supply no extra gradients.
        for case, key, _ in present:
            train_case(protocol, case, policies[key.family], ledger, known, arm)
        for key in dict.fromkeys(key for _, key, _ in present):
            if key not in modules and key in qualification:
                module, receipts = qualify_cases(protocol, key, policies[key.family], qualification[key], ledger)
                if receipts:
                    admissions.append(dict(slot=slot, key=key.label, outcome=[state for _, _, state in receipts],
                                           floors=[floor for floor, _, _ in receipts], registered=module is not None))
                if module is not None:
                    modules[key] = module
                    frozen[module.digest] = model_type.from_frozen(module.weights, torch.device("cpu")).eval().requires_grad_(False)
        skills.commit_sources(position, records)
        for i, scenario in enumerate(prepared["plan"][slot]["evaluation"]):
            game_path(protocol, scenario["game"], "development", scenario["sha256"])
            adapter = open_public(protocol, ledger, scenario["game"], "development", "reuse")
            try:
                status, steps, diagnostic = reuse_episode(adapter, f"v4:{slot}", known, arm, modules, frozen)
            finally:
                adapter.close()
            evaluations.append(dict(slot=slot, index=i, prior_subset=scenario["prior_subset"], outcome=status,
                                    steps=steps, known=sorted(known), diagnostic=diagnostic))
    native = check_ledger(ledger)
    assert len(evaluations) == 24 and sum(r["prior_subset"] for r in evaluations) == 11
    assert sum(r["steps"] for r in evaluations) == native["steps"]["reuse"]
    assert sum(e["cost"] for e in telemetry if "cost" in e) <= native["steps"]["probe"]
    tally = {kind: native["steps"][kind] + common["steps"][kind] for kind in COUNTERS}
    out = dict(method=method, evaluations=evaluations, admissions=admissions, registered=sorted(key.label for key in modules),
               updates=skills.optimizer_steps, interactions=tally, preparation=common,
               probes=telemetry, journal=ledger.events, seconds=monotonic()-started)
    publish(output / "result.json", out)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt", default="run")
    args = parser.parse_args()
    if Path(args.attempt).name != args.attempt or args.attempt in {"", ".", ".."}:
        parser.error("attempt must be a single new directory name")
    cpu_only(1)
    started = monotonic()
    output = OUTPUT / args.attempt
    output.mkdir(parents=True, exist_ok=False)
    freeze = json.loads(FREEZE.read_bytes())
    pins = json.loads(CONFIG.read_bytes())
    parent, binding = parent_inputs(pins)
    gate_pin = freeze["development"]["gate_sha256"]
    gate = readonly(BASE / "gate.json", gate_pin)
    prepared = readonly(BASE / "prepared.json", gate["preparation_sha256"])
    assert sha256(encoded(prepared["plan"])).hexdigest() == PAIRED_PLAN_SHA
    s2_folds = pins["development_gate"]["floor_folds"]
    s2_roles = {**parent["corpus"]["floorplans"], "development": sorted(s2_folds["training"]+s2_folds["evaluation"]),
                "qualification": s2_folds["qualification"]}
    s2_protocol = {**parent, "corpus": {**parent["corpus"], "floorplans": s2_roles}}
    s1_roles = {**s2_roles, "development": sorted(set(s2_folds["training"]) | {5, 224, 306})}
    s1_protocol = {**parent, "corpus": {**parent["corpus"], "floorplans": s1_roles}}
    split_for(s1_protocol)
    split_for(s2_protocol)
    context = multiprocessing.get_context("spawn")
    stream = make_catalog(s1_protocol, parent, prepared, output, context)
    after_prepare = monotonic()
    print(json.dumps(dict(s1_spis=len(stream), preparation_seconds=after_prepare-started)), flush=True)
    runs, summaries, times = {}, {}, {}
    for feature in POLICIES:
        if feature != "Round 2" and summaries["Round 2"]["cold"]["1"]["qualified"] != len(STREAM):
            break
        batch = monotonic()
        families = {key.family for _, _, key, *_ in stream}
        jobs = [(s1_protocol, [row for row in stream if row[2].family == family], feature, family, evolve,
                 output / "s1" / feature / family / str(evolve)) for family in sorted(families) for evolve in (False, True)]
        with ProcessPoolExecutor(max_workers=len(jobs), mp_context=context) as pool:
            runs[feature] = list(pool.map(curve, jobs))
        times[feature] = monotonic()-batch
        summaries[feature] = curve_summary(runs[feature])
        print(json.dumps(dict(feature=feature, summary=summaries[feature], seconds=times[feature]), ensure_ascii=False), flush=True)
    choice = select_budget(summaries)
    selection = dict(summaries=summaries, selected=choice, runs=runs, times=times, preparation_seconds=after_prepare-started)
    publish(output / "s1.json", selection)
    print(json.dumps(dict(s2_budget=choice), ensure_ascii=False), flush=True)
    batch = monotonic()
    jobs = [(s2_protocol, prepared, probe_rows(binding, SEED), pins, method, choice, output / "s2" / method)
            for method in METHOD_ORDER]
    with ProcessPoolExecutor(max_workers=4, mp_context=context) as pool:
        results = list(pool.map(s2_arm, jobs))
    outcomes = {row["method"]: sum(case["outcome"] == "success" for case in row["evaluations"]) for row in results}
    receipt = dict(selected=choice, s1_sha256=sha(output / "s1.json"), s2_seconds=monotonic()-batch,
                   total_seconds=monotonic()-started, outcomes=outcomes,
                   interaction=outcomes["Full"]-outcomes["K-only"]-outcomes["S-only"]+outcomes["Static"],
                   arm_seconds={row["method"]:row["seconds"] for row in results}, paired_game_plan=PAIRED_PLAN_SHA)
    publish(output / "s2.json", receipt)
    print(json.dumps(receipt, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
