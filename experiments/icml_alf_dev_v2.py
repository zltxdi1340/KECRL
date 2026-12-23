"""ALFWorld paired development only, with separate native qualification and composition floors."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
import os
import tempfile
from time import monotonic

import torch
from experiments import alfworld_kecrl_v5 as v
from experiments import alfworld_kecrl_v5_acquisition as acq
from experiments.alfworld_kecrl_v4_driver import BoundPolicy, Example
from experiments.alfworld_kecrl_v5_env import TRAIN, NATIVE_RUNTIME, local_train
from experiments.icml_dev_preflight_v1 import ROOT, FOLDS, SEED, isolate

ARMS = ("Static", "K-only", "S-only", "Full")
SEEDS = (2026121912, 2026121913, 2026121914, 2026121915)
QUAL = (418, 422, 426)
SCORE = (407, 405)
TARGET = ("move", "fixed_surface")


def roster():
    prior = v.read(ROOT/"configs/alfworld_kecrl_v1_protocol_draft.json",
                   "8178913103d5c9b52d3f7333c1f2b39778387317ef97e18c3bee015c9dc10b3d")
    logs = ROOT/"logs/alfworld-kecrl-v5"
    seal = v.read(logs/"formal-2026-12-17"/
                  "d48c033a00b10b251ea7dd0d71513658a5750d2c49aa63fd1791bccb00c34593"/"stage1-seal.json",
                  "752932301b7f1cf907bfc282d59c7cf851f75d976ce68c3a2d64c055224d57f7")
    probes = v.read(logs/"recheck-public-acquisition/inputs.json",
                    "d68fd860e2b02f01717fdeeedb112bc300be7c3855ab29787acbf759e8766969")
    used = set(sum(prior["corpus"]["floorplans"].values(), [])) | set(sum(FOLDS.values(), []))
    used.update(f for cell in seal["cells"] for f in cell["train_floors"])
    used.update(r["floor"] for r in probes["floors"])
    if used.intersection(QUAL + SCORE) or len(set(QUAL + SCORE)) != 5:
        raise ValueError("development partition conflict")
    patterns = {411:"pick_and_place_simple-*-None-CounterTop", 412:"pick_and_place_simple-*-None-Toilet",
                418:"pick_clean_then_place_in_recep-*-None-Cabinet",
                422:"pick_clean_then_place_in_recep-*-None-Cabinet",
                426:"pick_clean_then_place_in_recep-*-None-Drawer",
                407:"pick_two_obj_and_place-SoapBottle-None-CounterTop",
                405:"pick_two_obj_and_place-SoapBottle-None-Toilet"}
    games = {}
    for floor, pattern in patterns.items():
        names = [str(p.relative_to(TRAIN.parent)) for p in TRAIN.glob(f"{pattern}-{floor}/*/game.tw-pddl")
                 if "Sliced" not in p.parent.parent.name]
        ordered = sorted(names, key=lambda g: (sha256(f"{SEED}:{g}".encode()).digest(), g))
        count = 2 if floor == 412 else 1
        if len(names) < count:
            raise ValueError(f"missing floor {floor}")
        games[floor] = ordered[:count]
    return games


def scan(game, ledger, kind):
    """Bind public prefixes without testing a candidate or using any score signal."""
    floor = v.floor_of(game)
    cases = {}
    with v.native(ledger, game, kind) as env:
        obs = env.reset("development-scan")
        locations = acq.public_locations(obs)
        for dest in locations:
            go = "go to " + dest
            step = env.step(go)
            if step.truncated or step.terminated:
                break
            obs = step.observation
            if obs.detect(v.atom("At", dest)) is not v.Truth.TRUE:
                continue
            cases.setdefault(("go", "navigable"), Example(game, floor, (), "go", dest))
            scope = env._detector.scope(dest)
            prefix = (go,)
            if scope == "openable_container" and obs.detect(v.atom("Open", dest)) is v.Truth.FALSE:
                cases.setdefault(("open", scope), Example(game, floor, prefix, "open", dest))
                command = "open " + dest
                step = env.step(command)
                if step.truncated or step.terminated:
                    break
                obs = step.observation
                prefix += (command,)
            if scope not in ("openable_container", "fixed_surface"):
                continue
            contents = sorted(a.args[0] for a, value in obs.facts if a.name == "In" and
                              a.args[1] == dest and value is v.Truth.TRUE and a.args[0] not in locations
                              and "lamp" not in a.args[0])
            if contents:
                obj = contents[0]
                cases.setdefault(("take", scope), Example(game, floor, (*prefix, "inventory"), "take", dest, obj))
                if scope == "fixed_surface":
                    lift = (*prefix, f"take {obj} from {dest}")
                    cases.setdefault(TARGET, Example(game, floor, lift, "move", dest, obj))
    return cases


def lesson(case, ledger):
    with v.native(ledger, case.game, "training") as env:
        obs, req = v.contract_case(env, case)
        if req is None or not v.prepared_precondition(obs, req, False):
            return None
        commands = tuple(sorted(v.public_commands(obs, env._detector, clean=obs)))
        if req.command not in commands:
            return None
        step = env.step(req.command)
        if v.effect(step.observation, req) is not True:
            return None
        return v.Decision(obs, req, req.key.family, commands, commands.index(req.command), 1., True)


def prepare(games, ledger):
    sources, ordinary = [], defaultdict(list)
    for game in games[412]:
        recipe = acq.make_recipe(game, "closed_container", ledger)
        if not recipe:
            raise ValueError("unavailable source")
        dest = recipe["control"]
        with v.native(ledger, game, "training") as env:
            prefix = tuple(recipe["prefix"])
            obs = v.follow(env, "source", prefix)
            if obs.detect(v.atom("Open", dest)) is not v.Truth.TRUE:
                prefix += ("open " + dest,)
        example = lesson(Example(game, 412, prefix, "move", dest, recipe["object_id"]), ledger)
        if not example or example.goal.key.scope != "openable_container":
            raise ValueError("source not demonstrated")
        sources.append(example)
        for name, case in scan(game, ledger, "training").items():
            if name != TARGET and (item := lesson(case, ledger)):
                ordinary[item.goal.key].append(item)

    if not any(key.operation == "take" for key in ordinary):
        raise ValueError("missing ordinary take support")
    game = games[411][0]
    recipe = acq.make_recipe(game, "closed_container", ledger)
    with v.native(ledger, game, "probe") as env:
        locations = acq.public_locations(env.reset("probe"))
    surface = next(r for r in locations if v.category(r) == "countertop")
    recipe.update(scope="countertop", surface=surface)
    pair = [v.branch(ledger, recipe, control, v.Noise(SEED, "dev")) for control in (True, False)]
    # Get the target contract on support only. Never use its move outcome as a label.
    with v.native(ledger, game, "training") as env:
        v.follow(env, "target-contract", [*recipe["prefix"], "go to " + surface])
        key = v.request("move", surface, detector=env._detector, obj=recipe["object_id"], known={"countertop"}).key
    if (key.operation, key.scope) != TARGET:
        raise ValueError("target contract")
    cases = [scan(games[f][0], ledger, "qualification") for f in QUAL]
    return sources, ordinary, pair, key, cases


def qualify(seed, evolve, prepared, ledger):
    sources, ordinary, _, target, banks = prepared
    v.cpu(seed)
    skills = v.BoundSkills(torch.device("cpu"), evolve=evolve)
    models, decisions = {}, {}
    for position, record in enumerate(sources):
        skills.commit_sources(position, {record.family: [record]})
    for key in [*ordinary, target]:
        model = skills.instantiate(key.family)
        if key != target:
            for _ in range(12):
                skills.adapt(model, ordinary[key])
        name = (key.operation, key.scope)
        cases = [table[name] for table in banks if name in table]
        module = v.qualify_model(ledger, key, model, cases)
        decisions["/".join(name)] = dict(coverage=len(cases), passed=module is not None,
                                          sha=module.digest if module else None)
        if module:
            models[key] = BoundPolicy.from_frozen(module.weights, torch.device("cpu")).eval().requires_grad_(False)
    return models, dict(gates=decisions, updates=skills.optimizer_steps, version=skills.versions[target.family])


class Rules(v.KnowledgeRules):
    def __init__(self, enabled):
        super().__init__(enabled)
        self.blocks = 0

    def eligible(self, req, obs):
        ok = super().eligible(req, obs)
        if not ok and req.key.operation == "move" and v.category(req.receptacle) == "countertop":
            self.blocks += 1
        return ok


def run():
    games = roster()
    files = [local_train(g) for g in sum(games.values(), [])]
    os.environ["ALFWORLD_DATA"] = str(v.V5)
    isolate([NATIVE_RUNTIME, *files], tempfile.mkdtemp(dir=os.environ["TMPDIR"]))
    bindings = {str(f.relative_to(v.V5)): sha256(f.read_bytes()).hexdigest() for f in files}
    if len(set(bindings.values())) != len(files):
        raise ValueError("duplicate content")
    v.cpu(SEED)
    ledger = v.InteractionLedger(12000)
    prepared = prepare(games, ledger)
    pair = prepared[2]
    print(json.dumps(dict(stage="development-v2.1", bindings=bindings, seeds=SEEDS, probe=pair, adam_lr=.003,
                          torch=torch.__version__, preparation=ledger.snapshot())), flush=True)
    for seed in SEEDS:
        # K has no inputs to fit/qualification. Charge the same shared prefix to both K settings.
        for evolve in (False, True):
            before = ledger.total
            models, skill = qualify(seed, evolve, prepared, ledger)
            charge = ledger.total-before
            for arm in ARMS[2*int(evolve):2*int(evolve)+2]:
                rules = Rules(arm in ("K-only", "Full"))
                rules.pair("countertop", *pair, 411)
                scores = []
                for floor in SCORE:
                    game = games[floor][0]
                    blocks, steps = rules.blocks, ledger.total
                    solved, actions, trace = v.episode(ledger, game, rules, None, models,
                                                      v.Noise(seed, game), 60)
                    scores.append(dict(floor=floor, game=game, success=solved, trace=trace, actions=actions,
                                       blocked=rules.blocks-blocks, charged=ledger.total-steps))
                print(json.dumps(dict(seed=seed, arm=arm, skill=skill, qualification_charge=charge,
                                      withdrawn=sorted(rules.withdrawn), scores=scores)), flush=True)
    return ledger.snapshot()


if __name__ == "__main__":
    started = monotonic()
    print(json.dumps(dict(physical=run(), seconds=monotonic()-started)))
