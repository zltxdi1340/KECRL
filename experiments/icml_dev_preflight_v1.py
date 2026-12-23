"""One-shot development checks. No formal reader, training runner or release flag."""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import tempfile
from time import monotonic

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = Path("/data/zl202621/KECRL/configs")
SEED = 2026121901
FOLDS = {"dev": [411, 412], "support": [414, 413], "probe": [406],
         "qualification": [416, 421, 427], "panel": [417, 428, 419, 430]}


def isolate(files, scratch):
    from experiments.alfworld_kecrl_v36_custody import landlock, runtime_imports
    scratch = Path(scratch)
    runtime_imports(scratch)
    os.environ.update(TMPDIR=str(scratch), TEMP=str(scratch), TMP=str(scratch))
    tempfile.tempdir = str(scratch)
    landlock([ROOT/"experiments", ROOT/"src", Path(sys.prefix), *files,
              *map(Path, ("/usr", "/etc", "/proc", "/sys", "/dev/urandom", "/dev/random"))],
             [scratch, Path("/dev/null"), Path("/dev/shm")])


def alf_paths():
    from experiments import alfworld_kecrl_v5 as v
    from experiments.alfworld_kecrl_v5_env import TRAIN

    prior = v.read(ROOT/"configs/alfworld_kecrl_v1_protocol_draft.json",
                   "8178913103d5c9b52d3f7333c1f2b39778387317ef97e18c3bee015c9dc10b3d")
    logs = ROOT/"logs/alfworld-kecrl-v5"
    seal = v.read(logs/"formal-2026-12-17"/
                  "d48c033a00b10b251ea7dd0d71513658a5750d2c49aa63fd1791bccb00c34593"/"stage1-seal.json",
                  "752932301b7f1cf907bfc282d59c7cf851f75d976ce68c3a2d64c055224d57f7")
    acquisition = v.read(logs/"recheck-public-acquisition/inputs.json",
                         "d68fd860e2b02f01717fdeeedb112bc300be7c3855ab29787acbf759e8766969")
    used = set(sum(prior["corpus"]["floorplans"].values(), []))
    used.update(r["floor"] for r in acquisition["floors"])
    used.update(n for cell in seal["cells"] for n in cell["train_floors"])
    floors = sum(FOLDS.values(), [])
    if len(set(floors)) != len(floors) or used.intersection(floors):
        raise ValueError("historical or overlapping floor")
    games = {}
    for floor in floors:
        target = ("Toilet" if floor in (412, 419, 430) else "Cabinet" if floor == 413
                  else "CounterTop")
        task = "pick_two_obj_and_place" if floor == 406 else "pick_and_place_simple"
        names = [str(path.relative_to(TRAIN.parent))
                 for path in TRAIN.glob(f"{task}-*-None-{target}-{floor}/*/game.tw-pddl")
                 if "Sliced" not in path.parent.parent.name]
        games[floor] = sorted(names, key=lambda g: (sha256(f"{SEED}:{g}".encode()).digest(), g))
        if len(names) < (2 if floor in FOLDS["panel"] else 1):
            raise ValueError(f"insufficient floor {floor}")
    return games


def alf(scratch):
    import torch
    from experiments import alfworld_kecrl_v5 as v
    from experiments import alfworld_kecrl_v5_acquisition as acq
    from experiments.alfworld_kecrl_v5_env import local_train, NATIVE_RUNTIME

    games = alf_paths()
    selected = games[412][:2] + games[411][:3]
    files = [local_train(g) for g in selected]
    os.environ["ALFWORLD_DATA"] = str(v.V5)
    isolate([NATIVE_RUNTIME, *files], scratch)
    v.cpu(SEED)
    ledger = v.InteractionLedger(1800)
    lessons, targets, pairs = [], [], []
    for game in selected:
        recipe = acq.make_recipe(game, "closed_container", ledger)
        if not recipe:
            continue
        source = game in games[412]
        with v.native(ledger, game, "probe") as env:
            obs = v.follow(env, "dev", recipe["prefix"])
            if obs is None:
                continue
            if source:
                dest = recipe["control"]
                if obs.detect(v.atom("Open", dest)) is not v.Truth.TRUE:
                    obs = env.step("open " + dest).observation
            else:
                counters = [r for r in acq.public_locations(obs) if v.category(r) == "countertop"]
                if not counters:
                    continue
                dest = counters[0]
                obs = env.step("go to " + dest).observation
            req = v.request("move", dest, detector=env._detector, obj=recipe["object_id"],
                            known={v.category(dest)})
            if req is None or not obs.permits((*req.start, *req.hold)):
                continue
            actions = tuple(sorted(v.public_commands(obs, env._detector, clean=obs)))
            if req.command not in actions:
                continue
            result = env.step(req.command)
            if v.effect(result.observation, req) is not True:
                continue
            decision = v.Decision(obs, req, req.key.family, actions, actions.index(req.command), 1., True)
            if source:
                lessons.append(decision)
                continue
            targets.append(decision)
        recipe.update(scope="countertop", surface=dest)
        control, contrast = [v.branch(ledger, recipe, flag, v.Noise(SEED, "dev")) for flag in (True, False)]
        rules = v.KnowledgeRules(True)
        before = rules.eligible(req, obs)
        rules.pair("countertop", control, contrast, 411)
        pairs.append(dict(control=control, contrast=contrast, before=before, after=rules.eligible(req, obs)))

    skill = {}
    if any(d.goal.key.scope != "openable_container" for d in lessons) or any(
            d.goal.key.scope != "fixed_surface" for d in targets):
        raise ValueError("incorrect SPI transfer")
    for seed in range(SEED, SEED + 8):
        skill[seed] = {}
        for evolve in (False, True):
            v.cpu(seed)
            skills = v.BoundSkills(torch.device("cpu"), evolve=evolve)
            family = "TransferObject"
            for i, lesson in enumerate(lessons):
                skills.commit_sources(i, {family: [lesson]})
            model = skills.instantiate(family).eval().requires_grad_(False)
            hits = [model.select(d.observation, d.goal, d.actions) == d.goal.command for d in targets]
            skill[seed][str(evolve)] = dict(version=skills.versions[family], hits=hits,
                                            updates=skills.optimizer_steps)
    return dict(counts={f: len(g) for f, g in games.items()}, panel_path_digest=sha256(
                json.dumps([games[f][:2] for f in FOLDS["panel"]]).encode()).hexdigest(),
                dev_files={g: sha256(p.read_bytes()).hexdigest() for g, p in zip(selected, files)},
                steps=ledger.snapshot(), pairs=pairs, source_lessons=len(lessons), skill=skill,
                torch=torch.__version__, adam_lr=.003, target_updates=0)


def crafter(scratch):
    import crafter as native
    from experiments import crafter_knowledge_skill_bridge_v2_formal_dev4_manifests_v1 as m
    from experiments import crafter_knowledge_skill_bridge_v2_execution as e
    from experiments import icml_claims_v1 as claims

    p, layouts = m.p, m.layouts
    dev, first, assets = m.development_inputs()
    old = p.read(ARCHIVE/p.MANIFEST.name, layouts.OLD_MANIFEST_SHA)["rows"]
    rgb = p.read(ARCHIVE/layouts.OLD_RGB.name, layouts.OLD_RGB_SHA)["initial_rgb_sha256"]
    prior = p.read(m.OUTPUT/"nonterminal-manifest.json",
                   "fd49d4e88b484022c623eb7104336f291098705bd66a6b2ccaa0f4fdf627920d")
    opaque = p.read(layouts.OPAQUE, layouts.OPAQUE_SHA)
    smoke = layouts.build_smoke()["rows"]
    history = old + dev + smoke + prior["rows"]
    fingerprints = {**rgb, **first, **m.rgb.fingerprints(smoke, assets), **prior["first_rgb"]}
    m._partition_ids(history, fingerprints)
    p.require(not ({SEED, *claims.B_ROOTS} & {r["root"] for r in history}), "root collision")
    rows = []
    for i, (role, roster) in enumerate(m.ROSTER.items()):
        for j, (slot, count) in enumerate(roster.items()):
            if slot == "chain" and role != p.COMPOSITION:
                continue
            for n in range(count):
                row = m._base_row(SEED, 0, role, slot, n, 910000000+i*10000+j*100+n)
                row["scene_id"] = f"dev19/{role}/{slot}/{n}"
                rows.append(row)
    for n in range(48):
        row = m._base_row(SEED, 0, p.QUALIFICATION, "wood_refill", n, 910040000+n)
        row["scene_id"] = f"dev19/fallback/{n}"
        rows.append(row)
    frames = m.rgb.fingerprints(rows, assets)
    for r in rows:
        m._validate_row(r)
    m._partition_ids(history + rows, {**fingerprints, **frames})
    proof = p.verify_formal_identity_isolation(history + rows, opaque["identities"],
                                               list(fingerprints.values()) + list(frames.values()))
    p.require(dict(proof, identities=opaque["identities"]) == opaque and proof["sha256"] == layouts.FORMAL_COMMITMENT,
              "identity commitment")
    support = [r for r in rows if r["role"] == p.SUPPORT and r["slot"] == "wood_open"]
    p.require(len(support) == 12 and len(rows) == 440, "development roster")
    digest = p.digest(p.canonical(rows))
    isolate([], scratch)
    budget = e.Budget()
    ground = e.public.Ground(assets)
    trials = []
    for row in support:
        budget.call(p.SUPPORT, "trial", row["scene_id"])
        world = e.public.Native(row, p.SUPPORT, budget, 12)
        p.require(p.digest(world.public.rgb.tobytes()) == frames[row["scene_id"]], "native first RGB")
        heading = -1
        actions = []
        for _ in range(12):
            action = e.public.teacher(world.public, ground.grid(world.public.rgb), "wood", heading)
            if action is None:
                break
            actions.append(action)
            _, _, done = budget.call(p.SUPPORT, "step", row["scene_id"], lambda: world.step(action))
            if action < 4:
                heading = action
            if done or world.public.inv["wood"]:
                break
        trials.append(dict(scene=row["scene_id"], actions=actions, wood=world.public.inv["wood"]))
    p.require(sum(len(t["actions"]) for t in trials) == budget.counts[p.SUPPORT, "step"], "steps")
    return dict(development_rows=440, manifest_digest=digest, prior_rows=len(history),
                opaque_count=len(opaque["identities"]), costs=budget.rows(), trials=trials,
                native=native.__file__, updates=0)


if __name__ == "__main__":
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or os.environ.get("OMP_NUM_THREADS") != "1":
        raise PermissionError("single-thread CPU only")
    start = monotonic()
    work = tempfile.mkdtemp(prefix="icml-dev-", dir=os.environ["TMPDIR"])
    data = {"alf": alf, "crafter": crafter}[sys.argv[1]](work)
    print(json.dumps(dict(stage="development_only", seed=SEED, python=sys.version, device="cpu",
                          source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                          seconds=monotonic()-start, result=data), allow_nan=False, sort_keys=True))
