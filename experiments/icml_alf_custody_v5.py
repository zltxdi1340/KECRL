"""ALFWorld stream and scene custody only. No Policy fitting, voting or scoring."""
from dataclasses import asdict
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys
import tempfile
from time import monotonic

from experiments import icml_alf_stream_v4 as dev
from experiments.alfworld_kecrl_v4_driver import check_ledger
from experiments.icml_dev_preflight_v1 import alf_paths, FOLDS, ROOT, SEED

a, v, check = dev.a, dev.v, dev.check
DATA = Path("/data/zl202621/KECRL")
OUT = DATA/"results/icml-alf-panel-v5-20261219"
FREEZE = ROOT/"configs/icml_alf_panel_freeze_v5.json"
PLAN, PANEL, READY = (OUT/f"{name}.json" for name in ("reservation", "panel", "prefixes"))
ROOTS = tuple(range(2026122101, 2026122141))
COUNTS = {406:1, 413:2, 414:3, 416:3, 421:5, 427:3, 417:6, 428:3, 419:6, 430:2}
TARGET, TAKE, SOURCE = "move/fixed_surface", "take/openable_container", "move/openable_container"
LIMIT = 6000
RELEASE = dict(training=False, qualification_votes=False, terminal=False)


def encode(obj):
    return (json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)+"\n").encode()


def digest(path):
    check(path.resolve(strict=True) == path and path.is_file(), "physical file required")
    with path.open("rb") as handle:
        return sha256_file(handle)


def sha256_file(handle):
    h = sha256()
    for block in iter(lambda: handle.read(131072), b""):
        h.update(block)
    return h.hexdigest()


def save(path, obj):
    with path.open("xb") as handle:
        handle.write(encode(obj))
        handle.flush()
        os.fsync(handle.fileno())
    path.chmod(0o444 if path == FREEZE else 0o400)
    return digest(path)


def read(path, expected):
    check(path.resolve(strict=True) == path, "storage drift")
    blob = path.read_bytes()
    check(dev.sha(blob) == expected, "pin drift")
    return json.loads(blob)


def schedule(root, games):
    check(type(root) is int and root in ROOTS, "foreign root")
    def rank(tag, x):
        return dev.sha(f"alf-stream-5/{root}/{tag}/{x}".encode())
    return dict(root=root, policy_seed=int(rank("initialization", 0)[:8], 16),
                sources=sorted(games["413"], key=lambda g: (rank("source", g), g)),
                support=min(games["414"], key=lambda g: (rank("support", g), g)))


def history():
    cfg = ROOT/"configs"
    base = v.read(cfg/"alfworld_kecrl_v1_protocol_draft.json",
                  "8178913103d5c9b52d3f7333c1f2b39778387317ef97e18c3bee015c9dc10b3d")
    old = v.read(cfg/"alfworld_kecrl_v4_protocol.json",
                 "b08696a12199b30de50ab9b7b38ffef009302f2e9de49025c9395ba25fbbb85c")
    stamp = "d48c033a00b10b251ea7dd0d71513658a5750d2c49aa63fd1791bccb00c34593"
    binding = v.read(cfg/"alfworld_kecrl_v5_formal_freeze_2026-12-17.json", stamp)
    for path in (v.SOURCE, v.CONFIG):
        check(digest(path) == binding["dependencies"][str(path.relative_to(ROOT))], "old binding")
    logs = ROOT/"logs/alfworld-kecrl-v5"
    train = v.read(logs/"formal-2026-12-17"/stamp/"stage1-seal.json",
                   "752932301b7f1cf907bfc282d59c7cf851f75d976ce68c3a2d64c055224d57f7")
    probes = v.read(logs/"recheck-public-acquisition/inputs.json",
                    "d68fd860e2b02f01717fdeeedb112bc300be7c3855ab29787acbf759e8766969")
    prior = base["corpus"]["floorplans"]
    floors = set(sum(prior.values(), [])) | set(sum(old["development_gate"]["floor_folds"].values(), []))
    floors.update(f for cell in train["cells"] for f in cell["train_floors"])
    floors.update(r["floor"] for r in probes["floors"])
    floors.update([*FOLDS["dev"], *a.QUAL, *a.SCORE])
    check(not floors.intersection(COUNTS), "historical floor")
    # Exclude the old held-out split by metadata alone. No path into that split.
    reference = floors - set(prior["final_test"])
    games = {str(p.relative_to(v.V5)): digest(p) for floor in sorted(reference)
             for p in a.TRAIN.glob(f"*-{floor}/*/game.tw-pddl")}
    check({v.floor_of(g) for g in games} == reference and len(games) == 2838, "historical train coverage")
    return set(games.values()), dict(excluded=sorted(floors), train_files=len(games),
                                     train_index=dev.sha(encode(games)))


def allocate(pool):
    panels, public = {}, {}
    for floor, count in COUNTS.items():
        names = pool[floor]
        check(len(names) == len(set(names)) == count and all(v.floor_of(g) == floor for g in names),
              "scene inventory")
        check(names == sorted(names, key=lambda g: (dev.sha(f"{SEED}:{g}".encode()), g)), "path order")
        if floor in FOLDS["panel"]:
            panels[str(floor)] = names[:2]
        else:
            public[str(floor)] = names
    return public, panels


def validate(public, panels, bindings, previous):
    selected = sum(public.values(), []) + sum(panels.values(), [])
    check(len(set(selected)) == len(selected) == len(bindings) == 25 and set(selected) == set(bindings),
          "scene identity")
    check(len(set(bindings.values())) == len(selected) and not previous.intersection(bindings.values()),
          "duplicate game bytes")


def sources():
    files = [ROOT/"docs/icml-alf-panel-v5-2026-12-19.md", ROOT/"tests/test_icml_alf_custody_v5.py",
             a.NATIVE_RUNTIME/"libdownward.so"]
    for module in tuple(sys.modules.values()):
        name = getattr(module, "__file__", None)
        if name and str(name).endswith(".py") and any(Path(name).is_relative_to(ROOT/p) for p in ("src", "experiments")):
            files.append(Path(name))
    return {str(p):digest(p) for p in files}


def reserve():
    prior, summary = history()
    pool = alf_paths()
    games, panel = allocate(pool)
    bindings = {g:digest(a.local_train(g)) for g in sum(games.values(), []) + sum(panel.values(), [])}
    validate(games, panel, bindings, prior)
    streams = [schedule(r, games) for r in ROOTS]
    check(len({s["policy_seed"] for s in streams}) == 40, "seed collision")
    sealed = dict(schema="icml-a5-panel", floors=FOLDS["panel"], scenes=panel,
                  bindings={g:bindings[g] for g in sum(panel.values(), [])})
    plan = dict(schema="icml-a5-reservation", history=summary, games=games, streams=streams,
                bindings={g:bindings[g] for g in sum(games.values(), [])},
                panel=dev.sha(encode(sealed)), pool=dev.sha(encode({f:pool[f] for f in COUNTS})),
                roles=FOLDS, arms=a.ARMS, spis=sorted(dev.GATES), releases=RELEASE,
                budget=dict(prefix_check=LIMIT, per_arm_root=48000, terminal=480, horizon=60,
                            episodes=1280, ordinary_updates=12, target_updates=0, adam=0.003, gate=[2,3]),
                runtime=dict(executable=sys.executable, python=sys.version, checkout=str(ROOT), output=str(OUT),
                             packages={p:version(p) for p in ("torch", "textworld", "alfworld", "numpy")}),
                dependencies=sources())
    return sealed, plan


def usable(ledger, name, case, kind):
    with v.native(ledger, case.game, kind) as env:
        obs, req = v.contract_case(env, case)
        if (req and name == f"{req.key.operation}/{req.key.scope}" and
                v.prepared_precondition(obs, req, False) and
                req.command in v.public_commands(obs, env._detector, clean=obs)):
            return dict(case=asdict(case), key=req.key.label)
    return None


def container(game, ledger, kind):
    recipe = a.acq.make_recipe(game, "closed_container", ledger)
    if not recipe:
        return None
    dest = recipe["control"]
    prefix = tuple(recipe["prefix"])
    with v.native(ledger, game, kind) as env:
        obs = v.follow(env, "prepare-container", prefix)
        if obs is None:
            return None
        if obs.detect(v.atom("Open", dest)) is not v.Truth.TRUE:
            prefix += ("open "+dest,)
    return a.Example(game, v.floor_of(game), prefix, "move", dest, recipe["object_id"])


def staged_take(source, ledger, kind):
    if not source:
        return None
    prefix = (*source.prefix, f"move {source.obj} to {source.r}", "inventory")
    case = a.Example(source.game, source.floor, prefix, "take", source.r, source.obj)
    return usable(ledger, TAKE, case, kind)


def scan(game, ledger, kind):
    rows = {}
    for parts, case in a.scan(game, ledger, kind).items():
        name = "/".join(parts)
        if name in dev.GATES and (ready := usable(ledger, name, case, kind)):
            rows[name] = ready
    return rows


def prepare(games, ledger):
    game = games["406"][0]
    recipe = a.acq.make_recipe(game, "closed_container", ledger)
    with v.native(ledger, game, "probe") as env:
        locs = a.acq.public_locations(env.reset("probe"))
    surface = next(r for r in locs if v.category(r) == "countertop")
    recipe.update(scope="countertop", surface=surface)
    pair = [v.branch(ledger, recipe, flag, v.Noise(SEED, "probe")) for flag in (True, False)]
    support, qual, source_cases = {}, {}, []
    for game in games["413"]:
        source = container(game, ledger, "training")
        rows = scan(game, ledger, "training")
        rows.pop(TARGET, None)
        if source and (row := usable(ledger, SOURCE, source, "training")):
            rows[SOURCE] = row
            source_cases.append(source)
        support[game] = rows
    for game in games["414"]:
        support[game] = scan(game, ledger, "training")
    if not any(TAKE in support[g] for g in games["413"]) and any(TAKE not in support[g] for g in games["414"]):
        for source in source_cases:
            if row := staged_take(source, ledger, "training"):
                support[source.game][TAKE] = row
                break

    for floor in FOLDS["qualification"]:
        bank = {}
        for game in games[str(floor)]:
            for key, row in scan(game, ledger, "qualification").items():
                bank.setdefault(key, row)
            if set(bank) == dev.GATES:
                break
        if TAKE not in bank:
            for game in games[str(floor)]:
                if row := staged_take(container(game, ledger, "qualification"), ledger, "qualification"):
                    bank[TAKE] = row
                    break
        qual[str(floor)] = bank
    return dict(probe=dict(recipe=recipe, paired=pair), support=support, qualification=qual)


def validate_prefixes(plan, receipt):
    info = receipt["prefixes"]
    games = plan["games"]
    probe = info["probe"]
    check(probe["recipe"]["game"] == games["406"][0] and probe["paired"] == [True, True],
          "incomplete probe")
    support = info["support"]
    check(set(support) == set(games["413"] + games["414"]), "support coverage")
    labels = {}

    def validate_bank(rows, allowed):
        for name, row in rows.items():
            case = a.Example(**row["case"])
            check(case.game in allowed and case.floor == v.floor_of(case.game) and not case.terminal
                  and case.operation == name.split("/")[0] and name in (dev.GATES | {SOURCE})
                  and row["key"] == labels.setdefault(name, row["key"]), "contract mismatch")

    for game, rows in support.items():
        validate_bank(rows, [game])
        origin = game in games["413"]
        check((SOURCE in rows) == origin and (TARGET in rows) != origin, "source or target")
    for stream in plan["streams"]:
        check(set.union(*(set(support[g]) for g in [*stream["sources"], stream["support"]]))
              == dev.GATES | {SOURCE}, "missing ordinary support")
    banks = info["qualification"]
    check(set(banks) == set(map(str, FOLDS["qualification"])), "qualification floors")
    for floor, rows in banks.items():
        check(set(rows) == dev.GATES, f"prefix coverage {floor}")
        validate_bank(rows, games[floor])
    ledger = v.InteractionLedger(LIMIT)
    active, count = None, 0
    for event in receipt["events"]:
        if event["event"] == "reset":
            game = event["game"]
            floor = str(v.floor_of(game))
            kinds = {"probe":"knowledge_acquisition", "training":"development", "qualification":"qualification"}
            kind = event["kind"]
            check(game in games.get(floor, []) and kind in kinds and event["role"] == kinds[kind]
                  and (kind == "probe" or kind == ("qualification" if floor in banks else "training") and floor != "406"),
                  "unauthorized reset")
            count = 0
            active = ledger.reset(event["role"], game=game, kind=event["kind"], key=event["key"])
        else:
            ep = event["episode"]
            count += 1
            check(type(ep) is int and ep == active and count <= 60 and type(event["reward"]) is int
                  and type(event["terminated"]) is bool and type(event["truncated"]) is bool, "unbound step")
            ledger.charge(ledger.events[ep]["kind"], ep)
            ledger.events[-1].update({key:event[key] for key in ("reward", "terminated", "truncated")})
            if event["terminated"] or event["truncated"]:
                active = None
    check(ledger.total > 0 and check_ledger(ledger) == receipt["cost"] and ledger.events == receipt["events"],
          "preparation costs")


def check_plan(pin):
    plan = read(PLAN, pin)
    check(plan["releases"] == RELEASE and plan["dependencies"] == sources(), "reservation drift")
    return plan


def prebind(pin):
    plan = check_plan(pin)
    ledger = v.InteractionLedger(LIMIT)
    data = dict(schema="icml-a5-check", reservation=pin)
    started = monotonic()
    # Open only the output descriptor before the permanent restriction.
    with READY.open("xb") as handle:
        try:
            os.environ["ALFWORLD_DATA"] = str(v.V5)
            files = [a.local_train(g) for g in plan["bindings"]]
            a.isolate([a.NATIVE_RUNTIME, *files], tempfile.mkdtemp(dir=DATA/"tmp"))
            for game, stamp in plan["bindings"].items():
                check(digest(a.local_train(game)) == stamp, "game drift")
            v.cpu(SEED)
            data["prefixes"] = prepare(plan["games"], ledger)
        finally:
            data.update(events=ledger.events, cost=ledger.snapshot(), seconds=monotonic()-started)
            handle.write(encode(data))
            handle.flush()
            os.fsync(handle.fileno())
            os.fchmod(handle.fileno(), 0o400)
    validate_prefixes(plan, data)
    return dict(sha256=dev.sha(encode(data)), cost=data["cost"], seconds=data["seconds"])


def declaration(pin, receipt_sha):
    plan = check_plan(pin)
    panel, expected = reserve()
    check(encode(expected) == encode(plan) and panel == read(PANEL, plan["panel"]), "roster drift")
    receipt = read(READY, receipt_sha)
    check(receipt["reservation"] == pin and receipt["schema"] == "icml-a5-check", "foreign check")
    validate_prefixes(plan, receipt)
    return dict(schema="icml-a5-scene-freeze", reservation=pin, prefixes=receipt_sha, panel=plan["panel"],
                directory=str(OUT), arms=plan["arms"], roots=list(ROOTS), releases=RELEASE,
                streams=plan["streams"], budget=plan["budget"], roles=plan["roles"], spis=plan["spis"])


def main(args):
    check(OUT.resolve() == OUT and FREEZE.resolve() == FREEZE, "physical destinations")
    if args == ["reserve"]:
        panel, plan = reserve()
        OUT.mkdir(mode=0o700)
        check(save(PANEL, panel) == plan["panel"], "panel binding")
        return dict(reservation=save(PLAN, plan), panel=plan["panel"], streams=len(plan["streams"]),
                    history=plan["history"]["train_files"], public=len(plan["bindings"]),
                    sealed=len(panel["bindings"]))
    if len(args) == 2 and args[0] == "prefix":
        return prebind(args[1])
    if len(args) == 3 and args[0] == "seal":
        return dict(sha256=save(FREEZE, declaration(*args[1:])), releases=RELEASE)
    if len(args) == 2 and args[0] == "verify":
        frozen = read(FREEZE, args[1])
        expected = declaration(frozen["reservation"], frozen["prefixes"])
        check(encode(frozen) == encode(expected), "scene freeze drift")
        return dict(verified=args[1], roots=len(ROOTS), qualification_prefixes=15,
                    panel_games=8, releases=RELEASE)
    raise ValueError("reserve | prefix RESERVATION | seal RESERVATION PREFIX | verify FREEZE")


if __name__ == "__main__":
    print(json.dumps(main(sys.argv[1:]), allow_nan=False))
