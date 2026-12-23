"""One independent train-only development stream. Replay never loads a game."""
from contextlib import contextmanager
from dataclasses import asdict
from hashlib import sha256
import json
import os
import sys
import tempfile
from time import monotonic
from types import SimpleNamespace
from unittest.mock import patch

from experiments import icml_alf_exploration_v3 as explore
from src.environments.alfworld_kecrl_adapter_v1 import Step, native_command

a, v = explore.trace.a, explore.v
ROOTS = tuple(range(2026121921, 2026121925))
FAMILIES = ("Candle", "SprayBottle")
GATES = {"go/navigable", "take/fixed_surface", "take/openable_container",
         "open/openable_container", "move/fixed_surface"}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return sha256(data).hexdigest()


def schedule(root, pool):
    check(type(root) is int and root in ROOTS, "development roots only")
    def rank(tag, x):
        return sha(f"alf-stream-4/{root}/{tag}/{x}".encode())
    sources = []
    for family in FAMILIES:
        paths = [p for p in pool if p.startswith(f"train/pick_and_place_simple-{family}-None-Toilet-412/")]
        check(len(paths) == (2 if family == "Candle" else 3) and len(set(paths)) == len(paths), "source pool")
        sources.append(min(paths, key=lambda g: rank("draw", g)))
    return dict(root=root, sources=sorted(sources, key=lambda g: rank("order", g)),
                policy_seed=int(rank("initialization", 0)[:8], 16))


def allocate():
    games = a.roster()
    pool = sorted(str(p.relative_to(a.TRAIN.parent)) for family in FAMILIES for p in
                  a.TRAIN.glob(f"pick_and_place_simple-{family}-None-Toilet-412/*/game.tw-pddl"))
    return games, pool


class Tape:
    """Public text and actions only. A replay spends no native interaction."""
    def __init__(self, rows):
        self.rows = iter(rows)
        self._detector = v.InstanceDetector()
        self._ledger = SimpleNamespace(events=[{}])

    def reset(self, key):
        row = next(self.rows)
        check(row.keys() == {"reset", "text"} and row["reset"] == key, "reset mismatch")
        self._detector.reset(key)
        return self._detector.observe(row["text"])

    def step(self, command):
        row = next(self.rows)
        check(row["action"] == native_command(command) and type(row["reward"]) is int
              and type(row["terminated"]) is bool and type(row["truncated"]) is bool, "step mismatch")
        obs = self._detector.observe(row["text"], row["action"])
        return Step(obs, row["reward"], row["terminated"], row["truncated"])


def capture(ledger, key, model, cases):
    original = v.native
    trials = []
    weights = model.frozen()

    @contextmanager
    def recorded(book, game, kind):
        check(kind == "qualification" and book is ledger, "qualification isolation")
        log = []
        with original(book, game, kind) as env:
            reset, step = env.reset, env.step

            def start(label):
                obs = reset(label)
                log.append(dict(reset=label, text=obs.text))
                return obs

            def act(command):
                result = step(command)
                log.append(dict(action=native_command(command), text=result.observation.text, reward=result.reward,
                                terminated=result.terminated, truncated=result.truncated))
                return result

            env.reset, env.step = start, act
            yield env
            trials.append(dict(game=game, events=log))

    receipts = []
    # Retain the original adjudicator while recording the three raw votes.
    original_gate = v.qualify
    def record_votes(actual, data, votes):
        check(actual == key and data == weights, "candidate weight drift")
        receipts.extend(votes)
        return original_gate(actual, data, votes)

    with patch.object(v, "native", recorded), patch.object(v, "qualify", record_votes):
        module = v.qualify_model(ledger, key, model, cases)
    for case, trial, (floor, matched, outcome) in zip(cases, trials, receipts, strict=True):
        check(floor == case.floor and key == matched and trial["game"] == case.game, "qualification case")
        trial.update(case=asdict(case), outcome=outcome)
    return module, dict(key=asdict(key), candidate=weights.hex(), sha=sha(weights), trials=trials,
                        registered=module.digest if module else None)


def fit(seed, evolve, prepared, ledger):
    sources, ordinary, _, target, banks = prepared
    v.cpu(seed)
    skills = v.BoundSkills(a.torch.device("cpu"), evolve=evolve)
    init = sha(skills.priors[target.family].frozen())
    for i, source in enumerate(sources):
        skills.commit_sources(i, {source.family: [source]})
    models, gates = {}, {}
    for key in [*ordinary, target]:
        model = skills.instantiate(key.family)
        if key != target:
            for _ in range(12):
                skills.adapt(model, ordinary[key])
        name = key.operation, key.scope
        module, gates["/".join(name)] = capture(ledger, key, model, [b[name] for b in banks])
        if module:
            models[key] = a.BoundPolicy.from_frozen(module.weights, a.torch.device("cpu")).eval().requires_grad_(False)
    return models, dict(gates=gates, initial=init, updates=skills.optimizer_steps, adam=skills.learning_rate,
                        version=skills.versions[target.family])


def run(root):
    started = monotonic()
    games, pool = allocate()
    plan = schedule(root, pool)
    games[412] = plan["sources"]
    files = [a.local_train(g) for g in sum(games.values(), [])]
    os.environ["ALFWORLD_DATA"] = str(v.V5)
    a.isolate([a.NATIVE_RUNTIME, *files], tempfile.mkdtemp(dir=os.environ["TMPDIR"]))
    bindings = {str(f.relative_to(v.V5)): sha(f.read_bytes()) for f in files}
    v.cpu(plan["policy_seed"])
    ledger = v.InteractionLedger(12000)
    prepared = a.prepare(games, ledger)
    data = dict(stage="development-v4", plan=plan, games=games, bindings=bindings, pool=pool,
                preparation=ledger.snapshot(), probe=prepared[2], fits=[], scores={}, torch=a.torch.__version__)
    for i in range(2):
        models, report = fit(plan["policy_seed"], bool(i), prepared, ledger)
        data["fits"].append(report)
        for arm in a.ARMS[2*i:2*i+2]:
            rules = a.Rules(arm in ("K-only", "Full"))
            rules.pair("countertop", *prepared[2], 411)
            trials = []
            for floor in a.SCORE:
                game = games[floor][0]
                with explore.inspection():
                    solved, actions, trace = v.episode(ledger, game, rules, None, models, v.Noise(root, game), 60)
                trials.append(dict(game=game, floor=floor, success=solved, trace=trace, actions=actions))
            data["scores"][arm] = dict(fit=i, trials=trials, withdrawn=sorted(rules.withdrawn))
    return dict(data, physical=ledger.snapshot(), seconds=monotonic()-started)


def replay_gate(data, games):
    from experiments.alfworld_kecrl_v4_control import SkillKey
    fields = dict(data["key"])
    fields["parameter_types"] = tuple(fields["parameter_types"])
    for field in ("start", "hold"):
        fields[field] = tuple(map(tuple, fields[field]))
    key = SkillKey(**fields)
    weights = bytes.fromhex(data["candidate"])
    check(sha(weights) == data["sha"], "weight digest")
    actor = a.BoundPolicy.from_frozen(weights, a.torch.device("cpu")).eval().requires_grad_(False)
    receipts, cost = [], 0
    check(len(data["trials"]) == 3, "coverage")
    for floor, row in zip(a.QUAL, data["trials"], strict=True):
        case = a.Example(**row["case"])
        check(case.floor == floor and games[str(floor)] == [case.game] == [row["game"]]
              and case.operation == key.operation and not case.terminal, "foreign qualification")
        tape = Tape(row["events"])
        before, req = v.contract_case(tape, case)
        outcome = "failure"
        if req and req.key == key and a.v.prepared_precondition(before, req, case.terminal):
            _, reason, _ = v.dispatch(tape, tape._detector, before, req, v.Candidate(key), actor.select,
                                      require_native=case.terminal, policy_obs=v.Noise(0,"qualification").apply(before))
            outcome = "success" if reason == "success" else "failure"
        check(next(tape.rows, None) is None and outcome == row["outcome"], "vote replay")
        cost += len(row["events"])-1
        receipts.append((floor, key, outcome))
    module = v.qualify(key, weights, receipts)
    check((module.digest if module else None) == data["registered"], "registration")
    return cost, sum(r[2] == "success" for r in receipts)


if __name__ == "__main__":
    print(json.dumps(run(int(sys.argv[1])), allow_nan=False))
