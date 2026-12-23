"""ALFWorld A6. Public observations only, replay without an environment."""
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict
from unittest.mock import patch

from experiments import icml_alf_custody_v5 as c
from experiments.alfworld_kecrl_v4_control import SkillKey
from experiments.alfworld_kecrl_v5_env import native_file
from src.environments.alfworld_kecrl_adapter_v1 import native_command

a, v, dev, check = c.a, c.v, c.dev, c.check
torch = a.torch
CPU = torch.device("cpu")
NATIVE = v.native
ORDER = ("go/navigable", "open/openable_container", "take/openable_container", "take/fixed_surface", c.TARGET)
ARMS = a.ARMS
QUAL = tuple(c.FOLDS["qualification"])


def sha(obj):
    return dev.sha(c.encode(obj))


def same(left, right, message):
    check(c.encode(left) == c.encode(right), message)


def key_of(data):
    return SkillKey(**dict(data, parameter_types=tuple(data["parameter_types"]),
                           start=tuple(map(tuple, data["start"])), hold=tuple(map(tuple, data["hold"]))))


def actor(blob):
    return a.BoundPolicy.from_frozen(blob, CPU).eval().requires_grad_(False)


class Journal:
    """Record before and after each operation. On audit consume exactly the same sequence."""
    def __init__(self, games, limit, *, output=None, replay=None):
        check((output is None) != (replay is None), "journal mode")
        self.allowed = games
        self.book = v.InteractionLedger(limit)
        self.out = output
        self.rows = iter(replay) if replay is not None else None
        self.counts = Counter()

    def event(self, op, **fields):
        row = dict(op=op, **fields)
        if self.rows is None:
            self.out.write(c.encode(row))
            self.out.flush()
        else:
            same(row, next(self.rows), "operation mismatch")
        self.counts[op] += 1

    @contextmanager
    def open(self, ledger, game, kind, horizon=60):
        check(ledger is self.book and game in self.allowed and kind in self.allowed[game]
              and horizon == 60, "unauthorized scene or channel")
        self.event("enter", game=game, kind=kind)
        if self.rows is not None:
            # Use the same public detector as the native adapter. Never create a backend on replay.
            rows = []
            header = next(self.rows)
            check(header["op"] == "reset", "reset order")
            first = next(self.rows)
            check(first["op"] == "initial", "initial observation")
            rows.append(dict(reset=header["key"], text=first["text"]))
            role = {"reuse":"final_test", "qualification":"qualification",
                    "probe":"knowledge_acquisition", "training":"development"}[kind]
            ep = ledger.reset(role, game=game, kind=kind, key=header["key"])
            self.counts.update(["reset", "initial"])
            done = False
            while (item := next(self.rows)) != {"op":"exit"}:
                check(item["op"] == "step" and len(rows) <= horizon and not done, "episode boundary")
                result = next(self.rows)
                check(result["op"] == "feedback" and set(result) ==
                      {"op","text","reward","terminated","truncated"}, "step receipt")
                done = result["terminated"] or result["truncated"]
                check(result["truncated"] == (not result["terminated"] and len(rows) == horizon), "horizon")
                ledger.charge(kind, ep)
                rows.append(dict(action=item["action"], **{k:x for k,x in result.items() if k != "op"}))
                self.counts.update(["step", "feedback"])
            self.counts["exit"] += 1
            tape = dev.Tape(rows)
            yield tape
            check(next(tape.rows, None) is None, "unconsumed actions")
            return

        ctx = (native_file(a.local_train(game), ledger, game, "final_test", kind, horizon)
               if kind == "reuse" else NATIVE(ledger, game, kind, horizon))
        with ctx as env:
            start, act = env.reset, env.step

            def reset(key):
                self.event("reset", key=key)
                obs = start(key)
                self.event("initial", text=obs.text)
                return obs

            def step(cmd):
                self.event("step", action=native_command(cmd))
                result = act(cmd)
                self.event("feedback", text=result.observation.text, reward=result.reward,
                           terminated=result.terminated, truncated=result.truncated)
                return result

            env.reset, env.step = reset, step
            yield env
        self.event("exit")

    def finish(self):
        if self.rows is not None:
            check(next(self.rows, None) is None, "trailing events")
        n = self.counts
        cost = self.book.snapshot()
        check(n["enter"] == n["reset"] == n["initial"] == n["exit"] == sum(cost["resets"].values())
              and n["step"] == n["feedback"] == cost["total"] <= cost["limit"]
              and n["adam"] == n["updated"], "actual charges")
        return dict(cost=cost, operations=dict(n))


def lesson(row, ledger):
    item = a.lesson(a.Example(**row["case"]), ledger)
    check(item and item.goal.key.label == row["key"], "demonstration contract")
    return item


def prepare(spec, ledger):
    game = spec["probe"]
    recipe = a.acq.make_recipe(game, "closed_container", ledger)
    with v.native(ledger, game, "probe") as env:
        locs = a.acq.public_locations(env.reset("probe"))
    surface = next(r for r in locs if v.category(r) == "countertop")
    recipe.update(scope="countertop", surface=surface)
    pair = [v.branch(ledger, recipe, flag, v.Noise(c.SEED, "probe")) for flag in (True, False)]
    check(all(x is True for x in pair), "invalid witness")
    # Reconstruct the selected public prefixes before using any label.
    stream = spec["stream"]
    records = {}
    for g in stream["sources"]:
        source = c.container(g, ledger, "training")
        rows = c.scan(g, ledger, "training")
        rows.pop(c.TARGET, None)
        rows[c.SOURCE] = c.usable(ledger, c.SOURCE, source, "training")
        records[g] = rows
    support = stream["support"]
    records[support] = c.scan(support, ledger, "training")
    prefix = sha(dict(recipe=recipe, support=records))
    check(prefix == spec["binding"] or stream["root"] in dev.ROOTS, "prebound preparation drift")
    sources = [lesson(records[g][c.SOURCE], ledger) for g in stream["sources"]]
    ordinary = {name:[lesson(rows[name], ledger) for rows in records.values() if name in rows]
                for name in ORDER[:-1]}
    check(all(ordinary.values()), "missing ordinary learning input")
    keys = {name:items[0].goal.key for name,items in ordinary.items()}
    case = a.Example(**records[support][c.TARGET]["case"])
    with v.native(ledger, support, "training") as env:
        obs, req = v.contract_case(env, case)
        check(req and v.prepared_precondition(obs, req, False), "target start")
        keys[c.TARGET] = req.key  # Never issue the target action as a demonstration.
    check(all(name == f"{k.operation}/{k.scope}" for name,k in keys.items()) and
          all(x.family == keys[c.TARGET].family for x in sources), "SPI identities")
    samples = []
    for item in [*sources, *(i for group in ordinary.values() for i in group)]:
        features = a.BoundPolicy.features(item.observation, item.goal, item.family, item.actions)
        samples.append(dict(key=item.goal.key.label, commands=item.actions, chosen=item.chosen,
                            features=dev.sha(features.numpy().tobytes()), reward=item.reward))
    return dict(pair=pair, prefix=prefix, samples=samples), sources, ordinary, keys


def init(seed, evolve):
    v.cpu(seed)
    skills = v.BoundSkills(CPU, evolve=evolve)
    return skills, {k:dev.sha(m.frozen()) for k,m in skills.priors.items()}


def fit(seed, evolve, sources, ordinary, keys, journal):
    skills, initial = init(seed, evolve)
    updates, weights = [], {}
    original = torch.optim.Adam.step

    def step(optimizer, *args, **kwargs):
        group, = optimizer.param_groups
        check(group["lr"] == .003 and list(map(id,group["params"])) == list(map(id,model.parameters())),
              "optimizer binding")
        record = dict(spi=name, before=dev.sha(model.frozen()), lr=group["lr"],
                      betas=group["betas"], eps=group["eps"], weight_decay=group["weight_decay"])
        journal.event("adam", **record)
        result = original(optimizer, *args, **kwargs)
        record.update(after=dev.sha(model.frozen()))
        journal.event("updated", after=record["after"])
        updates.append(record)
        return result

    with patch.object(torch.optim.Adam, "step", step):
        name = "prior"
        model = skills.priors[keys[c.TARGET].family]
        for position, item in enumerate(sources):
            skills.commit_sources(position, {item.family:[item]})
        for name in ORDER:
            model = skills.instantiate(keys[name].family)
            if name != c.TARGET:
                for _ in range(12):
                    skills.adapt(model, ordinary[name])
            weights[name] = model.frozen().hex()
    return dict(initial=initial, updates=updates, counts=skills.optimizer_steps,
                version=skills.versions[keys[c.TARGET].family], weights=weights)


def inspect_fit(row, seed, evolve, keys, replay=None):
    _, initial = init(seed, evolve)
    same(initial, row["initial"], "unpaired initialization")
    same(row["counts"], dict(target=48, source=int(evolve), source_gradients=2*int(evolve)), "update counts")
    check(row["version"] == int(evolve) and set(row["weights"]) == set(ORDER), "candidate inventory")
    it = iter(row["updates"])

    def verify_step(name, before):
        step = next(it)
        after = step["after"]
        expected = dict(spi=name, before=before, lr=.003, betas=[.9,.999], eps=1e-8, weight_decay=0)
        check(step == dict(expected, after=after) and len(bytes.fromhex(after)) == 32, "Adam chain")
        if replay:
            replay.event("adam", **{k:x for k,x in step.items() if k != "after"})
            replay.event("updated", after=after)
        return after

    family = keys[c.TARGET].family
    if evolve:
        initial[family] = verify_step("prior", initial[family])
    for name in ORDER:
        stamp = initial[keys[name].family]
        if name != c.TARGET:
            for _ in range(12):
                stamp = verify_step(name, stamp)
        check(dev.sha(bytes.fromhex(row["weights"][name])) == stamp, "unbound candidate")
    check(next(it, None) is None, "extra update")


def train(spec, journal, saved=None):
    with patch.object(v, "native", journal.open), patch.object(a.acq, "native", journal.open):
        prep, sources, ordinary, keys = prepare(spec, journal.book)
    fits = []
    for idx in range(2):
        seed = spec["stream"]["policy_seed"]
        if saved is None:
            row = fit(seed, bool(idx), sources, ordinary, keys, journal)
        else:
            row = saved["fits"][idx]
            inspect_fit(row, seed, bool(idx), keys, journal)
        fits.append(row)
    return dict(stream=spec["stream"], prep=prep, keys={n:asdict(k) for n,k in keys.items()},
                fits=fits, **journal.finish())


def certify(ledger, cases, name, key, data):
    votes = []
    original = v.qualify

    def record(actual, weights, receipts):
        check(key == actual and data == weights, "candidate replaced")
        votes.extend(dict(floor=f, result=r) for f,_,r in receipts)
        return original(actual, weights, receipts)

    with patch.object(v, "qualify", record):
        module = v.qualify_model(ledger, key, actor(data), cases)
    return dict(votes=votes, sha=dev.sha(data), registered=module.digest if module else None)


def qualify(spec, journal, trained):
    banks = []
    ledger = journal.book
    with patch.object(v, "native", journal.open):
        for floor, game in spec["games"]:
            bank = c.scan(game, ledger, "qualification")
            check(set(bank) == set(ORDER) and v.floor_of(game) == floor and
                  (floor in a.QUAL or sha(bank) == spec["prefix"][str(floor)]), "qualification binding")
            banks.append(bank)
        gates, steps = [], []
        preparation = ledger.total
        for row in trained["fits"]:
            before = ledger.total
            gate = {}
            for name in ORDER:
                key = key_of(trained["keys"][name])
                cases = [a.Example(**b[name]["case"]) for b in banks]
                check(all(b[name]["key"] == key.label for b in banks), "qualification contract")
                gate[name] = certify(ledger, cases, name, key, bytes.fromhex(row["weights"][name]))
            gates.append(gate)
            steps.append(ledger.total-before)
    return dict(gates=gates, preparation=preparation, steps=steps, **journal.finish())


def restore(train_data, qual_data, idx, floors):
    models = {}
    gate = qual_data["gates"][idx]
    check(set(gate) == set(ORDER), "missing SPI")
    for name in ORDER:
        row = gate[name]
        data = bytes.fromhex(train_data["fits"][idx]["weights"][name])
        key = key_of(train_data["keys"][name])
        check(name == f"{key.operation}/{key.scope}" and dev.sha(data) == row["sha"] and [r["floor"] for r in row["votes"]] == list(floors),
              "vote or candidate drift")
        module = v.qualify(key, data, [(r["floor"], key, r["result"]) for r in row["votes"]])
        check(row["registered"] == (module.digest if module else None), "registration mismatch")
        if module:
            models[key] = actor(module.weights)
    return models


def score(spec, journal, trained, qualified):
    outcome = {}
    original = a.BoundPolicy.select

    def select(model, obs, req, commands):
        choice = original(model, obs, req, commands)
        calls.append(dict(spi=req.key.label, requested=req.command, chosen=choice))
        return choice

    with patch.object(a.BoundPolicy, "select", select), dev.explore.inspection():
        for i, arm in enumerate(ARMS):
            models = restore(trained, qualified, i//2, spec["floors"])
            rules = a.Rules(bool(i%2))
            rules.pair("countertop", *trained["prep"]["pair"], spec["probe_floor"])
            trials = []
            for game in spec["games"]:
                calls = []
                before = journal.book.total
                ok, actions, trace = v.episode(journal.book, game, rules, None, models,
                                              v.Noise(spec["root"], game), 60, opener=journal.open)
                check(trace["steps"] == journal.book.total-before <= 60, "episode steps")
                trials.append(dict(game=game, success=ok, actions=actions, trace=trace, decisions=calls))
            check(all(dev.sha(m.frozen()) == qualified["gates"][i//2][f"{k.operation}/{k.scope}"]["registered"]
                      for k,m in models.items()), "terminal learning")
            outcome[arm] = dict(trials=trials, withdrawn=sorted(rules.withdrawn), blocks=rules.blocks)
    return dict(arms=outcome, **journal.finish())
