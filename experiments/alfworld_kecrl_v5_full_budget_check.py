"""Observe full-budget v5 train runs without changing decisions, budgets or the candidate."""

from collections import Counter
from contextlib import ExitStack
from functools import wraps
from hashlib import sha256
import json
import multiprocessing as mp
from pathlib import Path
import re
from time import monotonic, process_time
from unittest.mock import patch

from experiments import alfworld_kecrl_v5 as v5
from experiments.alfworld_kecrl_v5_baselines import CausalHRL, ModularRouter, applies, literals, signature
from experiments.alfworld_kecrl_v5_env import Noise
from src.environments.alfworld_kecrl_adapter_v1 import ALFWorldAdapter, Truth


OUTPUT = v5.ROOT / "logs/alfworld-kecrl-v5/full-budget-seed1"
WORKERS = 20


def conditions():
    primary = [(m, "trivalent", 0., 0.) for m in v5.METHODS]
    primary += [("Full", mode, fp, miss) for mode in ("trivalent", "closed_world")
                for fp, miss in ((.20, 0.), (0., .10), (0., .20))]
    primary += [(arm, "trivalent", fp, miss) for arm in ("Unverified-Rule-Update", "MTSGI")
                for fp, miss in ((.20, 0.), (0., .20))]
    supplemental = [(arm, "trivalent", fp, miss) for arm in ("Static", "STRIPS-RL", "Causal HRL")
                    for fp, miss in ((.20, 0.), (0., .20))]
    supplemental += [("Full", "closed_world", 0., 0.)]
    return [(v5.SEED0, method, "default", mode, fp, miss) for method, mode, fp, miss in primary + supplemental]


def truth(value):
    return value.name if isinstance(value, Truth) else value


def clauses(rule):
    return [[list(x) for x in sorted(clause)] for clause in rule]


def feedback_label(text):
    message = text.strip().lower()
    if re.search(r"nothing happens|not (?:a )?valid|not understood|unknown command|cannot|can't|don't see|cannot see|not possible|not carrying|not holding", message):
        return "public_refusal"
    return "public_non_refusal"


class Monitor:
    def __init__(self):
        self.episodes, self.probes, self.rule_observations = [], [], []
        self.optimizer, self.router = [], []
        self.active = self.probe = self.model = None
        self.scope_requests = {}

    def step(self, original, ep, command):
        result = original(ep, command)
        focus = self.active if self.active is not None else self.probe
        if focus is not None:
            obs = result.observation
            row = dict(command=command, feedback=obs.text, response=feedback_label(obs.text),
                       reward=result.reward, terminated=result.terminated, truncated=result.truncated,
                       state=sha256(repr(obs.facts).encode()).hexdigest()[:20])
            if self.active is not None:
                row["turn"] = obs.turn
            focus["actions"].append(row)
            if self.active is not None and "_decisions" in focus:
                row["causal_choices"] = focus.pop("_decisions")
        return result

    def episode(self, original, ledger, game, rules, actor, models, noise, horizon, training=False):
        row = dict(game=game, training=training, horizon=horizon, actions=[])
        self.active = row
        try:
            result = original(ledger, game, rules, actor, models, noise, horizon, training)
        finally:
            self.active = None
        row.pop("_decisions", None)
        row.update(solved=result[0], counters=result[1],
                   end=("native_success" if result[0] else "truncated" if row["actions"] and row["actions"][-1]["truncated"]
                        else "native_end" if row["actions"] and row["actions"][-1]["terminated"]
                        else "hold_unverified" if result[1].get("hold_unverified") else "no_dispatch"))
        self.episodes.append(row)
        return result

    def branch(self, original, ledger, row, control, noise):
        dest = (row["control"] if control else row["surface"]) if "surface" in row else row["appliance"]
        _, target = v5.primitive(row, dest)
        probe = dict(game=row["game"], scope=v5.category(row.get("surface", row.get("appliance"))),
                     control=control, actions=[])
        self.probe = probe
        original_apply = noise.apply

        def apply(obs, *args, **kwargs):
            noisy = original_apply(obs, *args, **kwargs)
            probe.update(clean_target=truth(obs.detect(target)), viewed_target=truth(noisy.detect(target)))
            return noisy

        try:
            with patch.object(noise, "apply", apply):
                result = original(ledger, row, control, noise)
        finally:
            self.probe = None
        probe["result"] = result
        probe["exit"] = ("decision" if "viewed_target" in probe else
                         "post_action_public_check" if probe["actions"] and
                         probe["actions"][-1]["command"] == v5.primitive(row, dest)[0]
                         else "prefix_or_clean_precheck")
        self.probes.append(probe)
        return result

    def method(self, original, method, seed):
        rules, actor = original(method, seed)
        self.model = rules
        self.actor = actor
        observe = rules.observe

        def observed(req, before, after, reached):
            scoped = applies(req)
            if scoped:
                op, scope = signature(req)
                self.scope_requests[scope] = req
                old = clauses(rules.rule(req))
            result = observe(req, before, after, reached)
            if scoped:
                self.rule_observations.append(dict(scope=scope, operation=op, source="episode" if self.active else "ordinary",
                    reached=reached, open=truth(before.detect(v5.atom("Open", req.receptacle))),
                    before=old, after=clauses(rules.rule(req)), literals=[list(x) for x in sorted(literals(before, req))]))
            return result

        rules.observe = observed
        if isinstance(rules, CausalHRL):
            update = rules.update_option

            def update_option(req, reward, reached, successors, after, terminal):
                key = signature(req)
                previous = rules.q[key]
                self.scope_requests[key[1]] = req if applies(req) else self.scope_requests.get(key[1])
                result = update(req, reward, reached, successors, after, terminal)
                if self.active:
                    self.active["actions"][-1]["option_update"] = dict(key=key, previous=previous, next=rules.q[key], reached=reached)
                return result

            rules.update_option = update_option
        if actor is not None:
            learn = actor.learn

            def learning(items):
                updates = actor.updates
                result = learn(items)
                self.optimizer.append(dict(source="episode" if self.active else self.learning_source, new=len(items),
                    demos=sum(item.demonstration for item in items), buffer=len(actor.buffer), updates=actor.updates-updates))
                return result

            actor.learn = learning
            if isinstance(actor, ModularRouter):
                end_task = actor.end_task

                def completed(ok):
                    count = len(actor.frozen)
                    result = end_task(ok)
                    self.router.append(dict(accepted=ok, frozen=len(actor.frozen)-count))
                    return result

                actor.end_task = completed
        return rules, actor

    def wrap(self, stack, obj, name, hook):
        original = getattr(obj, name)

        @wraps(original)
        def wrapped(*args, **kwargs):
            return hook(original, *args, **kwargs)

        stack.enter_context(patch.object(obj, name, wrapped))

    def run(self, config, key, bundle):
        def label(original, source):
            @wraps(original)
            def wrapper(*args, **kwargs):
                self.learning_source = source
                return original(*args, **kwargs)

            return wrapper

        def route(original, *args, **kwargs):
            result = original(*args, **kwargs)
            if self.active is not None and isinstance(self.model, CausalHRL):
                desired, exploration = result
                self.active["_decisions"] = [[option.command, self.model.preference(option), idx == 0]
                                             for idx, group in enumerate((desired, exploration)) for option in group]
            return result

        self.learning_source = "ordinary"
        t = process_time()
        with ExitStack() as stack:
            self.wrap(stack, ALFWorldAdapter, "step", self.step)
            self.wrap(stack, v5, "episode", self.episode)
            self.wrap(stack, v5, "branch", self.branch)
            self.wrap(stack, v5, "make_method", self.method)
            self.wrap(stack, v5, "route", route)
            for name in ("ordinary_transition", "demonstrate"):
                stack.enter_context(patch.object(v5, name, label(getattr(v5, name), name)))
            summary = v5.cell(config, key, bundle, False)
        summary["worker_cpu_seconds"] = process_time()-t
        rules = self.model
        summary["scope_rules"] = {}
        for scope, req in self.scope_requests.items():
            if scope not in v5.SCOPES or req is None:
                continue
            item = dict(clauses=clauses(rules.rule(req)))
            if hasattr(rules, "withdrawn"):
                item.update(withdrawn=scope in rules.withdrawn)
            if isinstance(rules, CausalHRL):
                item.update(paired_support=rules.effects[scope][True], paired_opposition=rules.effects[scope][False],
                            released=rules.released(scope), option_value=rules.q[signature(req)])
            summary["scope_rules"][scope] = item
        summary["monitor"] = dict(episodes=self.episodes, probes=self.probes, observations=self.rule_observations,
                                  optimizer=self.optimizer, router=self.router)
        return summary


def worker(args):
    index, jobs, config, bundle = args
    path = OUTPUT/f"worker-{index:02d}"
    v5.sandbox(path)
    for ordinal, key in jobs:
        summary = Monitor().run(config, key, bundle)
        v5.write(path/f"cell-{ordinal:02d}.json", summary)
        print(f"{ordinal:02d} / worker {index:02d} {key} -> {summary['successes']}/24, {summary['duration']:.2f}s", flush=True)


def main():
    if OUTPUT.resolve(strict=False) != OUTPUT:
        raise PermissionError("diagnostic output must be physically in this repository")
    v5.cpu()
    config = v5.read(v5.CONFIG)
    assert config["budget"]["adaptation_updates"] == 12 and config["budget"]["episode"] == 60 and v5.PROBE_LIMIT == 16
    jobs = list(enumerate(conditions()))
    assert len(set(key for _,key in jobs)) == 27
    bundle = v5.input_bundle(v5.SEED0)
    eligible = {scope: len(rows) for scope,rows in bundle[2].items()}
    OUTPUT.mkdir(parents=True, exist_ok=False)
    start = monotonic()
    with mp.get_context("spawn").Pool(WORKERS, maxtasksperchild=1) as pool:
        pool.map(worker, [(i,jobs[i::WORKERS],config,bundle) for i in range(WORKERS)])
    elapsed = monotonic()-start
    rows = []
    for ordinal,key in jobs:
        path = OUTPUT/f"worker-{ordinal % WORKERS:02d}"/f"cell-{ordinal:02d}.json"
        raw = path.read_bytes()
        row = json.loads(raw)
        if tuple(row["key"])!=key or row["native"]["resets"]["final_test"]:
            raise RuntimeError("incorrect diagnostic coverage or role")
        rows.append(dict(key=key, ordinal=ordinal, path=str(path.relative_to(OUTPUT)), sha256=sha256(raw).hexdigest(),
                         **{k:v for k,v in row.items() if k not in {"key","monitor"}}))
    v5.write(OUTPUT/"summary.json", dict(runtime_seconds=elapsed, workers=WORKERS, primary=20, supplemental=7,
        eligible_independent_pairs=eligible, settings=dict(updates=12,horizon=60,probe_pair_cap=16,seed=v5.SEED0),
        rows=rows))


if __name__ == "__main__":
    main()
